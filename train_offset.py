#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import numpy as np
import random
import os
import sys
import copy
from time import time
from random import randint

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn
from torchvision.utils import make_grid
import pandas as pd

from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from omegaconf import DictConfig, OmegaConf

from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from scene import Scene
from scene.streamoff_gaussian_model import GaussianModel
from gaussian_renderer import stream_render

from utils.general_utils import safe_state
from utils.loss_utils import l1_loss, l1_loss_mask, lpips_loss
from utils.image_utils import psnr
from fused_ssim import fused_ssim as ssim
from utils.timer import Timer
from lpipsPyTorch import lpips

from compression.compression_exp import run_compressions, run_decompressions, decompress_geo_attr, run_single_decompression
from compression.decompress import decompress_all_to_ply


to8b = lambda x : (255*np.clip(x.cpu().numpy(),0,1)).astype(np.uint8)

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def training_report(tb_writer, iteration, loss_dict, loss, elapsed, testing_iterations, scene: Scene, gaussian: GaussianModel,
                    renderFunc, renderArgs, stage, lr_dict=None, compress=False, decom_stage=False):
    decom = 'refined' if decom_stage else ''
    if tb_writer and iteration > 49:
        tb_writer.add_scalar(decom + f'train_loss_patches/l1_loss', loss_dict['L1'].item(), iteration)
        tb_writer.add_scalar(decom + f'train_loss_patches/ssim_loss', loss_dict['Ltssim'].item(), iteration)
        tb_writer.add_scalar(decom + f'train_loss_patches/ssimd_loss', loss_dict['Lssim'].item(), iteration)
        tb_writer.add_scalar(decom + f'train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar(decom + f'train_loss_patches/total_points', scene.gaussians.get_xyz.shape[0], iteration)
        if lr_dict is not None and 'transformer' in lr_dict.keys():
            tb_writer.add_scalar(decom + f'train_loss_patches/transformer_lr', lr_dict['transformer'], iteration)
        if 'dist' in loss_dict.keys():
            tb_writer.add_scalar(decom + f'train_loss_patches/dist_loss', loss_dict['dist'].item(), iteration)

        for key, value in loss_dict.items():
            if 'anl' in key:
                tb_writer.add_scalar(decom + f'compression_loss/{key}', value, iteration)

    # Report test and samples of training set
    test_psnr_ = 0.0
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        scene.gaussians.eval()
        #
        if stage == 'coarse':
            validation_configs = ({'name': 'test', 'cameras': [scene.getTestCameras()[idx % len(scene.getTestCameras())] for idx in range(0, 4)]},
                                  {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(0, 34)]})
        else:
            validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                                  {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, len(scene.getTrainCameras()), 40)]})
        com = 'decompress' if compress else ''
        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0

                for idx, viewpoint in enumerate(config['cameras']):
                    outputs = renderFunc(viewpoint, gaussian, *renderArgs, stage, evaluation=True)

                    image = torch.clamp(outputs["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    try:
                        if tb_writer and (idx % 5 == 0) and stage == 'coarse':
                            tb_writer.add_images(config['name'] + com + decom + f"_view/render_{viewpoint.image_name}", image[None], global_step=iteration)
                        if tb_writer and config['name'] == 'test' and stage != 'coarse' and (idx % 20 == 1):
                            tb_writer.add_images(config['name'] + com + decom + f"_view/render_{viewpoint.image_name}", image[None], global_step=iteration)
                    except:
                        pass
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image, mask=None).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])

                if config['name'] == 'test':
                    tqdm.write(com + decom + f"[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test:.5f} PSNR {psnr_test:.5f}")
                    test_psnr_ = psnr_test

                if tb_writer:
                    tb_writer.add_scalar(config['name'] + com + decom + f'_eval/l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + com + decom + f'_eval/psnr', psnr_test, iteration)
                    # tb_writer.add_scalar(config['name'] + com + decom + f'_eval/test_FPS', test_fps.item(), iteration)

        torch.cuda.empty_cache()

        scene.gaussians.train()
    return test_psnr_


def prepare_output_and_logger(expname):
    if not args.model_path:
        unique_str = expname

        args.model_path = os.path.join("./output/", unique_str)
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations,
                         args, gaussians: GaussianModel, scene, stage, tb_writer, train_iter, timer):
    first_iter = 0

    gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0

    final_iter = train_iter

    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    print(f"loaded {len(train_cams)} images")
    if opt.dataloader:
        viewpoint_stack_loader = DataLoader(train_cams, batch_size=opt.batch_size, shuffle=True, num_workers=6, collate_fn=list)
        loader = iter(viewpoint_stack_loader)

    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")
    first_iter += 1

    for iteration in range(first_iter, final_iter+1):
        iter_start.record()
        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # dynerf's branch
        if opt.dataloader:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                loader = iter(viewpoint_stack_loader)

        # Render
        images = []
        gt_images = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        opacity_list = []

        for idx, viewpoint_cam in enumerate(viewpoint_cams):
            render_pkg = stream_render(viewpoint_cam, gaussians, pipe, background, stage)

            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)
            images.append(image.unsqueeze(0))

            gt_image = viewpoint_cam.original_image.cuda()
            gt_images.append(gt_image.unsqueeze(0))

            opacity_list.append(render_pkg["opacity"])

        gt_image_tensor = torch.cat(gt_images, 0)

        image_tensor = torch.cat(images, 0)
        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)

        # Loss
        Ll1, Lssim, Ltssim = torch.tensor(0), torch.tensor(0), torch.tensor(0)

        Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])
        Lssim = 1.0 - ssim(image_tensor, gt_image_tensor)
        loss = 0.8 * Ll1 + 0.2 * Lssim
        loss = Ll1
        psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()

        loss_dict = {'L1': Ll1, 'Lssim': Lssim, 'Ltssim': Ltssim}

        loss.backward()
        if torch.isnan(loss).any():
            print("loss is nan,end training, reexecv program now.")
            os.execv(sys.executable, [sys.executable] + sys.argv)

        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        opacity_merged = torch.mean(torch.stack(opacity_list), dim=0)
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            # ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log
            total_point = gaussians._xyz.shape[0]
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{4}f}",
                                          "psnr": f"{psnr_:.{2}f}",
                                          "points": f"{total_point}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, gaussians,
                            stream_render, [pipe, background], stage)

            timer.start()
            # Densification
            if iteration < opt.densify_until_iter:
                if iteration > 500:
                    # Keep track of max radii in image-space for pruning
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)
                    gaussians.update_opacity_stats(opacity_merged, visibility_filter, opacity_threshold)

                opacity_threshold = opt.opacity_threshold_coarse
                densify_threshold = opt.densify_grad_threshold_coarse
                
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:  #  and gaussians.get_xyz.shape[0] < 80000
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)

            # Optimizer step
            if iteration < final_iter:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
            else:
                gaussians.save(dataset.model_path, name='coarse.pth', save_geometry_only=True)


def scene_reconstruction_refine(dataset, opt, hyper, pipe, testing_iterations, compres_thres, args,
                                gaussians: GaussianModel, scene, stage, tb_writer, train_iter, timer):
    first_iter = 0
    compression_config = os.path.dirname(args.configs) + "/" + args.compre_config
    assert os.path.isfile(compression_config), f"Compression config file not exists in {compression_config}!"

    gaussians.training_setup(opt)

    if hyper.sorting_enabled:
        gaussians.prune_to_square_shape()
        gaussians.sort_into_grid(hyper, False)

    gaussians.update_bound()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    opacity_threshold = opt.opacity_threshold_coarse
    densify_threshold = opt.densify_grad_threshold_coarse

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    ema_loss_for_log = 0.0

    final_iter = train_iter

    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    batch_size = opt.batch_size
    print(f"loaded {len(train_cams)} images")
    if opt.dataloader:
        viewpoint_stack_loader = DataLoader(train_cams, batch_size=batch_size, shuffle=True, num_workers=8, collate_fn=list)  #  pin_memory=True
        loader = iter(viewpoint_stack_loader)

    neighbor_loss_weight = hyper.neighbor_loss_weight
    neighbor_loss_weight_sum = sum(neighbor_loss_weight.values())
    # gs_num_thre = 150_000
    temporal_reg = opt.temporal_reg
    print(f"stages: {opt.stage}")

    best_test_psnr = 0.0
    best_decom_test_psnr = 0.0
    best_iteration = 0

    compression_iterations = []
    compr_results = None
    relocate_points = 0
    progress_bar = tqdm(range(first_iter, opt.refine_iterations+1), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, final_iter + 1):
        iter_start.record()
        lr_dict = gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
            # gaussians.update_bound()

        # dynerf's branch
        if opt.dataloader:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                loader = iter(viewpoint_stack_loader)

        # Render
        images = []
        images_t = []
        gt_images = []
        dy_masks = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        opacity_list = []
        scale_list = []
        time_feat_loss = []

        time_batch = [viewpoint_camera.time for viewpoint_camera in viewpoint_cams]
        former_feats, added_noises = gaussians.query_time_feats(time_batch, following=False)

        for idx, viewpoint_cam in enumerate(viewpoint_cams):
            render_pkg = stream_render(viewpoint_cam, gaussians, pipe, background, stage, noise=added_noises[idx])

            # render_pkg_t = stream_render(viewpoint_cam, gaussians, pipe, background, stage, former_feats[idx, :, :])

            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg[
                "visibility_filter"], render_pkg["radii"]
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)
            opacity_list.append(render_pkg["opacity"])
            # scale_list.append(render_pkg["scales"])

            images.append(image.unsqueeze(0))

            # image_t = render_pkg_t["render"]
            # images_t.append(image_t.unsqueeze(0))

            gt_image = viewpoint_cam.original_image.cuda()
            gt_images.append(gt_image.unsqueeze(0))
            if viewpoint_cam.mask is not None:
                dy_mask = viewpoint_cam.mask.cuda()
                dy_masks.append(dy_mask.repeat(3, 1, 1).unsqueeze(0))

            # if 'time_feats' in render_pkg.keys():
            #     time_feat_loss.append(F.l1_loss(render_pkg['time_feats'], render_pkg_t['time_feats']))

        gt_image_tensor = torch.cat(gt_images, 0)
        if len(dy_masks) > 0:
            dy_mask_tensor = torch.cat(dy_masks, 0)
        else:
            dy_mask_tensor = None

        image_tensor = torch.cat(images, 0)
        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)

        # image_t_tensor = torch.cat(images_t, 0)

        # Loss
        Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])
        # 2000 | 5000 | 6000 | 9000
        # 1000 | 3000 | 4000 | 5000
        if opt.stage[0] <= iteration < opt.stage[1]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = (1 - opt.s_ssim) * Ll1 + opt.s_ssim * Lssim
        elif opt.stage[1] <= iteration < opt.stage[2]:
            if dy_mask_tensor is not None:
                Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, mask=dy_mask_tensor)
            else:
                Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = (1 - opt.d_ssim) * Ll1 + opt.d_ssim * Lssim
        elif opt.stage[2] <= iteration < opt.stage[3]:
            if opt.d_ssim2 > 0 and dy_mask_tensor is not None:
                Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, mask=dy_mask_tensor)
                d_ssim2 = opt.d_ssim2
            else:
                Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
                d_ssim2 = -opt.d_ssim2
            loss = (1 - d_ssim2) * Ll1 + d_ssim2 * Lssim
        elif iteration >= opt.stage[3]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = 0.8 * Ll1 + 0.2 * Lssim
        else:
            loss = Ll1 * 1.

        # time batch transformer loss
        # Ll1_t = l1_loss(image_t_tensor, gt_image_tensor[:, :3, :, :])
        # Lssim_t = 1.0 - ssim(image_t_tensor, gt_image_tensor[:, :3, :, :])
        # loss = loss + opt.transformer_reg * Lssim_t
        Lssim_t = Lssim

        if dy_mask_tensor is not None:
            LDssim = 1.0 - ssim(image_tensor.detach() * dy_mask_tensor, gt_image_tensor[:, :3, :, :] * dy_mask_tensor, mask=dy_mask_tensor)
        else:
            LDssim = 1.0 - ssim(image_tensor.detach(), gt_image_tensor[:, :3, :, :])
        loss_dict = {'L1': Ll1, 'Lssim': LDssim, 'Ltssim': Lssim_t}

        if len(time_feat_loss) > 0 and iteration > 2000:
            time_feat_loss = torch.mean(torch.stack(time_feat_loss))
            loss_dict['anl_timeformer_loss'] = time_feat_loss
            loss += 0.005 * time_feat_loss
            # loss += 1e-4 * time_feat_loss

        neighbor_loss = []
        if iteration > 600:
            for attr_name, weight in neighbor_loss_weight.items():
                if weight > 0:
                    attr_neighbor_loss = gaussians.neighborloss_2d(attr_name, hyper) * weight / neighbor_loss_weight_sum
                    neighbor_loss.append(attr_neighbor_loss)
                    loss_dict[f"anl_{attr_name}"] = attr_neighbor_loss
            loss += opt.neighbor_reg * sum(neighbor_loss)

        # temporal smooth regularization
        temp_loss = []
        if iteration > 5050:
            temporal_reg = opt.temporal_reg2
        if 1000 < iteration:
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                # start_ = int((timestamp * 300) % 60)
                # Ltemporal = (F.l1_loss(gaussians._point_feats[start_], gaussians._point_feats[start_+1])
                #              + F.l1_loss(gaussians._point_feats[start_+1], gaussians._point_feats[start_+2]))
                # small delta, large video size
                if gaussians.time_batch == 1:
                    if start_ == gaussians.time_line - 1:
                        temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ - 1].detach(), delta=0.1))
                    else:
                        temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1].detach(), delta=0.1))
                elif gaussians.time_batch == 3:
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
                elif gaussians.time_batch == 5:
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 2], gaussians._point_feats[start_ + 3], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 3], gaussians._point_feats[start_ + 4], delta=0.1))
                # temp_loss.append(F.mse_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1]))
                # temp_loss.append(F.mse_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2]))

            temp_loss = torch.mean(torch.stack(temp_loss))
            loss_dict['anl_temporal_loss'] = temp_loss
            loss += temporal_reg * temp_loss
            # loss += 1.5 * temp_loss

        # temporal bound loss
        bound_loss = False
        bound = 2.0
        if bound_loss and iteration > 3000:
            trained_timestamps = []
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                for idx in range(start_, start_+gaussians.time_batch, 1):
                    if start_ not in trained_timestamps:
                        trained_timestamps.append(start_)
            residual = []
            for trained_timestamp in trained_timestamps:
                abs_point_feat = torch.abs(gaussians._point_feats[trained_timestamp])
                ex_bound = abs_point_feat > bound
                if ex_bound.any():
                    diffs = abs_point_feat[ex_bound] - bound
                    residual.append(diffs.mean())
            if len(residual) > 0:
                temporal_dy_reg = torch.stack(residual).mean()
                loss_dict['anl_bound_loss'] = temporal_dy_reg
                loss += 0.01 * temporal_dy_reg

        # attr reg
        if 600 < iteration:  # 3000
            opacity_reg = torch.stack(opacity_list).mean()
            loss += opt.opacity_reg * opacity_reg
            loss_dict['anl_opacity_reg'] = opacity_reg

            # scale_reg = torch.abs(torch.stack(scale_list)).mean()
            # loss += opt.scaling_reg * scale_reg
            # loss_dict['anl_scales_reg'] = scale_reg

        loss.backward()
        if torch.isnan(loss).any():
            print("loss is nan,end training, reexecv program now.")
            os.execv(sys.executable, [sys.executable] + sys.argv)

        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        opacity_merged = torch.mean(torch.stack(opacity_list), dim=0)
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * Ll1.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                total_point = gaussians._xyz.shape[0]
                psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
                progress_bar.set_postfix({"L1": f"{ema_loss_for_log:.{4}f}",
                                          "Lt": f"{Lssim_t:.{4}f}",
                                          "psnr": f"{psnr_:.{2}f}",
                                          "tp": f"{total_point}",
                                          "rp": f"{relocate_points}"})
                progress_bar.update(10)
                torch.cuda.empty_cache()
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, gaussians,
                                        stream_render, [pipe, background], stage, lr_dict)

            # Compression
            # or (test_psnr > best_test_psnr and iteration > 6000)
            if (test_psnr > compres_thres and test_psnr > best_test_psnr) or iteration == testing_iterations[-1]:
                if test_psnr > best_test_psnr:
                    best_test_psnr = test_psnr
                    best_iteration = iteration

                gaussians.print_gaussian_bound(tqdm)

                compr_path = os.path.join(dataset.model_path, "compression", f"iteration_{iteration}")
                # tqdm.write(f"Compressed Gaussians saved in {compr_path}")
                compression_iterations.append(iteration)

                # enable compression of non-sorted gaussians without affecting results
                gaussians_to_compress = copy.deepcopy(gaussians)
                gaussians_to_compress.prune_to_square_shape()

                compr_results = run_compressions(gaussians_to_compress, compr_path, OmegaConf.load(compression_config), qp=args.qp)

                if stage == "compress":
                    skip = ["_xyz", "_features_dc", "_scaling", "_rotation", "_opacity"]
                else:
                    skip = []

                flag = False
                if os.stat(os.path.join(compr_results['out_path'], '_point_feats.mp4')).st_size > (1 * 1024 * 1024) and flag:
                    experiment_name = os.listdir(compr_path)[0]
                    decompressed_gaussians = run_single_decompression(compr_results['out_path'], compr_results[str(experiment_name)], gaussians_to_compress, skip)
                    decom_test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                                                      scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                    if decom_test_psnr > best_decom_test_psnr:
                        best_decom_test_psnr = decom_test_psnr
                        compr_best_path = os.path.join(dataset.model_path, "compression", f"best")
                        if os.path.exists(compr_best_path):
                            os.remove(compr_best_path)
                        os.symlink(compr_path, compr_best_path)
                else:
                    tqdm.write(f"[ERROR] temporal feature video compression failed, skip testing!")

            timer.start()
            # Densification
            if iteration <= opt.stage[3]:  # opt.densify_until_iter
                if iteration > 500:
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)
                    gaussians.update_opacity_stats(opacity_merged, visibility_filter, opacity_threshold)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gs_num_thre = opt.num_gaussian if iteration <= opt.stage[1] else opt.num_gaussian2
                    # gs_num_thre = opt.num_gaussian2
                    if gaussians.get_xyz.shape[0] < gs_num_thre:
                        gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)
                    else:
                        relocate_points = gaussians.relocate_gs(densify_threshold, opacity_threshold, scene.cameras_extent, tqdm)

                    if hyper.sorting_enabled:
                        gaussians.sort_into_grid(hyper, False)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

                gaussians._features_dc.clamp_(0, 4)

        if iteration > opt.refine_iterations+1:
            break


def scene_reconstruction_refine_wo_timeformer(dataset, opt, hyper, pipe, testing_iterations, compres_thres, args,
                                gaussians: GaussianModel, scene, stage, tb_writer, train_iter, timer):
    first_iter = 0
    compression_config = os.path.dirname(args.configs) + "/" + args.compre_config
    assert os.path.isfile(compression_config), f"Compression config file not exists in {compression_config}!"

    gaussians.training_setup(opt)

    if hyper.sorting_enabled:
        gaussians.prune_to_square_shape()
        gaussians.sort_into_grid(hyper, False)

    gaussians.update_bound()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    opacity_threshold = opt.opacity_threshold_coarse
    densify_threshold = opt.densify_grad_threshold_coarse

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    ema_loss_for_log = 0.0

    final_iter = train_iter

    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    batch_size = opt.batch_size
    print(f"loaded {len(train_cams)} images")
    if opt.dataloader:
        viewpoint_stack_loader = DataLoader(train_cams, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=list, pin_memory=True)
        loader = iter(viewpoint_stack_loader)

    neighbor_loss_weight = hyper.neighbor_loss_weight
    neighbor_loss_weight_sum = sum(neighbor_loss_weight.values())
    # gs_num_thre = 150_000
    temporal_reg = opt.temporal_reg
    print(f"stages: {opt.stage}")

    best_test_psnr = 0.0
    best_decom_test_psnr = 0.0
    best_iteration = 0

    compression_iterations = []
    compr_results = None
    relocate_points = 0
    progress_bar = tqdm(range(first_iter, opt.refine_iterations+1), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, final_iter + 1):
        iter_start.record()
        lr_dict = gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
            # gaussians.update_bound()

        # dynerf's branch
        if opt.dataloader:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                loader = iter(viewpoint_stack_loader)

        # Render
        images = []
        images_t = []
        gt_images = []
        dy_masks = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        opacity_list = []
        scale_list = []
        time_feat_loss = []

        time_batch = [viewpoint_camera.time for viewpoint_camera in viewpoint_cams]
        # former_feats, added_noises = gaussians.query_time_feats(time_batch, following=False)

        for idx, viewpoint_cam in enumerate(viewpoint_cams):
            render_pkg = stream_render(viewpoint_cam, gaussians, pipe, background, stage, noise=None)

            # render_pkg_t = stream_render(viewpoint_cam, gaussians, pipe, background, stage, former_feats[idx, :, :])

            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg[
                "visibility_filter"], render_pkg["radii"]
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)
            opacity_list.append(render_pkg["opacity"])
            # scale_list.append(render_pkg["scales"])

            images.append(image.unsqueeze(0))

            # image_t = render_pkg_t["render"]
            # images_t.append(image_t.unsqueeze(0))

            gt_image = viewpoint_cam.original_image.cuda()
            gt_images.append(gt_image.unsqueeze(0))
            if viewpoint_cam.mask is not None:
                dy_mask = viewpoint_cam.mask.cuda()
                dy_masks.append(dy_mask.repeat(3, 1, 1).unsqueeze(0))

            # if 'time_feats' in render_pkg.keys():
            #     time_feat_loss.append(F.l1_loss(render_pkg['time_feats'], render_pkg_t['time_feats']))

        gt_image_tensor = torch.cat(gt_images, 0)
        if len(dy_masks) > 0:
            dy_mask_tensor = torch.cat(dy_masks, 0)
        else:
            dy_mask_tensor = None

        image_tensor = torch.cat(images, 0)
        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)

        # image_t_tensor = torch.cat(images_t, 0)

        # Loss
        Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])
        Lssim = torch.tensor(0)
        # 2000 | 5000 | 6000 | 9000
        # 1000 | 3000 | 4000 | 5000
        if opt.stage[0] <= iteration < opt.stage[1]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = (1 - opt.s_ssim) * Ll1 + opt.s_ssim * Lssim
        elif opt.stage[1] <= iteration < opt.stage[2]:
            if dy_mask_tensor is not None:
                Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, dy_mask_tensor)
            else:
                Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = (1 - opt.d_ssim) * Ll1 + opt.d_ssim * Lssim
        elif opt.stage[2] <= iteration < opt.stage[3]:
            if opt.d_ssim2 > 0 and dy_mask_tensor is not None:
                Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, dy_mask_tensor)
                d_ssim2 = opt.d_ssim2
            else:
                Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
                d_ssim2 = -opt.d_ssim2
            loss = (1 - d_ssim2) * Ll1 + d_ssim2 * Lssim
        elif iteration >= opt.stage[3]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = 0.8 * Ll1 + 0.2 * Lssim
        else:
            loss = Ll1 * 1.

        # if iteration > 2000:
        #     Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
        #     loss = 0.8 * Ll1 + 0.2 * Lssim
        # else:
        #     loss = Ll1 * 1.

        # time batch transformer loss
        # Ll1_t = l1_loss(image_t_tensor, gt_image_tensor[:, :3, :, :])
        # Lssim_t = 1.0 - ssim(image_t_tensor, gt_image_tensor[:, :3, :, :])
        # loss = loss + opt.transformer_reg * Lssim_t

        if dy_mask_tensor is not None:
            LDssim = 1.0 - ssim(image_tensor.detach() * dy_mask_tensor, gt_image_tensor[:, :3, :, :] * dy_mask_tensor, dy_mask_tensor)
        else:
            LDssim = 1.0 - ssim(image_tensor.detach(), gt_image_tensor[:, :3, :, :])
        loss_dict = {'L1': Ll1, 'Lssim': LDssim, 'Ltssim': Lssim}

        if len(time_feat_loss) > 0 and iteration > 2000:
            time_feat_loss = torch.mean(torch.stack(time_feat_loss))
            loss_dict['anl_timeformer_loss'] = time_feat_loss
            loss += 0.005 * time_feat_loss
            # loss += 1e-4 * time_feat_loss

        neighbor_loss = []
        if iteration > 600:
            for attr_name, weight in neighbor_loss_weight.items():
                if weight > 0:
                    attr_neighbor_loss = gaussians.neighborloss_2d(attr_name, hyper) * weight / neighbor_loss_weight_sum
                    neighbor_loss.append(attr_neighbor_loss)
                    loss_dict[f"anl_{attr_name}"] = attr_neighbor_loss
            loss += opt.neighbor_reg * sum(neighbor_loss)

        # temporal smooth regularization
        temp_loss = []
        if iteration > 5050:
            temporal_reg = opt.temporal_reg2
        if 1000 < iteration:
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                # Ltemporal = (F.l1_loss(gaussians._point_feats[start_], gaussians._point_feats[start_+1])
                #              + F.l1_loss(gaussians._point_feats[start_+1], gaussians._point_feats[start_+2]))
                # small delta, large video size
                if gaussians.time_batch == 1:
                    if start_ == gaussians.time_line - 1:
                        temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ - 1].detach(), delta=0.1))
                    else:
                        temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1].detach(), delta=0.1))
                elif gaussians.time_batch == 3:
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
                elif gaussians.time_batch == 5:
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 2], gaussians._point_feats[start_ + 3], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 3], gaussians._point_feats[start_ + 4], delta=0.1))
                # temp_loss.append(F.mse_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1]))
                # temp_loss.append(F.mse_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2]))

            temp_loss = torch.mean(torch.stack(temp_loss))
            loss_dict['anl_temporal_loss'] = temp_loss
            loss += temporal_reg * temp_loss
            # loss += 1.5 * temp_loss

        # temporal bound loss
        bound_loss = False
        bound = 2.0
        if bound_loss and iteration > 3000:
            trained_timestamps = []
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                for idx in range(start_, start_+gaussians.time_batch, 1):
                    if start_ not in trained_timestamps:
                        trained_timestamps.append(start_)
            residual = []
            for trained_timestamp in trained_timestamps:
                abs_point_feat = torch.abs(gaussians._point_feats[trained_timestamp])
                ex_bound = abs_point_feat > bound
                if ex_bound.any():
                    diffs = abs_point_feat[ex_bound] - bound
                    residual.append(diffs.mean())
            if len(residual) > 0:
                temporal_dy_reg = torch.stack(residual).mean()
                loss_dict['anl_bound_loss'] = temporal_dy_reg
                loss += 0.01 * temporal_dy_reg

        # attr reg
        if 600 < iteration:  # 3000
            opacity_reg = torch.stack(opacity_list).mean()
            loss += opt.opacity_reg * opacity_reg
            loss_dict['anl_opacity_reg'] = opacity_reg

            # scale_reg = torch.abs(torch.stack(scale_list)).mean()
            # loss += opt.scaling_reg * scale_reg
            # loss_dict['anl_scales_reg'] = scale_reg

        loss.backward()
        if torch.isnan(loss).any():
            print("loss is nan,end training, reexecv program now.")
            os.execv(sys.executable, [sys.executable] + sys.argv)

        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        opacity_merged = torch.mean(torch.stack(opacity_list), dim=0)
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * Ll1.item() + 0.6 * ema_loss_for_log
            # total_point = gaussians._xyz.shape[0]
            psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
            if iteration % 10 == 0:
                progress_bar.set_postfix({"L1": f"{ema_loss_for_log:.{4}f}",
                                          "psnr": f"{psnr_:.{2}f}",
                                          "p": f"{relocate_points}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, gaussians,
                                        stream_render, [pipe, background], stage, lr_dict)

            # Compression
            # or (test_psnr > best_test_psnr and iteration > 6000)
            if (test_psnr > compres_thres and test_psnr > best_test_psnr) or iteration == testing_iterations[-1]:
                if test_psnr > best_test_psnr:
                    best_test_psnr = test_psnr
                    best_iteration = iteration

                gaussians.print_gaussian_bound(tqdm)

                compr_path = os.path.join(dataset.model_path, "compression", f"iteration_{iteration}")
                # tqdm.write(f"Compressed Gaussians saved in {compr_path}")
                compression_iterations.append(iteration)

                # enable compression of non-sorted gaussians without affecting results
                gaussians_to_compress = copy.deepcopy(gaussians)
                gaussians_to_compress.prune_to_square_shape()

                compr_results = run_compressions(gaussians_to_compress, compr_path, OmegaConf.load(compression_config), qp=args.qp)

                if stage == "compress":
                    skip = ["_xyz", "_features_dc", "_scaling", "_rotation", "_opacity"]
                else:
                    skip = []

                # for compr_name, decompressed_gaussians in run_decompressions(compr_path, compr_results, skip, gaussians_to_compress):
                #     training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                #                     scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                if os.stat(os.path.join(compr_results['out_path'], '_point_feats.mp4')).st_size > (2 * 1024 * 1024):
                    experiment_name = os.listdir(compr_path)[0]
                    decompressed_gaussians = run_single_decompression(compr_results['out_path'], compr_results[str(experiment_name)], gaussians_to_compress, skip)
                    decom_test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                                                      scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                    if decom_test_psnr > best_decom_test_psnr:
                        best_decom_test_psnr = decom_test_psnr
                        compr_best_path = os.path.join(dataset.model_path, "compression", f"best")
                        if os.path.exists(compr_best_path):
                            os.remove(compr_best_path)
                        os.symlink(compr_path, compr_best_path)
                else:
                    tqdm.write(f"[ERROR] temporal feature video compression failed, skip testing!")

            timer.start()
            # Densification
            if iteration <= opt.stage[3]:  # opt.densify_until_iter
                if iteration > 500:
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)
                    gaussians.update_opacity_stats(opacity_merged, visibility_filter, opacity_threshold)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gs_num_thre = opt.num_gaussian if iteration <= opt.stage[1] else opt.num_gaussian2
                    if gaussians.get_xyz.shape[0] < gs_num_thre:
                        gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)
                    else:
                        relocate_points = gaussians.relocate_gs(densify_threshold, opacity_threshold, scene.cameras_extent, tqdm)

                    if hyper.sorting_enabled:
                        gaussians.sort_into_grid(hyper, False)
            if iteration == 14000:
                stage = 'compress'
                # freeze decompressed geometry attrs
                best_compressed_ckpt_path = os.path.join(dataset.model_path, "compression", f"iteration_{best_iteration}", "jxl_quant_sh")
                compr_exp_config = OmegaConf.load(compression_config)
                experiment = compr_exp_config['experiments'][0]

                compr_info = pd.read_csv(os.path.join(best_compressed_ckpt_path, "compression_info.csv"), index_col=0)

                attr_list = []
                for attribute in experiment['attributes']:
                    attr_name = attribute["name"]
                    if 'point_feat' not in attr_name:
                        compressed_file = os.path.join(best_compressed_ckpt_path, compr_info.loc[attr_name, "file"])
                        attr_tensor = decompress_geo_attr(gaussians, attribute, compressed_file,
                                                          compr_info.loc[attr_name, "min"], compr_info.loc[attr_name, "max"])
                        attr_list.append(attr_tensor)
                tensors_dict = {"xyz": attr_list[0],
                                "f_dc": attr_list[1],
                                "scaling": attr_list[2],
                                "rotation": attr_list[3],
                                "opacity": attr_list[4]}
                gaussians.set_geo_attr_from_grid_img(tensors_dict)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

                gaussians._features_dc.clamp_(0, 4)

                add_noise = False
                if add_noise:
                    gaussians.add_noise(opt.noise_lr * lr_dict['xyz'])

        if iteration > opt.refine_iterations+1:
            break


def scene_reconstruction_refine_wo_dydensity(dataset, opt, hyper, pipe, testing_iterations, compres_thres, args,
                                gaussians: GaussianModel, scene, stage, tb_writer, train_iter, timer):
    first_iter = 0
    compression_config = os.path.dirname(args.configs) + "/" + args.compre_config
    assert os.path.isfile(compression_config), f"Compression config file not exists in {compression_config}!"

    gaussians.training_setup(opt)

    if hyper.sorting_enabled:
        gaussians.prune_to_square_shape()
        gaussians.sort_into_grid(hyper, False)

    gaussians.update_bound()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    opacity_threshold = opt.opacity_threshold_coarse
    densify_threshold = opt.densify_grad_threshold_coarse

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    ema_loss_for_log = 0.0

    final_iter = train_iter

    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    batch_size = opt.batch_size
    print(f"loaded {len(train_cams)} images")
    if opt.dataloader:
        viewpoint_stack_loader = DataLoader(train_cams, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=list, pin_memory=True)
        loader = iter(viewpoint_stack_loader)

    neighbor_loss_weight = hyper.neighbor_loss_weight
    neighbor_loss_weight_sum = sum(neighbor_loss_weight.values())
    # gs_num_thre = 150_000
    temporal_reg = opt.temporal_reg
    print(f"stages: {opt.stage}")

    best_test_psnr = 0.0
    best_decom_test_psnr = 0.0
    best_iteration = 0

    compression_iterations = []
    compr_results = None
    relocate_points = 0
    progress_bar = tqdm(range(first_iter, opt.refine_iterations+1), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, final_iter + 1):
        iter_start.record()
        lr_dict = gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
            # gaussians.update_bound()

        # dynerf's branch
        if opt.dataloader:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                loader = iter(viewpoint_stack_loader)

        # Render
        images = []
        images_t = []
        gt_images = []
        dy_masks = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        opacity_list = []
        scale_list = []
        time_feat_loss = []

        time_batch = [viewpoint_camera.time for viewpoint_camera in viewpoint_cams]
        former_feats, added_noises = gaussians.query_time_feats(time_batch, following=False)

        for idx, viewpoint_cam in enumerate(viewpoint_cams):
            render_pkg = stream_render(viewpoint_cam, gaussians, pipe, background, stage, noise=added_noises[idx])

            render_pkg_t = stream_render(viewpoint_cam, gaussians, pipe, background, stage, former_feats[idx, :, :])

            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg[
                "visibility_filter"], render_pkg["radii"]
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)
            opacity_list.append(render_pkg["opacity"])
            # scale_list.append(render_pkg["scales"])

            images.append(image.unsqueeze(0))

            image_t = render_pkg_t["render"]
            images_t.append(image_t.unsqueeze(0))

            gt_image = viewpoint_cam.original_image.cuda()
            gt_images.append(gt_image.unsqueeze(0))
            if viewpoint_cam.mask is not None:
                dy_mask = viewpoint_cam.mask.cuda()
                dy_masks.append(dy_mask.repeat(3, 1, 1).unsqueeze(0))

            if 'time_feats' in render_pkg.keys():
                time_feat_loss.append(F.l1_loss(render_pkg['time_feats'], render_pkg_t['time_feats']))

        gt_image_tensor = torch.cat(gt_images, 0)
        if len(dy_masks) > 0:
            dy_mask_tensor = torch.cat(dy_masks, 0)
        else:
            dy_mask_tensor = None

        image_tensor = torch.cat(images, 0)
        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)

        image_t_tensor = torch.cat(images_t, 0)

        # Loss
        Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])
        # 2000 | 5000 | 6000 | 9000
        # 1000 | 3000 | 4000 | 5000
        # if opt.stage[0] <= iteration < opt.stage[1]:
        #     Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
        #     loss = (1 - opt.s_ssim) * Ll1 + opt.s_ssim * Lssim
        # elif opt.stage[1] <= iteration < opt.stage[2]:
        #     if dy_mask_tensor is not None:
        #         Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, dy_mask_tensor)
        #     else:
        #         Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
        #     loss = (1 - opt.d_ssim) * Ll1 + opt.d_ssim * Lssim
        # elif opt.stage[2] <= iteration < opt.stage[3]:
        #     if opt.d_ssim2 > 0 and dy_mask_tensor is not None:
        #         Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, dy_mask_tensor)
        #         d_ssim2 = opt.d_ssim2
        #     else:
        #         Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
        #         d_ssim2 = -opt.d_ssim2
        #     loss = (1 - d_ssim2) * Ll1 + d_ssim2 * Lssim
        # elif iteration >= opt.stage[3]:
        #     Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
        #     loss = 0.8 * Ll1 + 0.2 * Lssim
        # else:
        #     loss = Ll1 * 1.

        if iteration > opt.stage[0]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = 0.85 * Ll1 + 0.15 * Lssim
        else:
            loss = Ll1 * 1.

        # time batch transformer loss
        # Ll1_t = l1_loss(image_t_tensor, gt_image_tensor[:, :3, :, :])
        Lssim_t = 1.0 - ssim(image_t_tensor, gt_image_tensor[:, :3, :, :])
        loss = loss + opt.transformer_reg * Lssim_t

        if dy_mask_tensor is not None:
            LDssim = 1.0 - ssim(image_tensor.detach() * dy_mask_tensor, gt_image_tensor[:, :3, :, :] * dy_mask_tensor, dy_mask_tensor)
        else:
            LDssim = 1.0 - ssim(image_tensor.detach(), gt_image_tensor[:, :3, :, :])
        loss_dict = {'L1': Ll1, 'Lssim': LDssim, 'Ltssim': Lssim_t}

        if len(time_feat_loss) > 0 and iteration > 2000:
            time_feat_loss = torch.mean(torch.stack(time_feat_loss))
            loss_dict['anl_timeformer_loss'] = time_feat_loss
            loss += 0.005 * time_feat_loss
            # loss += 1e-4 * time_feat_loss

        neighbor_loss = []
        if iteration > 600:
            for attr_name, weight in neighbor_loss_weight.items():
                if weight > 0:
                    attr_neighbor_loss = gaussians.neighborloss_2d(attr_name, hyper) * weight / neighbor_loss_weight_sum
                    neighbor_loss.append(attr_neighbor_loss)
                    loss_dict[f"anl_{attr_name}"] = attr_neighbor_loss
            loss += opt.neighbor_reg * sum(neighbor_loss)

        # temporal smooth regularization
        temp_loss = []
        if iteration > 5050:
            temporal_reg = opt.temporal_reg2
        if 1000 < iteration:
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                # Ltemporal = (F.l1_loss(gaussians._point_feats[start_], gaussians._point_feats[start_+1])
                #              + F.l1_loss(gaussians._point_feats[start_+1], gaussians._point_feats[start_+2]))
                # small delta, large video size
                if gaussians.time_batch == 1:
                    if start_ == gaussians.time_line - 1:
                        temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ - 1].detach(), delta=0.1))
                    else:
                        temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1].detach(), delta=0.1))
                elif gaussians.time_batch == 3:
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
                elif gaussians.time_batch == 5:
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 2], gaussians._point_feats[start_ + 3], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 3], gaussians._point_feats[start_ + 4], delta=0.1))
                # temp_loss.append(F.mse_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1]))
                # temp_loss.append(F.mse_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2]))

            temp_loss = torch.mean(torch.stack(temp_loss))
            loss_dict['anl_temporal_loss'] = temp_loss
            loss += temporal_reg * temp_loss
            # loss += 1.5 * temp_loss

        # temporal bound loss
        bound_loss = False
        bound = 2.0
        if bound_loss and iteration > 3000:
            trained_timestamps = []
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                for idx in range(start_, start_+gaussians.time_batch, 1):
                    if start_ not in trained_timestamps:
                        trained_timestamps.append(start_)
            residual = []
            for trained_timestamp in trained_timestamps:
                abs_point_feat = torch.abs(gaussians._point_feats[trained_timestamp])
                ex_bound = abs_point_feat > bound
                if ex_bound.any():
                    diffs = abs_point_feat[ex_bound] - bound
                    residual.append(diffs.mean())
            if len(residual) > 0:
                temporal_dy_reg = torch.stack(residual).mean()
                loss_dict['anl_bound_loss'] = temporal_dy_reg
                loss += 0.01 * temporal_dy_reg

        # attr reg
        if 600 < iteration:  # 3000
            opacity_reg = torch.stack(opacity_list).mean()
            loss += opt.opacity_reg * opacity_reg
            loss_dict['anl_opacity_reg'] = opacity_reg

            # scale_reg = torch.abs(torch.stack(scale_list)).mean()
            # loss += opt.scaling_reg * scale_reg
            # loss_dict['anl_scales_reg'] = scale_reg

        loss.backward()
        if torch.isnan(loss).any():
            print("loss is nan,end training, reexecv program now.")
            os.execv(sys.executable, [sys.executable] + sys.argv)

        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        opacity_merged = torch.mean(torch.stack(opacity_list), dim=0)
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * Ll1.item() + 0.6 * ema_loss_for_log
            # total_point = gaussians._xyz.shape[0]
            psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
            if iteration % 10 == 0:
                progress_bar.set_postfix({"L1": f"{ema_loss_for_log:.{4}f}",
                                          "Lt": f"{Lssim_t:.{4}f}",
                                          "psnr": f"{psnr_:.{2}f}",
                                          "p": f"{relocate_points}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, gaussians,
                                        stream_render, [pipe, background], stage, lr_dict)

            # Compression
            # or (test_psnr > best_test_psnr and iteration > 6000)
            if (test_psnr > compres_thres and test_psnr > best_test_psnr) or iteration == testing_iterations[-1]:
                if test_psnr > best_test_psnr:
                    best_test_psnr = test_psnr
                    best_iteration = iteration

                gaussians.print_gaussian_bound(tqdm)

                compr_path = os.path.join(dataset.model_path, "compression", f"iteration_{iteration}")
                # tqdm.write(f"Compressed Gaussians saved in {compr_path}")
                compression_iterations.append(iteration)

                # enable compression of non-sorted gaussians without affecting results
                gaussians_to_compress = copy.deepcopy(gaussians)
                gaussians_to_compress.prune_to_square_shape()

                compr_results = run_compressions(gaussians_to_compress, compr_path, OmegaConf.load(compression_config), qp=args.qp)

                if stage == "compress":
                    skip = ["_xyz", "_features_dc", "_scaling", "_rotation", "_opacity"]
                else:
                    skip = []

                # for compr_name, decompressed_gaussians in run_decompressions(compr_path, compr_results, skip, gaussians_to_compress):
                #     training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                #                     scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                if os.stat(os.path.join(compr_results['out_path'], '_point_feats.mp4')).st_size > (2 * 1024 * 1024):
                    experiment_name = os.listdir(compr_path)[0]
                    decompressed_gaussians = run_single_decompression(compr_results['out_path'], compr_results[str(experiment_name)], gaussians_to_compress, skip)
                    decom_test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                                                      scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                    if decom_test_psnr > best_decom_test_psnr:
                        best_decom_test_psnr = decom_test_psnr
                        compr_best_path = os.path.join(dataset.model_path, "compression", f"best")
                        if os.path.exists(compr_best_path):
                            os.remove(compr_best_path)
                        os.symlink(compr_path, compr_best_path)
                else:
                    tqdm.write(f"[ERROR] temporal feature video compression failed, skip testing!")

            timer.start()
            # Densification
            if iteration <= opt.stage[3]:  # opt.densify_until_iter
                if iteration > 500:
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)
                    gaussians.update_opacity_stats(opacity_merged, visibility_filter, opacity_threshold)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gs_num_thre = opt.num_gaussian if iteration <= opt.stage[1] else opt.num_gaussian2
                    if gaussians.get_xyz.shape[0] < gs_num_thre:
                        gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)
                    else:
                        relocate_points = gaussians.relocate_gs(densify_threshold, opacity_threshold, scene.cameras_extent, tqdm)

                    if hyper.sorting_enabled:
                        gaussians.sort_into_grid(hyper, False)
            if iteration == 14000:
                stage = 'compress'
                # freeze decompressed geometry attrs
                best_compressed_ckpt_path = os.path.join(dataset.model_path, "compression", f"iteration_{best_iteration}", "jxl_quant_sh")
                compr_exp_config = OmegaConf.load(compression_config)
                experiment = compr_exp_config['experiments'][0]

                compr_info = pd.read_csv(os.path.join(best_compressed_ckpt_path, "compression_info.csv"), index_col=0)

                attr_list = []
                for attribute in experiment['attributes']:
                    attr_name = attribute["name"]
                    if 'point_feat' not in attr_name:
                        compressed_file = os.path.join(best_compressed_ckpt_path, compr_info.loc[attr_name, "file"])
                        attr_tensor = decompress_geo_attr(gaussians, attribute, compressed_file,
                                                          compr_info.loc[attr_name, "min"], compr_info.loc[attr_name, "max"])
                        attr_list.append(attr_tensor)
                tensors_dict = {"xyz": attr_list[0],
                                "f_dc": attr_list[1],
                                "scaling": attr_list[2],
                                "rotation": attr_list[3],
                                "opacity": attr_list[4]}
                gaussians.set_geo_attr_from_grid_img(tensors_dict)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

                gaussians._features_dc.clamp_(0, 4)

                add_noise = False
                if add_noise:
                    gaussians.add_noise(opt.noise_lr * lr_dict['xyz'])

        if iteration > opt.refine_iterations+1:
            break


def scene_reconstruction_refine_wo_relocate(dataset, opt, hyper, pipe, testing_iterations, compres_thres, args,
                                gaussians: GaussianModel, scene, stage, tb_writer, train_iter, timer):
    first_iter = 0
    compression_config = os.path.dirname(args.configs) + "/" + args.compre_config
    assert os.path.isfile(compression_config), f"Compression config file not exists in {compression_config}!"

    gaussians.training_setup(opt)

    if hyper.sorting_enabled:
        gaussians.prune_to_square_shape()
        gaussians.sort_into_grid(hyper, False)

    gaussians.update_bound()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    opacity_threshold = opt.opacity_threshold_coarse
    densify_threshold = opt.densify_grad_threshold_coarse

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    ema_loss_for_log = 0.0

    final_iter = train_iter

    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    batch_size = opt.batch_size
    print(f"loaded {len(train_cams)} images")
    if opt.dataloader:
        viewpoint_stack_loader = DataLoader(train_cams, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=list, pin_memory=True)
        loader = iter(viewpoint_stack_loader)

    neighbor_loss_weight = hyper.neighbor_loss_weight
    neighbor_loss_weight_sum = sum(neighbor_loss_weight.values())
    # gs_num_thre = 150_000
    temporal_reg = opt.temporal_reg
    print(f"stages: {opt.stage}")

    best_test_psnr = 0.0
    best_decom_test_psnr = 0.0
    best_iteration = 0

    compression_iterations = []
    compr_results = None
    relocate_points = 0
    progress_bar = tqdm(range(first_iter, opt.refine_iterations+1), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, final_iter + 1):
        iter_start.record()
        lr_dict = gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
            # gaussians.update_bound()

        # dynerf's branch
        if opt.dataloader:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                loader = iter(viewpoint_stack_loader)

        # Render
        images = []
        images_t = []
        gt_images = []
        dy_masks = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        opacity_list = []
        scale_list = []
        time_feat_loss = []

        time_batch = [viewpoint_camera.time for viewpoint_camera in viewpoint_cams]
        former_feats, added_noises = gaussians.query_time_feats(time_batch, following=False)

        for idx, viewpoint_cam in enumerate(viewpoint_cams):
            render_pkg = stream_render(viewpoint_cam, gaussians, pipe, background, stage, noise=added_noises[idx])

            render_pkg_t = stream_render(viewpoint_cam, gaussians, pipe, background, stage, former_feats[idx, :, :])

            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg[
                "visibility_filter"], render_pkg["radii"]
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)
            opacity_list.append(render_pkg["opacity"])
            # scale_list.append(render_pkg["scales"])

            images.append(image.unsqueeze(0))

            image_t = render_pkg_t["render"]
            images_t.append(image_t.unsqueeze(0))

            gt_image = viewpoint_cam.original_image.cuda()
            gt_images.append(gt_image.unsqueeze(0))
            if viewpoint_cam.mask is not None:
                dy_mask = viewpoint_cam.mask.cuda()
                dy_masks.append(dy_mask.repeat(3, 1, 1).unsqueeze(0))

            if 'time_feats' in render_pkg.keys():
                time_feat_loss.append(F.l1_loss(render_pkg['time_feats'], render_pkg_t['time_feats']))

        gt_image_tensor = torch.cat(gt_images, 0)
        if len(dy_masks) > 0:
            dy_mask_tensor = torch.cat(dy_masks, 0)
        else:
            dy_mask_tensor = None

        image_tensor = torch.cat(images, 0)
        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)

        image_t_tensor = torch.cat(images_t, 0)

        # Loss
        Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])
        # 2000 | 5000 | 6000 | 9000
        # 1000 | 3000 | 4000 | 5000
        if opt.stage[0] <= iteration < opt.stage[1]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = (1 - opt.s_ssim) * Ll1 + opt.s_ssim * Lssim
        elif opt.stage[1] <= iteration < opt.stage[2]:
            if dy_mask_tensor is not None:
                Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, dy_mask_tensor)
            else:
                Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = (1 - opt.d_ssim) * Ll1 + opt.d_ssim * Lssim
        elif opt.stage[2] <= iteration < opt.stage[3]:
            if opt.d_ssim2 > 0 and dy_mask_tensor is not None:
                Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, dy_mask_tensor)
                d_ssim2 = opt.d_ssim2
            else:
                Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
                d_ssim2 = -opt.d_ssim2
            loss = (1 - d_ssim2) * Ll1 + d_ssim2 * Lssim
        elif iteration >= opt.stage[3]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = 0.8 * Ll1 + 0.2 * Lssim
        else:
            loss = Ll1 * 1.

        # if iteration > 2000:
        #     Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
        #     loss = 0.8 * Ll1 + 0.2 * Lssim
        # else:
        #     loss = Ll1 * 1.

        # time batch transformer loss
        # Ll1_t = l1_loss(image_t_tensor, gt_image_tensor[:, :3, :, :])
        Lssim_t = 1.0 - ssim(image_t_tensor, gt_image_tensor[:, :3, :, :])
        loss = loss + opt.transformer_reg * Lssim_t

        if dy_mask_tensor is not None:
            LDssim = 1.0 - ssim(image_tensor.detach() * dy_mask_tensor, gt_image_tensor[:, :3, :, :] * dy_mask_tensor, dy_mask_tensor)
        else:
            LDssim = 1.0 - ssim(image_tensor.detach(), gt_image_tensor[:, :3, :, :])
        loss_dict = {'L1': Ll1, 'Lssim': LDssim, 'Ltssim': Lssim_t}

        if len(time_feat_loss) > 0 and iteration > 2000:
            time_feat_loss = torch.mean(torch.stack(time_feat_loss))
            loss_dict['anl_timeformer_loss'] = time_feat_loss
            loss += 0.005 * time_feat_loss
            # loss += 1e-4 * time_feat_loss

        neighbor_loss = []
        if iteration > 600:
            for attr_name, weight in neighbor_loss_weight.items():
                if weight > 0:
                    attr_neighbor_loss = gaussians.neighborloss_2d(attr_name, hyper) * weight / neighbor_loss_weight_sum
                    neighbor_loss.append(attr_neighbor_loss)
                    loss_dict[f"anl_{attr_name}"] = attr_neighbor_loss
            loss += opt.neighbor_reg * sum(neighbor_loss)

        # temporal smooth regularization
        temp_loss = []
        if iteration > 5050:
            temporal_reg = opt.temporal_reg2
        if 1000 < iteration:
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                # Ltemporal = (F.l1_loss(gaussians._point_feats[start_], gaussians._point_feats[start_+1])
                #              + F.l1_loss(gaussians._point_feats[start_+1], gaussians._point_feats[start_+2]))
                # small delta, large video size
                if gaussians.time_batch == 1:
                    if start_ == gaussians.time_line - 1:
                        temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ - 1].detach(), delta=0.1))
                    else:
                        temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1].detach(), delta=0.1))
                elif gaussians.time_batch == 3:
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
                elif gaussians.time_batch == 5:
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 2], gaussians._point_feats[start_ + 3], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 3], gaussians._point_feats[start_ + 4], delta=0.1))
                # temp_loss.append(F.mse_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1]))
                # temp_loss.append(F.mse_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2]))

            temp_loss = torch.mean(torch.stack(temp_loss))
            loss_dict['anl_temporal_loss'] = temp_loss
            loss += temporal_reg * temp_loss
            # loss += 1.5 * temp_loss

        # temporal bound loss
        bound_loss = False
        bound = 2.0
        if bound_loss and iteration > 3000:
            trained_timestamps = []
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                for idx in range(start_, start_+gaussians.time_batch, 1):
                    if start_ not in trained_timestamps:
                        trained_timestamps.append(start_)
            residual = []
            for trained_timestamp in trained_timestamps:
                abs_point_feat = torch.abs(gaussians._point_feats[trained_timestamp])
                ex_bound = abs_point_feat > bound
                if ex_bound.any():
                    diffs = abs_point_feat[ex_bound] - bound
                    residual.append(diffs.mean())
            if len(residual) > 0:
                temporal_dy_reg = torch.stack(residual).mean()
                loss_dict['anl_bound_loss'] = temporal_dy_reg
                loss += 0.01 * temporal_dy_reg

        # attr reg
        # if 600 < iteration:  # 3000
        #     opacity_reg = torch.stack(opacity_list).mean()
        #     loss += opt.opacity_reg * opacity_reg
        #     loss_dict['anl_opacity_reg'] = opacity_reg

            # scale_reg = torch.abs(torch.stack(scale_list)).mean()
            # loss += opt.scaling_reg * scale_reg
            # loss_dict['anl_scales_reg'] = scale_reg

        loss.backward()
        if torch.isnan(loss).any():
            print("loss is nan,end training, reexecv program now.")
            os.execv(sys.executable, [sys.executable] + sys.argv)

        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        opacity_merged = torch.mean(torch.stack(opacity_list), dim=0)
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * Ll1.item() + 0.6 * ema_loss_for_log
            # total_point = gaussians._xyz.shape[0]
            psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
            if iteration % 10 == 0:
                progress_bar.set_postfix({"L1": f"{ema_loss_for_log:.{4}f}",
                                          "Lt": f"{Lssim_t:.{4}f}",
                                          "psnr": f"{psnr_:.{2}f}",
                                          "p": f"{relocate_points}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, gaussians,
                                        stream_render, [pipe, background], stage, lr_dict)

            # Compression
            # or (test_psnr > best_test_psnr and iteration > 6000)
            if (test_psnr > compres_thres and test_psnr > best_test_psnr) or iteration == testing_iterations[-1]:
                if test_psnr > best_test_psnr:
                    best_test_psnr = test_psnr
                    best_iteration = iteration

                gaussians.print_gaussian_bound(tqdm)

                compr_path = os.path.join(dataset.model_path, "compression", f"iteration_{iteration}")
                # tqdm.write(f"Compressed Gaussians saved in {compr_path}")
                compression_iterations.append(iteration)

                # enable compression of non-sorted gaussians without affecting results
                gaussians_to_compress = copy.deepcopy(gaussians)
                gaussians_to_compress.prune_to_square_shape()

                compr_results = run_compressions(gaussians_to_compress, compr_path, OmegaConf.load(compression_config), qp=args.qp)

                if stage == "compress":
                    skip = ["_xyz", "_features_dc", "_scaling", "_rotation", "_opacity"]
                else:
                    skip = []

                # for compr_name, decompressed_gaussians in run_decompressions(compr_path, compr_results, skip, gaussians_to_compress):
                #     training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                #                     scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                if os.stat(os.path.join(compr_results['out_path'], '_point_feats.mp4')).st_size > (2 * 1024 * 1024):
                    experiment_name = os.listdir(compr_path)[0]
                    decompressed_gaussians = run_single_decompression(compr_results['out_path'], compr_results[str(experiment_name)], gaussians_to_compress, skip)
                    decom_test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                                                      scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                    if decom_test_psnr > best_decom_test_psnr:
                        best_decom_test_psnr = decom_test_psnr
                        compr_best_path = os.path.join(dataset.model_path, "compression", f"best")
                        if os.path.exists(compr_best_path):
                            os.remove(compr_best_path)
                        os.symlink(compr_path, compr_best_path)
                else:
                    tqdm.write(f"[ERROR] temporal feature video compression failed, skip testing!")

            timer.start()
            # Densification
            if iteration <= opt.stage[3]:  # opt.densify_until_iter
                if iteration > 500:
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)
                    gaussians.update_opacity_stats(opacity_merged, visibility_filter, opacity_threshold)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gs_num_thre = opt.num_gaussian if iteration <= opt.stage[1] else opt.num_gaussian2
                    if gaussians.get_xyz.shape[0] < gs_num_thre:
                        gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)
                    # else:
                    #     relocate_points = gaussians.relocate_gs(densify_threshold, opacity_threshold, scene.cameras_extent, tqdm)

                    if hyper.sorting_enabled:
                        gaussians.sort_into_grid(hyper, False)
            if iteration == 14000:
                stage = 'compress'
                # freeze decompressed geometry attrs
                best_compressed_ckpt_path = os.path.join(dataset.model_path, "compression", f"iteration_{best_iteration}", "jxl_quant_sh")
                compr_exp_config = OmegaConf.load(compression_config)
                experiment = compr_exp_config['experiments'][0]

                compr_info = pd.read_csv(os.path.join(best_compressed_ckpt_path, "compression_info.csv"), index_col=0)

                attr_list = []
                for attribute in experiment['attributes']:
                    attr_name = attribute["name"]
                    if 'point_feat' not in attr_name:
                        compressed_file = os.path.join(best_compressed_ckpt_path, compr_info.loc[attr_name, "file"])
                        attr_tensor = decompress_geo_attr(gaussians, attribute, compressed_file,
                                                          compr_info.loc[attr_name, "min"], compr_info.loc[attr_name, "max"])
                        attr_list.append(attr_tensor)
                tensors_dict = {"xyz": attr_list[0],
                                "f_dc": attr_list[1],
                                "scaling": attr_list[2],
                                "rotation": attr_list[3],
                                "opacity": attr_list[4]}
                gaussians.set_geo_attr_from_grid_img(tensors_dict)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

                gaussians._features_dc.clamp_(0, 4)

                add_noise = False
                if add_noise:
                    gaussians.add_noise(opt.noise_lr * lr_dict['xyz'])

        if iteration > opt.refine_iterations+1:
            break


def scene_reconstruction_refine_wo_temporalreg(dataset, opt, hyper, pipe, testing_iterations, compres_thres, args,
                                gaussians: GaussianModel, scene, stage, tb_writer, train_iter, timer):
    first_iter = 0
    compression_config = os.path.dirname(args.configs) + "/" + args.compre_config
    assert os.path.isfile(compression_config), f"Compression config file not exists in {compression_config}!"

    gaussians.training_setup(opt)

    if hyper.sorting_enabled:
        gaussians.prune_to_square_shape()
        gaussians.sort_into_grid(hyper, False)

    gaussians.update_bound()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    opacity_threshold = opt.opacity_threshold_coarse
    densify_threshold = opt.densify_grad_threshold_coarse

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    ema_loss_for_log = 0.0

    final_iter = train_iter

    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    batch_size = opt.batch_size
    print(f"loaded {len(train_cams)} images")
    if opt.dataloader:
        viewpoint_stack_loader = DataLoader(train_cams, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=list, pin_memory=True)
        loader = iter(viewpoint_stack_loader)

    neighbor_loss_weight = hyper.neighbor_loss_weight
    neighbor_loss_weight_sum = sum(neighbor_loss_weight.values())
    # gs_num_thre = 150_000
    temporal_reg = opt.temporal_reg
    print(f"stages: {opt.stage}")

    best_test_psnr = 0.0
    best_decom_test_psnr = 0.0
    best_iteration = 0

    compression_iterations = []
    compr_results = None
    relocate_points = 0
    progress_bar = tqdm(range(first_iter, opt.refine_iterations+1), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, final_iter + 1):
        iter_start.record()
        lr_dict = gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
            # gaussians.update_bound()

        # dynerf's branch
        if opt.dataloader:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                loader = iter(viewpoint_stack_loader)

        # Render
        images = []
        images_t = []
        gt_images = []
        dy_masks = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        opacity_list = []
        scale_list = []
        time_feat_loss = []

        time_batch = [viewpoint_camera.time for viewpoint_camera in viewpoint_cams]
        former_feats, added_noises = gaussians.query_time_feats(time_batch, following=False)

        for idx, viewpoint_cam in enumerate(viewpoint_cams):
            render_pkg = stream_render(viewpoint_cam, gaussians, pipe, background, stage, noise=added_noises[idx])

            render_pkg_t = stream_render(viewpoint_cam, gaussians, pipe, background, stage, former_feats[idx, :, :])

            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg[
                "visibility_filter"], render_pkg["radii"]
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)
            opacity_list.append(render_pkg["opacity"])
            # scale_list.append(render_pkg["scales"])

            images.append(image.unsqueeze(0))

            image_t = render_pkg_t["render"]
            images_t.append(image_t.unsqueeze(0))

            gt_image = viewpoint_cam.original_image.cuda()
            gt_images.append(gt_image.unsqueeze(0))
            if viewpoint_cam.mask is not None:
                dy_mask = viewpoint_cam.mask.cuda()
                dy_masks.append(dy_mask.repeat(3, 1, 1).unsqueeze(0))

            if 'time_feats' in render_pkg.keys():
                time_feat_loss.append(F.l1_loss(render_pkg['time_feats'], render_pkg_t['time_feats']))

        gt_image_tensor = torch.cat(gt_images, 0)
        if len(dy_masks) > 0:
            dy_mask_tensor = torch.cat(dy_masks, 0)
        else:
            dy_mask_tensor = None

        image_tensor = torch.cat(images, 0)
        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)

        image_t_tensor = torch.cat(images_t, 0)

        # Loss
        Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])
        # 2000 | 5000 | 6000 | 9000
        # 1000 | 3000 | 4000 | 5000
        if opt.stage[0] <= iteration < opt.stage[1]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = (1 - opt.s_ssim) * Ll1 + opt.s_ssim * Lssim
        elif opt.stage[1] <= iteration < opt.stage[2]:
            if dy_mask_tensor is not None:
                Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, dy_mask_tensor)
            else:
                Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = (1 - opt.d_ssim) * Ll1 + opt.d_ssim * Lssim
        elif opt.stage[2] <= iteration < opt.stage[3]:
            if opt.d_ssim2 > 0 and dy_mask_tensor is not None:
                Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, dy_mask_tensor)
                d_ssim2 = opt.d_ssim2
            else:
                Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
                d_ssim2 = -opt.d_ssim2
            loss = (1 - d_ssim2) * Ll1 + d_ssim2 * Lssim
        elif iteration >= opt.stage[3]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = 0.8 * Ll1 + 0.2 * Lssim
        else:
            loss = Ll1 * 1.

        # if iteration > 2000:
        #     Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
        #     loss = 0.8 * Ll1 + 0.2 * Lssim
        # else:
        #     loss = Ll1 * 1.

        # time batch transformer loss
        # Ll1_t = l1_loss(image_t_tensor, gt_image_tensor[:, :3, :, :])
        Lssim_t = 1.0 - ssim(image_t_tensor, gt_image_tensor[:, :3, :, :])
        loss = loss + opt.transformer_reg * Lssim_t

        if dy_mask_tensor is not None:
            LDssim = 1.0 - ssim(image_tensor.detach() * dy_mask_tensor, gt_image_tensor[:, :3, :, :] * dy_mask_tensor, dy_mask_tensor)
        else:
            LDssim = 1.0 - ssim(image_tensor.detach(), gt_image_tensor[:, :3, :, :])
        loss_dict = {'L1': Ll1, 'Lssim': LDssim, 'Ltssim': Lssim_t}

        if len(time_feat_loss) > 0 and iteration > 2000:
            time_feat_loss = torch.mean(torch.stack(time_feat_loss))
            loss_dict['anl_timeformer_loss'] = time_feat_loss
            loss += 0.005 * time_feat_loss
            # loss += 1e-4 * time_feat_loss

        neighbor_loss = []
        if iteration > 600:
            for attr_name, weight in neighbor_loss_weight.items():
                if weight > 0:
                    attr_neighbor_loss = gaussians.neighborloss_2d(attr_name, hyper) * weight / neighbor_loss_weight_sum
                    neighbor_loss.append(attr_neighbor_loss)
                    loss_dict[f"anl_{attr_name}"] = attr_neighbor_loss
            loss += opt.neighbor_reg * sum(neighbor_loss)

        # temporal smooth regularization
        # temp_loss = []
        # if iteration > 5050:
        #     temporal_reg = opt.temporal_reg2
        # if 1000 < iteration:
        #     for timestamp in time_batch:
        #         start_ = int(timestamp * gaussians.time_line)
        #         # Ltemporal = (F.l1_loss(gaussians._point_feats[start_], gaussians._point_feats[start_+1])
        #         #              + F.l1_loss(gaussians._point_feats[start_+1], gaussians._point_feats[start_+2]))
        #         # small delta, large video size
        #         if gaussians.time_batch == 1:
        #             if start_ == gaussians.time_line - 1:
        #                 temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ - 1].detach(), delta=0.1))
        #             else:
        #                 temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1].detach(), delta=0.1))
        #         elif gaussians.time_batch == 3:
        #             temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
        #             temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
        #         elif gaussians.time_batch == 5:
        #             temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
        #             temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
        #             temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 2], gaussians._point_feats[start_ + 3], delta=0.1))
        #             temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 3], gaussians._point_feats[start_ + 4], delta=0.1))
        #         # temp_loss.append(F.mse_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1]))
        #         # temp_loss.append(F.mse_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2]))
        #
        #     temp_loss = torch.mean(torch.stack(temp_loss))
        #     loss_dict['anl_temporal_loss'] = temp_loss
        #     loss += temporal_reg * temp_loss

        # temporal bound loss
        bound_loss = False
        bound = 2.0
        if bound_loss and iteration > 3000:
            trained_timestamps = []
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                for idx in range(start_, start_+gaussians.time_batch, 1):
                    if start_ not in trained_timestamps:
                        trained_timestamps.append(start_)
            residual = []
            for trained_timestamp in trained_timestamps:
                abs_point_feat = torch.abs(gaussians._point_feats[trained_timestamp])
                ex_bound = abs_point_feat > bound
                if ex_bound.any():
                    diffs = abs_point_feat[ex_bound] - bound
                    residual.append(diffs.mean())
            if len(residual) > 0:
                temporal_dy_reg = torch.stack(residual).mean()
                loss_dict['anl_bound_loss'] = temporal_dy_reg
                loss += 0.01 * temporal_dy_reg

        # attr reg
        if 600 < iteration:  # 3000
            opacity_reg = torch.stack(opacity_list).mean()
            loss += opt.opacity_reg * opacity_reg
            loss_dict['anl_opacity_reg'] = opacity_reg

            # scale_reg = torch.abs(torch.stack(scale_list)).mean()
            # loss += opt.scaling_reg * scale_reg
            # loss_dict['anl_scales_reg'] = scale_reg

        loss.backward()
        if torch.isnan(loss).any():
            print("loss is nan,end training, reexecv program now.")
            os.execv(sys.executable, [sys.executable] + sys.argv)

        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        opacity_merged = torch.mean(torch.stack(opacity_list), dim=0)
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * Ll1.item() + 0.6 * ema_loss_for_log
            # total_point = gaussians._xyz.shape[0]
            psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
            if iteration % 10 == 0:
                progress_bar.set_postfix({"L1": f"{ema_loss_for_log:.{4}f}",
                                          "Lt": f"{Lssim_t:.{4}f}",
                                          "psnr": f"{psnr_:.{2}f}",
                                          "p": f"{relocate_points}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, gaussians,
                                        stream_render, [pipe, background], stage, lr_dict)

            # Compression
            # or (test_psnr > best_test_psnr and iteration > 6000)
            if (test_psnr > compres_thres and test_psnr > best_test_psnr) or iteration == testing_iterations[-1]:
                if test_psnr > best_test_psnr:
                    best_test_psnr = test_psnr
                    best_iteration = iteration

                gaussians.print_gaussian_bound(tqdm)

                compr_path = os.path.join(dataset.model_path, "compression", f"iteration_{iteration}")
                # tqdm.write(f"Compressed Gaussians saved in {compr_path}")
                compression_iterations.append(iteration)

                # enable compression of non-sorted gaussians without affecting results
                gaussians_to_compress = copy.deepcopy(gaussians)
                gaussians_to_compress.prune_to_square_shape()

                compr_results = run_compressions(gaussians_to_compress, compr_path, OmegaConf.load(compression_config), qp=args.qp)

                if stage == "compress":
                    skip = ["_xyz", "_features_dc", "_scaling", "_rotation", "_opacity"]
                else:
                    skip = []

                # for compr_name, decompressed_gaussians in run_decompressions(compr_path, compr_results, skip, gaussians_to_compress):
                #     training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                #                     scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                if os.stat(os.path.join(compr_results['out_path'], '_point_feats.mp4')).st_size > (2 * 1024 * 1024):
                    experiment_name = os.listdir(compr_path)[0]
                    decompressed_gaussians = run_single_decompression(compr_results['out_path'], compr_results[str(experiment_name)], gaussians_to_compress, skip)
                    decom_test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                                                      scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                    if decom_test_psnr > best_decom_test_psnr:
                        best_decom_test_psnr = decom_test_psnr
                        compr_best_path = os.path.join(dataset.model_path, "compression", f"best")
                        if os.path.exists(compr_best_path):
                            os.remove(compr_best_path)
                        os.symlink(compr_path, compr_best_path)
                else:
                    tqdm.write(f"[ERROR] temporal feature video compression failed, skip testing!")

            timer.start()
            # Densification
            if iteration <= opt.stage[3]:  # opt.densify_until_iter
                if iteration > 500:
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)
                    gaussians.update_opacity_stats(opacity_merged, visibility_filter, opacity_threshold)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gs_num_thre = opt.num_gaussian if iteration <= opt.stage[1] else opt.num_gaussian2
                    if gaussians.get_xyz.shape[0] < gs_num_thre:
                        gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)
                    else:
                        relocate_points = gaussians.relocate_gs(densify_threshold, opacity_threshold, scene.cameras_extent, tqdm)

                    if hyper.sorting_enabled:
                        gaussians.sort_into_grid(hyper, False)
            if iteration == 14000:
                stage = 'compress'
                # freeze decompressed geometry attrs
                best_compressed_ckpt_path = os.path.join(dataset.model_path, "compression", f"iteration_{best_iteration}", "jxl_quant_sh")
                compr_exp_config = OmegaConf.load(compression_config)
                experiment = compr_exp_config['experiments'][0]

                compr_info = pd.read_csv(os.path.join(best_compressed_ckpt_path, "compression_info.csv"), index_col=0)

                attr_list = []
                for attribute in experiment['attributes']:
                    attr_name = attribute["name"]
                    if 'point_feat' not in attr_name:
                        compressed_file = os.path.join(best_compressed_ckpt_path, compr_info.loc[attr_name, "file"])
                        attr_tensor = decompress_geo_attr(gaussians, attribute, compressed_file,
                                                          compr_info.loc[attr_name, "min"], compr_info.loc[attr_name, "max"])
                        attr_list.append(attr_tensor)
                tensors_dict = {"xyz": attr_list[0],
                                "f_dc": attr_list[1],
                                "scaling": attr_list[2],
                                "rotation": attr_list[3],
                                "opacity": attr_list[4]}
                gaussians.set_geo_attr_from_grid_img(tensors_dict)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

                gaussians._features_dc.clamp_(0, 4)

                add_noise = False
                if add_noise:
                    gaussians.add_noise(opt.noise_lr * lr_dict['xyz'])

        if iteration > opt.refine_iterations+1:
            break


def scene_reconstruction_refine_wo_spatialreg(dataset, opt, hyper, pipe, testing_iterations, compres_thres, args,
                                gaussians: GaussianModel, scene, stage, tb_writer, train_iter, timer):
    first_iter = 0
    compression_config = os.path.dirname(args.configs) + "/" + args.compre_config
    assert os.path.isfile(compression_config), f"Compression config file not exists in {compression_config}!"

    gaussians.training_setup(opt)

    if hyper.sorting_enabled:
        gaussians.prune_to_square_shape()
        gaussians.sort_into_grid(hyper, False)

    gaussians.update_bound()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    opacity_threshold = opt.opacity_threshold_coarse
    densify_threshold = opt.densify_grad_threshold_coarse

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    ema_loss_for_log = 0.0

    final_iter = train_iter

    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    batch_size = opt.batch_size
    print(f"loaded {len(train_cams)} images")
    if opt.dataloader:
        viewpoint_stack_loader = DataLoader(train_cams, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=list, pin_memory=True)
        loader = iter(viewpoint_stack_loader)

    neighbor_loss_weight = hyper.neighbor_loss_weight
    neighbor_loss_weight_sum = sum(neighbor_loss_weight.values())
    # gs_num_thre = 150_000
    temporal_reg = opt.temporal_reg
    print(f"stages: {opt.stage}")

    best_test_psnr = 0.0
    best_decom_test_psnr = 0.0
    best_iteration = 0

    compression_iterations = []
    compr_results = None
    relocate_points = 0
    progress_bar = tqdm(range(first_iter, opt.refine_iterations+1), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, final_iter + 1):
        iter_start.record()
        lr_dict = gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
            # gaussians.update_bound()

        # dynerf's branch
        if opt.dataloader:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                loader = iter(viewpoint_stack_loader)

        # Render
        images = []
        images_t = []
        gt_images = []
        dy_masks = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        opacity_list = []
        scale_list = []
        time_feat_loss = []

        time_batch = [viewpoint_camera.time for viewpoint_camera in viewpoint_cams]
        former_feats, added_noises = gaussians.query_time_feats(time_batch, following=False)

        for idx, viewpoint_cam in enumerate(viewpoint_cams):
            render_pkg = stream_render(viewpoint_cam, gaussians, pipe, background, stage, noise=added_noises[idx])

            render_pkg_t = stream_render(viewpoint_cam, gaussians, pipe, background, stage, former_feats[idx, :, :])

            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg[
                "visibility_filter"], render_pkg["radii"]
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)
            opacity_list.append(render_pkg["opacity"])
            # scale_list.append(render_pkg["scales"])

            images.append(image.unsqueeze(0))

            image_t = render_pkg_t["render"]
            images_t.append(image_t.unsqueeze(0))

            gt_image = viewpoint_cam.original_image.cuda()
            gt_images.append(gt_image.unsqueeze(0))
            if viewpoint_cam.mask is not None:
                dy_mask = viewpoint_cam.mask.cuda()
                dy_masks.append(dy_mask.repeat(3, 1, 1).unsqueeze(0))

            if 'time_feats' in render_pkg.keys():
                time_feat_loss.append(F.l1_loss(render_pkg['time_feats'], render_pkg_t['time_feats']))

        gt_image_tensor = torch.cat(gt_images, 0)
        if len(dy_masks) > 0:
            dy_mask_tensor = torch.cat(dy_masks, 0)
        else:
            dy_mask_tensor = None

        image_tensor = torch.cat(images, 0)
        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)

        image_t_tensor = torch.cat(images_t, 0)

        # Loss
        Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])
        # 2000 | 5000 | 6000 | 9000
        # 1000 | 3000 | 4000 | 5000
        if opt.stage[0] <= iteration < opt.stage[1]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = (1 - opt.s_ssim) * Ll1 + opt.s_ssim * Lssim
        elif opt.stage[1] <= iteration < opt.stage[2]:
            if dy_mask_tensor is not None:
                Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, dy_mask_tensor)
            else:
                Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = (1 - opt.d_ssim) * Ll1 + opt.d_ssim * Lssim
        elif opt.stage[2] <= iteration < opt.stage[3]:
            if opt.d_ssim2 > 0 and dy_mask_tensor is not None:
                Lssim = 1.0 - ssim(image_tensor*dy_mask_tensor, gt_image_tensor[:, :3, :, :]*dy_mask_tensor, dy_mask_tensor)
                d_ssim2 = opt.d_ssim2
            else:
                Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
                d_ssim2 = -opt.d_ssim2
            loss = (1 - d_ssim2) * Ll1 + d_ssim2 * Lssim
        elif iteration >= opt.stage[3]:
            Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
            loss = 0.8 * Ll1 + 0.2 * Lssim
        else:
            loss = Ll1 * 1.

        # if iteration > 2000:
        #     Lssim = 1.0 - ssim(image_tensor, gt_image_tensor[:, :3, :, :])
        #     loss = 0.8 * Ll1 + 0.2 * Lssim
        # else:
        #     loss = Ll1 * 1.

        # time batch transformer loss
        # Ll1_t = l1_loss(image_t_tensor, gt_image_tensor[:, :3, :, :])
        Lssim_t = 1.0 - ssim(image_t_tensor, gt_image_tensor[:, :3, :, :])
        loss = loss + opt.transformer_reg * Lssim_t

        if dy_mask_tensor is not None:
            LDssim = 1.0 - ssim(image_tensor.detach() * dy_mask_tensor, gt_image_tensor[:, :3, :, :] * dy_mask_tensor, dy_mask_tensor)
        else:
            LDssim = 1.0 - ssim(image_tensor.detach(), gt_image_tensor[:, :3, :, :])
        loss_dict = {'L1': Ll1, 'Lssim': LDssim, 'Ltssim': Lssim_t}

        if len(time_feat_loss) > 0 and iteration > 2000:
            time_feat_loss = torch.mean(torch.stack(time_feat_loss))
            loss_dict['anl_timeformer_loss'] = time_feat_loss
            loss += 0.005 * time_feat_loss
            # loss += 1e-4 * time_feat_loss

        # neighbor_loss = []
        # if iteration > 600:
        #     for attr_name, weight in neighbor_loss_weight.items():
        #         if weight > 0:
        #             attr_neighbor_loss = gaussians.neighborloss_2d(attr_name, hyper) * weight / neighbor_loss_weight_sum
        #             neighbor_loss.append(attr_neighbor_loss)
        #             loss_dict[f"anl_{attr_name}"] = attr_neighbor_loss
        #     loss += opt.neighbor_reg * sum(neighbor_loss)

        # temporal smooth regularization
        temp_loss = []
        if iteration > 5050:
            temporal_reg = opt.temporal_reg2
        if 1000 < iteration:
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                # Ltemporal = (F.l1_loss(gaussians._point_feats[start_], gaussians._point_feats[start_+1])
                #              + F.l1_loss(gaussians._point_feats[start_+1], gaussians._point_feats[start_+2]))
                # small delta, large video size
                if gaussians.time_batch == 1:
                    if start_ == gaussians.time_line - 1:
                        temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ - 1].detach(), delta=0.1))
                    else:
                        temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1].detach(), delta=0.1))
                elif gaussians.time_batch == 3:
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
                elif gaussians.time_batch == 5:
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 2], gaussians._point_feats[start_ + 3], delta=0.1))
                    temp_loss.append(F.huber_loss(gaussians._point_feats[start_ + 3], gaussians._point_feats[start_ + 4], delta=0.1))
                # temp_loss.append(F.mse_loss(gaussians._point_feats[start_], gaussians._point_feats[start_ + 1]))
                # temp_loss.append(F.mse_loss(gaussians._point_feats[start_ + 1], gaussians._point_feats[start_ + 2]))

            temp_loss = torch.mean(torch.stack(temp_loss))
            loss_dict['anl_temporal_loss'] = temp_loss
            loss += temporal_reg * temp_loss
            # loss += 1.5 * temp_loss

        # temporal bound loss
        bound_loss = False
        bound = 2.0
        if bound_loss and iteration > 3000:
            trained_timestamps = []
            for timestamp in time_batch:
                start_ = int(timestamp * gaussians.time_line)
                for idx in range(start_, start_+gaussians.time_batch, 1):
                    if start_ not in trained_timestamps:
                        trained_timestamps.append(start_)
            residual = []
            for trained_timestamp in trained_timestamps:
                abs_point_feat = torch.abs(gaussians._point_feats[trained_timestamp])
                ex_bound = abs_point_feat > bound
                if ex_bound.any():
                    diffs = abs_point_feat[ex_bound] - bound
                    residual.append(diffs.mean())
            if len(residual) > 0:
                temporal_dy_reg = torch.stack(residual).mean()
                loss_dict['anl_bound_loss'] = temporal_dy_reg
                loss += 0.01 * temporal_dy_reg

        # attr reg
        if 600 < iteration:  # 3000
            opacity_reg = torch.stack(opacity_list).mean()
            loss += opt.opacity_reg * opacity_reg
            loss_dict['anl_opacity_reg'] = opacity_reg

            # scale_reg = torch.abs(torch.stack(scale_list)).mean()
            # loss += opt.scaling_reg * scale_reg
            # loss_dict['anl_scales_reg'] = scale_reg

        loss.backward()
        if torch.isnan(loss).any():
            print("loss is nan,end training, reexecv program now.")
            os.execv(sys.executable, [sys.executable] + sys.argv)

        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        opacity_merged = torch.mean(torch.stack(opacity_list), dim=0)
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * Ll1.item() + 0.6 * ema_loss_for_log
            # total_point = gaussians._xyz.shape[0]
            psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
            if iteration % 10 == 0:
                progress_bar.set_postfix({"L1": f"{ema_loss_for_log:.{4}f}",
                                          "Lt": f"{Lssim_t:.{4}f}",
                                          "psnr": f"{psnr_:.{2}f}",
                                          "p": f"{relocate_points}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, gaussians,
                                        stream_render, [pipe, background], stage, lr_dict)

            # Compression
            # or (test_psnr > best_test_psnr and iteration > 6000)
            if (test_psnr > compres_thres and test_psnr > best_test_psnr) or iteration == testing_iterations[-1]:
                if test_psnr > best_test_psnr:
                    best_test_psnr = test_psnr
                    best_iteration = iteration

                gaussians.print_gaussian_bound(tqdm)

                compr_path = os.path.join(dataset.model_path, "compression", f"iteration_{iteration}")
                # tqdm.write(f"Compressed Gaussians saved in {compr_path}")
                compression_iterations.append(iteration)

                # enable compression of non-sorted gaussians without affecting results
                gaussians_to_compress = copy.deepcopy(gaussians)
                gaussians_to_compress.prune_to_square_shape()

                compr_results = run_compressions(gaussians_to_compress, compr_path, OmegaConf.load(compression_config), qp=args.qp)

                if stage == "compress":
                    skip = ["_xyz", "_features_dc", "_scaling", "_rotation", "_opacity"]
                else:
                    skip = []

                # for compr_name, decompressed_gaussians in run_decompressions(compr_path, compr_results, skip, gaussians_to_compress):
                #     training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                #                     scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                if os.stat(os.path.join(compr_results['out_path'], '_point_feats.mp4')).st_size > (2 * 1024 * 1024):
                    experiment_name = os.listdir(compr_path)[0]
                    decompressed_gaussians = run_single_decompression(compr_results['out_path'], compr_results[str(experiment_name)], gaussians_to_compress, skip)
                    decom_test_psnr = training_report(tb_writer, iteration, loss_dict, loss, iter_start.elapsed_time(iter_end), compression_iterations,
                                                      scene, decompressed_gaussians, stream_render, [pipe, background], stage, compress=True)
                    if decom_test_psnr > best_decom_test_psnr:
                        best_decom_test_psnr = decom_test_psnr
                        compr_best_path = os.path.join(dataset.model_path, "compression", f"best")
                        if os.path.exists(compr_best_path):
                            os.remove(compr_best_path)
                        os.symlink(compr_path, compr_best_path)
                else:
                    tqdm.write(f"[ERROR] temporal feature video compression failed, skip testing!")

            timer.start()
            # Densification
            if iteration <= opt.stage[3]:  # opt.densify_until_iter
                if iteration > 500:
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)
                    gaussians.update_opacity_stats(opacity_merged, visibility_filter, opacity_threshold)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gs_num_thre = opt.num_gaussian if iteration <= opt.stage[1] else opt.num_gaussian2
                    if gaussians.get_xyz.shape[0] < gs_num_thre:
                        gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)
                    else:
                        relocate_points = gaussians.relocate_gs(densify_threshold, opacity_threshold, scene.cameras_extent, tqdm)

                    if hyper.sorting_enabled:
                        gaussians.sort_into_grid(hyper, False)
            if iteration == 14000:
                stage = 'compress'
                # freeze decompressed geometry attrs
                best_compressed_ckpt_path = os.path.join(dataset.model_path, "compression", f"iteration_{best_iteration}", "jxl_quant_sh")
                compr_exp_config = OmegaConf.load(compression_config)
                experiment = compr_exp_config['experiments'][0]

                compr_info = pd.read_csv(os.path.join(best_compressed_ckpt_path, "compression_info.csv"), index_col=0)

                attr_list = []
                for attribute in experiment['attributes']:
                    attr_name = attribute["name"]
                    if 'point_feat' not in attr_name:
                        compressed_file = os.path.join(best_compressed_ckpt_path, compr_info.loc[attr_name, "file"])
                        attr_tensor = decompress_geo_attr(gaussians, attribute, compressed_file,
                                                          compr_info.loc[attr_name, "min"], compr_info.loc[attr_name, "max"])
                        attr_list.append(attr_tensor)
                tensors_dict = {"xyz": attr_list[0],
                                "f_dc": attr_list[1],
                                "scaling": attr_list[2],
                                "rotation": attr_list[3],
                                "opacity": attr_list[4]}
                gaussians.set_geo_attr_from_grid_img(tensors_dict)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

                gaussians._features_dc.clamp_(0, 4)

                add_noise = False
                if add_noise:
                    gaussians.add_noise(opt.noise_lr * lr_dict['xyz'])

        if iteration > opt.refine_iterations+1:
            break


def training_coarse(dataset, hyper, opt, pipe, args, expname):
    tb_writer = prepare_output_and_logger(expname+'/coarse')
    gaussians = GaussianModel(dataset.sh_degree, True)
    dataset.model_path = args.model_path
    timer = Timer()
    # scene = Scene(dataset, gaussians, duration=[0, int(dataset.num_times)], timedordered=False)
    scene = Scene(dataset, gaussians, duration=[0, 1], timedordered=False)
    # opt.iterations = 3000
    args.test_iterations = [i for i in range(1000, opt.coarse_iterations+1, 1000)]
    opt.batch_size = 4
    timer.start()
    scene_reconstruction(dataset, opt, hyper, pipe, args.test_iterations, args, gaussians, scene, 'coarse', tb_writer, opt.coarse_iterations, timer)


ablation_function_map = {
    "wo_timeformer": scene_reconstruction_refine_wo_timeformer,
    "wo_dydensity": scene_reconstruction_refine_wo_dydensity,
    "wo_relocate": scene_reconstruction_refine_wo_relocate,
    "wo_temporalreg": scene_reconstruction_refine_wo_temporalreg,
    "wo_spatialreg": scene_reconstruction_refine_wo_spatialreg
}


def training_refine(dataset, hyper, opt, pipe, compres_thres, checkpoint_path, args, expname, postfix, idx, gop=60):
    args.model_path = None
    tb_writer = prepare_output_and_logger(os.path.join(expname, f'gop{idx+1}' if postfix is None else f'gop{idx+1}_{postfix}'))
    gaussians = GaussianModel(dataset.sh_degree, True)
    dataset.model_path = args.model_path
    timer = Timer()
    scene = Scene(dataset, gaussians, duration=[idx*gop, (idx+1)*gop], timedordered=False, skip_init=True)

    assert os.path.exists(os.path.join(checkpoint_path, "coarse.pth")), f"checkpoint not found in {checkpoint_path}!"
    checkpoint = torch.load(os.path.join(checkpoint_path, "coarse.pth"), map_location='cuda')
    gaussians.create_from_coarse(checkpoint, scene.cameras_extent, scene.maxtime)

    torch.cuda.empty_cache()

    testing_iterations = [i for i in range(900, args.iterations+1, 900)]

    timer.start()
    if args.ablation is None:
        scene_reconstruction_refine(dataset, opt, hyper, pipe, testing_iterations, compres_thres, args,
                                    gaussians, scene, 'refine', tb_writer, opt.iterations, timer)
    else:
        # Ablations with wo_timeformer | wo_dydensity | wo_relocate | wo_temporalreg | wo_spatialreg
        if args.ablation in ablation_function_map:
            print(f"Ablation function {args.ablation}")
            ablation_function_map[args.ablation](dataset, opt, hyper, pipe, testing_iterations, compres_thres, args,
                                                 gaussians, scene, 'refine', tb_writer, opt.iterations, timer)
        else:
            print(f"Ablation function {args.ablation} not found!")


if __name__ == "__main__":
    # Set up command line argument parser
    # torch.set_default_tensor_type('torch.FloatTensor')
    torch.cuda.empty_cache()

    # setup_seed
    seed = 6666
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[1500, 3000, 4500, 6000, 8000, 10000, 15000])
    parser.add_argument("--compres_thres", type=float, default=33.3)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--expname", type=str, default="")
    parser.add_argument("--postfix", type=str, default=None)
    parser.add_argument("--ablation", type=str, default=None)
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--compre_config", type=str, default="")
    parser.add_argument("--qp", type=int, default=20)
    parser.add_argument("--compres_refine", action="store_true")
    parser.add_argument("--coarse", action="store_true")
    parser.add_argument("--gopids", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--gop", type=int, default=60)
    parser.add_argument("--total", action="store_true")
    args = parser.parse_args(sys.argv[1:])

    if args.configs:
        import mmengine
        from utils.params_utils import merge_hparams
        config = mmengine.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    if args.coarse:
        training_coarse(lp.extract(args), hp.extract(args), op.extract(args), pp.extract(args), args, args.expname)
    else:
        for gopid in args.gopids:
            training_refine(lp.extract(args), hp.extract(args), op.extract(args), pp.extract(args), args.compres_thres, args.checkpoint_path,
                            args, args.expname, args.postfix, gopid, args.gop)
            torch.cuda.empty_cache()

    # All done
    print("\nTraining complete.")
