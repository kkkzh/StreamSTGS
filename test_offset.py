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
from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from omegaconf import DictConfig, OmegaConf
import pandas as pd
import cv2
import ffmpeg

from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from scene import Scene
from scene.streamoff_gaussian_model import GaussianModel
from gaussian_renderer import stream_render
from scene.dataset import MultiEpochsDataLoader
from gaussian_renderer import stream_render_eval

from utils.loader_utils import FineSampler, get_stamp_list
from utils.general_utils import safe_state
from utils.loss_utils import l1_loss, ssim, l2_loss, lpips_loss
from utils.image_utils import psnr
from utils.timer import Timer
from lpipsPyTorch import lpips
from utils.scene_utils import render_training_image

from compression.compression_exp import run_compressions, run_decompressions
from compression.compression_exp import decompress_attr_2, decompress_attr_3
from compression.jpeg_xl import JpegXlCodec
from compression.png import PNGCodec

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def measure_decode_latency(input_file, gop : int=60):
    try:
        probe = ffmpeg.probe(input_file)
        video_info = next(stream for stream in probe['streams'] if stream['codec_type'] == 'video')
        # 启动 ffmpeg 进程
        process = (
            ffmpeg
            .input(input_file)
            .output('pipe:', format='rawvideo', pix_fmt='gray16be')
            .run_async(pipe_stdout=True, quiet=True)
        )

        width = int(video_info['width'])
        height = int(video_info['height'])

        decode_start_time = time()
        frames = []
        while True:
            frame_data = process.stdout.read(width * height * 2)

            if not frame_data:
                break

            frame = np.frombuffer(frame_data, dtype=np.uint16)
            frame = frame.newbyteorder('>')
            frame = frame.reshape((width, height))
            frames.append(frame)

        decode_end_time = time()
        print(f"Decoding latency: {(decode_end_time - decode_start_time) / gop:.6f}s")
        return frames

    except Exception as e:
        print(f"Error: {e}")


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


def reconstruction_testing(dataset, opt, hyper, pipe, args, gaussians: GaussianModel, scene: Scene, gopid):
    image_output_path = os.path.join(args.model_path, 'images')
    os.makedirs(image_output_path, exist_ok=True)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    test_cams = scene.getTestCameras()

    test_view_num = len(test_cams)
    # print(f"loaded {test_view_num} images")

    viewpoint_stack_loader = MultiEpochsDataLoader(test_cams, batch_size=1, shuffle=False, num_workers=6, collate_fn=list, pin_memory=True)

    progress_bar = tqdm(range(0, test_view_num), desc="Evaluating progress")

    psnr_test, ssim_test, lpips_test = 0.0, 0.0, 0.0
    for idx, viewpoint_cams in enumerate(viewpoint_stack_loader):
        viewpoint_cam = viewpoint_cams[0]
        outputs = stream_render(viewpoint_cam, gaussians, pipe, background, stage="refine", evaluation=True)

        image = torch.clamp(outputs["render"], 0.0, 1.0)
        gt_image = torch.clamp(viewpoint_cam.original_image.to("cuda"), 0.0, 1.0)

        # psnr_test += psnr(image, gt_image, mask=None).mean().double().item()
        # ssim_test += ssim(image, gt_image).double().item()
        # lpips_test += lpips(image, gt_image, net_type='vgg').double().item()
        psnr_ = psnr(image, gt_image, mask=None).mean().double().item()
        psnr_test += psnr_
        ssim_ = ssim(image, gt_image).double().item()
        ssim_test += ssim_
        lpips_ = lpips(image, gt_image, net_type='vgg').double().item()
        lpips_test += lpips_

        progress_bar.set_postfix({"psnr": f"{psnr_:.{2}f}",
                                  "ssim": f"{ssim_:.{2}f}",
                                  "lpips": f"{lpips_:.{2}f}"})
        progress_bar.update(1)

        if args.write_images:
            image = image.permute(1, 2, 0).detach().cpu().numpy()

            image = (image * 255).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            timestamp = viewpoint_cam.time * args.gop
            img_idx = int(timestamp) + gopid * args.gop
            cv2.imwrite(os.path.join(image_output_path, '{0:05d}'.format(img_idx) + ".png"), image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    progress_bar.close()

    psnr_test /= test_view_num
    ssim_test /= test_view_num
    lpips_test /= test_view_num
    print(f"PSNR={psnr_test:.5f}, SSIM={ssim_test:.5f}, LPIPS={lpips_test:.5f}")
    return psnr_test, ssim_test, lpips_test


def render_nogt(dataset, opt, hyper, pipe, args, gaussians: GaussianModel, scene: Scene):
    print("point nums:", gaussians._xyz.shape[0])

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    test_cams = scene.getTestCameras()

    test_view_num = len(test_cams)
    print(f"loaded {test_view_num} images")

    viewpoint_stack_loader = MultiEpochsDataLoader(test_cams, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, collate_fn=list)

    # start timing
    times = []
    iteration = 0
    for _ in range(3):
        for idx, viewpoint_cams in enumerate(tqdm(viewpoint_stack_loader, desc="timing ")):
            viewpoint_cam = viewpoint_cams[0]
            torch.cuda.synchronize()
            t0 = time()
            images = stream_render_eval(viewpoint_cam, gaussians, pipe, background, stage="refine", evaluation=True)
            torch.cuda.synchronize()
            t1 = time()
            duration = t1 - t0
            if iteration > 30:  # warm up
                times.append(duration)
            iteration += 1
    delay = np.mean(np.array(times))
    print("render_latency : {:>12.7f}".format(delay))
    return delay


def render_video(dataset, opt, hyper, pipe, args, gaussians: GaussianModel, scene: Scene, gopid):
    image_output_path = os.path.join(args.model_path, 'video_images')
    os.makedirs(image_output_path, exist_ok=True)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    test_cams = scene.getVideoCameras()

    test_view_num = len(test_cams)
    print(f"loaded {test_view_num} images")

    viewpoint_stack_loader = MultiEpochsDataLoader(test_cams, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, collate_fn=list)

    # start timing
    times = []
    iteration = 0

    for idx, viewpoint_cams in enumerate(tqdm(viewpoint_stack_loader, desc="render video")):
        viewpoint_cam = viewpoint_cams[0]
        outputs = stream_render(viewpoint_cam, gaussians, pipe, background, stage="refine", evaluation=True)
        image = torch.clamp(outputs["render"], 0.0, 1.0)

        image = image.permute(1, 2, 0).detach().cpu().numpy()
        image = (image * 255).astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        timestamp = viewpoint_cam.time * args.gop
        img_idx = int(timestamp) + gopid * args.gop
        cv2.imwrite(os.path.join(image_output_path, '{0:05d}'.format(img_idx) + ".png"), image, [cv2.IMWRITE_PNG_COMPRESSION, 3])


def test(dataset, hyper, opt, pipe, args, checkpoint_path, gopid, gop=60):
    args.model_path = os.path.join(checkpoint_path, f'test_{args.qp}')
    os.makedirs(args.model_path, exist_ok=True)
    gaussians = GaussianModel(dataset.sh_degree, True, eval=True)
    dataset.model_path = args.model_path

    scene = Scene(dataset, gaussians, duration=[gopid*gop, (gopid+1)*gop], timedordered=False, skip_init=True)
    time_line = scene.maxtime
    gaussians.time_line = time_line
    gaussians.time_embedding_num = time_line + gaussians.time_batch - 1

    # load compressed features
    compression_config = os.path.dirname(args.configs) + "/" + args.compre_config
    assert os.path.isfile(compression_config), f"Compression config file not exists in {compression_config}!"
    compr_exp_config = OmegaConf.load(compression_config)
    experiment = compr_exp_config['experiments'][0]
    experiment_name = experiment['name']
    assert experiment_name == 'jxl_quant_sh', f'config file error!'

    # assert os.path.exists(os.path.join(checkpoint_path, "model.pth")), f"checkpoint not found in {checkpoint_path}!"
    # checkpoint = torch.load(os.path.join(checkpoint_path, "model.pth"), map_location='cuda')

    gaussians.active_sh_degree = dataset.sh_degree
    gaussians.time_embedding_num = scene.maxtime + gaussians.time_batch - 1
    if not os.path.exists(os.path.join(checkpoint_path, "compression_info.csv")):
        print(f"checkpoints not found in {checkpoint_path}!")
    compr_info = pd.read_csv(os.path.join(checkpoint_path, "compression_info.csv"), index_col=0)

    compressed_file = os.path.join(checkpoint_path, f'_point_feats.mp4' if args.qp == 20 else f'_point_feats_{args.qp}.mp4')
    if not os.path.exists(compressed_file):
        os.system(f"ffmpeg -y -framerate 30 -i {checkpoint_path}/feat_images/_point_feat_%d.png -c:v libx265 -pix_fmt gray12le -color_range pc -crf {args.qp} {checkpoint_path}/_point_feats_{args.qp}.mp4")
    assert os.path.exists(compressed_file)
    temporal_features = measure_decode_latency(compressed_file, gop)

    for attribute in experiment['attributes']:
        attr_name = attribute["name"]
        compressed_file = os.path.join(checkpoint_path, compr_info.loc[attr_name, "file"])
        # decompress_attr_2(gaussians, attribute, compressed_file, compr_info.loc[attr_name, "min"],
        #                   compr_info.loc[attr_name, "max"], None, f'feat_images' if args.qp == 20 else f'feat_images_{args.qp}')
        decompress_attr_3(gaussians, attribute, compressed_file, compr_info.loc[attr_name, "min"],
                          compr_info.loc[attr_name, "max"], None, temporal_features)

    gaussians.mlp_time.load_state_dict(torch.load(os.path.join(checkpoint_path, "mlp_time.pth"), map_location="cuda"))
    gaussians.mlp_deform.load_state_dict(torch.load(os.path.join(checkpoint_path, "mlp_deform.pth"), map_location="cuda"))
    gaussians.mlp_cov.load_state_dict(torch.load(os.path.join(checkpoint_path, "mlp_cov.pth"), map_location="cuda"))
    gaussians.mlp_opacity.load_state_dict(torch.load(os.path.join(checkpoint_path, "mlp_opacity.pth"), map_location="cuda"))
    gaussians.mlp_color.load_state_dict(torch.load(os.path.join(checkpoint_path, "mlp_color.pth"), map_location="cuda"))

    torch.cuda.empty_cache()

    with torch.no_grad():
        if args.fps_test:
            delay = render_nogt(dataset, opt, hyper, pipe, args, gaussians, scene)
            return delay
        elif args.video_render:
            render_video(dataset, opt, hyper, pipe, args, gaussians, scene, gopid)
        else:
            metrics = reconstruction_testing(dataset, opt, hyper, pipe, args, gaussians, scene, gopid)
            return metrics



def test_all(dataset, hyper, opt, pipe, args, checkpoint_path, gop=60):
    gop_nums = 300 // gop
    # check checkpoints
    none_ckpts = []
    for gopid in range(gop_nums):
        checkpoint_dir = os.path.join(checkpoint_path, f'gop{gopid+1}' if args.postfix is None else f'gop{gopid+1}_{args.postfix}', 'compression', 'best', 'jxl_quant_sh')
        if not os.path.exists(checkpoint_dir):
            none_ckpts.append(f"gop{gopid+1}_{args.postfix}")
    if len(none_ckpts) != 0:
        print(none_ckpts)
        sys.exit(-1)

    psnr_ = []
    ssim_ = []
    lpips_ = []
    render_latency = []
    for gopid in range(gop_nums):
        checkpoint_dir = os.path.join(checkpoint_path, f'gop{gopid+1}' if args.postfix is None else f'gop{gopid+1}_{args.postfix}', 'compression', 'best', 'jxl_quant_sh')
        outputs = test(dataset, hyper, opt, pipe, args, checkpoint_dir, gopid, gop=gop)
        args.model_path = None
        if not args.fps_test:
            psnr_.append(outputs[0])
            ssim_.append(outputs[1])
            lpips_.append(outputs[2])
        else:
            render_latency.append(outputs)

    save_path = os.path.join(checkpoint_path, f'gop1' if args.postfix is None else f'gop1_{args.postfix}', f'metrics_{args.qp}')
    os.makedirs(save_path, exist_ok=True)
    if not args.fps_test:
        # np.mean(np.array(times))
        psnr_ = np.array(psnr_)
        ssim_ = np.array(ssim_)
        lpips_ = np.array(lpips_)
        print(f"Average PSNR={np.mean(psnr_):.5f}, Average SSIM={np.mean(ssim_):.5f}, Average LPIPS={np.mean(lpips_):.5f}")
        np.save(os.path.join(save_path, 'psnr.npy'), psnr_)
        np.save(os.path.join(save_path, 'ssim.npy'), ssim_)
        np.save(os.path.join(save_path, 'lpips.npy'), lpips_)
    else:
        render_latency = np.array(render_latency)
        print(f"Average render_latency={np.mean(render_latency):.5f}, FPS={1/np.mean(render_latency)}")
        np.save(os.path.join(save_path, 'render_delay.npy'), render_latency)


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
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--expname", type=str, default="")
    parser.add_argument("--postfix", type=str, default=None)
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--compre_config", type=str, default="")
    parser.add_argument("--qp", type=int, default=20)
    # parser.add_argument("--gopids", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--gopid", type=int, default=0)
    parser.add_argument("--gop", type=int, default=60)
    parser.add_argument("--write_images", action="store_true")
    parser.add_argument("--fps_test", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--video_render", action="store_true")
    args = parser.parse_args(sys.argv[1:])

    if args.configs:
        import mmengine
        from utils.params_utils import merge_hparams
        config = mmengine.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    if os.path.exists(args.checkpoint_path):
        if args.all:
            test_all(lp.extract(args), hp.extract(args), op.extract(args), pp.extract(args), args, args.checkpoint_path, args.gop)
        else:
            test(lp.extract(args), hp.extract(args), op.extract(args), pp.extract(args), args, args.checkpoint_path, args.gopid, args.gop)
    else:
        raise NotADirectoryError
