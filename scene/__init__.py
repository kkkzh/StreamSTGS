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

import os
import random
import json
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.streamoff_gaussian_model import GaussianModel
from scene.dataset import FourDGSdataset
from arguments import ModelParams

from scene.dataset_readers import add_points
class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, duration=[0, 300], timedordered=False, skip_init=False):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.args = args
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        
        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}
        self.video_cameras = {}
        if args.dataset_type == 'n3dv':
            img_wh = [2704, 2028]
            pre_downsample = 2.0
            scene_info = sceneLoadTypeCallbacks["dynerf"](args.source_path, img_wh, pre_downsample, duration)
            dataset_type = "dynerf"
        elif args.dataset_type == 'meeting':
            img_wh = [1280, 720]
            pre_downsample = 1.0
            scene_info = sceneLoadTypeCallbacks["dynerf"](args.source_path, img_wh, pre_downsample, duration)
            dataset_type = "dynerf"
        elif args.dataset_type == 'vru':
            img_wh = [1920, 1080]
            pre_downsample = 1.0
            scene_info = sceneLoadTypeCallbacks["vru"](args.source_path, img_wh, pre_downsample, duration)
            dataset_type = "vru"

        else:
            assert False, "Could not recognize scene type!"
        self.maxtime = scene_info.maxtime
        self.dataset_type = dataset_type
        self.cameras_extent = scene_info.nerf_normalization["radius"]

        if not timedordered:
            # print("Loading Training Cameras")
            self.train_camera = FourDGSdataset(scene_info.train_cameras, args, dataset_type, dymask=scene_info.mask, gopid=duration[0]//self.maxtime, duration=self.maxtime)
            # print("Loading Test Cameras")
            self.test_camera = FourDGSdataset(scene_info.test_cameras, args, dataset_type)
            # print("Loading Video Cameras")
            self.video_camera = FourDGSdataset(scene_info.video_cameras, args, dataset_type)
        else:
            print("Loading Training Cameras")
            self.train_camera = scene_info.train_cameras
            print("Loading Test Cameras")
            self.test_camera = scene_info.test_cameras

        self.xyz_max = scene_info.point_cloud.points.max(axis=0)
        self.xyz_min = scene_info.point_cloud.points.min(axis=0)

        if self.loaded_iter or skip_init:
            # self.gaussians.load_ply(os.path.join(self.model_path, "point_cloud", "iteration_" + str(self.loaded_iter), "point_cloud.ply"))
            # self.gaussians.load_model(os.path.join(self.model_path, "point_cloud", "iteration_" + str(self.loaded_iter)))
            pass
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, self.maxtime)


    def getTrainCameras(self, scale=1.0):
        return self.train_camera

    def getTestCameras(self, scale=1.0):
        return self.test_camera


    def getVideoCameras(self, scale=1.0):
        return self.video_camera