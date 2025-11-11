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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self.dataset_type = ""
        self.num_times = 300
        self._images = "images"
        self._resolution = -1
        self._white_background = True
        self.data_device = "cuda"
        self.eval = True
        self.vr = False
        self.render_process = False
        self.add_points = False
        self.extension = ".png"
        self.llffhold = 8

        # hac
        self.use_feat_bank = False
        self.feat_dim = 32
        self.n_offsets = 10
        self.voxel_size = 0.001 # if voxel_size<=0, using 1nn dist
        self.update_depth = 3
        self.update_init_factor = 16
        self.update_hierachy_factor = 4

        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class ModelHiddenParams(ParamGroup):
    def __init__(self, parser):
        self.net_width = 64 # width of deformation MLP, larger will increase the rendering quality and decrase the training/rendering speed.
        self.timebase_pe = 4 # useless
        self.defor_depth = 1 # depth of deformation MLP, larger will increase the rendering quality and decrase the training/rendering speed.
        self.posebase_pe = 10 # useless
        self.scale_rotation_pe = 2 # useless
        self.opacity_pe = 2 # useless
        self.timenet_width = 64 # useless
        self.timenet_output = 32 # useless
        self.bounds = 1.6 
        self.plane_tv_weight = 0.0001 # TV loss of spatial grid
        self.time_smoothness_weight = 0.01 # TV loss of temporal grid
        self.l1_time_planes = 0.0001  # TV loss of temporal grid
        self.kplanes_config = {
                             'grid_dimensions': 2,
                             'input_coordinate_dim': 4,
                             'output_coordinate_dim': 32,
                             'resolution': [64, 64, 64, 25]  # [64,64,64]: resolution of spatial grid. 25: resolution of temporal grid, better to be half length of dynamic frames
                            }
        self.multires = [1, 2, 4, 8] # multi resolution of voxel grid
        self.no_dx=False # cancel the deformation of Gaussians' position
        self.no_grid=False # cancel the spatial-temporal hexplane.
        self.no_ds=False # cancel the deformation of Gaussians' scaling
        self.no_dr=False # cancel the deformation of Gaussians' rotations
        self.no_do=True # cancel the deformation of Gaussians' opacity
        self.no_dshs=True # cancel the deformation of SH colors.
        self.empty_voxel=False # useless
        self.grid_pe=0 # useless, I was trying to add positional encoding to hexplane's features
        self.static_mlp=False # useless
        self.apply_rotation=False # useless

        # --- splatfields
        self.use_isotropic = False
        self.contract_pts = False
        self.rgb_w = 128
        self.deform_weight = 1.0
        self.D = 8
        self.W = 256
        self.input_ch = 3
        self.multires = 10
        self.num_basis = 4
        self.encoder_type = ''
        self.encoder_args = {}
        self.flow_model = 'offset'
        self.layer_strategy = 'none'
        self.log2_hashmap_size = 20
        self.n_levels = 16
        self.contract_ngp = False
        self.color_model = 'linear' # mlp, hexplane, 'sh'
        self.opacity_model = 'nerf' # nerf or volsdf
        self.opacity_ones = False
        self.opt_pts = False
        self.opt_pts_per_frame = False
        self.encoder_query_scale = 1.0
        self.use_mlp_encoder = False
        self.cat_points = False
        self.dont_cat_time = False
        self.skips = [4]

        # resfields arguments
        self.composition_rank = 10
        self.compression = 'vm'
        # self.mode = 'lookup'
        self.resfield_layers = []

        # version 2 arguments
        self.geo_model_disable_pts = False
        self.use_view_dep_rgb = False
        # --- splatfields

        # --- self-organizing-gaussian

        self.normalize = False
        self.activated = False
        self.kernel_size = 5
        self.sigma = 3.0
        self.neighbor_loss_weight = {
            'xyz': 0.0,
            'features_dc': 0.0,
            'opacity': 1.0,
            'scaling': 1.0,
            'rotation': 10.0
        }

        self.sorting_enabled = True
        self.sorting_normalize = True
        self.sorting_activated = True
        self.sorting_shuffle = True
        self.improvement_break = 0.0001
        self.sorting_weights = {
            'xyz': 1.0,
            'features_dc': 1.0,
            'opacity': 0.0,
            'scaling': 1.0,
            'rotation': 0.0
        }
        # --- self-organizing-gaussian

        super().__init__(parser, "ModelHiddenParams")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.dataloader=False
        self.zerostamp_init=False
        self.custom_sampler=None

        self.iterations = 30_000
        self.coarse_iterations = 3000
        self.refine_iterations = 12000

        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000

        self.offset_lr_init = 0.001
        self.offset_lr_final = 0.00001
        self.offset_lr_delay_mult = 0.01
        self.offset_lr_max_steps = 30_000

        self.mlp_deform_lr_init = 0.005  # 0.005  0.01
        self.mlp_deform_lr_final = 0.00005  # 0.00005 0.0001
        self.mlp_deform_lr_delay_mult = 0.01
        self.mlp_deform_lr_max_steps = 30_000

        self.mlp_cov_lr_init = 0.004
        self.mlp_cov_lr_final = 0.004
        self.mlp_cov_lr_delay_mult = 0.01
        self.mlp_cov_lr_max_steps = 30_000

        self.mlp_opacity_lr_init = 0.002
        self.mlp_opacity_lr_final = 0.00002
        self.mlp_opacity_lr_delay_mult = 0.01
        self.mlp_opacity_lr_max_steps = 30_000

        self.mlp_color_lr_init = 0.008
        self.mlp_color_lr_final = 0.00005
        self.mlp_color_lr_delay_mult = 0.01
        self.mlp_color_lr_max_steps = 30_000

        self.encoding_xyz_lr_init = 0.002  # 0.005  0.002
        self.encoding_xyz_lr_final = 0.00001  # 0.00001
        self.encoding_xyz_lr_delay_mult = 0.01
        self.encoding_xyz_lr_max_steps = 30_000

        self.deformation_lr_init = 0.00016
        self.deformation_lr_final = 0.000016
        self.deformation_lr_delay_mult = 0.01

        self.grid_lr_init = 0.0016
        self.grid_lr_final = 0.00016

        # --- hac ---
        self.mask_lr_init = 0.01
        self.mask_lr_final = 0.0001
        self.mask_lr_delay_mult = 0.01
        self.mask_lr_max_steps = 30_000

        self.mlp_grid_lr_init = 0.005
        self.mlp_grid_lr_final = 0.00001
        self.mlp_grid_lr_delay_mult = 0.01
        self.mlp_grid_lr_max_steps = 30_000

        self.temporal_feature_lr_init = 0.0025
        self.temporal_feature_lr_final = 0.000025
        self.temporal_feature_lr_delay_mult = 0.01
        self.temporal_feature_lr_steps = 30_000

        self.start_stat = 1000

        self.mlp_featurebank_lr_init = 0.01
        self.mlp_featurebank_lr_final = 0.00001
        self.mlp_featurebank_lr_delay_mult = 0.01
        self.mlp_featurebank_lr_max_steps = 30_000
        # --- hac ---

        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0
        self.lambda_lpips = 0
        self.weight_constraint_init= 1
        self.weight_constraint_after = 0.2
        self.weight_decay_iteration = 5000
        self.opacity_reset_interval = 3000
        self.densification_interval = 100
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold_coarse = 0.0002
        self.densify_grad_threshold_fine_init = 0.0002
        self.densify_grad_threshold_after = 0.0002
        self.pruning_from_iter = 500
        self.pruning_interval = 100
        self.opacity_threshold_coarse = 0.005
        self.opacity_threshold_fine_init = 0.005
        self.opacity_threshold_fine_after = 0.005
        self.batch_size = 1
        self.add_point = False

        # 3dgs-mcmc
        self.noise_lr = 5e5
        # regularization
        self.transformer_reg = 0.1
        self.neighbor_reg = 1.0
        self.temporal_reg = 1.0
        self.temporal_reg2 = 1.5
        self.opacity_reg = 0.01
        self.scaling_reg = 0.01
        self.erank_reg = 0.01
        self.num_gaussian = 125000
        self.num_gaussian2 = 150000
        # loss
        self.stage = [2000, 5000, 6000, 9000]
        self.s_ssim = 0.15
        self.d_ssim = 0.06
        self.d_ssim2 = 0.2
        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
