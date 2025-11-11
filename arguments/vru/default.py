ModelParams = dict(
    dataset_type='vru'
)

OptimizationParams = dict(
    dataloader=True,
    iterations=30000,
    batch_size=2,
    coarse_iterations=5000,
    refine_iterations = 18000,
    densify_until_iter=25000,
    opacity_threshold_coarse=0.05,
    encoding_xyz_lr_init = 0.02,
    encoding_xyz_lr_final = 0.002,
    mlp_deform_lr_init=0.01,
    mlp_deform_lr_final=0.0001,
    transformer_reg=0.2,
    neighbor_reg=1.0,
    temporal_reg=1.0,
    temporal_reg2=1.0,
    opacity_reg=0.01,
    stage=[0, 1000, 4000, 10000],
    s_ssim=0.15,
    d_ssim=0.1,
    d_ssim2=0.15,
    num_gaussian=220000,
    num_gaussian2=300000
)