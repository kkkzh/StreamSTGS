ModelParams = dict(
    dataset_type='meeting'
)

OptimizationParams = dict(
    dataloader=True,
    iterations=30000,
    refine_iterations=7000,
    batch_size=2,
    coarse_iterations=1200,
    densify_until_iter=25000,
    opacity_reset_interval=3000,
    opacity_threshold_coarse=0.05,
    opacity_threshold_fine_init=0.005,
    opacity_threshold_fine_after=0.005,
    transformer_reg=0.2,
    neighbor_reg=1.0,
    temporal_reg=1.0,
    temporal_reg2=1.0,
    opacity_reg=0.01,
    scaling_reg=0.01,
    erank_reg=0.01,
    noise_lr=5e5,
    stage=[1000, 3000, 4000, 5000],
    s_ssim=0.05,
    d_ssim=0.05,
    d_ssim2=-0.05,
)