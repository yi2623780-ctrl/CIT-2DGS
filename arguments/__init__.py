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
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.use_neural_color = False # New: Switch for Neural Color MLP
        self.use_reflection_color = False # Use reflection vector as view dir for neural color
        self.use_fresnel_spec = False # Apply Schlick fresnel to neural residual
        self.use_appearance = False # New: Switch for Appearance Model
        self.use_appearance_affine = False # Apply per-camera affine/gamma post-color (usually worse on reflective objects)
        self.use_refinement = False # Deferred screen-space residual refinement
        self.use_neural_pde = False # Neural coefficient field for low-res screened diffusion supervision
        self.use_sg_env = False # Reflection-aware specular residual from a global spherical-Gaussian environment
        self.use_sg_roughness = False # Predict per-Gaussian roughness for SG-environment rendering
        self.use_material_sg = False # Static per-Gaussian material parameters with global SG environment
        self.view_independent_color = False # Canonical diffuse residual: neural color ignores view direction
        self.use_camera_exposure = False # Scalar per-camera radiometric gain to absorb auto-exposure drift
        self.sg_env_bases = 4 # Number of global SG lobes
        self.use_gated_residual = False # New method: confidence-gated neural residual
        self.use_reflection_aware = False # New method: split diffuse/specular residual for reflective surfaces
        self.phys_specular_mono = False # Physics-constrained reflection-aware mode: monochromatic specular branch
        self.use_dichromatic_reflection = False # Dichromatic decomposition: diffuse + nonnegative specular bases
        self.dichromatic_bases = 2 # Number of specular color bases (K)
        self.use_view_specular_head = False # Learn a small view-conditioned nonnegative specular residual
        self.view_specular_hidden_dim = 80 # Hidden width for the view-conditioned specular residual head
        self.view_specular_start_iter = 9000 # Delay view-specular residual learning until geometry/color stabilizes
        self.view_specular_lr = 0.0006 # Learning rate for the view-conditioned specular residual head
        self.view_specular_bias_init = -3.0 # Initial residual bias; larger values make the specular head less conservative
        self.view_specular_scale_init = -1.0 # Initial residual scale logit for the view-specular head
        self.view_specular_use_reflection = False # Feed reflection direction instead of raw view direction into the specular head
        self.view_specular_dual_direction = False # Feed both raw view direction and estimated reflection direction
        self.view_specular_reflection_mix = 1.0 # Blend raw view direction and reflection direction when reflection mode is enabled
        self.view_specular_fresnel_weight = 0.0 # Optional Fresnel-style gain for reflection-conditioned specular residuals
        self.view_specular_fresnel_power = 5.0 # Power used by the optional Fresnel-style gain
        self.mlp_hidden_dim = 96 # Hidden width for neural color / dichromatic color branches
        self.render_items = ['RGB', 'Alpha', 'Normal', 'Depth', 'Edge', 'Curvature']
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.depth_ratio = 0.0
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.lambda_dist = 0.0
        self.dist_pulse_interval = 0 # Enable distortion loss every N iters (0 disables pulse mode)
        self.dist_pulse_multiplier = 1.0 # Multiplier applied when pulse is active
        self.dist_pulse_start_iter = 3000 # Start iteration for distortion pulse window
        self.dist_pulse_end_iter = 18000 # End iteration for distortion pulse window
        self.lambda_normal = 0.05
        self.lambda_depth = 0.0
        self.lambda_normal_mono = 0.0
        self.opacity_cull = 0.05

        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        self.mono_until_iter = 15_000 # Stop monocular supervision after this iteration
        self.anneal_regularization = False # New: Anneal regularization weights
        self.dual_stage = False # New: Dual-stage optimization strategy
        self.strict_two_stage = False # Strict schedule: stop densification and switch objectives at refine_start_iter
        self.refine_start_iter = 18_000 # Stage-2 starts here in strict two-stage mode
        self.stage2_lambda_dssim = 0.45 # Stage-2 DSSIM weight when strict two-stage is enabled
        self.stage2_reset_opacity = True # Reset opacity at stage switch
        self.disable_stage2_reset_opacity = False # Keep learned opacity at stage switch to avoid a loss/time shock
        self.stage2_disable_geometry_loss = False # Keep weak geometry regularization by default for better generalization
        self.final_boost = False # New: Freeze MLP at the end to boost SH
        self.late_start = False # New: Freeze MLP at the beginning
        self.freeze_gaussians = False # New: Freeze Gaussians for refinement
        self.color_network_lr = 0.0001 # New: Learning rate for color network
        self.appearance_lr = 0.001 # Learning rate for camera appearance embeddings
        self.color_chunk_size = 32768 # Neural color forward chunk size (lower to reduce memory spikes)
        self.color_frustum_margin = 1.15 # Expand frustum selection for neural color branches to keep border contributors
        self.color_max_active_points = 0 # Cap neural color branch evaluation to top-opacity active points (0 disables)
        self.color_network_hidden_dim = 112 # Hidden width for ColorNetwork when use_neural_color is enabled
        self.refinement_lr = 0.0003 # Learning rate for deferred screen-space refinement
        self.refinement_start_iter = 18_000 # Enable screen-space refinement only after geometry is stable
        self.refinement_warmup_iters = 4000 # Ramp-in iterations for the refinement residual
        self.refinement_hidden_dim = 24 # Hidden width of the refinement CNN
        self.refinement_downsample = 4 # Predict residual at low resolution, then upsample
        self.refinement_max_residual = 0.10 # Bound on additive RGB correction magnitude
        self.pde_lr = 0.00015 # Learning rate for neural PDE coefficient network
        self.sg_env_lr = 0.002 # Learning rate for global SG environment parameters
        self.material_lr = 0.002 # Learning rate for per-Gaussian material parameters
        self.camera_exposure_lr = 0.001 # Learning rate for scalar camera exposure gains
        self.lambda_camera_exposure = 0.001 # Identity prior on camera exposure gains
        self.camera_exposure_start_iter = 0 # Delay camera exposure optimization until this iteration
        self.use_luminance_tail_adapter = False # Late screen-space luminance-only adapter for small photometric correction
        self.luminance_tail_start_iter = 26000 # Start iteration for luminance tail adapter
        self.luminance_tail_lr = 0.0003 # Learning rate for luminance tail adapter
        self.luminance_tail_max_gain = 0.08 # Maximum multiplicative luminance correction amplitude
        self.luminance_tail_hidden_dim = 16 # Hidden width for luminance tail adapter
        self.dichromatic_start_iter = 0 # Delay the entire dichromatic branch until late refinement
        self.dichromatic_specular_start_iter = 0 # Delay the explicit specular branch to reduce early-stage cost
        self.lambda_material_sparse = 0.0 # Sparsify SG specular coefficients
        self.lambda_material_smooth = 0.0 # Mild regularization on roughness/F0
        self.lambda_sg_roughness_reg = 0.0 # Mild prior on predicted SG roughness
        self.sg_roughness_target = 0.35 # Mid-roughness target for SG roughness prior
        self.lambda_pde = 0.04 # Base loss on PDE-smoothed diffuse field
        self.lambda_pde_grad = 0.02 # Gradient consistency on PDE diffuse field
        self.lambda_pde_prior = 0.01 # Keep learned conductance close to the physics heuristic
        self.pde_start_iter = 3000 # Start PDE supervision after coarse geometry emerges
        self.pde_interval = 4 # Evaluate PDE branch every N iterations
        self.pde_decay_start_iter = 0 # Linear decay start iteration for PDE supervision (0 disables decay)
        self.pde_stop_iter = 0 # Stop PDE supervision after this iteration (0 keeps it active to the end)
        self.pde_downsample = 4 # Low-res PDE grid downsample factor
        self.pde_hidden_dim = 16 # Hidden width of the PDE conductance network
        self.pde_steps = 6 # Unrolled screened-diffusion iterations
        self.pde_dt = 0.20 # Explicit step size for screened-diffusion updates
        self.pde_screen = 1.0 # Screened-Poisson anchoring weight
        self.pde_source_kernel = 5 # Blur kernel for the low-frequency anchor source
        self.pde_max_delta = 0.25 # Max learnable correction applied to heuristic conductance
        self.pde_spec_strength = 0.35 # Heuristic boost for low-saturation highlights
        self.pde_flat_strength = 0.35 # Heuristic diffusion in flat low-gradient regions
        self.reflection_lowfreq = False # Use lower PE frequencies for reflection-aware mode
        self.lambda_gate_sparsity = 0.0 # New method: sparsify residual gate
        self.lambda_residual_l2 = 0.0 # New method: regularize residual magnitude
        self.lambda_spec_chroma = 0.0 # Physics constraint: penalize residual specular chroma in reflection-aware mode
        self.lambda_spec_sparse = 0.0 # Dichromatic model: sparsify specular coefficients
        self.paper_clean_mode = False # Use simplified, stable supervision path for reproducible paper training
        self.use_reflective_loss = False # New lightweight method: reflective-region aware photometric loss
        self.lambda_reflective = 0.15 # Weight for reflective-region loss
        self.reflective_sat_thresh = 0.12 # Low saturation threshold (specular-like)
        self.reflective_luma_thresh = 0.55 # High luminance threshold (highlight-like)
        self.reflective_start_iter = 3000 # Start reflective loss after warmup
        self.use_piml_reflective = False # Physics-informed reflective constraints (tri-bias style)
        self.reflective_full_iter = 7000 # Ramp-up end for reflective physics constraints
        self.lambda_phys_sat = 0.06 # Saturation consistency in reflective regions
        self.lambda_phys_achro = 0.03 # Achromatic prior in Fresnel-dominant regions
        self.lambda_phys_luma = 0.06 # Luminance consistency in Fresnel-dominant regions
        self.reflective_loss_interval = 2 # Compute reflective/physics losses every N iterations
        self.reflective_downsample = 2 # Downsample factor for reflective/physics losses
        self.phys_detach_fresnel = True # Stop gradients through fresnel weight for speed/stability
        self.phys_enable_loss_thresh = 0.045 # Enable physics loss only after base photometric loss is below this value
        self.phys_enable_after_iter = 16000 # Do not enable physics loss before this iteration
        self.max_points_budget = 0 # Hard cap for Gaussian count (0 disables)
        self.point_budget_start_iter = 0 # Start enforcing point budget from this iteration
        self.max_new_points_per_densify = 0 # Cap newly added points per densify step (0 disables)
        self.max_new_points_start_iter = 0 # Start applying max_new_points_per_densify from this iteration
        self.use_amp = False # Mixed precision training for speed
        self.densify_stop_points = 0 # Stop densification once point count reaches this value (0 disables)
        self.late_color_only = False # Freeze geometry and optimize color only in late stage
        self.late_color_start_iter = 22000 # Iteration to start late color-only optimization
        self.late_color_network_lr = 0.0 # Override color network lr in late color-only stage (0 keeps current)
        self.hard_pixel_ratio = 0.0 # Ratio of highest-error pixels to upweight in late stage (0 disables)
        self.hard_pixel_boost = 0.0 # Extra weight for hard pixels
        self.hard_pixel_start_iter = 22000 # Start hard-pixel reweighting from this iteration
        self.use_confidence_focus = False # Mean-preserving late focus on hard-but-reliable pixels
        self.confidence_focus_beta = 0.0 # Blend strength for confidence focus reweighting
        self.confidence_focus_start_iter = 25001 # Start iteration for confidence focus
        self.confidence_focus_end_iter = 30000 # End iteration for confidence focus (<=0 disables)
        self.confidence_focus_ramp_end_iter = 0 # Linearly ramp confidence focus strength to full beta by this iteration (0 disables ramp)
        self.confidence_focus_interval = 4 # Evaluate confidence focus every N iterations
        self.confidence_focus_downsample = 8 # Downsample factor for confidence focus map
        self.confidence_focus_quantile = 0.85 # Residual quantile used to define hard pixels softly
        self.confidence_focus_temperature = 0.25 # Softness of the residual gate relative to the quantile threshold
        self.confidence_focus_residual_sigma = 0.02 # Residual scale used to estimate reliable diffuse regions
        self.confidence_focus_spec_strength = 0.35 # Suppress focus on likely specular highlights
        self.confidence_focus_conf_min = 0.10 # Minimum diffuse confidence in focus weighting
        self.confidence_focus_highlight_kernel = 9 # Highlight detector kernel for confidence focus
        self.confidence_focus_min_intensity = 0.05 # Ignore very dark pixels in confidence focus
        self.use_confidence_invariant_tail = False # Unified tail photometric model: reliable pixels use RGB, risky pixels use invariant chroma
        self.lambda_confidence_tail_photo = 0.015 # Reliable-pixel exposure-aligned robust RGB term
        self.lambda_confidence_tail_chroma = 0.006 # Risky-pixel chromaticity term
        self.lambda_confidence_tail_scale = 0.001 # Keep solved exposure scale close to identity
        self.confidence_tail_scale_grad = False # Backpropagate through solved exposure scale in confidence-invariant tail
        self.confidence_tail_start_iter = 25001 # Start confidence-invariant tail loss in late refinement
        self.confidence_tail_ramp_end_iter = 0 # Linearly ramp confidence-invariant loss to full strength by this iteration (0 disables ramp)
        self.confidence_tail_end_iter = 30000 # End iteration for confidence-invariant tail loss (<=0 disables)
        self.confidence_tail_interval = 6 # Evaluate confidence-invariant tail every N iterations
        self.confidence_tail_downsample = 8 # Downsample factor for confidence-invariant tail loss
        self.confidence_tail_residual_sigma = 0.03 # Residual scale used to infer photometric reliability
        self.confidence_tail_spec_strength = 0.35 # Reduce RGB trust in low-saturation highlights
        self.confidence_tail_cue_mode = "full" # residual | residual_saturation | residual_highlight | full
        self.confidence_tail_conf_min = 0.20 # Minimum RGB confidence to avoid over-delegating to chroma
        self.confidence_tail_highlight_kernel = 9 # Local highlight detector kernel for confidence estimation
        self.confidence_tail_min_intensity = 0.05 # Ignore very dark pixels in chromaticity branch
        self.confidence_tail_min_scale = 0.85 # Minimum solved exposure scale
        self.confidence_tail_max_scale = 1.18 # Maximum solved exposure scale
        self.confidence_tail_conf_quantile = 0.0 # Split reliable/risky pixels by confidence quantile (>0 enables harder gating)
        self.confidence_tail_reliable_power = 1.0 # Sharpen reliable-pixel weights after tail quantile gating
        self.confidence_tail_risky_power = 1.0 # Sharpen risky-pixel weights after tail quantile gating
        self.confidence_tail_use_luma_scale = False # Solve CIT exposure scale from luminance rather than RGB energy
        self.focus_center_boost = 0.0 # Center-prior boost for object-focused reconstruction (0 disables)
        self.focus_center_sigma = 0.30 # Relative sigma of center prior in normalized image coordinates
        self.focus_outer_weight = 1.0 # Peripheral base weight (1 keeps uniform; <1 suppresses background)
        self.focus_alpha_boost = 0.0 # Extra boost on gt alpha-mask foreground if available
        self.focus_start_iter = 0 # Start iteration for focus weighting
        self.focus_end_iter = 30_000 # End iteration for focus weighting
        self.use_auto_focus_mask = False # Auto focus mask from hard-error regions (or alpha if available)
        self.auto_focus_weight = 0.0 # Additional weight on auto-focus mask
        self.auto_focus_ratio = 0.18 # Top error ratio used to build auto-focus mask
        self.auto_focus_downsample = 4 # Downsample factor for auto-focus mask generation
        self.auto_focus_smooth_kernel = 11 # Smoothing kernel for auto-focus mask (odd integer)
        self.auto_focus_outer_weight = 1.0 # Base weight outside auto-focus mask (1 keeps uniform)
        self.auto_focus_center_bias = 0.0 # Bias hard-error selection towards center region
        self.auto_focus_center_sigma = 0.35 # Center bias sigma in normalized image coordinates
        self.auto_focus_start_iter = 4000 # Start iteration for auto-focus
        self.auto_focus_end_iter = 22_000 # End iteration for auto-focus
        self.auto_focus_prefer_alpha = True # Use gt alpha mask directly when available
        self.normalize_pix_weight = True # Normalize pixel weight map mean to 1 to keep loss scale stable
        # Directional Total Variation (DTV) for aligning image gradients with rendered normals
        self.use_dtv = False
        self.lambda_dtv = 0.0
        self.dtv_decay_iter = 20000
        self.dtv_use_alpha = False
        # Alpha-weighted photometric loss to emphasize opaque foreground
        self.use_alpha_weight = False
        self.alpha_weight_base = 0.3
        self.alpha_weight_gain = 0.7
        # Quadratic patch parameters (Monge patch) for each Gaussian
        self.use_quad = False
        self.quad_lr = 0.002
        self.lambda_quad_reg = 0.01
        self.quad_start_iter = 5000
        self.debug_snapshot_interval = 3000 # Write one debug training snapshot every N iterations (0 disables)
        self.debug_snapshot_file = "iter_debug_log.txt" # Debug snapshot filename under model_path
        self.empty_cache_interval = 0 # Call torch.cuda.empty_cache every N iterations (0 disables)
        self.progress_log_interval = 3000 # Refresh tqdm/loss display every N iterations
        self.use_mvpc = False # Multi-view photometric consistency via depth reprojection
        self.lambda_mvpc = 0.03 # Weight of MVPC photometric term
        self.mvpc_start_iter = 12000 # Enable MVPC only after this iteration
        self.mvpc_interval = 2 # Compute MVPC every N iterations
        self.mvpc_num_samples = 4096 # Number of source pixels sampled per MVPC step
        self.mvpc_neighbor_topk = 4 # Search nearest K cameras and sample from them
        self.mvpc_views_per_iter = 1 # Number of neighbor views used per iteration
        self.mvpc_min_depth = 1e-4 # Minimum valid depth for reprojection
        self.mvpc_use_depth_gate = True # Occlusion-aware gating by cross-view depth agreement
        self.mvpc_depth_abs_thresh = 0.02 # Absolute depth gate threshold (scene units)
        self.mvpc_depth_rel_thresh = 0.05 # Relative depth gate threshold
        self.lambda_mvpc_depth = 0.01 # Weight of depth reprojection consistency term
        self.lambda_mvpc_cycle = 0.01 # Weight of pixel-cycle consistency term
        self.use_igr_lite = False # Integrability-guided lightweight geometry regularization
        self.igr_start_iter = 7000 # Start IGR-Lite after early warm-up
        self.lambda_integrability = 0.01 # Weight for curl-free slope constraint from normals
        self.lambda_curvature_gate = 0.5 # Curvature gate strength for geometry losses
        self.igr_downsample = 4 # Compute IGR terms on low-res grid for stability and speed
        self.igr_slope_clamp = 5.0 # Clamp slope magnitude to avoid nz≈0 instability
        self.use_sobolev_photo = False # Sobolev H1 photometric consistency (single-view, lightweight)
        self.lambda_sobolev_grad = 0.05 # Weight for image-gradient consistency term
        self.sobolev_start_iter = 2000 # Start Sobolev loss after short warm-up
        self.sobolev_downsample = 2 # Downsample factor for Sobolev loss
        self.use_symmetry_loss = False # Mirror-consistency prior for approximately symmetric objects
        self.lambda_symmetry = 0.01 # Weight of the symmetry regularizer
        self.symmetry_start_iter = 4000 # Start symmetry loss after coarse geometry appears
        self.symmetry_end_iter = 24000 # Stop symmetry loss before final overfitting stage (<=0 disables)
        self.symmetry_interval = 12 # Compute symmetry loss every N iterations
        self.symmetry_axis = "auto" # auto/x/y/z
        self.symmetry_plane_offset = 0.0 # Additional offset applied to the estimated symmetry plane
        self.symmetry_query_samples = 768 # Number of mirrored Gaussians sampled per symmetry step
        self.symmetry_candidate_samples = 3072 # Candidate Gaussians on the opposite side for nearest matching
        self.symmetry_match_sigma = 0.05 # Relative matching radius w.r.t. scene extent
        self.symmetry_feature_weight = 0.5 # Weight on mirrored DC color mismatch
        self.symmetry_opacity_weight = 0.1 # Weight on mirrored opacity mismatch
        self.symmetry_scaling_weight = 0.1 # Weight on mirrored scale mismatch
        self.use_teacher_photo = False # Distill from teacher renders on training views only
        self.teacher_image_dir = "" # Directory of teacher images named by training camera image_name
        self.lambda_teacher = 0.0 # Weight of teacher distillation term
        self.teacher_start_iter = 2500 # Start teacher guidance after short warm-up
        self.teacher_end_iter = 18000 # Stop teacher guidance before late refinement (<=0 disables)
        self.teacher_interval = 2 # Compute teacher loss every N iterations
        self.teacher_advantage_margin = 0.002 # Minimum teacher advantage over current prediction before distilling
        self.teacher_conf_power = 1.0 # Sharpen/soften teacher advantage weights
        self.teacher_use_alpha_mask = True # Restrict teacher supervision to foreground when alpha exists
        self.teacher_charb_sigma = 0.01 # Charbonnier sigma for teacher loss
        self.teacher_charb_power = 0.5 # Charbonnier power for teacher loss
        self.teacher_dssim_weight = 0.0 # Optional DSSIM mixing for teacher loss

        # Robust photometric loss (Charbonnier) to downweight specular outliers
        self.use_robust_photo = False
        self.photo_charb_sigma = 0.01
        self.photo_charb_power = 0.5
        self.use_exposure_aligned_photo = False
        self.lambda_exposure_aligned = 0.03
        self.exposure_aligned_start_iter = 0
        self.exposure_aligned_end_iter = 18000
        self.exposure_aligned_interval = 2
        self.exposure_aligned_downsample = 4
        self.exposure_aligned_min_scale = 0.7
        self.exposure_aligned_max_scale = 1.4
        self.exposure_aligned_scale_grad = False
        self.exposure_aligned_conf_quantile = 0.0 # Use only top-confidence pixels for EA scale/loss (>0 enables quantile gating)
        self.exposure_aligned_conf_power = 1.0 # Sharpen reliable-pixel weights inside EA gating
        self.exposure_aligned_use_luma_scale = False # Solve EA exposure scale from luminance rather than RGB energy
        self.use_ngf_photo = False
        self.lambda_ngf = 0.05
        self.ngf_start_iter = 2000
        self.ngf_downsample = 4
        self.ngf_interval = 2
        self.ngf_epsilon = 0.05
        self.use_ordinal_consensus = False
        self.lambda_ordinal = 0.05
        self.ordinal_start_iter = 2000
        self.ordinal_end_iter = 0
        self.ordinal_interval = 2
        self.ordinal_downsample = 4
        self.ordinal_tau = 0.15
        self.ordinal_patch_radius = 1
        self.ordinal_residual_sigma = 0.10
        self.ordinal_spec_strength = 0.5
        self.ordinal_conf_min = 0.35
        self.ordinal_highlight_kernel = 9
        self.ordinal_conf_ema = 0.8
        self.use_retinex_consensus = False
        self.lambda_retinex_base = 0.08
        self.lambda_retinex_detail = 0.03
        self.retinex_start_iter = 2000
        self.retinex_interval = 2
        self.retinex_downsample = 4
        self.retinex_detail_kernel = 3
        self.retinex_tau = 0.20
        self.retinex_patch_radius = 1
        self.retinex_residual_sigma = 0.12
        self.retinex_spec_strength = 0.35
        self.retinex_conf_min = 0.45
        self.retinex_highlight_kernel = 9
        self.retinex_charb_sigma = 0.01
        self.retinex_charb_power = 0.5
        self.use_dichromatic_projection = False
        self.dichro_start_iter = 3000
        self.dichro_gray_scale = 0.25
        self.dichro_residual_sigma = 0.05
        self.dichro_highlight_kernel = 9
        self.dichro_strength = 1.0
        self.use_trimmed_photo = False
        self.trimmed_photo_start_ratio = 0.25
        self.trimmed_photo_end_ratio = 0.0
        self.trimmed_photo_start_iter = 0
        self.trimmed_photo_end_iter = 18000
        self.trimmed_photo_downsample = 8
        self.trimmed_photo_interval = 4
        self.use_em_specular_field = False
        self.em_specular_downsample = 16
        self.em_specular_start_iter = 4000
        self.em_specular_interval = 1
        self.em_specular_step = 0.2
        self.em_specular_max = 0.75
        self.lambda_em_specular_sparse = 0.002
        self.lambda_em_specular_smooth = 0.15
        self.lambda_em_specular_gray = 0.05
        self.em_specular_decay_start_iter = 18000
        self.em_specular_stop_iter = 26000
        self.use_specular_field = False
        self.specular_field_downsample = 16
        self.specular_field_start_iter = 4000
        self.specular_field_lr = 0.01
        self.lambda_specular_field_sparse = 0.001
        self.lambda_specular_field_tv = 0.01
        self.specular_field_init_bias = -7.0
        self.use_chromaticity_loss = False
        self.lambda_chromaticity = 0.02
        self.chromaticity_start_iter = 4000
        self.chromaticity_end_iter = 15000
        self.chromaticity_min_intensity = 0.05
        self.chromaticity_downsample = 4
        self.chromaticity_interval = 2
        self.use_color_ray_loss = False
        self.lambda_color_ray_orth = 0.018
        self.lambda_color_ray_parallel = 0.003
        self.color_ray_start_iter = 3000
        self.color_ray_end_iter = 15000
        self.color_ray_min_intensity = 0.05
        self.color_ray_downsample = 8
        self.color_ray_interval = 12
        self.color_ray_eps = 0.05
        self.use_log_chromaticity_loss = False
        self.lambda_log_chromaticity = 0.012
        self.lambda_log_chroma_grad = 0.006
        self.log_chroma_start_iter = 3000
        self.log_chroma_end_iter = 14000
        self.log_chroma_interval = 8
        self.log_chroma_downsample = 8
        self.log_chroma_eps = 0.01
        self.log_chroma_min_intensity = 0.05
        self.use_specular_suppression = False
        self.specular_start_iter = 4000
        self.specular_strength = 0.5
        self.specular_min_weight = 0.35
        self.specular_highlight_kernel = 9

        # Surface-manifold (local tangent) regularization
        self.use_manifold_loss = False
        self.lambda_manifold = 0.01
        self.manifold_knn = 12
        self.manifold_interval = 10
        self.manifold_max_points = 8000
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
