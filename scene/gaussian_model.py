import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import torch.nn.functional as F
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation

class RefinementNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Simple U-Net like structure or ResNet blocks
        # Input: RGB (3) + Depth (1) + Normal (3) = 7 channels
        # Output: RGB Residual (3)
        self.net = nn.Sequential(
            nn.Conv2d(7, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Tanh() # Residual range [-1, 1]
        )

    def forward(self, rgb, depth, normal):
        # rgb: [1, 3, H, W]
        # depth: [1, 1, H, W]
        # normal: [1, 3, H, W]
        x = torch.cat([rgb, depth, normal], dim=1)
        return self.net(x)

class LuminanceTailAdapter(nn.Module):
    def __init__(self, hidden_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(7, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, rgb, depth, normal):
        x = torch.cat([rgb, depth, normal], dim=1)
        return self.net(x)

class ColorNetwork(nn.Module):
    def __init__(self, in_dim=3, hidden_dim=112):
        super().__init__()
        # Positional Encoding for view direction AND position
        self.view_freqs = 6
        self.pos_freqs = 10
        # self.normal_freqs = 4 # REMOVED for Spatial Neural
        
        view_dim = 3 + 3 * 2 * self.view_freqs
        pos_dim = 3 + 3 * 2 * self.pos_freqs
        # normal_dim = 3 + 3 * 2 * self.normal_freqs # REMOVED
        
        self.net = nn.Sequential(
            nn.Linear(in_dim + view_dim + pos_dim, hidden_dim), # Removed normal_dim
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
            nn.Tanh()
        )
        
        # Initialize residual_scale in __init__ so it's properly registered as a parameter on the correct device
        self.residual_scale = nn.Parameter(torch.zeros(1))
    
    def positional_encoding(self, x, freqs, alpha):
        # alpha: 0 to freqs (controls bandwidth)
        res = [x]
        for i in range(freqs):
            # Windowed Positional Encoding (FreeNeRF style)
            # w = (1 - cos(pi * clamp(alpha - i, 0, 1))) / 2
            # Simplified: linear ramp
            w = torch.clamp(torch.tensor(alpha - i, device=x.device), 0.0, 1.0)
            
            res.append(w * torch.sin(2**i * x))
            res.append(w * torch.cos(2**i * x))
        return torch.cat(res, dim=-1)
    
    def forward(self, features, view_dirs, positions, iteration=0, max_iter=30000): # Removed normals arg
        # Anneal bandwidth from 0 to max_freqs
        # Start annealing at 0, finish at 80% of training
        progress = min(1.0, iteration / (max_iter * 0.8))
        alpha_view = progress * self.view_freqs
        alpha_pos = progress * self.pos_freqs
        # alpha_normal = progress * self.normal_freqs # REMOVED
        
        # Use AMP for MLP forward pass to save memory
        with torch.cuda.amp.autocast(enabled=True):
            view_encoded = self.positional_encoding(view_dirs, self.view_freqs, alpha_view)
            pos_encoded = self.positional_encoding(positions, self.pos_freqs, alpha_pos)
            # normal_encoded = self.positional_encoding(normals, self.normal_freqs, alpha_normal) # REMOVED
            
            x = torch.cat([features, view_encoded, pos_encoded], dim=-1) # Removed normal_encoded
             
            return self.net(x) * torch.tanh(self.residual_scale)


class DichromaticColorNetwork(nn.Module):
    def __init__(self, in_dim=3, hidden_dim=96, num_bases=2, specular_start_iter=0):
        super().__init__()
        self.view_freqs = 6
        self.pos_freqs = 8
        self.num_bases = num_bases
        self.specular_start_iter = int(specular_start_iter)

        view_dim = 3 + 3 * 2 * self.view_freqs
        pos_dim = 3 + 3 * 2 * self.pos_freqs

        self.diffuse_net = nn.Sequential(
            nn.Linear(in_dim + pos_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
            nn.Tanh(),
        )
        self.specular_net = nn.Sequential(
            nn.Linear(in_dim + view_dim + pos_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_bases),
        )

        self.diffuse_scale = nn.Parameter(torch.zeros(1))
        self.specular_bias = nn.Parameter(torch.full((num_bases,), -4.0))

    def positional_encoding(self, x, freqs, alpha):
        res = [x]
        for i in range(freqs):
            w = torch.clamp(torch.tensor(alpha - i, device=x.device), 0.0, 1.0)
            res.append(w * torch.sin(2 ** i * x))
            res.append(w * torch.cos(2 ** i * x))
        return torch.cat(res, dim=-1)

    def forward(self, features, view_dirs, positions, iteration=0, max_iter=30000):
        progress = min(1.0, iteration / (max_iter * 0.8))
        alpha_view = progress * self.view_freqs
        alpha_pos = progress * self.pos_freqs

        with torch.cuda.amp.autocast(enabled=True):
            pos_encoded = self.positional_encoding(positions, self.pos_freqs, alpha_pos)
            diffuse_in = torch.cat([features, pos_encoded], dim=-1)
            diffuse_residual = self.diffuse_net(diffuse_in) * torch.tanh(self.diffuse_scale)
            if int(iteration) < self.specular_start_iter:
                specular_coeff = torch.zeros(
                    (features.shape[0], self.num_bases),
                    device=features.device,
                    dtype=diffuse_residual.dtype,
                )
            else:
                view_encoded = self.positional_encoding(view_dirs, self.view_freqs, alpha_view)
                specular_in = torch.cat([features, view_encoded, pos_encoded], dim=-1)
                specular_coeff = F.softplus(self.specular_net(specular_in) + self.specular_bias)
            return diffuse_residual, specular_coeff

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(center, scaling, scaling_modifier, rotation):
            RS = build_scaling_rotation(torch.cat([scaling * scaling_modifier, torch.ones_like(scaling)], dim=-1), rotation).permute(0,2,1)
            trans = torch.zeros((center.shape[0], 4, 4), dtype=torch.float, device="cuda")
            trans[:,:3,:3] = RS
            trans[:, 3,:3] = center
            trans[:, 3, 3] = 1
            return trans
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree : int):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.geo_gradient_accum = torch.empty(0) # New: Accumulate geometry gradients
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.color_chunk_size = 0
        self.color_frustum_margin = 1.15
        self.color_max_active_points = 0
        self.use_appearance_affine = False
        self.phys_specular_mono = False
        self.appearance_embeddings = None # New: Appearance embeddings
        self.color_network = None # New: Neural Color MLP
        self.color_network_meta = None
        self.dichromatic_network = None
        self.dichromatic_meta = None
        self.dichromatic_base_logits = None
        self.dichromatic_start_iter = 0
        self.camera_exposure = None
        self.refinement_network = None # New: Screen-Space Refinement
        self.luminance_tail_adapter = None
        self.luminance_tail_start_iter = 0
        self.luminance_tail_max_gain = 0.08
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.geo_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self._build_aux_state(),
        )
    
    def restore(self, model_args, training_args):
        aux_state = None
        if len(model_args) >= 14:
            (self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            xyz_gradient_accum,
            geo_gradient_accum,
            denom,
            opt_dict,
            self.spatial_lr_scale,
            aux_state) = model_args
        elif len(model_args) == 13:
            (self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            xyz_gradient_accum,
            geo_gradient_accum,
            denom,
            opt_dict,
            self.spatial_lr_scale) = model_args
        else:
            (self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            xyz_gradient_accum,
            denom,
            opt_dict,
            self.spatial_lr_scale) = model_args
            geo_gradient_accum = torch.zeros_like(xyz_gradient_accum)
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.geo_gradient_accum = geo_gradient_accum
        self.denom = denom
        if aux_state is not None:
            self._load_aux_state(aux_state, for_training=True)
        try:
            self.optimizer.load_state_dict(opt_dict)
        except Exception as exc:
            print(f"[WARN] Optimizer state mismatch during checkpoint restore, using fresh optimizer state: {exc}")

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling) #.clamp(max=1)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_xyz, self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 2)
        rots = torch.rand((fused_point_cloud.shape[0], 4), device="cuda")

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def set_appearance(self, num_cameras):
        # Initialize appearance embeddings: Scale (3) + Shift (3) + Gamma (1) per camera
        # Initialize scale to 1.0, shift to 0.0, gamma to 1.0
        self.appearance_embeddings = nn.Parameter(torch.zeros(num_cameras, 7, device="cuda").requires_grad_(True))
        # Set first 3 channels (scale) to 1.0
        # Set last channel (gamma) to 1.0
        with torch.no_grad():
            self.appearance_embeddings[:, :3] = 1.0
            self.appearance_embeddings[:, 6] = 1.0

    def set_camera_exposure(self, num_cameras):
        self.camera_exposure = nn.Parameter(torch.zeros(num_cameras, 1, device="cuda").requires_grad_(True))

    def set_dichromatic_reflection(self, num_bases=2, hidden_dim=96, specular_start_iter=0, start_iter=0):
        self.dichromatic_network = DichromaticColorNetwork(
            in_dim=3,
            hidden_dim=hidden_dim,
            num_bases=num_bases,
            specular_start_iter=specular_start_iter,
        ).cuda()
        self.dichromatic_base_logits = nn.Parameter(torch.zeros(num_bases, 3, device="cuda").requires_grad_(True))
        self.dichromatic_start_iter = int(start_iter)
        self.dichromatic_meta = {
            "in_dim": 3,
            "hidden_dim": hidden_dim,
            "num_bases": num_bases,
            "start_iter": int(start_iter),
            "specular_start_iter": int(specular_start_iter),
        }

    def _build_aux_state(self):
        return {
            "appearance_embeddings": self.appearance_embeddings.detach().cpu() if self.appearance_embeddings is not None else None,
            "use_appearance_affine": bool(self.use_appearance_affine),
            "phys_specular_mono": bool(self.phys_specular_mono),
            "color_chunk_size": int(self.color_chunk_size),
            "color_frustum_margin": float(self.color_frustum_margin),
            "color_max_active_points": int(self.color_max_active_points),
            "color_network_state": self.color_network.state_dict() if self.color_network is not None else None,
            "color_network_meta": self.color_network_meta,
            "dichromatic_network_state": self.dichromatic_network.state_dict() if self.dichromatic_network is not None else None,
            "dichromatic_meta": self.dichromatic_meta,
            "dichromatic_base_logits": self.dichromatic_base_logits.detach().cpu() if self.dichromatic_base_logits is not None else None,
            "camera_exposure": self.camera_exposure.detach().cpu() if self.camera_exposure is not None else None,
            "refinement_network_state": self.refinement_network.state_dict() if self.refinement_network is not None else None,
            "luminance_tail_adapter_state": self.luminance_tail_adapter.state_dict() if self.luminance_tail_adapter is not None else None,
            "luminance_tail_start_iter": int(self.luminance_tail_start_iter),
            "luminance_tail_max_gain": float(self.luminance_tail_max_gain),
        }

    def _load_aux_state(self, aux_state, for_training=False):
        appearance = aux_state.get("appearance_embeddings", None)
        self.use_appearance_affine = bool(aux_state.get("use_appearance_affine", self.use_appearance_affine))
        self.phys_specular_mono = bool(aux_state.get("phys_specular_mono", self.phys_specular_mono))
        self.color_chunk_size = int(aux_state.get("color_chunk_size", self.color_chunk_size))
        self.color_frustum_margin = float(aux_state.get("color_frustum_margin", self.color_frustum_margin))
        self.color_max_active_points = int(aux_state.get("color_max_active_points", self.color_max_active_points))
        if appearance is not None:
            self.set_appearance(appearance.shape[0])
            with torch.no_grad():
                self.appearance_embeddings.copy_(appearance.to(device="cuda", dtype=torch.float32))

        color_state = aux_state.get("color_network_state", None)
        color_meta = aux_state.get("color_network_meta", None) or {"in_dim": 3, "hidden_dim": 112}
        if color_state is not None:
            in_dim = int(color_meta.get("in_dim", 3))
            hidden_dim = int(color_meta.get("hidden_dim", 112))
            if self.color_network is None:
                self.color_network = ColorNetwork(in_dim=in_dim, hidden_dim=hidden_dim).cuda()
            self.color_network_meta = {"in_dim": in_dim, "hidden_dim": hidden_dim}
            self.color_network.load_state_dict(color_state)
            if not for_training:
                self.color_network.eval()

        dichro_state = aux_state.get("dichromatic_network_state", None)
        dichro_meta = aux_state.get("dichromatic_meta", None)
        dichro_bases = aux_state.get("dichromatic_base_logits", None)
        if dichro_state is not None:
            num_bases = 2
            hidden_dim = 96
            start_iter = 0
            specular_start_iter = 0
            if dichro_meta is not None:
                num_bases = int(dichro_meta.get("num_bases", num_bases))
                hidden_dim = int(dichro_meta.get("hidden_dim", hidden_dim))
                start_iter = int(dichro_meta.get("start_iter", start_iter))
                specular_start_iter = int(dichro_meta.get("specular_start_iter", specular_start_iter))
            if self.dichromatic_network is None or self.dichromatic_base_logits is None:
                self.set_dichromatic_reflection(
                    num_bases=num_bases,
                    hidden_dim=hidden_dim,
                    start_iter=start_iter,
                    specular_start_iter=specular_start_iter,
                )
            self.dichromatic_meta = {
                "in_dim": 3,
                "hidden_dim": hidden_dim,
                "num_bases": num_bases,
                "start_iter": start_iter,
                "specular_start_iter": specular_start_iter,
            }
            self.dichromatic_start_iter = int(start_iter)
            self.dichromatic_network.load_state_dict(dichro_state)
            if dichro_bases is not None:
                with torch.no_grad():
                    self.dichromatic_base_logits.copy_(dichro_bases.to(device="cuda", dtype=torch.float32))
            if not for_training:
                self.dichromatic_network.eval()

        camera_exposure = aux_state.get("camera_exposure", None)
        if camera_exposure is not None:
            self.set_camera_exposure(camera_exposure.shape[0])
            with torch.no_grad():
                self.camera_exposure.copy_(camera_exposure.to(device="cuda", dtype=torch.float32))

        refinement_state = aux_state.get("refinement_network_state", None)
        if refinement_state is not None:
            if self.refinement_network is None:
                self.refinement_network = RefinementNetwork().cuda()
            self.refinement_network.load_state_dict(refinement_state)
            if not for_training:
                self.refinement_network.eval()

        self.luminance_tail_start_iter = int(aux_state.get("luminance_tail_start_iter", self.luminance_tail_start_iter))
        self.luminance_tail_max_gain = float(aux_state.get("luminance_tail_max_gain", self.luminance_tail_max_gain))
        luminance_adapter_state = aux_state.get("luminance_tail_adapter_state", None)
        if luminance_adapter_state is not None:
            if self.luminance_tail_adapter is None:
                self.luminance_tail_adapter = LuminanceTailAdapter().cuda()
            self.luminance_tail_adapter.load_state_dict(luminance_adapter_state)
            if not for_training:
                self.luminance_tail_adapter.eval()

    def save_auxiliary(self, path):
        mkdir_p(os.path.dirname(path))
        torch.save(self._build_aux_state(), path)

    def load_auxiliary(self, path, for_training=False):
        if not os.path.exists(path):
            return False
        aux_state = torch.load(path, map_location="cpu")
        self._load_aux_state(aux_state, for_training=for_training)
        return True

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.color_chunk_size = int(getattr(training_args, "color_chunk_size", self.color_chunk_size))
        self.color_frustum_margin = float(getattr(training_args, "color_frustum_margin", self.color_frustum_margin))
        self.color_max_active_points = int(getattr(training_args, "color_max_active_points", self.color_max_active_points))
        self.phys_specular_mono = bool(getattr(training_args, "phys_specular_mono", self.phys_specular_mono))
        self.luminance_tail_start_iter = int(getattr(training_args, "luminance_tail_start_iter", self.luminance_tail_start_iter))
        self.luminance_tail_max_gain = float(getattr(training_args, "luminance_tail_max_gain", self.luminance_tail_max_gain))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.geo_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda") # New
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]
        
        if self.appearance_embeddings is not None:
            l.append({'params': [self.appearance_embeddings], 'lr': 0.001, "name": "appearance"})

        # Initialize Neural Color Network if requested
        # We use features_dc as the feature vector input to MLP
        if bool(getattr(training_args, 'use_dichromatic_reflection', False)):
            if self.dichromatic_network is None or self.dichromatic_base_logits is None:
                hidden_dim = int(getattr(training_args, "mlp_hidden_dim", 96))
                self.set_dichromatic_reflection(
                    num_bases=int(getattr(training_args, "dichromatic_bases", 2)),
                    hidden_dim=max(64, hidden_dim),
                    start_iter=int(getattr(training_args, "dichromatic_start_iter", 0)),
                    specular_start_iter=int(getattr(training_args, "dichromatic_specular_start_iter", 0)),
                )
            l.append({'params': self.dichromatic_network.parameters(), 'lr': 0.001, "name": "dichromatic_network"})
            l.append({'params': [self.dichromatic_base_logits], 'lr': training_args.feature_lr, "name": "dichromatic_bases"})
        elif hasattr(training_args, 'use_neural_color') and training_args.use_neural_color:
            hidden_dim = int(getattr(training_args, "color_network_hidden_dim", 112))
            self.color_network = ColorNetwork(in_dim=3, hidden_dim=hidden_dim).cuda()
            self.color_network_meta = {"in_dim": 3, "hidden_dim": hidden_dim}
            l.append({'params': self.color_network.parameters(), 'lr': 0.001, "name": "color_network"})

        if self.camera_exposure is not None:
            l.append({'params': [self.camera_exposure], 'lr': float(getattr(training_args, "camera_exposure_lr", 0.001)), "name": "camera_exposure"})
             
        # Initialize Refinement Network
        if hasattr(training_args, 'use_refinement') and training_args.use_refinement:
            self.refinement_network = RefinementNetwork().cuda()
            l.append({'params': self.refinement_network.parameters(), 'lr': 0.0005, "name": "refinement"})

        if hasattr(training_args, 'use_luminance_tail_adapter') and training_args.use_luminance_tail_adapter:
            hidden_dim = int(getattr(training_args, "luminance_tail_hidden_dim", 16))
            self.luminance_tail_adapter = LuminanceTailAdapter(hidden_dim=hidden_dim).cuda()
            l.append({'params': self.luminance_tail_adapter.parameters(), 'lr': float(getattr(training_args, "luminance_tail_lr", 0.0003)), "name": "luminance_tail_adapter"})

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in ["appearance", "color_network", "dichromatic_network", "dichromatic_bases", "camera_exposure", "refinement", "luminance_tail_adapter"]:
                continue
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.geo_gradient_accum = self.geo_gradient_accum[valid_points_mask] # New

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in ["appearance", "color_network", "dichromatic_network", "dichromatic_bases", "camera_exposure", "refinement", "luminance_tail_adapter"]:
                continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.geo_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda") # New
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2, max_new_points=0):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)
        selected_indices = torch.where(selected_pts_mask)[0]
        if max_new_points is not None and max_new_points > 0 and selected_indices.numel() > 0:
            max_selected = max(1, int(max_new_points // max(1, N)))
            if selected_indices.numel() > max_selected:
                selected_grads = padded_grad[selected_indices]
                keep_local = torch.topk(selected_grads, k=max_selected, largest=True).indices
                keep_indices = selected_indices[keep_local]
                selected_pts_mask = torch.zeros_like(selected_pts_mask)
                selected_pts_mask[keep_indices] = True

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        stds = torch.cat([stds, 0 * torch.ones_like(stds[:,:1])], dim=-1)
        means = torch.zeros_like(stds)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent, max_new_points=0):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        selected_indices = torch.where(selected_pts_mask)[0]
        if max_new_points is not None and max_new_points > 0 and selected_indices.numel() > 0:
            if selected_indices.numel() > max_new_points:
                selected_grads = torch.norm(grads[selected_indices], dim=-1)
                keep_local = torch.topk(selected_grads, k=max_new_points, largest=True).indices
                keep_indices = selected_indices[keep_local]
                selected_pts_mask = torch.zeros_like(selected_pts_mask)
                selected_pts_mask[keep_indices] = True
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation)

    def prune_to_point_budget(self, max_points):
        if max_points is None or max_points <= 0:
            return
        cur_points = self.get_xyz.shape[0]
        if cur_points <= max_points:
            return

        remove_count = cur_points - max_points
        opacity = self.get_opacity.squeeze(-1)
        remove_idx = torch.topk(opacity, k=remove_count, largest=False).indices
        prune_mask = torch.zeros(cur_points, dtype=torch.bool, device=opacity.device)
        prune_mask[remove_idx] = True
        self.prune_points(prune_mask)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, max_points_budget=0, max_new_points_per_densify=0):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        
        # New: Incorporate geometry gradients
        geo_grads = self.geo_gradient_accum / self.denom
        geo_grads[geo_grads.isnan()] = 0.0
        
        # Combine gradients: use the maximum of RGB and Geometry gradients
        # This ensures that points are densified if EITHER texture OR geometry is under-fitted
        combined_grads = torch.max(grads, geo_grads)

        self.densify_and_clone(combined_grads, max_grad, extent, max_new_points=max_new_points_per_densify)
        self.densify_and_split(combined_grads, max_grad, extent, max_new_points=max_new_points_per_densify)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
            
        # New: Geometry-Guided Pruning
        # Prune points that have high geometry gradients (high error) AND low opacity (likely floaters)
        # geo_grads is already computed above
        if self.geo_gradient_accum.shape[0] > 0:
             geo_grads = self.geo_gradient_accum / self.denom
             geo_grads[geo_grads.isnan()] = 0.0
             # Threshold: Top 10% of geometry errors? Or absolute threshold?
             # Let's use a heuristic: if geo_grad is high (> 2 * threshold) and opacity is low (< 0.3)
             geo_error_mask = (torch.norm(geo_grads, dim=-1) > max_grad * 2.0)
             low_opacity_mask = (self.get_opacity < 0.3).squeeze()
             geo_prune_mask = torch.logical_and(geo_error_mask, low_opacity_mask)
             prune_mask = torch.logical_or(prune_mask, geo_prune_mask)

        self.prune_points(prune_mask)
        self.prune_to_point_budget(max_points_budget)

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter, geo_grad=None):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter], dim=-1, keepdim=True)
        
        if geo_grad is not None:
             self.geo_gradient_accum[update_filter] += torch.norm(geo_grad[update_filter], dim=-1, keepdim=True)
             
        self.denom[update_filter] += 1
