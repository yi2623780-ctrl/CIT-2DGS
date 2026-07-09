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

from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

WARNED = False

def loadCam(args, id, cam_info, resolution_scale):
    orig_w, orig_h = cam_info.image.size

    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    if len(cam_info.image.split()) > 3:
        import torch
        resized_image_rgb = torch.cat([PILtoTorch(im, resolution) for im in cam_info.image.split()[:3]], dim=0)
        loaded_mask = PILtoTorch(cam_info.image.split()[3], resolution)
        gt_image = resized_image_rgb
    else:
        import torch
        resized_image_rgb = PILtoTorch(cam_info.image, resolution)
        loaded_mask = None
        gt_image = resized_image_rgb

    loaded_depth = None
    if cam_info.depth_path != "":
        try:
            from PIL import Image
            depth_image = Image.open(cam_info.depth_path)
            # Assuming depth is single channel, if not, take first channel or convert to L
            if depth_image.mode != 'L' and depth_image.mode != 'I;16':
                 depth_image = depth_image.convert('L')
            
            # Resize depth to match image resolution
            resized_depth_pil = depth_image.resize(resolution)
            # Convert to tensor and normalize if needed.
            # Usually depth maps are stored as uint16 (mm) or float.
            # Here we assume standard image reading which gives 0-255 for 8bit or raw values.
            # We'll convert to numpy then torch.
            depth_np = np.array(resized_depth_pil)
            
            # If it's 16-bit integer, it might be millimeters.
            # If it's 8-bit, it's likely quantized.
            # Without specific info on depth format, we'll just load it as float tensor.
            # Common practice: if uint16, divide by 1000 to get meters.
            if depth_np.dtype == np.uint16:
                 depth_np = depth_np.astype(np.float32) / 1000.0
            elif depth_np.dtype == np.uint8:
                 depth_np = depth_np.astype(np.float32) / 255.0 # Normalized 0-1
            else:
                 depth_np = depth_np.astype(np.float32)

            loaded_depth = torch.from_numpy(depth_np).unsqueeze(0) # (1, H, W)
        except Exception as e:
            print(f"Failed to load depth map from {cam_info.depth_path}: {e}")
            loaded_depth = None

    loaded_normal = None
    if cam_info.normal_path != "":
        try:
            from PIL import Image
            normal_image = Image.open(cam_info.normal_path)
            
            # Resize normal to match image resolution
            resized_normal_pil = normal_image.resize(resolution)
            normal_np = np.array(resized_normal_pil)
            
            # Normalize to [-1, 1]
            # Assuming normal map is stored as 8-bit RGB where [0, 255] maps to [-1, 1]
            normal_np = normal_np.astype(np.float32) / 255.0
            normal_np = normal_np * 2.0 - 1.0
            
            loaded_normal = torch.from_numpy(normal_np).permute(2, 0, 1) # (3, H, W)
        except Exception as e:
            print(f"Failed to load normal map from {cam_info.normal_path}: {e}")
            loaded_normal = None

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device, depth=loaded_depth, normal=loaded_normal)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale))

    return camera_list

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry