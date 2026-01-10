import os
import torch
import numpy as np
import matplotlib.pyplot as plt

import torchvision.transforms as T

from pytorch3d.io import load_objs_as_meshes
from pytorch3d.renderer import (
    FoVPerspectiveCameras,
    RasterizationSettings,
    MeshRasterizer,
    look_at_view_transform,
)
from pytorch3d.structures import Meshes
from pytorch3d.renderer import TexturesVertex

from pytorch3d.renderer import (
    MeshRenderer, MeshRasterizer,
    SoftPhongShader, RasterizationSettings
)
from pytorch3d.renderer import CamerasBase
from utils import depth_to_mesh, mesh_depth, initial_mesh, get_textured_renderer, load_and_normalize_mesh, init_scene


# config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mesh_path = "data/cow/cow.obj"
image_size = 512

# load mesh, set up cameras
mesh = load_and_normalize_mesh(os.path.join("./data", "cow/cow.obj"), device)
num_views = 20
R, T, cameras, default_camera, lights = init_scene(device, num_views=num_views, light_position=[0,0,-3])

print('loaded init')

# set up renderer
renderer = get_textured_renderer(device, default_camera, lights)

rgb = renderer(mesh)[0, ..., :3]      # (H, W, 3)
rgb_np = (rgb.cpu().numpy() * 255).astype(np.uint8)

plt.imshow(rgb_np)
plt.axis("off")
plt.show()




pred_mesh = initial_mesh(rgb_np, default_camera)

image = renderer(pred_mesh)
plt.imshow(image[0, ..., :3].cpu())
plt.axis("off")
plt.show()

