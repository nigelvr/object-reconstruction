import os
import sys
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
num_views = 20
R, T, cameras, default_camera, lights = init_scene(device, num_views=num_views, light_position=[0,0,-3])

# get image
img = np.loadim