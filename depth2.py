import torch
import numpy as np
import matplotlib.pyplot as plt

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
from utils import depth_to_mesh, mesh_depth


# -------------------------
# Configuration
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mesh_path = "data/cow/cow.obj"
image_size = 512

# -------------------------
# Load mesh
# -------------------------
mesh = load_objs_as_meshes([mesh_path], device=device)

# -------------------------
# Camera setup
# -------------------------
R, T = look_at_view_transform(
    dist=2.5,
    elev=20,
    azim=30
)
cameras = FoVPerspectiveCameras(device=device, R=R, T=T)

# -------------------------
# Rasterizer (NO SHADER)
# -------------------------
raster_settings = RasterizationSettings(
    image_size=image_size,
    blur_radius=0.0,
    faces_per_pixel=1,
)

rasterizer = MeshRasterizer(
    cameras=cameras,
    raster_settings=raster_settings,
)

depth, depth_norm = mesh_depth(mesh, rasterizer)

# -------------------------
# Show depth map
# -------------------------
plt.imshow(depth_norm, cmap="inferno")
plt.colorbar(label="Normalized depth")
plt.title("Rendered Depth Map (Z-buffer)")
plt.axis("off")
plt.show()

################################################


mymesh = depth_to_mesh(depth, cameras)

raster_settings = RasterizationSettings(
    image_size=512,
    faces_per_pixel=1,
)

renderer = MeshRenderer(
    rasterizer=MeshRasterizer(
        cameras=cameras,
        raster_settings=raster_settings,
    ),
    shader=SoftPhongShader(
        device=device,
        cameras=cameras,
    ),
)

rgb = renderer(mesh)[0, ..., :3]      # (H, W, 3)
rgb_np = (rgb.cpu().numpy() * 255).astype(np.uint8)

plt.imshow(rgb_np)
plt.axis("off")
plt.show()


#image = renderer(mymesh)
#plt.imshow(image[0, ..., :3].cpu())
#plt.axis("off")
#plt.show()
