import torch
from pytorch3d.io import load_objs_as_meshes
from pytorch3d.renderer import (
    look_at_view_transform, FoVPerspectiveCameras,
    RasterizationSettings, MeshRenderer,
    MeshRasterizer, SoftPhongShader
)
import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- 1) Load your OBJ mesh ---
mesh_path = "./data/cow/cow.obj"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mesh = load_objs_as_meshes([mesh_path], device=device)

# --- 2) Set up a simple renderer ---
R, T = look_at_view_transform(dist=2.5, elev=20, azim=30)
cameras = FoVPerspectiveCameras(device=device, R=R, T=T)

raster_settings = RasterizationSettings(image_size=512, blur_radius=0.0)
renderer = MeshRenderer(
    rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
    shader=SoftPhongShader(device=device, cameras=cameras),
)

# Render an RGB image
images = renderer(mesh)
rgb = images[0, ..., :3].cpu().numpy()
rgb = (rgb * 255).astype(np.uint8)

# Show
plt.imshow(rgb)
plt.title("Rendered Mesh")
plt.axis('off')
plt.show()

# --- 3) Run a monocular depth model (MiDaS) ---
import torch
import torchvision.transforms as T

# Load MiDaS from torch.hub
midas = torch.hub.load("intel-isl/MiDaS", "DPT_Large").to(device).eval()  # highest accuracy :contentReference[oaicite:3]{index=3}
transform = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform

# Prepare image for MiDaS
input_batch = transform(rgb).to(device)

with torch.no_grad():
    depth_output = midas(input_batch)
    depth = torch.nn.functional.interpolate(
        depth_output.unsqueeze(1),
        size=rgb.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()

# Normalize for display
depth_vis = (depth - depth.min()) / (depth.max() - depth.min())

plt.imshow(depth_vis, cmap="viridis")
plt.title("Predicted Depth Map")
plt.axis("off")
plt.show()
