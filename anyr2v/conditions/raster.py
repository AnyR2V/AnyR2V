"""Project appearance and optical depth with a shared z-buffer, and rasterize category cuboids."""

import cv2
import numpy as np
import torch
from .rig import WIDTH as W, HEIGHT as H

LABEL_COLORS = {
    "Car": [255, 0, 0],
    "Suv": [255, 69, 0],
    "Non_motor_rider": [255, 215, 0],
    "Bollards": [128, 128, 128],
    "Pedestrian": [0, 255, 0],
    "Crash_bucket": [192, 192, 192],
    "Tricycle": [135, 206, 250],
    "Truck": [255, 140, 0],
    "Motorcycle": [255, 0, 255],
    "Bus": [0, 0, 255],
    "Motor_rider": [255, 105, 180],
    "Pedestrian_else": [144, 238, 144],
    "Bicycle": [0, 255, 255],
    "Vehicle_else": [160, 82, 45],
    "Vehicle_door": [255, 192, 203],
    "Other_rider": [221, 160, 221],
    "Huge_vehicle": [139, 0, 0],
    "Unknown": [128, 128, 128],
    "Animal_small": [255, 228, 196],
    "Cone": [255, 255, 0],
    "unknown": [255, 0, 128],
}


def get_3d_bbox_corners(center, size, yaw):

    x, y, z = center
    l, w, h = size

    corners = np.array(
        [
            [-l / 2, -w / 2, -h / 2],
            [l / 2, -w / 2, -h / 2],
            [l / 2, w / 2, -h / 2],
            [-l / 2, w / 2, -h / 2],
            [-l / 2, -w / 2, h / 2],
            [l / 2, -w / 2, h / 2],
            [l / 2, w / 2, h / 2],
            [-l / 2, w / 2, h / 2],
        ]
    )

    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    R = np.array([[cos_yaw, -sin_yaw, 0], [sin_yaw, cos_yaw, 0], [0, 0, 1]])

    corners_rotated = (R @ corners.T).T + center
    return corners_rotated


BBOX_3D_FACES = {
    "bottom": [0, 3, 2, 1],
    "top": [4, 5, 6, 7],
    "front": [0, 1, 5, 4],
    "back": [2, 3, 7, 6],
    "left": [0, 4, 7, 3],
    "right": [1, 2, 6, 5],
}

FACE_BRIGHTNESS = {
    "top": 1.0,
    "front": 0.7,
    "back": 0.5,
    "left": 0.6,
    "right": 0.6,
    "bottom": 0.3,
}


def adjust_color_brightness(color, brightness):

    return tuple(int(c * brightness) for c in color)


def raster(pc, rgb, K, device, radius=1):
    """Deterministic winner index; missing-colour foreground still occludes."""
    finite = np.isfinite(pc).all(1) & (pc[:, 2] > 0.5)
    pc = np.asarray(pc[finite], np.float64)
    rgb = rgb[finite]
    uv = pc @ K.T
    u = np.rint(uv[:, 0] / uv[:, 2]).astype(np.int64)
    v = np.rint(uv[:, 1] / uv[:, 2]).astype(np.int64)
    keep = (u >= -radius) & (u < W + radius) & (v >= -radius) & (v < H + radius)
    u = torch.as_tensor(u[keep], device=device)
    v = torch.as_tensor(v[keep], device=device)
    z = torch.as_tensor(pc[keep, 2].astype(np.float32), device=device)
    rgb = rgb[keep]
    ids = torch.arange(len(z), device=device, dtype=torch.int64)
    depth = torch.full((H * W,), float("inf"), device=device)
    best = torch.full((H * W,), len(z), device=device, dtype=torch.int64)
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            x, y = u + dx, v + dy
            m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            idx = y[m] * W + x[m]
            depth.scatter_reduce_(0, idx, z[m], reduce="amin", include_self=True)
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            x, y = u + dx, v + dy
            m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            idx = y[m] * W + x[m]
            eligible = z[m] == depth[idx]
            best.scatter_reduce_(0, idx[eligible], ids[m][eligible], reduce="amin", include_self=True)
    zmap = depth.cpu().numpy()
    winner = best.cpu().numpy()
    valid = np.isfinite(zmap)
    app = np.zeros((H * W, 3), np.uint8)
    colour_valid = np.zeros(H * W, bool)
    idx = winner[valid]
    colour_valid[valid] = np.isfinite(rgb[idx]).all(1)
    app[valid] = (np.clip(np.nan_to_num(rgb[idx]), 0, 1)[:, ::-1] * 255).astype(np.uint8)
    zmap[~valid] = 0
    return app.reshape(H, W, 3), zmap.reshape(H, W), colour_valid.reshape(H, W)


def depth_condition(z):
    valid = z > 0
    d = np.zeros(z.shape, np.uint8)
    if valid.any():
        lo = float(z[valid].min())
        hi = float(z[valid].max())
        d[valid] = (
            np.rint((hi - z[valid]) / max(hi - lo, 1e-8) * 255).clip(0, 255).astype(np.uint8)
            if hi > lo
            else 255
        )
    return np.repeat(d[..., None], 3, axis=2)


def clip_near(poly, near=0.5):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        ina, inb = a[2] >= near, b[2] >= near
        if ina:
            out.append(a)
        if ina != inb:
            out.append(a + (b - a) * (near - a[2]) / (b[2] - a[2]))
    return np.array(out)


def layout(scene, q, cam, vr, rw, tw, exclude_index):
    boxes = []
    c = vr.cams[cam]
    for i, p in scene.poses_at(q, exclude_index=exclude_index).items():
        o = scene.objects[i]
        corners = get_3d_bbox_corners(p[:3], o["size"], p[3])
        pc = vr.cam_points(corners, cam, rw, tw)
        if pc[:, 2].max() <= 0.5:
            continue
        boxes.append((float(pc[:, 2].mean()), pc, o["label"]))
    img = np.zeros((H, W, 3), np.uint8)
    for _, pc, label in sorted(boxes, key=lambda x: x[0], reverse=True):
        colour = LABEL_COLORS.get(label, LABEL_COLORS["unknown"])
        faces = []
        for name, ids in BBOX_3D_FACES.items():
            face = pc[ids]
            if np.dot(np.cross(face[1] - face[0], face[2] - face[0]), face.mean(0)) >= 0:
                continue
            poly = clip_near(face)
            if len(poly) < 3:
                continue
            uv = poly @ c["nK_r"].T
            uv = uv[:, :2] / uv[:, 2:]
            pts = np.rint(uv).clip(-1000000, 1000000).astype(np.int32)
            faces.append(
                (float(face[:, 2].mean()), pts, adjust_color_brightness(colour, FACE_BRIGHTNESS[name]))
            )
        for _, pts, col in sorted(faces, key=lambda x: x[0], reverse=True):
            cv2.fillPoly(img, [pts], col)
        for _, pts, col in faces:
            cv2.polylines(img, [pts], True, adjust_color_brightness(colour, 0.3), 1)
    return img
