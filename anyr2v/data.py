# SPDX-License-Identifier: Apache-2.0
"""Load precomputed seven-camera conditions without reading onboard reference videos."""
import json
from pathlib import Path

import torch
from decord import VideoReader

CAMERAS = (
    "front_wide_120fov",
    "cross_right_120fov",
    "rear_right_70fov",
    "rear_tele_30fov",
    "rear_left_70fov",
    "cross_left_120fov",
    "front_tele_30fov",
)
CONTROL_KEYS = {
    "appearance": "control_input_blur",
    "depth": "control_input_depth",
    "layout": "control_input_hdmap_bbox",
}


def read_manifest(sample_dir):
    sample_dir = Path(sample_dir)
    manifest = json.loads((sample_dir / "manifest.json").read_text())
    seed = manifest.get("pre_encoding_seed")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError(f"{sample_dir}: invalid pre-encoding seed")
    if manifest["camera_order"] != list(CAMERAS):
        raise ValueError(f"{sample_dir}: camera order differs from the trained model")
    if manifest["frames_per_camera"] != 29 or manifest["resolution_hw"] != [720, 1280]:
        raise ValueError(f"{sample_dir}: expected 29 frames per camera at 1280 x 720")
    if len(manifest["captions"]) != len(CAMERAS):
        raise ValueError(f"{sample_dir}: expected exactly seven viewpoint captions")
    return manifest


def load_condition_video(path, manifest):
    reader = VideoReader(str(path), num_threads=1)
    n = manifest["frames_per_camera"]
    if len(reader) != n:
        raise ValueError(f"{path}: expected {n} frames, found {len(reader)}")
    if abs(reader.get_avg_fps() - manifest["fps"]) > 0.01:
        raise ValueError(f"{path}: frame rate differs from the manifest")
    frames = reader.get_batch(list(range(n))).asnumpy()
    if list(frames.shape[1:3]) != manifest["resolution_hw"] or frames.shape[3] != 3:
        raise ValueError(f"{path}: invalid video dimensions {frames.shape}")
    return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()


def sample_fields(sample_dir, manifest, use_placeholder):
    """Assemble camera-major controls and metadata shared by training and inference."""
    sample_dir = Path(sample_dir)
    count = manifest["frames_per_camera"]
    controls = {}
    for modality, key in CONTROL_KEYS.items():
        clips = [
            load_condition_video(sample_dir / "conditions" / modality / f"{camera}.mp4", manifest)
            for camera in CAMERAS
        ]
        controls[key] = torch.cat(clips, dim=0).permute(1, 0, 2, 3).contiguous()
    views = len(CAMERAS)
    sample = {
        "__key__": manifest["sample_id"],
        "__url__": str(sample_dir),
        "ai_caption": manifest["captions"],
        "view_indices": torch.arange(views, dtype=torch.int64).repeat_interleave(count),
        "fps": torch.tensor(float(manifest["fps"]), dtype=torch.float64),
        "chunk_index": torch.tensor(0, dtype=torch.int64),
        "frame_indices": torch.arange(count, dtype=torch.int64),
        "num_video_frames_per_view": torch.tensor(count, dtype=torch.int64),
        "view_indices_selection": torch.arange(views, dtype=torch.int64),
        "camera_keys_selection": ["camera_" + camera for camera in CAMERAS],
        "sample_n_views": torch.tensor(views, dtype=torch.int64),
        "padding_mask": torch.zeros((1, 720, 1280), dtype=torch.float32),
        "ref_cam_view_idx_sample_position": torch.tensor(-1, dtype=torch.int64),
        "front_cam_view_idx_sample_position": torch.tensor(0, dtype=torch.int64),
        "original_hw": torch.tensor([[720, 1280]] * views, dtype=torch.int64),
        **controls,
    }
    if use_placeholder:
        sample["video"] = torch.zeros_like(controls["control_input_blur"])
    return sample


def load_sample(sample_dir):
    """Batch one condition-only input. The zero video supplies the model's latent shape."""
    sample = sample_fields(sample_dir, read_manifest(sample_dir), use_placeholder=True)
    return {
        key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else [value]
        for key, value in sample.items()
    }
