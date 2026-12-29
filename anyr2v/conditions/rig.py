"""Seven calibrated cameras and transformations from roadside coordinates."""

from pathlib import Path
import json
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

CAMERAS = {
    "FW": "front_wide_120fov",
    "FR": "cross_right_120fov",
    "RR": "rear_right_70fov",
    "RN": "rear_tele_30fov",
    "RL": "rear_left_70fov",
    "FL": "cross_left_120fov",
    "FN": "front_tele_30fov",
}
WIDTH, HEIGHT = 1280, 720


def camera_intrinsics(directory, index):
    intr = yaml.safe_load((Path(directory) / f"camera_{index:02}_intrinsics.yaml").read_text())
    K = np.array(intr["K"]).reshape(3, 3)
    D = np.array(intr["D"])
    wh = (3840, 2160) if index <= 4 else (1920, 1080)
    fish = index in (2, 3, 4) and np.max(np.abs(D)) > 1
    if fish:
        opt = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D[:4], wh, np.eye(3), balance=0.0
        )
    else:
        opt, _ = cv2.getOptimalNewCameraMatrix(K, D, wh, 0, wh)
    return K, D, opt, wh, fish


class Rig:
    def __init__(self, directory):
        self.cams = {}
        for index, name in enumerate(("FN", "FW", "FL", "FR", "RL", "RR", "RN"), 1):
            prefix = f"camera_{index:02}"
            _, _, opt, (w, h), _ = camera_intrinsics(directory, index)
            tf = yaml.safe_load((Path(directory) / f"{prefix}_extrinsics.yaml").read_text())[
                "transform"
            ]
            resized = opt.copy()
            resized[0] *= WIDTH / w
            resized[1] *= HEIGHT / h
            resized[0, 2] = (opt[0, 2] + 0.5) * WIDTH / w - 0.5
            resized[1, 2] = (opt[1, 2] + 0.5) * HEIGHT / h - 0.5
            self.cams[name] = dict(
                nK_r=resized,
                Rc=Rotation.from_quat([tf["rotation"][k] for k in "xyzw"]).as_matrix(),
                tc=np.array([tf["translation"][k] for k in "xyz"]),
            )

    def cam_points(self, xyz, name, world_to_rig, translation):
        cam = self.cams[name]
        return (xyz @ world_to_rig.T + translation - cam["tc"]) @ cam["Rc"]


class EgoTrajectory:
    def __init__(self, path):
        rows = json.loads(Path(path).read_text())
        self.t = np.array([r["timestamp"] for r in rows], np.float64)
        world_to_rig = np.stack(
            [cv2.Rodrigues(np.array(r["world2lidar"]["rotation"], float))[0] for r in rows]
        )
        translations = np.stack([r["world2lidar"]["translation"] for r in rows]).reshape(-1, 3)
        self.p_lw = -np.einsum("nji,nj->ni", world_to_rig, translations)
        self.slerp = Slerp(self.t, Rotation.from_matrix(world_to_rig.transpose(0, 2, 1)))

    def lidar2world(self, seconds):
        times = np.atleast_1d(seconds)
        if not np.isfinite(times).all() or np.any(times < self.t[0]) or np.any(times > self.t[-1]):
            raise ValueError("Camera or scan time outside the recording trajectory")
        return self.slerp(times).as_matrix(), np.column_stack(
            [np.interp(times, self.t, x) for x in self.p_lw.T]
        )

    def world2lidar(self, seconds):
        rotations, positions = self.lidar2world(seconds)
        inverse = rotations[0].T
        return inverse, -inverse @ positions[0]


def corrected_pose(rotation, translation, theta):
    vector = np.array(theta["w_mrad"]) * 0.001
    correction = Rotation.from_rotvec(vector).as_matrix()
    shift = np.array(theta["t_cm"]) * 0.01
    centre = np.asarray(theta["c0"])
    return rotation @ correction.T, rotation @ (centre - correction.T @ (centre + shift)) + translation


def virtual_pose(scene, object_index, road_ms):
    pose = scene.pose_at(object_index, road_ms)
    if pose is None:
        raise ValueError(f"Target trajectory does not cover roadside time {road_ms}")
    x, y, z, yaw = pose
    height = scene.objects[object_index]["size"][2]
    centre = np.array([x, y, z + height / 2 + 0.25])
    inverse = Rotation.from_euler("z", yaw).as_matrix().T
    return inverse, -inverse @ centre
