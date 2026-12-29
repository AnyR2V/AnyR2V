"""Offline multi-frame aggregation in static and instance body coordinates."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import cv2
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from .sources import read_pcd, RoadTracks, box_pose, in_box
from .colour import RoadColorizer
from .storage import read_objects, save_objects


def voxel_mean(xyz, rgb, voxel):
    key = np.floor(xyz / voxel).astype(np.int64)
    df = pd.DataFrame(
        {
            "kx": key[:, 0],
            "ky": key[:, 1],
            "kz": key[:, 2],
            "x": xyz[:, 0],
            "y": xyz[:, 1],
            "z": xyz[:, 2],
            "r": rgb[:, 0],
            "g": rgb[:, 1],
            "b": rgb[:, 2],
        }
    )
    g = df.groupby(["kx", "ky", "kz"], sort=False)[["x", "y", "z", "r", "g", "b"]].mean()
    return g[["x", "y", "z"]].values, g[["r", "g", "b"]].values


def to_local(pts, pose):
    x, y, z, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    d = pts - [x, y, z]
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1)


def to_world(loc, pose):
    x, y, z, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack(
        [c * loc[:, 0] - s * loc[:, 1] + x, s * loc[:, 0] + c * loc[:, 1] + y, loc[:, 2] + z], 1
    )


def icp_xyz_yaw(src, tree, dst, iters=20, d0=0.6, d1=0.15):

    T = np.zeros(4)
    for it in range(iters):
        thr = d0 + (d1 - d0) * it / max(iters - 1, 1)
        c, s = np.cos(T[3]), np.sin(T[3])
        p = np.stack(
            [
                c * src[:, 0] - s * src[:, 1] + T[0],
                s * src[:, 0] + c * src[:, 1] + T[1],
                src[:, 2] + T[2],
            ],
            1,
        )
        d, j = tree.query(p, k=1, distance_upper_bound=thr)
        m = np.isfinite(d)
        if m.sum() < 15:
            break
        a, b = p[m], dst[j[m]]
        ma, mb = a.mean(0), b.mean(0)
        H = (a[:, :2] - ma[:2]).T @ (b[:, :2] - mb[:2])
        dth = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        cc, ss = np.cos(dth), np.sin(dth)
        R = np.array([[cc, -ss], [ss, cc]])
        tt = mb[:2] - R @ ma[:2]

        T[:2] = R @ T[:2] + tt
        T[2] += mb[2] - ma[2]
        T[3] += dth
    c, s = np.cos(T[3]), np.sin(T[3])
    p = np.stack(
        [c * src[:, 0] - s * src[:, 1] + T[0], s * src[:, 0] + c * src[:, 1] + T[1], src[:, 2] + T[2]],
        1,
    )
    d, _ = tree.query(p, k=1, distance_upper_bound=1.0)
    fin = np.isfinite(d)
    return T, (float(np.median(d[fin])) if fin.any() else np.inf), int((d < 0.15).sum())


def compose_inv(pose, T):

    c, s = np.cos(-T[3]), np.sin(-T[3])
    T = (-(c * T[0] - s * T[1]), -(s * T[0] + c * T[1]), -T[2], -T[3])
    x, y, z, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return (x + c * T[0] - s * T[1], y + s * T[0] + c * T[1], z + T[2], yaw + T[3])


def in_region_aniso(pts, o, m_len, m_wid, ground):
    R, c = box_pose(o)
    loc = (pts - c) @ R
    return (
        (np.abs(loc[:, 0]) <= o["length"] / 2 + m_len)
        & (np.abs(loc[:, 1]) <= o["width"] / 2 + m_wid)
        & (loc[:, 2] > -o["height"] / 2 + ground)
        & (loc[:, 2] <= o["height"] / 2 + 0.3)
    )


_W = {}


def _init(sequence):
    cv2.setNumThreads(1)
    _W.update(cd=sequence.directory, tracks=RoadTracks(sequence), cz=RoadColorizer(sequence))


def _frame(f):
    W = _W
    pts = read_pcd(W["cd"] / "road/lidar/merged_pcd" / f"{f}.pcd", ["x", "y", "z"])
    col = W["cz"](pts, int(f))[0].astype(np.float32)
    objs = W["tracks"].frames.get(int(f), [])
    dyn = np.zeros(len(pts), bool)
    per_obj = {}
    for o in objs:
        dyn |= in_box(pts, o, 0.5)
        m = in_region_aniso(pts, o, 1.0, 0.3, 0.25)
        if m.any():
            per_obj[(o["id"], o["label"])] = (pts[m].astype(np.float32), col[m])
    sx, sc = voxel_mean(pts[~dyn], col[~dyn], 0.1)
    return int(f), sx.astype(np.float32), sc.astype(np.float32), per_obj


def build(sequence, out, workers):
    scene = sequence.scene
    out.mkdir(parents=True, exist_ok=True)
    rf = [int(f) for f in sequence.times()]
    if not rf:
        raise ValueError("No fused roadside scans found")
    tracks = RoadTracks(sequence)
    if set(rf) - tracks.frames.keys():
        raise ValueError("Missing annotations for one or more roadside observations")
    eid = sequence.ego_id
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(sequence,)) as ex:
        res = []
        for result in ex.map(_frame, rf):
            res.append(result)
            print(f"[colour] {scene} {len(res)}/{len(rf)}", flush=True)

    sx = np.vstack([r[1] for r in res])
    sc = np.vstack([r[2] for r in res])
    sx, sc = voxel_mean(sx, sc, 0.1)
    np.savez_compressed(out / "static.npz", xyz=sx.astype(np.float32), rgb=sc.astype(np.float32))
    print(f"[static] {scene}: {len(rf)} frames → {len(sx)} voxels (raw)", flush=True)
    frame_obj = {r[0]: r[3] for r in res}

    objects = []
    for key, hist in tracks.by_id.items():
        print(f"[instance] {scene} {key}", flush=True)
        times = sorted(hist)
        obs = []
        for t in times:
            o = hist[t]
            pose = (o["x"], o["y"], o["z"], o["yaw"])
            po = frame_obj.get(int(t), {}).get(key)
            obs.append(
                dict(
                    t=int(t),
                    label_pose=pose,
                    pts=None if po is None else po[0],
                    rgb=None if po is None else po[1],
                )
            )
        poses = [ob["label_pose"] for ob in obs]
        refined = np.zeros(len(obs), bool)
        resid = np.full(len(obs), np.nan)
        usable = [i for i, ob in enumerate(obs) if ob["pts"] is not None and len(ob["pts"]) >= 5]
        for rnd in range(2):
            if len(usable) < 2:
                break

            # Fit each observation to a reference drawn from the other four groups.
            folds = {}
            for k in range(5):
                others = [i for i in usable if i % 5 != k]
                if not others:
                    continue
                m = np.vstack([to_local(obs[i]["pts"], poses[i]) for i in others])
                m, _ = voxel_mean(m, np.zeros_like(m), 0.05)
                folds[k] = (cKDTree(m), m)
            new_poses = list(poses)
            for i, ob in enumerate(obs):
                if ob["pts"] is None or len(ob["pts"]) < 30 or (i % 5) not in folds:
                    continue
                tree, model = folds[i % 5]
                T, r, nin = icp_xyz_yaw(to_local(ob["pts"], poses[i]), tree, model)

                if (
                    np.hypot(T[0], T[1]) < 2.5
                    and abs(T[2]) < 0.5
                    and abs(T[3]) < np.deg2rad(15)
                    and nin >= 15
                ):
                    new_poses[i] = compose_inv(poses[i], T)
                    refined[i] = True
                    resid[i] = r
            poses = new_poses

        # Interpolate pose corrections only between observations of this track.
        ri = np.where(refined)[0]
        if len(ri) >= 1:
            tt = np.array([ob["t"] for ob in obs], dtype=np.float64)
            lab = np.array([ob["label_pose"] for ob in obs], dtype=np.float64)
            lab[:, 3] = np.unwrap(lab[:, 3])
            cur = np.array(poses, dtype=np.float64)
            cur[:, 3] = lab[:, 3] + np.arctan2(
                np.sin(cur[:, 3] - lab[:, 3]), np.cos(cur[:, 3] - lab[:, 3])
            )
            corr = cur - lab
            for i in np.where(~refined)[0]:
                poses[i] = tuple(
                    lab[i] + np.array([np.interp(tt[i], tt[ri], corr[ri, c]) for c in range(4)])
                )
        loc = [
            to_local(ob["pts"], p)
            for ob, p in zip(obs, poses)
            if ob["pts"] is not None and len(ob["pts"]) >= 5
        ]
        if not loc:
            continue
        mrgb = np.vstack([ob["rgb"] for ob in obs if ob["pts"] is not None and len(ob["pts"]) >= 5])
        model, mrgb = voxel_mean(np.vstack(loc), mrgb, 0.05)
        P = np.array(poses, dtype=np.float64)
        P[:, 3] = np.unwrap(P[:, 3])
        o0 = hist[times[0]]
        lp = np.array([ob["label_pose"] for ob in obs])
        lp[:, 3] = np.unwrap(lp[:, 3])
        dur = (times[-1] - times[0]) / 1000 if len(times) > 1 else 0
        disp = np.hypot(*(P[-1, :2] - P[0, :2]))
        objects.append(
            dict(
                id=key[0],
                label=key[1],
                is_ego=(key[0] == eid),
                size=(o0["length"], o0["width"], o0["height"]),
                model=model.astype(np.float32),
                rgb=mrgb.astype(np.float32),
                times=np.array(times, dtype=np.int64),
                poses=P,
                label_poses=lp,
                refined=refined,
                icp_resid=resid,
                n_pts=np.array([0 if ob["pts"] is None else len(ob["pts"]) for ob in obs]),
                moving=bool(dur > 0 and disp / max(dur, 1e-3) > 0.5),
            )
        )
    save_objects(out, objects)
    # Remove residual object returns before counting distinct static observations.
    by_t = {}
    for o in objects:
        for t, p in zip(o["times"], o["poses"]):
            by_t.setdefault(int(t), []).append((p, o["size"]))
    kx, cx, frame_ids = [], [], []
    n_rm = 0
    for r in res:
        f, px, pc = r[0], r[1], r[2]
        rm = np.zeros(len(px), bool)
        for p, (L, Wd, Hh) in by_t.get(int(f), []):
            loc = to_local(px.astype(np.float64), p)
            rm |= (
                (np.abs(loc[:, 0]) <= L / 2 + 1.0)
                & (np.abs(loc[:, 1]) <= Wd / 2 + 0.5)
                & (loc[:, 2] > -Hh / 2 + 0.15)
                & (loc[:, 2] <= Hh / 2 + 0.5)
            )
        n_rm += int(rm.sum())
        kx.append(px[~rm])
        cx.append(pc[~rm])
        frame_ids.append(np.full(int((~rm).sum()), f, dtype=np.int64))
    X = np.vstack(kx).astype(np.float64)
    Cc = np.vstack(cx)
    key = np.floor(X / 0.1).astype(np.int64)
    df = pd.DataFrame(
        {
            "kx": key[:, 0],
            "ky": key[:, 1],
            "kz": key[:, 2],
            "x": X[:, 0],
            "y": X[:, 1],
            "z": X[:, 2],
            "r": Cc[:, 0],
            "g": Cc[:, 1],
            "b": Cc[:, 2],
        }
    )
    df["frame"] = np.concatenate(frame_ids)
    # Explicitly count DISTINCT frames, even if float32 voxel centroids cross a boundary.
    df = df.groupby(["kx", "ky", "kz", "frame"], sort=False, as_index=False)[
        ["x", "y", "z", "r", "g", "b"]
    ].mean()
    g = df.groupby(["kx", "ky", "kz"], sort=False)
    agg = g[["x", "y", "z", "r", "g", "b"]].mean()
    cnt = g["frame"].nunique().values
    del df, g
    stats = dict(removed_by_pose=n_rm)
    for K in (3,):
        sel = cnt >= K
        P = agg[["x", "y", "z"]].values[sel]
        Q = agg[["r", "g", "b"]].values[sel]
        nb = cKDTree(P).query_ball_point(P, 0.3, return_length=True)
        keep = nb >= 4
        np.savez_compressed(
            out / f"static_K{K}.npz", xyz=P[keep].astype(np.float32), rgb=Q[keep].astype(np.float32)
        )
        stats[f"K{K}_voxels"] = int(keep.sum())
        print(
            f"[static] K={K}: {int(sel.sum())} → after isolation filtering: {int(keep.sum())}",
            flush=True,
        )
    summary = dict(
        scene=scene,
        road_time_range_ms=[rf[0], rf[-1]],
        n_frames=len(rf),
        static_voxels=int(len(sx)),
        n_objects=len(objects),
        **stats,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


class Scene4D:
    def __init__(self, directory, static="K3"):
        d = Path(directory)
        s = np.load(d / ("static.npz" if static == "raw" else f"static_{static}.npz"))
        self.static_xyz, self.static_rgb = s["xyz"].astype(np.float64), s["rgb"]
        self.objects = read_objects(d)

    def pose_at(self, i, t, hold_ms=0):
        o = self.objects[i]
        ts, P = o["times"], o["poses"]
        if t < ts[0] - hold_ms or t > ts[-1] + hold_ms:
            return None
        if len(ts) == 1 or t <= ts[0]:
            return tuple(P[0])
        if t >= ts[-1]:
            return tuple(P[-1])
        k = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
        r = (t - ts[k - 1]) / (ts[k] - ts[k - 1])
        p = P[k - 1] + (P[k] - P[k - 1]) * r
        return tuple(p)

    def poses_at(self, t, exclude_index=None):
        out = {}
        for i, o in enumerate(self.objects):
            if i == exclude_index:
                continue
            p = self.pose_at(i, t)
            if p is not None:
                out[i] = p
        return out

    def points_at(self, t, static=True, dynamic=True, exclude_index=None, moving_only=False):
        xs, cs, dy, ids = [], [], [], []
        if static:
            xs.append(self.static_xyz)
            cs.append(self.static_rgb)
            dy.append(np.zeros(len(self.static_xyz), bool))
            ids.append(np.full(len(self.static_xyz), -1))
        if dynamic:
            for i, p in self.poses_at(t, exclude_index).items():
                o = self.objects[i]
                if moving_only and not o["moving"]:
                    continue
                xs.append(to_world(o["model"].astype(np.float64), p))
                cs.append(o["rgb"])
                dy.append(np.ones(len(o["model"]), bool))
                ids.append(np.full(len(o["model"]), o["id"]))
        if not xs:
            return np.zeros((0, 3)), np.zeros((0, 3), np.float32), np.zeros(0, bool), np.zeros(0, int)
        return np.vstack(xs), np.vstack(cs), np.concatenate(dy), np.concatenate(ids)
