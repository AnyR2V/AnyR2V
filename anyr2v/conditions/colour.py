"""Visibility-tested roadside RGB with equal contributions from the four pinhole cameras."""

import glob, os, json
import numpy as np
import cv2

SPLAT_M, REL, ABS, MAX_R = 0.05, 0.10, 0.3, 8


def visible(uv, z, wh, fx):
    w, h = wh
    zb = np.full((h, w), np.inf, np.float32)
    r = np.clip(np.round(fx * SPLAT_M / z), 1, MAX_R).astype(int)
    ui, vi = uv[:, 0].astype(int), uv[:, 1].astype(int)
    for rr in np.unique(r):
        m = r == rr
        layer = np.full((h, w), 1e6, np.float32)
        np.minimum.at(layer, (vi[m], ui[m]), z[m].astype(np.float32))
        zb = np.minimum(
            zb, cv2.erode(layer, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1)))
        )
    return z <= zb[vi, ui] * (1 + REL) + ABS


def bilinear(img, uv):

    x, y = uv[:, 0], uv[:, 1]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    ax, ay = (x - x0)[:, None], (y - y0)[:, None]
    I = img.astype(np.float32)
    return (
        I[y0, x0] * (1 - ax) * (1 - ay)
        + I[y0, x0 + 1] * ax * (1 - ay)
        + I[y0 + 1, x0] * (1 - ax) * ay
        + I[y0 + 1, x0 + 1] * ax * ay
    )


class RoadColorizer:
    def __init__(self, sequence):
        self.cd = sequence.directory
        calib = json.loads((sequence.support / "calib.json").read_text())
        self.cams = []
        for fd in sorted(glob.glob(str(self.cd / "road/cameras/*"))):
            files = sorted(glob.glob(fd + "/*.png"))
            if not files:
                continue
            cid = os.path.basename(files[0]).split("_")[0][3:]
            cfg = calib["camera"][cid]
            fish = bool(cfg.get("isFish", 0))
            if fish:
                continue
            self.cams.append(
                dict(
                    name=os.path.basename(fd),
                    cid=cid,
                    fish=fish,
                    K=np.asarray(cfg["intri"], float).reshape(3, 3),
                    D=np.asarray(cfg.get("distor", []), float).reshape(-1),
                    R=cv2.Rodrigues(
                        np.array(cfg["virtualLidarToCam"]["rotate"], dtype=np.float64).reshape(3)
                    )[0],
                    t=np.asarray(cfg["virtualLidarToCam"]["trans"], float).reshape(1, 3),
                    wh=tuple(calib["imgSize"]["fish" if fish else "notFish"]),
                )
            )

        if len(self.cams) != 4:
            raise ValueError(f"Expected four calibrated roadside pinholes, found {len(self.cams)}")

    def project(self, c, pts):
        pc = pts @ c["R"].T + c["t"]
        ok = np.where(pc[:, 2] > 0.1)[0]
        if not len(ok):
            return ok, np.zeros((0, 2)), np.zeros(0)
        P = pc[ok].reshape(-1, 1, 3)
        uv, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), c["K"], c["D"])
        uv = uv.reshape(-1, 2)
        w, h = c["wh"]
        inb = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        return ok[inb], uv[inb], pc[ok][inb, 2]

    def __call__(self, pts, f, return_stats=False):
        N = len(pts)
        acc = np.zeros((N, 3))
        wsum = np.zeros(N)
        stats = {}
        for c in self.cams:
            img = cv2.imread(str(self.cd / "road/cameras" / c["name"] / f"cam{c['cid']}_{int(f)}.png"))
            if img is None:
                raise FileNotFoundError(f"Missing roadside image {c['name']} at {f}")
            if img.shape[1::-1] != c["wh"]:
                raise ValueError("Roadside image/calibration resolution mismatch")
            idx, uv, z = self.project(c, pts)
            if not len(idx):
                continue
            vis = visible(uv, z, c["wh"], c["K"][0, 0])
            idx, uv = idx[vis], uv[vis]
            col = bilinear(img, uv)[:, ::-1] / 255.0
            good = np.isfinite(col).all(axis=1)
            acc[idx[good]] += col[good]
            wsum[idx[good]] += 1
            stats[c["name"]] = int(good.sum())
        valid = wsum > 0
        rgb = np.full((N, 3), np.nan)
        rgb[valid] = acc[valid] / wsum[valid, None]
        return (rgb, valid, stats) if return_stats else (rgb, valid)
