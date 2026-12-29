"""Jointly fit a constant clock offset and one global six-DoF trajectory correction."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from .sources import read_pcd
from .scene import Scene4D
from .rig import EgoTrajectory

PRIOR_MS = 120.0  # Initial search window for assigning returns to moving tracks.


def normals(P, k=10):
    tree = cKDTree(P)
    _, idx = tree.query(P, k=min(k, len(P)))
    nb = P[idx] - P[idx].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    w, v = np.linalg.eigh(cov)
    return v[:, :, 0]


def veh_world(pts, ego, nbins=20):
    t = pts[:, 3]
    edges = np.linspace(t.min(), t.max() + 1e-6, nbins + 1)
    idx = np.clip(np.digitize(t, edges) - 1, 0, nbins - 1)
    R, p = ego.lidar2world((edges[:-1] + edges[1:]) / 2)
    out = np.empty((len(pts), 3))
    for b in range(nbins):
        m = idx == b
        out[m] = pts[m, :3] @ R[b].T + p[b]
    return out


def in_region(pts, pose, size, m_len, m_wid, ground=0.3):
    x, y, z, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    d = pts - [x, y, z]
    lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
    L, W, H = size
    return (
        (np.abs(lx) <= L / 2 + m_len)
        & (np.abs(ly) <= W / 2 + m_wid)
        & (d[:, 2] > -H / 2 + ground)
        & (d[:, 2] <= H / 2 + 0.3)
    )


def prepare(sequence, directory, poses):
    scene = sequence.scene
    S = Scene4D(directory, static="raw")
    ego = EgoTrajectory(poses)
    rf = sequence.times()
    vfiles = sorted((sequence.directory / "car/pcds/main").glob("*.pcd"), key=lambda p: float(p.stem))
    tL = np.array([float(p.stem) for p in vfiles])
    rng = np.random.default_rng(0)
    lo, hi = max(ego.t[0] + 0.2, rf[0] / 1000 + 0.4), min(ego.t[-1] - 0.3, rf[-1] / 1000 - 0.4)
    movers = [i for i, o in enumerate(S.objects) if o["moving"] and not o["is_ego"]]
    st_X, dy_X, dy_t, dy_o = [], [], [], []
    for iL in range(0, len(tL), 2):
        if not (lo < tL[iL] < hi):
            continue
        veh = read_pcd(vfiles[iL], ["x", "y", "z", "timestamp"])
        rng_ = np.linalg.norm(veh[:, :2], axis=1)
        veh = veh[(rng_ > 3) & (rng_ < 50)]
        X = veh_world(veh, ego)
        tq = tL[iL] * 1000 + PRIOR_MS
        busy = np.zeros(len(X), bool)
        for i, o in enumerate(S.objects):
            if o["is_ego"]:
                continue
            p = S.pose_at(i, tq, hold_ms=300)
            if p is None:
                continue
            busy |= in_region(X, p, o["size"], 1.5, 1.0, ground=-10)
            if i in movers:
                m = in_region(X, p, o["size"], 2.5, 0.4)
                if m.sum() >= 30:
                    sel = np.where(m)[0]
                    sel = rng.choice(sel, min(300, len(sel)), replace=False)
                    dy_X.append(X[sel])
                    dy_t.append(veh[sel, 3])
                    dy_o.append(np.full(len(sel), i))
        free = np.where(~busy)[0]
        free = rng.choice(free, min(1500, len(free)), replace=False)
        st_X.append(X[free])
    if not dy_X or not st_X:
        raise ValueError("Calibration requires static returns and observed moving instances")
    st_X = np.vstack(st_X)
    dy_X = np.vstack(dy_X)
    dy_t = np.concatenate(dy_t)
    dy_o = np.concatenate(dy_o)

    path = ego.p_lw[:, :2]
    tree_p = cKDTree(path)
    d, _ = tree_p.query(S.static_xyz[:, :2])
    smap = S.static_xyz[d < 60]
    sn = normals(smap, 12)
    models = {}
    for i in set(dy_o.tolist()):
        o = S.objects[i]
        m = o["model"].astype(np.float64)
        models[i] = dict(
            P=m,
            N=normals(m, 10) if len(m) >= 10 else np.tile([1.0, 0, 0], (len(m), 1)),
            times=o["times"],
            poses=o["poses"],
            id=o["id"],
        )
    data = dict(
        scene=scene,
        rf=rf,
        st_X=st_X,
        dy_X=dy_X,
        dy_t=dy_t,
        dy_o=dy_o,
        smap=smap,
        sn=sn,
        models=models,
        c0=st_X.mean(0),
    )
    print(
        f"[prep] static pts {len(st_X)}, dyn pts {len(dy_X)} over {len(models)} movers, static map {len(smap)}",
        flush=True,
    )
    return data


def rodrigues(w):
    th = torch.sqrt((w**2).sum() + 1e-18)
    k = w / th
    K = torch.zeros(3, 3, dtype=w.dtype)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, dtype=w.dtype) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


class Problem:

    def __init__(self, data, stamps_ms, obj_subset=None, max_dyn=60000, max_st=50000):
        self.d = data
        self.stamps = torch.tensor(np.asarray(stamps_ms, np.float64) / 1000.0)
        fidx = {int(t): k for k, t in enumerate(data["rf"])}
        keep = (
            np.ones(len(data["dy_o"]), bool)
            if obj_subset is None
            else np.isin(data["dy_o"], list(obj_subset))
        )
        keep &= np.array([len(data["models"][i]["times"]) >= 2 for i in data["dy_o"]])
        idx = np.where(keep)[0]
        rng = np.random.default_rng(0)
        if len(idx) > max_dyn:
            idx = np.sort(rng.choice(idx, max_dyn, replace=False))
        self.dX = torch.tensor(data["dy_X"][idx])
        self.dt = torch.tensor(data["dy_t"][idx])
        self.do = data["dy_o"][idx]
        si = np.arange(len(data["st_X"]))
        if len(si) > max_st:
            si = np.sort(rng.choice(si, max_st, replace=False))
        self.sX = torch.tensor(data["st_X"][si])
        self.c0 = torch.tensor(data["c0"])
        self.stree = cKDTree(data["smap"])
        self.smap = torch.tensor(data["smap"])
        self.sn = torch.tensor(data["sn"])
        self.objs = sorted(set(self.do.tolist()))
        self.trees = {i: cKDTree(data["models"][i]["P"]) for i in self.objs}
        self.sel = {i: np.where(self.do == i)[0] for i in self.objs}
        gf, gp, self.start, self.n = [], [], {}, {}
        for i in self.objs:
            m = data["models"][i]
            self.start[i] = len(gf)
            self.n[i] = len(m["times"])
            gf += [fidx[int(t)] for t in m["times"]]
            gp.append(m["poses"])
        self.Gf = torch.tensor(gf, dtype=torch.long)
        self.GP = torch.tensor(np.vstack(gp))
        self.Gs = self.stamps[self.Gf]
        self.K = len(data["rf"])
        self.a = self.b = None

    def corrected(self, X, w, tc):
        R = rodrigues(w * 1e-3)
        return (X - self.c0) @ R.T + self.c0 + tc * 1e-2

    def tau(self, Delta, e):
        return self.Gs - (Delta + e[self.Gf]) / 1000.0

    def assign(self, Delta, e):
        tau = self.tau(Delta, e).detach().numpy()
        dt = self.dt.numpy()
        a = np.empty(len(dt), np.int64)
        for i in self.objs:
            s0, n, sel = self.start[i], self.n[i], self.sel[i]
            j = np.clip(np.searchsorted(tau[s0 : s0 + n], dt[sel]), 1, n - 1)
            a[sel] = s0 + j - 1
        self.a = torch.tensor(a)
        self.b = self.a + 1

    def dyn_local(self, Delta, e, w, tc):
        Xc = self.corrected(self.dX, w, tc)
        tau = self.tau(Delta, e)
        ta, tb = tau[self.a], tau[self.b]
        r = (self.dt - ta) / (tb - ta)
        valid = ((r >= -0.6) & (r <= 1.6)).detach().numpy()
        r = r.clamp(-0.6, 1.6)
        Pa, Pb = self.GP[self.a], self.GP[self.b]
        pose = Pa + (Pb - Pa) * r[:, None]
        c, s = torch.cos(pose[:, 3]), torch.sin(pose[:, 3])
        dxy = Xc[:, :2] - pose[:, :2]
        L = torch.stack(
            [c * dxy[:, 0] + s * dxy[:, 1], -s * dxy[:, 0] + c * dxy[:, 1], Xc[:, 2] - pose[:, 2]], 1
        )
        spd = ((Pb[:, :2] - Pa[:, :2]).norm(dim=1) / (tb - ta)).detach().numpy()
        return L, spd, valid

    def dyn_nn(self, L):
        Ln = L.detach().numpy()
        q = np.zeros_like(Ln)
        dist = np.zeros(len(Ln))
        for i in self.objs:
            sel = self.sel[i]
            dd, jj = self.trees[i].query(Ln[sel], k=1)
            q[sel] = self.d["models"][i]["P"][jj]
            dist[sel] = dd
        return torch.tensor(q), dist

    def static_nn(self, w, tc):
        Xc = self.corrected(self.sX, w, tc).detach().numpy()
        dd, jj = self.stree.query(Xc, k=1)
        return torch.tensor(jj), dd


def gm(r2, s):
    return r2 / (r2 + s * s)


def dyn_cost(pb, Delta_ms):
    z = torch.zeros(pb.K, dtype=torch.float64)
    w = torch.zeros(3, dtype=torch.float64)
    t = torch.zeros(3, dtype=torch.float64)
    with torch.no_grad():
        Dt = torch.tensor(float(Delta_ms), dtype=torch.float64)
        pb.assign(Dt, z)
        L, _, valid = pb.dyn_local(Dt, z, w, t)
        _, dist = pb.dyn_nn(L)
    return float(np.mean(np.minimum(dist[valid], 0.5)))


def solve(pb, outer=14, inner=25):
    grid = np.arange(-100, 301, 20)
    costs = [dyn_cost(pb, g) for g in grid]
    g0 = float(grid[int(np.argmin(costs))])
    fine = np.arange(g0 - 20, g0 + 21, 5)
    D0 = float(fine[int(np.argmin([dyn_cost(pb, g) for g in fine]))])
    f64 = torch.float64
    dD = torch.zeros(1, dtype=f64, requires_grad=True)
    e = torch.zeros(pb.K, dtype=f64, requires_grad=False)
    w = torch.zeros(3, dtype=f64, requires_grad=True)
    tc = torch.zeros(3, dtype=f64, requires_grad=True)
    params = [dD, w, tc]
    opt = torch.optim.Adam(params, lr=1.0)
    for it in range(outer):
        for g in opt.param_groups:
            g["lr"] = 1.0 * (0.85**it)
        with torch.no_grad():
            pb.assign(D0 + dD, e)
            L, _, _ = pb.dyn_local(D0 + dD, e, w, tc)
        qd, _ = pb.dyn_nn(L)
        js, _ = pb.static_nn(w, tc)
        qs, ns = pb.smap[js], pb.sn[js]
        for _ in range(inner):
            opt.zero_grad()
            L, _, valid = pb.dyn_local(D0 + dD, e, w, tc)
            vm = torch.tensor(valid)
            ld = gm(((L - qd) ** 2).sum(1)[vm], 0.15).mean()
            Xc = pb.corrected(pb.sX, w, tc)
            ls = gm((((Xc - qs) * ns).sum(1)) ** 2, 0.10).mean()
            loss = ld + ls
            loss.backward()
            opt.step()
    return dict(
        Delta=float(D0 + dD.item()),
        D0=D0,
        e=e.detach().numpy().copy(),
        w=w.detach().numpy().copy(),
        tc=tc.detach().numpy().copy(),
    )
