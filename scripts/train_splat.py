#!/usr/bin/env python3
"""
train_splat.py — geometry-aware Gaussian Splatting for indoor phone captures (gsplat).

Plain photometric 3DGS (nerfstudio splatfacto) only has to look right from the training cameras. With few or
compressed views of white walls it explains them with shards floating in space: the room looks fine on the capture
path and shatters everywhere else. This trainer adds the constraints that hold a room together:

  * MCMC densification (gsplat MCMCStrategy) with opacity + scale regularisation: a fixed splat budget, no
    clone/split floater explosions
  * depth supervision from the VGGT depth priors (confidence-weighted, same world units as the poses)
  * flat splats (min-scale penalty): surfaces become thin discs instead of needles
  * per-camera pose refinement (small SE3 deltas) to fix pose jitter
  * per-frame exposure (affine colour) so phone auto-exposure doesn't paint blotches on white walls

    python scripts/train_splat.py --data work/x/processed --out work/x/splat.ply --iters 15000 [--preview-dir d]

Prints "step N/M (P%)" lines for the pipeline's progress bar and, with --preview-dir, writes train.jpg
(ground truth | render | depth) every --preview-every steps for the live view in the dashboard.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gsio import Gaussians, read_ply, save_gaussians_ply  # noqa: E402

SH_C0 = 0.28209479177387814


def load_dataset(data, max_side, dev):
    with open(os.path.join(data, "transforms.json")) as f:
        meta = json.load(f)
    frames = sorted(meta["frames"], key=lambda fr: fr["file_path"])
    imgs, Ks, c2ws, names = [], [], [], []
    for fr in frames:
        im = Image.open(os.path.join(data, fr["file_path"])).convert("RGB")
        w0, h0 = im.size
        s = min(1.0, max_side / max(w0, h0))
        if s < 1:
            im = im.resize((round(w0 * s), round(h0 * s)), Image.LANCZOS)
        g = lambda k: fr.get(k, meta.get(k))  # noqa: E731  per-frame intrinsics override the global ones
        sx, sy = im.size[0] / w0, im.size[1] / h0
        Ks.append([[g("fl_x") * sx, 0, g("cx") * sx], [0, g("fl_y") * sy, g("cy") * sy], [0, 0, 1]])
        c2w = np.array(fr["transform_matrix"], np.float64)
        c2w[:3, 1:3] *= -1  # OpenGL -> OpenCV
        c2ws.append(c2w)
        imgs.append(torch.from_numpy(np.asarray(im)).to(dev))
        names.append(os.path.basename(fr["file_path"]))
    return meta, frames, names, torch.stack(imgs), torch.tensor(Ks, dtype=torch.float32, device=dev), \
        torch.tensor(np.array(c2ws), dtype=torch.float32, device=dev)


def load_depth(data, names, hw, dev):
    p = os.path.join(data, "depth_prior.npz")
    if not os.path.exists(p):
        return None, None
    z = np.load(p)
    idx = {n: i for i, n in enumerate(z["names"].tolist())}
    if not all(n in idx for n in names):
        return None, None
    order = [idx[n] for n in names]
    d = torch.from_numpy(z["depth"][order].astype(np.float32))[:, None]
    c = torch.from_numpy(z["conf"][order].astype(np.float32))[:, None]
    d = F.interpolate(d, size=hw, mode="nearest")[:, 0]
    c = F.interpolate(c, size=hw, mode="nearest")[:, 0]
    # Trust each frame's most confident 60 %
    thr = torch.quantile(c.flatten(1), 0.4, dim=1)[:, None, None]
    return d.to(dev), (c >= thr).to(dev)


def init_points(data, meta, dev, n_random=100_000, c2w=None):
    ply = meta.get("ply_file_path")
    if ply and os.path.exists(os.path.join(data, ply)):
        v = read_ply(os.path.join(data, ply))
        xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
        rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.float32) / 255 if "red" in v.dtype.names \
            else np.full_like(xyz, 0.5)
    else:  # no seed cloud: random points around the cameras
        ctr = c2w[:, :3, 3].mean(0).cpu().numpy()
        rad = float((c2w[:, :3, 3] - c2w[:, :3, 3].mean(0)).norm(dim=1).max()) * 3 + 1e-3
        xyz = (ctr + (np.random.rand(n_random, 3) * 2 - 1) * rad).astype(np.float32)
        rgb = np.random.rand(n_random, 3).astype(np.float32)
    return torch.from_numpy(xyz).to(dev), torch.from_numpy(rgb).to(dev)


def dense_points(images, depth, ok, Ks, c2w, target):
    """Splats straight from the depth maps: confident pixels on a grid, lifted with their camera, coloured from the
    frame, sized to the pixel's footprint at that depth, de-duplicated across frames on a voxel grid. The room is
    nearly complete before the first step, so a short refinement replaces thousands of steps of growing a sparse
    cloud (the Thor's memory bandwidth makes each step expensive). Returns xyz, rgb, per-splat size (world units)."""
    N, H, W = depth.shape
    n_ok = float(ok.float().sum())
    stride = max(1, int(round((n_ok / (2.0 * target)) ** 0.5)))       # oversample 2x, the voxel pass thins it
    gy, gx = torch.meshgrid(torch.arange(stride // 2, H, stride, device=depth.device),
                            torch.arange(stride // 2, W, stride, device=depth.device), indexing="ij")
    P, C, S = [], [], []
    for k in range(N):
        d = depth[k][gy, gx]
        m = ok[k][gy, gx] & (d > 1e-3)
        z, u, v = d[m], gx[m].float(), gy[m].float()
        K = Ks[k]
        pc = torch.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
        P.append(pc @ c2w[k, :3, :3].T + c2w[k, :3, 3])
        C.append(images[k][gy, gx][m].float() / 255.0)
        S.append(z / K[0, 0] * stride * 0.6)
    P, C, S = torch.cat(P), torch.cat(C), torch.cat(S)
    vox = float(S.median()) * 1.2
    key = torch.floor(P / vox).long()
    key = key[:, 0] * 73856093 ^ key[:, 1] * 19349663 ^ key[:, 2] * 83492791
    _, inv = torch.unique(key, return_inverse=True)
    first = torch.full((int(inv.max()) + 1,), len(P), device=P.device).scatter_reduce(
        0, inv, torch.arange(len(P), device=P.device), reduce="amin")
    P, C, S = P[first], C[first], S[first]
    if len(P) > target:
        pick = torch.randperm(len(P), device=P.device)[:target]
        P, C, S = P[pick], C[pick], S[pick]
    return P.contiguous(), C.contiguous(), S.clamp_min(1e-4)


def knn_scale(xyz, k=4):
    """Mean distance to the 3 nearest neighbours (chunked, GPU)."""
    out = torch.empty(len(xyz), device=xyz.device)
    for i in range(0, len(xyz), 4096):
        d = torch.cdist(xyz[i:i + 4096], xyz)
        out[i:i + 4096] = d.topk(k, largest=False).values[:, 1:].mean(1)
    return out.clamp_min(1e-7)


def so3_exp(w):
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = w / th
    K = torch.zeros(w.shape[:-1] + (3, 3), device=w.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    th = th[..., None]
    return torch.eye(3, device=w.device) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="dataset dir with transforms.json (+ sparse_pc.ply, depth_prior.npz)")
    ap.add_argument("--out", required=True, help="output splat .ply")
    ap.add_argument("--iters", type=int, default=15000)
    ap.add_argument("--cap", type=int, default=1_000_000, help="maximum number of splats (MCMC budget)")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--depth-weight", type=float, default=0.3)
    ap.add_argument("--flat-weight", type=float, default=1.0)
    ap.add_argument("--opacity-reg", type=float, default=0.001, help="MCMC opacity penalty (lower: more solid splats)")
    ap.add_argument("--scale-reg", type=float, default=0.01, help="MCMC scale penalty, relative to the scene size")
    ap.add_argument("--binarize", type=float, default=0.01,
                    help="opacity entropy weight in the last 30%%: splats become solid or vanish (no haze)")
    ap.add_argument("--depth-decay", type=int, default=0, help="fade the depth weight to 10%% over training")
    ap.add_argument("--carve", type=int, default=1,
                    help="free-space carving: kill splats that sit in space the depth priors saw through")
    ap.add_argument("--strategy", choices=["mcmc", "default"], default="mcmc",
                    help="mcmc: fixed budget, relocation; default: clone/split/prune with opacity resets")
    ap.add_argument("--pose-opt", type=int, default=1)
    ap.add_argument("--preview-dir")
    ap.add_argument("--preview-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", choices=["sparse", "dense"], default="sparse",
                    help="dense: splats straight from the depth maps (needs depth_prior.npz)")
    ap.add_argument("--dense-target", type=int, default=0, help="dense start size (0: 60%% of --cap)")
    ap.add_argument("--refine-every", type=int, default=100, help="MCMC growth interval: lower grows the splat faster")
    ap.add_argument("--holdout", type=int, default=0, help="evaluate on every Nth frame, never trained on (0: off)")
    a = ap.parse_args()

    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy, MCMCStrategy
    from pytorch_msssim import ssim

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"
    t_start = time.time()
    meta, frames, names, images, Ks, c2w0 = load_dataset(a.data, a.max_side, dev)
    N, H, W = images.shape[:3]
    depth_gt, depth_ok = load_depth(a.data, names, (H, W), dev)
    print(f"[train] {N} frames {W}x{H}, depth priors: {'yes' if depth_gt is not None else 'no'}", flush=True)

    centres = c2w0[:, :3, 3]
    scene_scale = float((centres - centres.mean(0)).norm(dim=1).max()) * 1.1 + 1e-6
    if depth_gt is not None:  # rooms are bigger than the walk: let the depth set the scale too
        scene_scale = max(scene_scale, float(depth_gt[depth_ok].median()))

    if a.init == "dense" and depth_gt is not None:
        xyz, rgb, dist = dense_points(images, depth_gt, depth_ok, Ks, c2w0, a.dense_target or int(a.cap * 0.6))
        print(f"[train] dense start: {len(xyz):,} splats from the depth maps", flush=True)
    else:
        xyz, rgb = init_points(a.data, meta, dev, c2w=c2w0)
        dist = knn_scale(xyz)
    n0 = len(xyz)
    params = torch.nn.ParameterDict({
        "means": xyz,
        "scales": torch.log(dist)[:, None].repeat(1, 3),
        "quats": F.normalize(torch.rand(n0, 4, device=dev) - 0.5, dim=-1),
        "opacities": torch.logit(torch.full((n0,), 0.5, device=dev)),
        "sh0": ((rgb - 0.5) / SH_C0)[:, None, :],
        "shN": torch.zeros(n0, (a.sh_degree + 1) ** 2 - 1, 3, device=dev),
    }).to(dev)
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in params.items()})
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
                  for k, lr in lrs.items()}
    mean_sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / a.iters))

    # Per-camera pose deltas (axis-angle, translation) and per-frame exposure (gain, bias)
    pose_d = torch.nn.Parameter(torch.zeros(N, 6, device=dev))
    expo = torch.nn.Parameter(torch.zeros(N, 6, device=dev))
    extra_opt = torch.optim.Adam([{"params": [pose_d], "lr": 5e-4 if a.pose_opt else 0.0},
                                  {"params": [expo], "lr": 1e-3}])

    if a.strategy == "mcmc":
        strategy = MCMCStrategy(cap_max=max(a.cap, n0), refine_stop_iter=int(a.iters * 0.8),
                                refine_every=a.refine_every, verbose=False)
    else:
        strategy = DefaultStrategy(absgrad=True, grow_grad2d=0.0008, refine_stop_iter=int(a.iters * 0.6),
                                   reset_every=3000, verbose=False)
        a.opacity_reg = 0.0
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()

    def cam(i, refine=True):
        c2w = c2w0[i]
        if refine:
            R = so3_exp(pose_d[i, :3])
            c2w = torch.cat([torch.cat([c2w[:3, :3] @ R, (c2w[:3, 3] + pose_d[i, 3:] * scene_scale * 0.1)[:, None]], 1),
                             c2w[3:]], 0)
        return torch.linalg.inv(c2w)

    def render(i, sh_deg, refine=True):
        out, alpha, info = rasterization(
            params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), torch.cat([params["sh0"], params["shN"]], 1),
            cam(i, refine)[None], Ks[i][None], W, H, sh_degree=sh_deg, render_mode="RGB+ED",
            packed=False, near_plane=0.01 * scene_scale / 10, absgrad=a.strategy == "default")
        return out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0], info

    def carve(step):
        """A splat in front of a confidently observed surface, in several views, is floating in empty space."""
        if depth_gt is None or not a.carve:
            return
        with torch.no_grad():
            X = params["means"]
            free = torch.zeros(len(X), device=dev)
            seen = torch.zeros(len(X), device=dev)
            for k in train_ids.tolist():
                V = cam(k)
                pc = X @ V[:3, :3].T + V[:3, 3]
                z = pc[:, 2]
                u = (Ks[k, 0, 0] * pc[:, 0] / z.clamp_min(1e-6) + Ks[k, 0, 2]).long()
                v = (Ks[k, 1, 1] * pc[:, 1] / z.clamp_min(1e-6) + Ks[k, 1, 2]).long()
                inb = (z > 1e-3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
                idx = torch.nonzero(inb).squeeze(1)
                uu, vv = u[idx], v[idx]
                ok = depth_ok[k][vv, uu]
                dp = depth_gt[k][vv, uu]
                seen[idx] += ok.float()
                free[idx] += (ok & (z[idx] < 0.8 * dp)).float()
            floater = (free >= 3) & (free > 0.3 * seen)
            # Space the phone moved through is empty: kill splats right at the capture path
            cams = torch.stack([torch.linalg.inv(cam(k))[:3, 3] for k in range(N)])
            clear = 0.15 * float(depth_gt[depth_ok].median())
            for c0 in range(0, len(X), 200_000):
                dmin = torch.cdist(X[c0:c0 + 200_000], cams).min(1).values
                floater[c0:c0 + 200_000] |= dmin < clear
            if a.strategy == "mcmc":
                params["opacities"].data[floater] = -12.0  # dead: MCMC relocates it onto real surfaces
            else:
                from gsplat.strategy.ops import remove
                remove(params, optimizers, state, floater)
            print(f"[train] carving at step {step}: {int(floater.sum()):,} floaters in free space", flush=True)

    gt_all = images.float() / 255.0
    train_ids = torch.tensor([k for k in range(N) if not a.holdout or k % a.holdout], dtype=torch.long)
    test_ids = [k for k in range(N) if a.holdout and k % a.holdout == 0]
    order = train_ids[torch.randperm(len(train_ids))]
    prev_i = int(order[0])
    last = time.time()
    for step in range(a.iters):
        i = int(order[step % len(order)])
        if step % len(order) == len(order) - 1:
            order = train_ids[torch.randperm(len(train_ids))]
        sh_deg = min(a.sh_degree, step // 1000)
        rgb_r, depth_r, alpha_r, info = render(i, sh_deg)
        e = expo[i]
        rgb_r = rgb_r * (1 + e[:3]) + e[3:]
        gt = gt_all[i]
        l1 = (rgb_r - gt).abs().mean()
        ss = 1 - ssim(rgb_r.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], data_range=1.0, size_average=True)
        loss = 0.8 * l1 + 0.2 * ss
        if depth_gt is not None and a.depth_weight > 0:
            m = depth_ok[i] & (alpha_r > 0.5)
            if m.any():
                w = a.depth_weight * (max(0.1, 1 - step / a.iters) if a.depth_decay else 1.0)
                loss = loss + w * ((depth_r[m] - depth_gt[i][m]).abs() / depth_gt[i][m].clamp_min(1e-3)).mean()
        sc = torch.exp(params["scales"])
        loss = loss + a.opacity_reg * torch.sigmoid(params["opacities"]).mean() + a.scale_reg * sc.mean() / scene_scale
        if a.flat_weight > 0:  # thin discs hug surfaces; needles and blobs float
            loss = loss + a.flat_weight * 0.01 * sc.min(dim=-1).values.mean() / scene_scale
        if a.binarize > 0 and step > int(a.iters * 0.7):  # late: solid splats rasterise slower
            o = torch.sigmoid(params["opacities"]).clamp(1e-4, 1 - 1e-4)
            loss = loss + a.binarize * (-(o * torch.log(o) + (1 - o) * torch.log(1 - o))).mean()
        loss = loss + 1e-3 * (expo[i] ** 2).sum() + 1e-2 * (pose_d[i] ** 2).sum()

        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        for o in optimizers.values():
            o.step()
            o.zero_grad(set_to_none=True)
        extra_opt.step()
        extra_opt.zero_grad(set_to_none=True)
        mean_sched.step()
        if a.strategy == "mcmc":
            strategy.step_post_backward(params, optimizers, state, step, info, lr=mean_sched.get_last_lr()[0])
        else:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
            if len(params["means"]) > a.cap:  # keep the budget: drop the faintest
                with torch.no_grad():
                    from gsplat.strategy.ops import remove
                    op = torch.sigmoid(params["opacities"])
                    drop = torch.zeros_like(op, dtype=torch.bool)
                    drop[op.argsort()[: len(op) - a.cap]] = True
                    remove(params, optimizers, state, drop)

        if step in (int(a.iters * 0.3), int(a.iters * 0.5), int(a.iters * 0.7), int(a.iters * 0.9), a.iters - 1):
            carve(step)
        if step % 100 == 0 or step == a.iters - 1:
            el = time.time() - t_start
            eta = el / (step + 1) * (a.iters - step - 1)
            print(f"step {step}/{a.iters} ({100 * (step + 1) / a.iters:.2f}%) loss {loss.item():.4f} "
                  f"l1 {l1.item():.4f} splats {len(params['means']):,} eta {eta:.0f}s", flush=True)
        if a.preview_dir and (step % a.preview_every == 0 or step == a.iters - 1) and time.time() - last > 2:
            last = time.time()
            with torch.no_grad():
                j = prev_i
                r, d, _, _ = render(j, sh_deg)
                dn = d / (torch.quantile(d[d > 0], 0.98) if (d > 0).any() else 1)
                dviz = torch.stack([dn.clamp(0, 1)] * 3, -1)
                tile = torch.cat([gt_all[j], r.clamp(0, 1), dviz], 1)
                im = Image.fromarray((tile.cpu().numpy() * 255).astype(np.uint8))
                im.thumbnail((1500, 400))
                os.makedirs(a.preview_dir, exist_ok=True)
                im.save(os.path.join(a.preview_dir, "train.tmp.jpg"), quality=80)
                os.replace(os.path.join(a.preview_dir, "train.tmp.jpg"), os.path.join(a.preview_dir, "train.jpg"))
                with open(os.path.join(a.preview_dir, "train.json"), "w") as f:
                    json.dump({"step": step, "iters": a.iters, "splats": len(params["means"]),
                               "loss": round(loss.item(), 4), "frame": names[j]}, f)
            prev_i = (prev_i + max(1, N // 17)) % N

    with torch.no_grad():
        psnr = []
        for k in range(N):
            r, _, _, _ = render(k, min(a.sh_degree, a.iters // 1000))
            r = r * (1 + expo[k, :3]) + expo[k, 3:]
            psnr.append(float(-10 * torch.log10(((r.clamp(0, 1) - gt_all[k]) ** 2).mean())))
        tr = [psnr[k] for k in train_ids.tolist()]
        print(f"[train] mean PSNR over {len(tr)} training frames: {np.mean(tr):.2f} dB (worst {np.min(tr):.2f})", flush=True)
        # how well it fits the frames it trained on, with its own refined poses and exposure: low here means the
        # optimisation itself averages detail away (pose error, over-regularisation), not a lack of steps
        fit = []
        for k in train_ids[torch.linspace(0, len(train_ids) - 1, min(12, len(train_ids))).long()].tolist():
            r, _, _, _ = render(k, min(a.sh_degree, a.iters // 1000), refine=True)
            r = r * (1 + expo[k, :3]) + expo[k, 3:]
            fit.append(float(-10 * torch.log10(((r.clamp(0, 1) - gt_all[k]) ** 2).mean())))
        print(f"[train] training-view PSNR (refined poses): {np.mean(fit):.2f} dB · pose refinement moved cameras "
              f"{float(pose_d[:, 3:].norm(dim=1).mean() * scene_scale * 0.1 * 100):.1f} cm, "
              f"{float(np.degrees(pose_d[:, :3].norm(dim=1).mean().item())):.2f}° on average", flush=True)
        if test_ids:  # unseen frames: exposure of the nearest training frame, unrefined pose
            te = []
            for k in test_ids:
                r, _, _, _ = render(k, min(a.sh_degree, a.iters // 1000), refine=False)
                nb = k + 1 if k + 1 < N else k - 1
                r = r * (1 + expo[nb, :3]) + expo[nb, 3:]
                te.append(float(-10 * torch.log10(((r.clamp(0, 1) - gt_all[k]) ** 2).mean())))
            print(f"[train] held-out PSNR over {len(te)} unseen frames: {np.mean(te):.2f} dB", flush=True)
        op = torch.sigmoid(params["opacities"])
        keep = op > 0.01
        shN = params["shN"][keep]
        g = Gaussians(params["means"][keep].cpu().numpy(), torch.exp(params["scales"][keep]).cpu().numpy(),
                      F.normalize(params["quats"][keep], dim=-1).cpu().numpy(), op[keep].cpu().numpy(),
                      np.clip((0.5 + SH_C0 * params["sh0"][keep, 0]).cpu().numpy(), 0, 1),
                      shN.transpose(1, 2).reshape(len(shN), -1).cpu().numpy())
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        save_gaussians_ply(a.out, g)
        # Refined poses back into transforms.json (original kept), so the space builder sees the same cameras
        tf = os.path.join(a.data, "transforms.json")
        orig = os.path.join(a.data, "transforms_initial.json")
        if not os.path.exists(orig):
            os.replace(tf, orig)
        for k, fr in enumerate(frames):
            c2w = torch.linalg.inv(cam(k)).cpu().numpy().astype(np.float64)
            c2w[:3, 1:3] *= -1  # OpenCV -> OpenGL
            fr["transform_matrix"] = c2w.tolist()
        meta["frames"] = frames
        with open(tf, "w") as f:
            json.dump(meta, f, indent=1)
    print(f"[train] {len(g.means):,} splats -> {a.out} in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
