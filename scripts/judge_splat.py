#!/usr/bin/env python3
"""
judge_splat.py — how good does a trained splat look, judged against the video it came from.

    python scripts/judge_splat.py --ply work/x/splat.ply --data work/x/processed --out judge/x [--views 8]

Renders the splat (in processed/ coordinates, i.e. straight from scripts/train_splat.py) from real video cameras at
full frame resolution and compares with the frames:
  * detail ratio  Laplacian energy of the render / of the photo, on the photo's textured pixels. 1.0 = as sharp as
                  the video; blur pulls it down; noise and floaters can push it above 1. This is the sharpness number.
  * PSNR          colour and content fidelity on the same views (training cameras, so pose error is small)
  * coverage      share of pixels the splat renders opaquely (holes, missing walls)
Writes judge.json and mosaic.jpg (photo | render, with a 3x zoom of the most textured region of each view).
Held-out PSNR (train_splat.py --holdout) under-rewards sharpness: it is dominated by pose error on unseen views.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gsio import load_gaussians  # noqa: E402

SH_C0 = 0.28209479177387814


def laplacian_energy(img):
    """Mean |Laplacian| per pixel of an (H, W) grey image tensor."""
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=img.dtype, device=img.device)[None, None]
    return F.conv2d(img[None, None], k, padding=1)[0, 0].abs()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--data", required=True, help="processed/ (transforms.json + images)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    from gsplat import rasterization
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)

    g = load_gaussians(a.ply)
    deg = 0
    colors = torch.tensor((g.rgb - 0.5) / SH_C0, device=dev)[:, None, :]
    if g.sh_rest is not None and g.sh_rest.shape[1] >= 9:                       # (N, 3*K) channel-major from save_ply
        K = g.sh_rest.shape[1] // 3
        rest = torch.tensor(g.sh_rest, device=dev).reshape(len(g), 3, K).transpose(1, 2)
        colors = torch.cat([colors, rest], 1)
        deg = int(round((K + 1) ** 0.5)) - 1
    means, quats = torch.tensor(g.means, device=dev), torch.tensor(g.quats, device=dev)
    scales, opac = torch.tensor(g.scales, device=dev), torch.tensor(g.opacity, device=dev)

    meta = json.load(open(os.path.join(a.data, "transforms.json")))
    frames = sorted(meta["frames"], key=lambda fr: fr["file_path"])
    pick = np.unique(np.linspace(0, len(frames) - 1, a.views).astype(int))
    rows, stats = [], []
    for i in pick:
        fr = frames[i]
        im = Image.open(os.path.join(a.data, fr["file_path"])).convert("RGB")
        W, H = im.size
        gget = lambda k: fr.get(k, meta.get(k))  # noqa: E731
        K = torch.tensor([[gget("fl_x"), 0, gget("cx")], [0, gget("fl_y"), gget("cy")], [0, 0, 1]], dtype=torch.float32,
                         device=dev)
        sx, sy = W / float(gget("w") or W), H / float(gget("h") or H)
        K[0] *= sx
        K[1] *= sy
        c2w = np.array(fr["transform_matrix"], np.float64)
        c2w[:3, 1:3] *= -1                                                       # OpenGL -> OpenCV
        view = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)
        with torch.no_grad():
            out, alpha, _ = rasterization(means, quats, scales, opac, colors, view[None], K[None], W, H,
                                          sh_degree=deg, render_mode="RGB")
        r = out[0].clamp(0, 1)
        gt = torch.tensor(np.asarray(im), dtype=torch.float32, device=dev) / 255.0
        grey = lambda x: (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])  # noqa: E731
        lg, lr = laplacian_energy(grey(gt)), laplacian_energy(grey(r))
        tex = lg > torch.quantile(lg.flatten()[::7], 0.6)                         # where the photo has detail
        detail = float(lr[tex].mean() / lg[tex].mean().clamp_min(1e-6))
        psnr = float(-10 * torch.log10(((r - gt) ** 2).mean()))
        cover = float((alpha[0, ..., 0] > 0.5).float().mean())
        stats.append({"frame": os.path.basename(fr["file_path"]), "detail": round(detail, 3), "psnr": round(psnr, 2),
                      "coverage": round(cover, 3)})
        # zoom: the most textured 1/6-width window of the photo
        tw, th = W // 6, H // 6
        e = F.avg_pool2d(lg[None, None], (th, tw), stride=(th // 2, tw // 2))[0, 0]
        yy, xx = np.unravel_index(int(e.argmax()), e.shape)
        y0, x0 = yy * (th // 2), xx * (tw // 2)
        rim = Image.fromarray((r.cpu().numpy() * 255).astype(np.uint8))
        crop = lambda img: img.crop((x0, y0, x0 + tw, y0 + th)).resize((tw * 3, th * 3), Image.NEAREST)  # noqa: E731
        s = 0.5
        row = Image.new("RGB", (int(W * s) * 2 + tw * 3 * 2, max(int(H * s), th * 3)), "white")
        row.paste(im.resize((int(W * s), int(H * s))), (0, 0))
        row.paste(rim.resize((int(W * s), int(H * s))), (int(W * s), 0))
        row.paste(crop(im), (int(W * s) * 2, 0))
        row.paste(crop(rim), (int(W * s) * 2 + tw * 3, 0))
        ImageDraw.Draw(row).text((8, 8), f"{stats[-1]['frame']}  detail {detail:.2f}  PSNR {psnr:.1f}", fill=(255, 0, 0))
        rows.append(row)
    mos = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
    y = 0
    for r_ in rows:
        mos.paste(r_, (0, y))
        y += r_.height
    mos.save(os.path.join(a.out, "mosaic.jpg"), quality=88)
    summary = {"label": a.label, "ply": a.ply, "splats": len(g), "sh_degree": deg,
               "detail_ratio": round(float(np.mean([s_["detail"] for s_ in stats])), 3),
               "psnr": round(float(np.mean([s_["psnr"] for s_ in stats])), 2),
               "coverage": round(float(np.mean([s_["coverage"] for s_ in stats])), 3), "views": stats}
    json.dump(summary, open(os.path.join(a.out, "judge.json"), "w"), indent=1)
    print(f"[judge] {a.label or a.ply}: detail {summary['detail_ratio']:.2f} (1 = as sharp as the video) · "
          f"PSNR {summary['psnr']:.2f} dB · coverage {summary['coverage']:.0%} · {len(g):,} splats", flush=True)


if __name__ == "__main__":
    main()
