"""Compare trained radiance, DC-only radiance, and the published scene at identical cameras.

Invoked by the server's space stage so the audit is visible in the job log.
The evenly spaced Nerfstudio split is reconstructed explicitly; evaluation views
are reported separately from training views. Metrics measure this input video,
not parity with an independently trained reference whose cameras are unknown.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from gsplat import rasterization

from build_space import load_cameras
from gsio import load_gaussians, SH_C0


def tensors(g):
    dc = ((g.rgb - 0.5) / SH_C0)[:, None, :]
    rest = g.sh_rest.reshape(len(g), 3, -1).transpose(0, 2, 1) if g.sh_rest is not None else None
    colors = np.concatenate([dc, rest], 1) if rest is not None else dc
    result = {k: torch.tensor(v, device="cuda", dtype=torch.float32) for k, v in
              dict(means=g.means, quats=g.quats, scales=g.scales, opacities=g.opacity, colors=colors).items()}
    result["sh_degree"] = int(round(colors.shape[1] ** 0.5)) - 1
    return result


def audit_target(data_dir, metadata, frame, rectify):
    """Load the reference pixels with the same perspective distortion model as training."""
    with Image.open(data_dir / frame["file_path"]) as source:
        w0, h0 = source.size
        w, h = 800, round(h0 * 800 / w0)
        image = np.array(source.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
    get = lambda key: frame.get(key, metadata.get(key))
    sx, sy = w / get("w"), h / get("h")
    intrinsics = np.array([[get("fl_x") * sx, 0, get("cx") * sx],
                           [0, get("fl_y") * sy, get("cy") * sy], [0, 0, 1]], dtype=np.float32)
    valid = None
    if frame.get("mask_path"):
        with Image.open(data_dir / frame["mask_path"]) as mask:
            valid = torch.from_numpy(np.array(mask.convert("L").resize((w, h), Image.Resampling.NEAREST)) > 127)
    distortion = np.array([get(key) or 0 for key in ("k1", "k2", "k3", "k4", "p1", "p2")])
    if rectify and np.any(distortion):
        from nerfstudio.cameras.cameras import Cameras, CameraType
        from nerfstudio.data.datamanagers.full_images_datamanager import _undistort_image
        camera = Cameras(camera_to_worlds=torch.eye(4)[:3], fx=intrinsics[0, 0].item(),
                         fy=intrinsics[1, 1].item(), cx=intrinsics[0, 2].item(),
                         cy=intrinsics[1, 2].item(), width=w, height=h, camera_type=CameraType.PERSPECTIVE)
        reference = {"mask": valid} if valid is not None else {}
        intrinsics, image, valid = _undistort_image(camera, distortion, reference, image, intrinsics)
    h, w = image.shape[:2]
    return image, intrinsics, valid.reshape(h, w) if valid is not None else torch.ones((h, w), dtype=torch.bool)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ply", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--training-dir", required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((Path(a.data) / "transforms.json").read_text())
    frames = sorted(data["frames"], key=lambda f: f["file_path"])
    # load_cameras uses file order; index by file name after sorting.
    pos, up, fwd = load_cameras(a.data, a.training_dir)
    index = {fr["file_path"]: i for i, fr in enumerate(data["frames"])}
    n = len(frames)
    train = set(np.linspace(0, n - 1, int(np.ceil(n * 0.9)), dtype=int))
    held = [i for i in range(n) if i not in train]
    picks = [(int(i), "train") for i in np.linspace(0, n - 1, 4, dtype=int) if i in train]
    if held:
        picks += [(held[int(i)], "heldout")
                  for i in np.linspace(0, len(held) - 1, min(4, len(held)), dtype=int)]
    manifest = json.loads((Path(a.scene) / "scene.json").read_text())
    world = np.asarray(manifest["pipeline"]["splatToWorld"])
    source = tensors(load_gaussians(a.ply))
    if manifest["splat"].endswith(".ply"):
        published = tensors(load_gaussians(str(Path(a.scene) / manifest["splat"])))
        pub_camera = np.linalg.inv(np.asarray(manifest["splatTransform"])) @ world
        pub_scale = float(np.cbrt(np.linalg.det(pub_camera[:3, :3])))
    else:
        from gsio import Gaussians
        raw = np.fromfile(Path(a.scene) / manifest["splat"], dtype=[("p", "<f4", 3), ("s", "<f4", 3),
                         ("c", "u1", 4), ("q", "u1", 4)])
        q = (raw["q"].astype(np.float32) - 128) / 128
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
        published = tensors(Gaussians(raw["p"], raw["s"], q, raw["c"][:, 3] / 255, raw["c"][:, :3] / 255))
        pub_camera, pub_scale = world, float(np.cbrt(np.linalg.det(world[:3, :3])))
    stats, rows = [], []
    rectify = manifest.get("rasterizeMode") == "antialiased" and data.get("camera_model") in (
        "OPENCV", "SIMPLE_RADIAL", "RADIAL", "PINHOLE", "SIMPLE_PINHOLE")
    for i, split in picks:
        fr = frames[i]
        image, intrinsics, valid = audit_target(Path(a.data), data, fr, rectify)
        h, w = image.shape[:2]
        gt = torch.tensor(image, dtype=torch.float32, device="cuda") / 255
        valid = valid.to("cuda")
        K = torch.tensor(intrinsics, device="cuda")
        j = index[fr["file_path"]]
        camera = np.eye(4)
        camera[:3, :3] = np.column_stack([np.cross(fwd[j], up[j]), up[j], -fwd[j]])
        camera[:3, 3] = pos[j]
        record = {"frame": fr["file_path"], "split": split}
        row = Image.new("RGB", (4 * w, h + 25))
        row.paste(Image.fromarray(image), (0, 25))
        ImageDraw.Draw(row).text((4, 4), f"Video: {i} ({split})", fill="white")
        for column, (label, model, matrix, scale) in enumerate([
            ("raw_sh", source, np.eye(4), 1.0), ("raw_dc", source, np.eye(4), 1.0),
            ("published", published, pub_camera, pub_scale)], start=1):
            c = matrix @ camera
            c[:3, :3] /= scale
            c = c @ np.diag([1, -1, -1, 1])
            view = torch.tensor(np.linalg.inv(c), dtype=torch.float32, device="cuda")
            kwargs = dict(model)
            if label == "raw_dc":
                kwargs["colors"] = model["colors"][:, :1]
                kwargs["sh_degree"] = 0
            with torch.no_grad():
                rgb, _, _ = rasterization(**kwargs, viewmats=view[None], Ks=K[None], width=w, height=h,
                                           near_plane=0.01 * scale, far_plane=1e10 * scale, packed=False,
                                           rasterize_mode=manifest.get("rasterizeMode", "classic"))
            rgb = rgb[0].clamp(0, 1)
            mse = ((rgb - gt) ** 2).mean()
            crop = (slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4))
            record[label] = {"psnr": float(-10 * torch.log10(mse)),
                             "static_psnr": float(-10 * torch.log10(((rgb[valid] - gt[valid]) ** 2).mean())),
                             "centre_psnr": float(-10 * torch.log10(((rgb[crop] - gt[crop]) ** 2).mean()))}
            row.paste(Image.fromarray((rgb.cpu().numpy() * 255).astype(np.uint8)), (column * w, 25))
            ImageDraw.Draw(row).text((column * w + 4, 4), f"{label}: {record[label]['psnr']:.2f} dB", fill="white")
        rows.append(row)
        stats.append(record)
    summary = {"views": stats, "resolution": [w, h], "source_splats": len(source["means"]),
               "published_splats": len(published["means"]), "splits": {}}
    for split in ("train", "heldout"):
        selected = [v for v in stats if v["split"] == split]
        if selected:
            summary["splits"][split] = {k: {metric: round(float(np.mean([v[k][metric] for v in selected])), 3)
                                            for metric in ("psnr", "centre_psnr", "static_psnr")}
                                       for k in ("raw_sh", "raw_dc", "published")}
    if manifest.get("splatTransform") is not None:
        deltas = {split: round(metrics["published"]["psnr"] - metrics["raw_sh"]["psnr"], 6)
                  for split, metrics in summary["splits"].items()}
        summary["export_check"] = {"psnr_delta_db": deltas,
                                   "passed": summary["source_splats"] == summary["published_splats"]
                                   and all(abs(delta) < 0.05 for delta in deltas.values())}
    mosaic = Image.new("RGB", (max(row.width for row in rows), sum(row.height for row in rows)))
    y = 0
    for row in rows:
        mosaic.paste(row, (0, y))
        y += row.height
    mosaic.save(out / "quality.jpg", quality=90)
    (out / "quality.json").write_text(json.dumps(summary, indent=2))
    print("[quality] " + json.dumps(summary["splits"]), flush=True)
    if summary.get("export_check", {}).get("passed") is False:
        raise RuntimeError("Photographic export changed the trained radiance; inspect quality.json")


if __name__ == "__main__":
    main()
