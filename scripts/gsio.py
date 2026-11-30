"""
gsio.py — Minimal, dependency-free (numpy only) I/O for 3D Gaussian Splatting PLY files.

Reads the standard 3DGS / nerfstudio `splat.ply` layout:
    x y z [nx ny nz] f_dc_0..2 [f_rest_*] opacity scale_0..2 rot_0..3
(opacity is a logit, scales are log-scales, rot is a w-first quaternion).
"""

import numpy as np

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}

SH_C0 = 0.28209479177387814


def read_ply(path):
    """Return a numpy structured array with the vertex element of a binary PLY."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt, props, count, in_vertex = None, [], 0, False
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    count = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError("list properties in vertex element are not supported")
                props.append((parts[2], _PLY_TYPES[parts[1]]))
        if fmt == "binary_little_endian":
            endian = "<"
        elif fmt == "binary_big_endian":
            endian = ">"
        else:
            raise ValueError(f"Unsupported PLY format '{fmt}' (need binary)")
        dtype = np.dtype([(name, endian + t) for name, t in props])
        return np.fromfile(f, dtype=dtype, count=count)


def write_ply(path, arrays):
    """Write a binary little-endian PLY from an ordered dict of {name: float32 1-D array}."""
    names = list(arrays.keys())
    n = len(arrays[names[0]])
    dtype = np.dtype([(k, "<f4") for k in names])
    out = np.empty(n, dtype=dtype)
    for k in names:
        out[k] = arrays[k]
    header = "ply\nformat binary_little_endian 1.0\n"
    header += f"element vertex {n}\n"
    header += "".join(f"property float {k}\n" for k in names)
    header += "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        out.tofile(f)


class Gaussians:
    """Gaussian parameters in activated form (linear scale, [0,1] opacity, RGB)."""

    def __init__(self, means, scales, quats, opacity, rgb, sh_rest=None):
        self.means = means.astype(np.float32)      # (N,3)
        self.scales = scales.astype(np.float32)    # (N,3) linear
        self.quats = quats.astype(np.float32)      # (N,4) w,x,y,z normalised
        self.opacity = opacity.astype(np.float32)  # (N,)  0..1
        self.rgb = rgb.astype(np.float32)          # (N,3)  0..1 (DC colour)
        self.sh_rest = sh_rest                     # (N,K) or None

    def __len__(self):
        return len(self.means)

    def subset(self, mask):
        return Gaussians(self.means[mask], self.scales[mask], self.quats[mask],
                         self.opacity[mask], self.rgb[mask],
                         None if self.sh_rest is None else self.sh_rest[mask])


def load_gaussians(path):
    v = read_ply(path)
    names = v.dtype.names
    means = np.stack([v["x"], v["y"], v["z"]], 1)
    n = len(means)
    if "scale_0" in names:
        scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1))
    else:
        scales = np.full((n, 3), 0.01, np.float32)
    if "rot_0" in names:
        quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1)
        quats /= np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12
    else:
        quats = np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1))
    if "opacity" in names:
        opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
    else:
        opacity = np.ones(n, np.float32)
    if "f_dc_0" in names:
        rgb = 0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)
    elif "red" in names:
        rgb = np.stack([v["red"], v["green"], v["blue"]], 1) / 255.0
    else:
        rgb = np.full((n, 3), 0.7, np.float32)
    rest = sorted([k for k in names if k.startswith("f_rest_")], key=lambda s: int(s[7:]))
    sh_rest = np.stack([v[k] for k in rest], 1) if rest else None
    # DC can legitimately exceed [0,1]; clamp only the evaluated colour/compact export.
    return Gaussians(means, scales, quats, opacity, rgb, sh_rest)


def save_gaussians_ply(path, g):
    """Save in the standard 3DGS PLY layout (logit opacity, log scale)."""
    eps = 1e-6
    op = np.clip(g.opacity, eps, 1 - eps)
    dc = (g.rgb - 0.5) / SH_C0
    arrays = {
        "x": g.means[:, 0], "y": g.means[:, 1], "z": g.means[:, 2],
        "f_dc_0": dc[:, 0], "f_dc_1": dc[:, 1], "f_dc_2": dc[:, 2],
    }
    if g.sh_rest is not None:
        for i in range(g.sh_rest.shape[1]):
            arrays[f"f_rest_{i}"] = g.sh_rest[:, i]
    arrays["opacity"] = np.log(op / (1 - op))
    for i in range(3):
        arrays[f"scale_{i}"] = np.log(np.maximum(g.scales[:, i], 1e-8))
    for i in range(4):
        arrays[f"rot_{i}"] = g.quats[:, i]
    write_ply(path, arrays)


def save_splat(path, g):
    """Write the compact antimatter15 `.splat` format (32 bytes/splat, no higher-order SH).

    Splats are sorted by importance (volume * opacity) so progressive loaders show
    the most significant splats first.
    """
    importance = -(g.scales.prod(1) * g.opacity)
    order = np.argsort(importance)
    n = len(order)
    buf = np.zeros(n, dtype=[("pos", "<f4", 3), ("scale", "<f4", 3),
                             ("rgba", "u1", 4), ("rot", "u1", 4)])
    buf["pos"] = g.means[order]
    buf["scale"] = g.scales[order]
    rgba = np.concatenate([g.rgb[order], g.opacity[order, None]], 1)
    buf["rgba"] = np.clip(rgba * 255.0 + 0.5, 0, 255).astype(np.uint8)
    q = g.quats[order]
    buf["rot"] = np.clip(q * 128.0 + 128.0, 0, 255).astype(np.uint8)
    buf.tofile(path)


def quat_from_matrix(R):
    """Rotation matrix (3x3) -> quaternion (w,x,y,z)."""
    m = R
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x = 0.25 * s, (m[2, 1] - m[1, 2]) / s
        y, z = (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x = (m[2, 1] - m[1, 2]) / s, 0.25 * s
        y, z = (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s
        y, z = 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s
        y, z = (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z], np.float64)
    return q / np.linalg.norm(q)


def quat_mul(a, b):
    """Hamilton product a*b; a is (4,), b is (N,4), both w-first."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], 1)


def transform_gaussians(g, R, t, s):
    """Apply x' = s * R @ x + t to every Gaussian (rotating orientations, scaling sizes).

    Higher-order SH are dropped because they would need rotating too; the web viewer
    only uses the DC colour.
    """
    means = (s * (g.means.astype(np.float64) @ R.T)) + t
    q = quat_mul(quat_from_matrix(R), g.quats.astype(np.float64))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return Gaussians(means, g.scales * s, q, g.opacity, g.rgb, None)
