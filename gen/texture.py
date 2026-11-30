"""
texture.py — real photo textures for the composed scene (shell, objects, panels).

Vertex colours on 10-40k-face meshes can only carry blotches. Here every mesh gets a UV atlas (xatlas) and a texture
image baked from the video frames:
  * texels are rasterised in UV space to get their 3D position and normal
  * for every frame the whole composed scene is rasterised with that frame's camera (nvdiffrast) — a depth buffer and
    an owner buffer (which mesh is visible at each pixel), so visibility and occlusion between objects are exact
  * a texel takes the pixel colour of each frame that truly sees it (depth agrees, the pixel belongs to its mesh, and
    for objects the pixel is inside that object's own segmentation mask in that frame); walls/floor/ceiling never take
    pixels inside an object mask
  * views are weighted by viewing angle and distance, raised to a power so the best view dominates (sharp, not an
    average of slightly misaligned photos)
  * texels no frame saw (backs, undersides) and the gutters between charts are filled push-pull from what was seen
"""

import io

import numpy as np
import torch
import trimesh
from PIL import Image



def _pow2(x, lo, hi):
    return int(min(hi, max(lo, 2 ** int(np.ceil(np.log2(max(x, 1)))))))


def unwrap(mesh, texel_m, max_size):
    """xatlas UV atlas. Returns (mesh with split vertices, uv, texture size)."""
    import xatlas
    vmap, faces, uv = xatlas.parametrize(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32))
    m = trimesh.Trimesh(np.asarray(mesh.vertices)[vmap], faces, process=False)
    size = _pow2(np.sqrt(max(mesh.area, 1e-6) / texel_m ** 2 / 0.6), 128, max_size)
    return m, uv.astype(np.float32), size


def push_pull(img, known):
    """Fill unknown texels from known ones across scales (classic push-pull)."""
    if known.all() or not known.any():
        return img
    levels = [(img * known[..., None], known.astype(np.float32))]
    while min(levels[-1][1].shape) > 2:
        c, w = levels[-1]
        H, W = w.shape
        h2, w2 = (H + 1) // 2, (W + 1) // 2
        cp = np.zeros((h2 * 2, w2 * 2, 3), np.float32); cp[:H, :W] = c
        wp = np.zeros((h2 * 2, w2 * 2), np.float32); wp[:H, :W] = w
        cs = cp.reshape(h2, 2, w2, 2, 3).sum((1, 3))
        ws = wp.reshape(h2, 2, w2, 2).sum((1, 3))
        levels.append((cs, ws))
    filled = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)[..., None]
    for c, w in reversed(levels[:-1]):
        H, W = w.shape
        up = np.repeat(np.repeat(filled, 2, 0), 2, 1)[:H, :W]
        own = c / np.maximum(w, 1e-6)[..., None]
        filled = np.where((w > 0)[..., None], own, up)
    return np.where(known[..., None], img, filled)


class TextureBaker:
    def __init__(self, frames, T, width=960, every=1, power=3.0):
        import nvdiffrast.torch as dr
        self.dr = dr
        self.ctx = dr.RasterizeCudaContext()
        self.frames = frames[::every]
        self.Tinv = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device="cuda")
        self.width, self.power = width, power

    def _frame_hits(self, fr, atl, V, Fall, owner_f, names, masks):
        """Texels of every atlas that this frame truly sees: [(atlas index, texel idx, pixel colour, weight)]."""
        dr = self.dr
        img = Image.open(fr["path"]).convert("RGB")
        W0, H0 = img.size
        Wr, Hr = self.width, int(round(H0 * self.width / W0 / 8) * 8)
        img_t = torch.tensor(np.asarray(img.resize((Wr, Hr), Image.BILINEAR)), dtype=torch.float32, device="cuda")
        w2c = torch.tensor(np.linalg.inv(fr["c2w"]), dtype=torch.float32, device="cuda")
        K = fr["K"]
        fx, fy = K[0, 0] * Wr / W0, K[1, 1] * Hr / H0
        cx, cy = K[0, 2] * Wr / W0, K[1, 2] * Hr / H0

        def project(P):
            pc = P @ w2c[:3, :3].T + w2c[:3, 3]
            Z = pc[:, 2]
            return fx * pc[:, 0] / Z.clamp_min(1e-5) + cx, fy * pc[:, 1] / Z.clamp_min(1e-5) + cy, Z
        u, v, Z = project(V)
        n_, f_ = 1e-3, 1e3
        clip = torch.stack([(2 * u / Wr - 1) * Z, (2 * v / Hr - 1) * Z, (f_ + n_) / (f_ - n_) * Z - 2 * f_ * n_ / (f_ - n_), Z], 1)
        clip[Z <= 1e-5] = torch.tensor([0, 0, -2.0, 1.0], device="cuda")
        rast, _ = dr.rasterize(self.ctx, clip[None].contiguous(), Fall, (Hr, Wr))
        zbuf, _ = dr.interpolate(Z[None, :, None].contiguous(), rast, Fall)
        zbuf = zbuf[0, ..., 0]
        tri = rast[0, ..., 3].long() - 1
        own_img = torch.where(tri >= 0, owner_f[tri.clamp_min(0)], torch.full_like(tri, -1))
        mk, allmask = {}, torch.zeros((Hr, Wr), dtype=torch.bool, device="cuda")
        for i, n in enumerate(names):
            m = masks.get(n, {}).get(fr["name"])
            if m is None:
                continue
            mm = torch.tensor(np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((Wr, Hr), Image.NEAREST)) > 0,
                              device="cuda")
            mm = torch.nn.functional.max_pool2d(mm[None, None].float(), 5, 1, 2)[0, 0] > 0  # dilate a little
            mk[i], allmask = mm, allmask | mm
        cam = torch.tensor(fr["c2w"][:3, 3], dtype=torch.float32, device="cuda")
        hits = []
        for i, a in enumerate(atl):
            pu, pv, pz = project(a["praw"])
            iu, iv = pu.long(), pv.long()
            ok = (pz > 1e-4) & (iu >= 0) & (iu < Wr) & (iv >= 0) & (iv < Hr)
            if not ok.any():
                continue
            idx = torch.nonzero(ok).squeeze(1)
            iu, iv, z = iu[idx], iv[idx], pz[idx]
            vis = (own_img[iv, iu] == i) & ((z - zbuf[iv, iu]).abs() < 0.01 + 0.01 * z)
            if a["kind"] == "shell":
                vis &= ~allmask[iv, iu]
            elif a["kind"] == "object" and i in mk:
                vis &= mk[i][iv, iu]
            if not vis.any():
                continue
            idx, iu, iv, z = idx[vis], iu[vis], iv[vis], z[vis]
            vd = torch.nn.functional.normalize(cam - a["praw"][idx], dim=-1)
            cos = (a["nraw"][idx] * vd).sum(-1).clamp_min(0)
            hits.append((i, idx, img_t[iv, iu], (cos / z.clamp_min(0.2)) ** self.power))
        return hits

    def bake(self, items, masks, texel={"shell": 0.025, "object": 0.008, "panel": 0.012},
             max_size={"shell": 4096, "object": 2048, "panel": 1024}, gain=None):
        """items: [(name, mesh, kind)] -> {name: (textured mesh, coverage)}"""
        dr = self.dr
        # 1. atlases and texel positions
        atl = []
        for name, mesh, kind in items:
            m, uv, size = unwrap(mesh, texel[kind], max_size[kind])
            uvc = torch.tensor(np.c_[uv * 2 - 1, np.zeros(len(uv)), np.ones(len(uv))], dtype=torch.float32, device="cuda")
            F = torch.tensor(m.faces, dtype=torch.int32, device="cuda")
            rast, _ = dr.rasterize(self.ctx, uvc[None].contiguous(), F, (size, size))
            Vw = torch.tensor(m.vertices, dtype=torch.float32, device="cuda")
            Nw = torch.tensor(m.vertex_normals, dtype=torch.float32, device="cuda")
            pos, _ = dr.interpolate(Vw[None], rast, F)
            nrm, _ = dr.interpolate(Nw[None], rast, F)
            valid = rast[0, ..., 3] > 0
            atl.append({"name": name, "kind": kind, "mesh": m, "uv": uv, "size": size, "valid": valid,
                        "pos": pos[0][valid], "nrm": torch.nn.functional.normalize(nrm[0][valid], dim=-1),
                        "acc": torch.zeros(int(valid.sum()), 3, device="cuda"),
                        "w": torch.zeros(int(valid.sum()), device="cuda")})
        # 2. the whole scene as one mesh in VGGT coordinates (cameras live there), with a per-face owner id
        V, Fl, own, off = [], [], [], 0
        for i, a in enumerate(atl):
            v = torch.tensor(a["mesh"].vertices, dtype=torch.float32, device="cuda")
            V.append(v @ self.Tinv[:3, :3].T + self.Tinv[:3, 3])
            Fl.append(torch.tensor(a["mesh"].faces, dtype=torch.int64, device="cuda") + off)
            own.append(torch.full((len(a["mesh"].faces),), i, device="cuda"))
            off += len(v)
        V, Fall, owner_f = torch.cat(V), torch.cat(Fl).int(), torch.cat(own)
        names = [a["name"] for a in atl]
        for a in atl:
            a["praw"] = a["pos"] @ self.Tinv[:3, :3].T + self.Tinv[:3, 3]
            a["nraw"] = torch.nn.functional.normalize(a["nrm"] @ self.Tinv[:3, :3].T, dim=-1)
        # 3. every frame, twice: pass 0 bakes; pass 1 corrects each frame's exposure (phone auto-exposure changes
        #    brightness frame to frame, which the best-view weighting would turn into a patchwork) against pass 0
        lumw = torch.tensor([0.2126, 0.7152, 0.0722], device="cuda")
        prev = None
        for pass_i in (0, 1):
            for a in atl:
                a["acc"].zero_()
                a["w"].zero_()
            for fr in self.frames:
                hits = self._frame_hits(fr, atl, V, Fall, owner_f, names, masks)
                g = 1.0
                if pass_i == 1:
                    num, den = [], []
                    for i, idx, col, w in hits:
                        ok = prev[i][1][idx]
                        if ok.any():
                            num.append(prev[i][0][idx][ok] @ lumw)
                            den.append(col[ok] @ lumw)
                    if num:
                        r = torch.cat(num) / torch.cat(den).clamp_min(1.0)
                        g = float(r.median().clamp(0.6, 1.7)) if len(r) > 50 else 1.0
                for i, idx, col, w in hits:
                    atl[i]["acc"].index_add_(0, idx, col * g * w[:, None])
                    atl[i]["w"].index_add_(0, idx, w)
            prev = []
            for a in atl:
                seen = a["w"] > 1e-12
                c = torch.zeros_like(a["acc"])
                c[seen] = a["acc"][seen] / a["w"][seen, None]
                prev.append((c, seen))
        # 4. textures (one exposure gain for everything, from the room's bright surfaces)
        if gain == "auto":
            sh = [a for a in atl if a["kind"] == "shell"]
            gain = 1.0
            if sh and (sh[0]["w"] > 1e-12).any():
                c = sh[0]["acc"][sh[0]["w"] > 1e-12] / sh[0]["w"][sh[0]["w"] > 1e-12, None]
                lum = (c @ torch.tensor([0.2126, 0.7152, 0.0722], device="cuda")).cpu().numpy()
                gain = float(np.clip(225.0 / max(np.percentile(lum, 95), 1.0), 1.0, 1.6))
        self.gain = gain or 1.0
        out = {}
        for a in atl:
            size = a["size"]
            seen = a["w"] > 1e-12
            col = torch.zeros_like(a["acc"])
            col[seen] = a["acc"][seen] / a["w"][seen, None]
            tex = np.zeros((size, size, 3), np.float32)
            known = np.zeros((size, size), bool)
            vmask = a["valid"].cpu().numpy()
            tex[vmask] = col.cpu().numpy()
            known[vmask] = seen.cpu().numpy()
            tex *= self.gain
            if a["kind"] == "shell":
                # unseen parts of the room: the typical colour of that surface (floor / ceiling / walls), not colours
                # stretched across metres from wherever the nearest seen texel happens to be
                ny = a["nrm"][:, 1].cpu().numpy()
                cls = np.where(ny > 0.9, 0, np.where(ny < -0.9, 1, 2))
                vk = known[vmask]
                vals = tex[vmask]
                for k in range(3):
                    sel = cls == k
                    if (sel & vk).sum() > 50:
                        med = np.median(vals[sel & vk], 0)
                        vals[sel & ~vk] = med
                        vk = vk | sel
                tex[vmask] = vals
                known[vmask] = vk
            tex = push_pull(tex, known)
            tex_img = Image.fromarray(np.clip(tex, 0, 255).astype(np.uint8))
            buf = io.BytesIO()
            tex_img.save(buf, format="JPEG", quality=88)
            buf.seek(0)
            jpg = Image.open(buf)            # keeps format=JPEG so the GLB embeds a JPEG, not a huge PNG
            mat = trimesh.visual.material.PBRMaterial(baseColorTexture=jpg, metallicFactor=0.0, roughnessFactor=0.9,
                                                      name=a["name"])
            m = a["mesh"]
            uv = a["uv"].copy()
            uv[:, 1] = 1 - uv[:, 1]          # rows: rasterised with v up; images store top row first
            m.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
            out[a["name"]] = (m, float(seen.float().mean()) if len(seen) else 0.0)
        return out
