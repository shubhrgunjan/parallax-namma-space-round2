#!/usr/bin/env python3
"""
layout.py — the layout engineer: an exact, verified plan of the captured space before anything is generated.

    python gen/layout.py --processed work/x/processed --out work/x/understand --preview-dir work/x/preview

  1. track     — SAM 3 Video finds every object of ~60 categories (furniture down to keyboards and cups) and keeps one
                 identity per physical object across the whole walkthrough, plus "floor" / "wall" surfaces
  2. identity  — tracks that are the same object under two names (desk/table, monitor/computer) are merged by mask
                 overlap in shared frames; tracks of one object that left and re-entered the view are merged by 3D
                 overlap — never two tracks that were visible side by side in the same frame (that's two objects)
  3. measure   — each object's metric 3D points from all its frames (MapAnything depth): exact footprint rectangle
                 (min-area, yaw to 0.1°), real height, and what it stands on — the floor or a specific surface
  4. room      — floor = only where floor was actually seen (plus object footprints); walls = only vertical planes
                 of observed wall pixels, ending where the observations end. Nothing is invented where the camera
                 didn't look; no ceiling unless one was seen
  5. check     — every planned box is reprojected into the video frames and compared with the tracked masks; the
                 plan render and the reprojection overlay go to the live view
Writes scene_graph.json (version 2) and per-object masks / points / view crops for the builder.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G  # noqa: E402

PROMPTS = [
    # furniture
    "chair", "office chair", "sofa", "armchair", "bean bag", "stool", "bench", "table", "desk", "coffee table",
    "bed", "cabinet", "wardrobe", "shelf", "bookshelf", "drawer unit", "counter",
    # electronics and fixtures
    "television", "monitor", "computer", "laptop", "keyboard", "computer mouse", "printer", "speaker", "lamp",
    "ceiling light", "air conditioner", "fan", "refrigerator", "microwave", "whiteboard", "clock", "projector screen",
    # things
    "backpack", "bag", "suitcase", "box", "tripod", "robot", "toy car", "power strip", "router", "phone",
    "bottle", "cup", "mug", "book", "notebook", "plant", "vase", "picture frame", "trash can", "basket", "pillow",
    "rug", "curtain", "door", "window", "glass partition",
    "tv stand", "mobile stand", "easel", "trolley", "cart", "rack", "water bottle", "flask", "monitor arm",
    # surfaces
    "floor", "wall", "ceiling",
]
SMALL_PROMPTS = ["keyboard", "computer mouse", "phone", "laptop", "bottle", "water bottle", "flask", "cup", "mug",
                 "book", "notebook", "box", "robot", "toy car", "speaker", "lamp", "plant", "printer", "router",
                 "monitor", "clock", "picture frame", "power strip", "vase"]
CANON = {"office chair": "chair", "armchair": "armchair", "bookshelf": "shelf", "drawer unit": "cabinet",
         "computer": "monitor", "toy car": "robot", "mug": "cup", "notebook": "book", "projector screen": "whiteboard",
         "ceiling light": "light", "glass partition": "glass wall", "desk": "table", "coffee table": "coffee table",
         "tv stand": "stand", "mobile stand": "stand", "easel": "stand", "trolley": "stand", "cart": "stand",
         "rack": "shelf", "water bottle": "bottle", "flask": "bottle"}
SURFACES = {"floor", "wall", "ceiling"}
# PARALLAX_QUALITY=accurate: SAM 3 again on 4 tiles per frame for small objects, and the surface audit agent
ACCURATE = os.environ.get("PARALLAX_QUALITY", "fast") == "accurate"
# fast: SAM 3 on every 2nd keyframe (~70 of 140). Every view-count threshold below is in units of the full keyframe set
# and scales with the stride. Measured on M7 (2026-10-15): every 4th keyframe found only 70% of the all-keyframes
# objects (kitchen cabinet faces seen in 6-11 of 140 frames got 1-2 sightings and were dropped as noise).
STRIDE = 1 if ACCURATE else max(1, int(os.environ.get("PARALLAX_DETECT_STRIDE", "2")))
T_START = time.time()        # every [layout] line is stamped with the seconds since start


def lap(msg):
    """Timed progress line: where the layout's time goes (detection vs. geometry)."""
    print(f"[layout] +{time.time() - T_START:.0f}s +{time.time() - T_START:.0f}s {msg}", flush=True)


def V(n):
    """A view-count threshold written for every keyframe, for the frames SAM 3 actually sees."""
    return max(2, int(round(n / STRIDE)))
ARCH = {"door", "window", "curtain", "glass wall"}
COMPAT = [{"chair", "armchair", "sofa", "bean bag", "stool"}, {"table", "coffee table", "counter"},
          {"television", "whiteboard", "monitor"}, {"stand", "shelf"},
          {"cabinet", "wardrobe", "shelf"}, {"monitor", "television", "laptop"}, {"bag", "backpack", "suitcase"},
          {"cup", "bottle"}, {"robot", "box"}, {"book", "box"}]
FLOOR_STANDING = {"stand", "chair", "armchair", "sofa", "bean bag", "stool", "bench", "table", "coffee table", "bed", "cabinet",
                  "wardrobe", "bookshelf", "refrigerator", "trash can", "tripod", "suitcase", "backpack", "plant"}
# real-world size ranges (width = long side, height, depth) — partial views get clamped into reality
PRIORS = {
    "chair": ((0.45, 0.75), (0.75, 1.05), (0.45, 0.75)), "office chair": ((0.55, 0.75), (0.95, 1.35), (0.55, 0.75)),
    "armchair": ((0.6, 1.0), (0.7, 1.0), (0.6, 0.95)), "sofa": ((1.2, 3.2), (0.7, 1.0), (0.75, 1.8)),
    "bean bag": ((0.6, 1.05), (0.5, 0.9), (0.6, 1.0)), "stool": ((0.3, 0.5), (0.4, 0.8), (0.3, 0.5)),
    "table": ((0.6, 2.4), (0.72, 0.78), (0.45, 1.2)), "desk": ((0.8, 2.4), (0.72, 0.78), (0.5, 1.0)),
    "coffee table": ((0.5, 1.4), (0.35, 0.5), (0.4, 0.9)), "bed": ((1.9, 2.2), (0.4, 1.2), (0.9, 2.0)),
    "cabinet": ((0.4, 2.5), (0.6, 2.2), (0.35, 0.65)), "wardrobe": ((0.8, 2.4), (1.8, 2.3), (0.5, 0.65)),
    "shelf": ((0.4, 2.0), (0.03, 2.2), (0.2, 0.45)), "bookshelf": ((0.6, 2.0), (1.0, 2.2), (0.25, 0.45)),
    "television": ((0.7, 2.0), (0.4, 1.8), (0.04, 0.7)), "monitor": ((0.4, 0.75), (0.3, 0.55), (0.12, 0.25)),
    "keyboard": ((0.28, 0.48), (0.015, 0.05), (0.1, 0.2)), "computer mouse": ((0.06, 0.13), (0.02, 0.05), (0.05, 0.08)),
    "printer": ((0.38, 0.6), (0.15, 0.4), (0.3, 0.5)), "laptop": ((0.28, 0.4), (0.015, 0.26), (0.19, 0.3)),
    "whiteboard": ((0.6, 2.4), (0.6, 2.0), (0.02, 0.7)), "lamp": ((0.15, 0.6), (0.3, 1.9), (0.15, 0.6)),
    "plant": ((0.15, 1.0), (0.2, 2.0), (0.15, 1.0)), "trash can": ((0.2, 0.45), (0.25, 0.75), (0.2, 0.45)),
    "backpack": ((0.25, 0.45), (0.35, 0.6), (0.15, 0.35)), "suitcase": ((0.35, 0.55), (0.5, 0.8), (0.2, 0.35)),
    "refrigerator": ((0.55, 0.95), (1.4, 2.0), (0.55, 0.8)), "tripod": ((0.3, 1.0), (0.8, 2.0), (0.3, 1.0)),
    "stand": ((0.5, 1.6), (0.4, 1.9), (0.3, 0.9)), "bottle": ((0.05, 0.12), (0.15, 0.4), (0.05, 0.12)),
    "cup": ((0.06, 0.12), (0.07, 0.15), (0.06, 0.12)),
}


def apply_priors(o):
    """Clamp a measured box into the category's real-world range, keeping its centre on the footprint and its
    bottom where it stands. A whiteboard on an easel measured from above stands up again; a half-seen chair is
    full height."""
    pr = PRIORS.get(o["label"])
    if not pr:
        return
    w, h, d = o["size"]
    bottom = o["center"][1] - h / 2
    if o["label"] == "whiteboard" and bottom < 0.4 and max(w, d) > 0.6:
        w, d, h = max(w, d), 0.55, max(h, 1.7)        # a standing board on an easel, not a slab on the floor
    w2 = float(np.clip(w, *pr[0]))
    h2 = float(np.clip(h, *pr[1]))
    d2 = float(np.clip(d, *pr[2]))
    if d2 > w2:                                        # keep size[0] the long side
        w2, d2 = d2, w2
        o["yaw"] = float(o["yaw"] + np.pi / 2)
    o["size"] = [w2, h2, d2]
    o["center"][1] = bottom + h2 / 2


RECTILINEAR = {"table", "desk", "coffee table", "cabinet", "wardrobe", "shelf", "bookshelf", "counter", "television",
               "whiteboard", "bed", "refrigerator", "printer", "monitor", "keyboard", "laptop", "rug", "box", "light"}
ALWAYS_SQUARE = {"table", "desk", "cabinet", "wardrobe", "shelf", "bookshelf", "counter", "whiteboard", "television", "light"}
STATIC = {"cabinet", "wardrobe", "shelf", "counter", "refrigerator", "whiteboard", "air conditioner", "light", "clock",
          "picture frame", "television"}


def canon(label):
    return CANON.get(label, label)


def compatible(a, b):
    return a == b or any(a in g and b in g for g in COMPAT)


# ── 1. tracking ───────────────────────────────────────────────────────────────

class Detector:
    """SAM 3 instance segmentation for every prompt, the image encoded once per frame."""

    def __init__(self, threshold=0.45):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch, self.thr = torch, threshold
        self.proc = Sam3Processor.from_pretrained("facebook/sam3")
        self.model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.bfloat16).to("cuda").eval()
        self.text = self.proc(text=PROMPTS, return_tensors="pt").to("cuda")

    def _expand(self, x, n):
        torch = self.torch
        if torch.is_tensor(x):
            return x.expand(n, *x.shape[1:]) if x.shape[0] == 1 else x
        if isinstance(x, (list, tuple)):
            return type(x)(self._expand(e, n) for e in x)
        if hasattr(x, "items"):
            for k, v in list(x.items()):
                x[k] = self._expand(v, n)
        return x

    def __call__(self, im, chunk=32, tiles=True):
        """All prompts on the whole frame, then the small-object prompts again on 4 overlapping quarter tiles
        (SAM 3 sees ~1000 px: a mouse or a bottle on a desk is only a few pixels in the whole frame)."""
        labs, scs, ms = self._detect(im, PROMPTS, chunk, (im.height // 2, im.width // 2), (0, 0))
        if tiles:
            W, H = im.size
            tw, th = int(W * 0.6), int(H * 0.6)
            for x0 in (0, W - tw):
                for y0 in (0, H - th):
                    t = im.crop((x0, y0, x0 + tw, y0 + th))
                    l2, s2, m2 = self._detect(t, SMALL_PROMPTS, chunk, (th // 2, tw // 2), (y0 // 2, x0 // 2),
                                              full=(H // 2, W // 2))
                    labs += l2
                    scs += s2
                    ms += m2
        return labs, scs, ms

    def _detect_text(self, im, names, size, offset, full=None, thr=0.35):
        """Detect arbitrary phrases (the auditor's names) in an image crop; masks mapped into the whole frame."""
        torch = self.torch
        pv = self.proc(images=im, return_tensors="pt")["pixel_values"].to("cuda", torch.bfloat16)
        text = self.proc(text=names, return_tensors="pt").to("cuda")
        out_l, out_s, out_m = [], [], []
        with torch.no_grad():
            import copy
            vf = self.model.get_vision_features(pixel_values=pv)
            ve = self._expand(copy.copy(vf) if hasattr(vf, "items") else vf, len(names))
            out = self.model(vision_embeds=ve, input_ids=text["input_ids"], attention_mask=text["attention_mask"])
            res = self.proc.post_process_instance_segmentation(out, threshold=thr, mask_threshold=0.5, target_sizes=[size] * len(names))
        for c, r in zip(names, res):
            for m, sc in zip(r["masks"], r["scores"]):
                m = m.cpu().numpy().astype(bool)
                if full is not None:
                    big = np.zeros(full, bool)
                    hh, ww = min(m.shape[0], full[0] - offset[0]), min(m.shape[1], full[1] - offset[1])
                    big[offset[0]:offset[0] + hh, offset[1]:offset[1] + ww] = m[:hh, :ww]
                    m = big
                out_l.append(c)
                out_s.append(float(sc))
                out_m.append(m)
        return out_l, out_s, out_m

    def _detect(self, im, prompts, chunk, size, offset, full=None):
        torch = self.torch
        pv = self.proc(images=im, return_tensors="pt")["pixel_values"].to("cuda", torch.bfloat16)
        out_l, out_s, out_m = [], [], []
        idx = [PROMPTS.index(p) for p in prompts]
        with torch.no_grad():
            vf = self.model.get_vision_features(pixel_values=pv)          # once per image
            for c0 in range(0, len(idx), chunk):
                ii = idx[c0:c0 + chunk]
                cats = [PROMPTS[i] for i in ii]
                import copy
                ve = self._expand(copy.copy(vf) if hasattr(vf, "items") else vf, len(cats))
                out = self.model(vision_embeds=ve, input_ids=self.text["input_ids"][ii],
                                 attention_mask=self.text["attention_mask"][ii])
                res = self.proc.post_process_instance_segmentation(out, threshold=self.thr, mask_threshold=0.5,
                                                                   target_sizes=[size] * len(cats))
                for c, r in zip(cats, res):
                    for m, sc in zip(r["masks"], r["scores"]):
                        m = m.cpu().numpy().astype(bool)
                        if full is not None:                     # tile mask -> whole-frame mask
                            big = np.zeros(full, bool)
                            big[offset[0]:offset[0] + m.shape[0], offset[1]:offset[1] + m.shape[1]] = m[:full[0] - offset[0], :full[1] - offset[1]]
                            m = big
                        out_l.append(c)
                        out_s.append(float(sc))
                        out_m.append(m)
        return out_l, out_s, out_m


def track(frames, half_hw, out_cache, depth=None, T=None, rng=None, log_every=10, preview=None):
    """Detect every prompt in every keyframe and give each physical object one identity across the walkthrough:
    {track_id: {"prompt", "frames": {name: (score, packed half-res mask, shape)}}}.

    Within a frame, two prompts on the same pixels (desk/table) are one detection. Across frames a detection joins
    the identity whose 3D points it overlaps (metric depth), never an identity that already has a detection in the
    same frame — two things seen side by side are two objects."""
    import torch
    t0 = time.time()
    det = Detector() if not os.path.exists(out_cache.replace("tracks.pkl", "detections.pkl")) else None
    print(f"[layout] +{time.time() - T_START:.0f}s SAM 3 ready ({time.time() - t0:.0f}s): {len(PROMPTS)} categories over {len(frames)} frames", flush=True)
    tracks, dets = {}, []
    next_id = 0
    det_cache = out_cache.replace("tracks.pkl", "detections.pkl")
    if os.path.exists(det_cache):
        tracks, dets = pickle.load(open(det_cache, "rb"))
        next_id = len(tracks)
        print(f"[layout] +{time.time() - T_START:.0f}s reusing {len(dets)} cached detections", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    ids = {"next": next_id}

    def bbox(m):
        ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
        return (ys[0], ys[-1] + 1, xs[0], xs[-1] + 1) if len(ys) else (0, 0, 0, 0)

    def post(n, fr, im, labs, scs, ms):
        """CPU half of a frame (same-frame duplicates, records), on a worker while the GPU detects the next frame.
        One worker, frames in order: identical results to doing it inline."""
        # same-frame duplicates across prompts: keep the most confident, remember the other names as votes
        order = np.argsort(-np.array(scs)) if scs else []
        kept = []
        for k in order:
            m = ms[k]
            area = int(m.sum())
            if area < 20:
                continue
            box = bbox(m)
            dup = None
            for q in kept:
                # the overlap can only be inside both boxes: compare there (same numbers, a fraction of the pixels)
                y0, y1 = max(box[0], q["box"][0]), min(box[1], q["box"][1])
                x0, x1 = max(box[2], q["box"][2]), min(box[3], q["box"][3])
                if y0 >= y1 or x0 >= x1:
                    continue
                inter = int((m[y0:y1, x0:x1] & q["mask"][y0:y1, x0:x1]).sum())
                if inter / max(1, area + q["area"] - inter) > 0.7 or inter / max(1, min(area, q["area"])) > 0.9:
                    dup = q
                    break
            if dup is not None:
                if canon(labs[k]) in SURFACES or canon(dup["label"]) in SURFACES:
                    continue
                dup["votes"][labs[k]] = dup["votes"].get(labs[k], 0) + scs[k]
                continue
            kept.append({"label": labs[k], "score": scs[k], "mask": m, "votes": {labs[k]: scs[k]}, "box": box, "area": area})
        for d in kept:
            lab = canon(d["label"])
            rec = (d["score"], np.packbits(d["mask"]), d["mask"].shape)
            if lab in SURFACES or depth is None or fr["name"] not in depth:
                tracks[f"s{ids['next']}"] = {"prompt": d["label"], "votes": d["votes"], "frames": {fr["name"]: rec}}
                ids["next"] += 1
                continue
            dets.append({"frame": fr["name"], "label": lab, "votes": d["votes"], "score": d["score"], "rec": rec})
        if (n + 1) % log_every == 0 or n + 1 == len(frames):
            print(f"step {n + 1}/{len(frames)} ({100 * (n + 1) / len(frames):.1f}%) {fr['name']}: {len(kept)} detections",
                  flush=True)
            if preview:
                ov = np.asarray(im.resize((im.width // 2, im.height // 2))).copy()
                for d in kept:
                    if canon(d["label"]) in SURFACES:
                        continue
                    ov[d["mask"]] = (0.55 * ov[d["mask"]] + 0.45 * np.array(colour(canon(d["label"])))).astype(np.uint8)
                pim = Image.fromarray(ov)
                dr = ImageDraw.Draw(pim)
                for d in kept:
                    if canon(d["label"]) not in SURFACES:
                        ys, xs = np.nonzero(d["mask"])
                        dr.text((int(xs.mean()), int(ys.mean())), canon(d["label"]), fill=(255, 255, 255))
                pim.save(preview, quality=82)

    with ThreadPoolExecutor(1) as pool:
        pending = None
        for n, fr in enumerate(frames if not dets else []):
            im = Image.open(fr["path"]).convert("RGB")
            out = det(im, tiles=ACCURATE)
            if pending:
                pending.result()
            pending = pool.submit(post, n, fr, im, *out)
        if pending:
            pending.result()
    next_id = ids["next"]
    if not os.path.exists(det_cache):
        pickle.dump((tracks, dets), open(det_cache, "wb"))
    # each detection's 3D extent (dense lift, robust percentiles; recomputed from the cached masks every run)
    fby = {f["name"]: f for f in frames}
    good = []
    for d in dets:
        P = lift(unpack(d["rec"]), fby[d["frame"]], depth[d["frame"]], half_hw, T, rng, 3000)
        if len(P) < 30:
            continue
        P = main_cluster(P, voxel=0.08)
        d["lo"], d["hi"] = np.percentile(P, 4, 0), np.percentile(P, 96, 0)
        good.append(d)
    dets = good
    # one identity per physical object: agglomerate detections whose 3D boxes overlap, strongest overlap first,
    # never joining two clusters that were seen in the same frame
    N = len(dets)
    lo = np.array([d["lo"] for d in dets]) - 0.04
    hi = np.array([d["hi"] for d in dets]) + 0.04
    vol = np.prod(hi - lo, 1)
    pairs = []
    for a_ in range(N):
        inter = np.prod(np.clip(np.minimum(hi[a_], hi[a_ + 1:]) - np.maximum(lo[a_], lo[a_ + 1:]), 0, None), 1)
        ov = inter / np.minimum(vol[a_], vol[a_ + 1:])
        for b_ in np.nonzero(ov > 0.3)[0]:
            b_ = a_ + 1 + b_
            if dets[a_]["frame"] != dets[b_]["frame"] and compatible(dets[a_]["label"], dets[b_]["label"]):
                pairs.append((ov[b_ - a_ - 1], a_, b_))
    pairs.sort(reverse=True)
    parent = list(range(N))
    frames_of = [{d["frame"]} for d in dets]
    box_of = [(lo[k].copy(), hi[k].copy()) for k in range(N)]

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for ov, a_, b_ in pairs:
        ra, rb = root(a_), root(b_)
        if ra == rb or frames_of[ra] & frames_of[rb]:
            continue
        # the clusters as a whole must still overlap (chains of small overlaps don't make one object)
        (la, ha), (lb, hb) = box_of[ra], box_of[rb]
        inter = np.prod(np.clip(np.minimum(ha, hb) - np.maximum(la, lb), 0, None))
        if inter / max(1e-9, min(np.prod(ha - la), np.prod(hb - lb))) < 0.25:
            continue
        parent[rb] = ra
        frames_of[ra] |= frames_of[rb]
        box_of[ra] = (np.minimum(la, lb), np.maximum(ha, hb))
    for k, d in enumerate(dets):
        tid = f"t{root(k)}"
        t = tracks.setdefault(tid, {"prompt": d["label"], "votes": {}, "frames": {}})
        t["frames"][d["frame"]] = d["rec"]
        for k2, v2 in d["votes"].items():
            t["votes"][k2] = t["votes"].get(k2, 0) + v2
        t["prompt"] = max(t["votes"], key=t["votes"].get)
    print(f"[layout] +{time.time() - T_START:.0f}s {N} object detections -> {sum(1 for k in tracks if k.startswith('t'))} identities", flush=True)
    for t in tracks.values():
        t.pop("vox", None)
    with open(out_cache, "wb") as f:
        pickle.dump(tracks, f)
    del det
    torch.cuda.empty_cache()
    return tracks


def unpack(rec):
    sc, bits, shape = rec
    return np.unpackbits(bits)[:np.prod(shape)].reshape(shape).astype(bool)


# ── 2-3. lift, merge, measure ─────────────────────────────────────────────────

_LIFT_CACHE = {}


def lift(mask, fr, depth, half_hw, T, rng, max_pts=3000):
    """World points of a (half-res) mask's interior, from metric depth sampled at the mask's resolution (small things
    like a mouse are only ~10 depth pixels wide: sampling at depth resolution drags in the desk around them)."""
    import cv2
    hh, hw = mask.shape
    # the frame's depth at mask resolution, its smooth-depth mask and confidence floor: the same for every detection
    # in the frame (~100 of them), so computed once per frame
    key = (fr["name"], hh, hw, id(depth))
    if key not in _LIFT_CACHE:
        d, c = depth
        dz = cv2.resize(d.astype(np.float32), (hw, hh), interpolation=cv2.INTER_LINEAR)
        cz = cv2.resize(c.astype(np.float32), (hw, hh), interpolation=cv2.INTER_NEAREST)
        gx, gy = np.abs(np.gradient(dz, axis=1)), np.abs(np.gradient(dz, axis=0))
        ok = np.maximum(gx, gy) < 0.03 * np.maximum(dz, 0.3)                # no depth discontinuities
        if (cz > 0).any():
            ok &= cz >= np.quantile(cz[cz > 0], 0.2)
        _LIFT_CACHE[key] = (dz, ok)
    dz, ok = _LIFT_CACHE[key]
    r = 2 if mask.sum() > 400 else 1
    m = cv2.erode(mask.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0   # outlines smear depth
    if m.sum() < 8:
        m = mask.copy()
    m &= ok
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros((0, 3))
    if len(ys) > max_pts:
        sel = rng.choice(len(ys), max_pts, replace=False)
        ys, xs = ys[sel], xs[sel]
    K = fr["K"]
    sx, sy = hw / (2 * K[0, 2]), hh / (2 * K[1, 2])                         # mask grid vs image pixels
    u, v = (xs + 0.5) / sx, (ys + 0.5) / sy
    z = dz[ys, xs]
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
    P = cam @ fr["c2w"][:3, :3].T + fr["c2w"][:3, 3]
    return G.apply(T, P)


def main_cluster(P, voxel=0.06):
    from scipy import ndimage
    if len(P) < 20:
        return P
    q = np.floor(P / voxel).astype(int)
    q -= q.min(0)
    grid = np.zeros(q.max(0) + 1, bool)
    grid[tuple(q.T)] = True
    lab, n = ndimage.label(ndimage.binary_dilation(grid))
    if n <= 1:
        return P
    ids = lab[tuple(q.T)]
    cnt = np.bincount(ids)
    cnt[0] = 0
    return P[ids == cnt.argmax()]


def footprint_rect(P):
    """Exact gravity-aligned box: min-area rectangle of the footprint (robust hull), real height range."""
    import cv2
    xz = P[:, [0, 2]].astype(np.float32)
    # drop the outermost 2% (depth noise) before the hull
    c = np.median(xz, 0)
    r = np.linalg.norm(xz - c, axis=1)
    xz = xz[r <= np.percentile(r, 98 if len(xz) > 2000 else 92)]
    (cx, cz), (w, d), ang = cv2.minAreaRect(xz)
    yaw = np.radians(ang)
    if w < d:                                       # size[0] is the long side, yaw its direction
        w, d = d, w
        yaw += np.pi / 2
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    y0, y1 = np.percentile(P[:, 1], [1.5, 98.5])
    return {"center": [float(cx), float((y0 + y1) / 2), float(cz)], "size": [float(w), float(y1 - y0), float(d)],
            "yaw": float(yaw)}


def voxels(P, v=0.05):
    return set(map(tuple, np.floor(P / v).astype(int)))


def aabb3(P):
    return np.percentile(P, 3, 0), np.percentile(P, 97, 0)


def contained(a, b, pad=0.12):
    """Fraction of the smaller box inside the (padded) bigger one."""
    (la, ha), (lb, hb) = a, b
    va, vb = np.prod(np.maximum(ha - la, 1e-3)), np.prod(np.maximum(hb - lb, 1e-3))
    (ls, hs), (lB, hB) = (a, b) if va <= vb else (b, a)
    inter = np.prod(np.clip(np.minimum(hs, hB + pad) - np.maximum(ls, lB - pad), 0, None))
    return inter / max(np.prod(np.maximum(hs - ls, 1e-3)), 1e-9)


def close_xz(a, b):
    """Centres closer than a third of the smaller object's footprint: one object (two real chairs side by side
    are a full chair-width apart)."""
    (la, ha), (lb, hb) = a, b
    ca, cb = (la + ha) / 2, (lb + hb) / 2
    fa, fb = max(ha[0] - la[0], ha[2] - la[2]), max(hb[0] - lb[0], hb[2] - lb[2])
    return float(np.hypot(ca[0] - cb[0], ca[2] - cb[2])) < 0.35 * min(fa, fb) + 0.05


def merge_tracks(objs, half_hw):
    """One object under two prompts (co-visible, masks agree), a fragment of an object (mostly inside its box or
    centred on it), or an object that left and re-entered the view (not co-visible, 3D overlap). One pass over the
    candidate pairs (boxes near each other), union-find — linear in practice."""
    n = len(objs)
    if n < 2:
        return objs
    boxes = [aabb3(o["P"]) for o in objs]
    lo = np.array([b[0] for b in boxes]) - 0.15
    hi = np.array([b[1] for b in boxes]) + 0.15
    cand = []
    for i in range(n):
        near = np.all((lo[i] <= hi[i + 1:]) & (lo[i + 1:] <= hi[i]), axis=1)
        for j in np.nonzero(near)[0] + i + 1:
            a, b = objs[i], objs[j]
            same = False
            shared = set(a["frames"]) & set(b["frames"])
            side_by_side = False
            if shared:                    # seen together: separate masks in the same frames = separate objects
                ov = []
                for f in list(shared)[:8]:
                    ma, mb = unpack(a["frames"][f]), unpack(b["frames"][f])
                    ov.append((ma & mb).sum() / max(1, min(ma.sum(), mb.sum())))
                side_by_side = np.median(ov) < 0.3
            if compatible(a["label"], b["label"]) and not side_by_side and \
                    (contained(boxes[i], boxes[j]) > 0.7 or close_xz(boxes[i], boxes[j])):
                same = True
            elif shared:
                ious = []
                for f in list(shared)[:8]:
                    ma, mb = unpack(a["frames"][f]), unpack(b["frames"][f])
                    inter = (ma & mb).sum()
                    ious.append(max(inter / max(1, (ma | mb).sum()), inter / max(1, min(ma.sum(), mb.sum())) - 0.15))
                same = np.median(ious) > 0.55
            elif compatible(a["label"], b["label"]):
                same = len(a["vox"] & b["vox"]) / max(1, min(len(a["vox"]), len(b["vox"]))) > 0.35
            if same:
                cand.append((i, j))
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in cand:
        ri, rj = root(i), root(j)
        if ri != rj:
            parent[rj] = ri
    groups = {}
    for k in range(n):
        groups.setdefault(root(k), []).append(objs[k])
    out = []
    for g in groups.values():
        keep = max(g, key=lambda o: o["score"] * len(o["frames"]))
        for o in g:
            if o is keep:
                continue
            for f, rec in o["frames"].items():
                if f not in keep["frames"] or rec[0] > keep["frames"][f][0]:
                    keep["frames"][f] = rec
            for k2, v2 in o["votes"].items():
                keep["votes"][k2] = keep["votes"].get(k2, 0) + v2
        if len(g) > 1:
            keep["P"] = np.concatenate([o["P"] for o in g])
            keep["label"] = max(keep["votes"], key=keep["votes"].get)
        out.append(keep)
    return out


def visible_in(o, fr, depth, Tinv, W, H):
    """Is the object's centre in this frame's view and not hidden behind something nearer?"""
    c = G.apply(Tinv, np.array([o["center"]]))[0]
    w2c = np.linalg.inv(fr["c2w"])
    pc = w2c[:3, :3] @ c + w2c[:3, 3]
    if pc[2] < 0.3:
        return False
    u, v = (fr["K"] @ pc)[:2] / pc[2]
    if not (0.08 * W < u < 0.92 * W and 0.08 * H < v < 0.92 * H):
        return False
    d, _ = depth[fr["name"]]
    dz = d[int(v / H * d.shape[0]), int(u / W * d.shape[1])]
    return dz > pc[2] - 0.6 * max(o["size"]) - 0.2


def merge_ghosts(objs, frames, depth, T, W, H, radius=1.5):
    """Drift makes one object appear twice, a little apart, at different times. A ghost is never detected in the
    frames where its twin is detected even though those frames look straight at where the ghost would be. Merge it
    into its twin (the better-evidenced of the two keeps its place)."""
    Tinv = np.linalg.inv(T)
    fby = {f["name"]: f for f in frames}
    order = sorted(objs, key=lambda o: -o["views"])
    gone = set()
    for i, a in enumerate(order):
        if id(a) in gone:
            continue
        fa = set(a["frames"])
        for b in order[i + 1:]:
            if id(b) in gone or not compatible(a["label"], b["label"]):
                continue
            d = np.hypot(a["center"][0] - b["center"][0], a["center"][2] - b["center"][2])
            if d > radius or fa & set(b["frames"]):
                continue
            # frames that detected a and look at b's spot: b should have been detected there too
            expected = [n for n in a["frames"] if n in fby and visible_in(b, fby[n], depth, Tinv, W, H)]
            # and the converse
            expected_b = [n for n in b["frames"] if n in fby and visible_in(a, fby[n], depth, Tinv, W, H)]
            if len(expected) + len(expected_b) >= 3:
                gone.add(id(b))
                a["merged_ghosts"] = a.get("merged_ghosts", 0) + 1
                a["views"] += b["views"]
    out = [o for o in objs if id(o) not in gone]
    print(f"[layout] +{time.time() - T_START:.0f}s ghost check: {len(objs) - len(out)} objects were the same thing placed twice by camera drift",
          flush=True)
    return out


# ── 3b. the agent: inventory audit of every surface ──────────────────────────

AUDIT_SURFACES = {"table", "desk", "coffee table", "counter", "cabinet", "shelf", "stand"}
VLM_ASK = ("This photo shows a {label}. List every separate object standing ON the {label} (not the {label} itself, "
           "not things behind, under or far from it), one per line as '<count> x <simple name>', e.g. '3 x water "
           "bottle'. Only list what you can clearly see.")


class Auditor:
    """Local vision-language model (Qwen2.5-VL-7B, already on disk as Qwen-Image-Edit's text encoder) that takes
    inventory of a surface. It only PROPOSES; nothing it says is added without detector + geometry evidence."""

    def __init__(self):
        import glob as _g
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        snap = sorted(_g.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen-Image-Edit-2511/snapshots/*")))[-1]
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(os.path.join(snap, "text_encoder"),
                                                                         torch_dtype=torch.bfloat16).to("cuda").eval()
        self.proc = AutoProcessor.from_pretrained(os.path.join(snap, "processor"))

    def inventory(self, im, label):
        import re
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_ASK.format(label=label)}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        x = self.proc(text=[text], images=[im], return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**x, max_new_tokens=160, do_sample=False)
        ans = self.proc.batch_decode(out[:, x.input_ids.shape[1]:], skip_special_tokens=True)[0]
        items = {}
        for line in ans.splitlines():
            m = re.match(r"\s*[-*]?\s*(\d+)\s*[x×]\s*(.+?)\s*$", line, re.I)
            if m:
                name = re.sub(r"\(.*?\)", "", m.group(2)).strip().lower().rstrip(".")
                if 2 < len(name) < 40 and name not in (label, "table", "desk", "shelf", "surface"):
                    items[name] = max(items.get(name, 0), int(m.group(1)))
        return items, ans


def audit_surfaces(objs, frames, depth, T, half_hw, rng, out_dir, W, H, max_add=40):
    """For every desk / shelf / stand: the vision model takes inventory from the frames that see it best; where it
    counts more of something than the plan has on that surface, SAM 3 searches for exactly that thing in a full-
    resolution crop of the surface, and a new object is added only if it is found in >= 2 frames at the same 3D spot
    on top of the surface (not inside an existing object)."""
    import shapely
    from shapely.geometry import Point
    surfaces = [o for o in objs if o["label"] in AUDIT_SURFACES and o["views"] >= 5 and len(o.get("footprint", [])) >= 3]
    if not surfaces:
        return []
    t0 = time.time()
    vlm = Auditor()
    det = Detector()
    byname = {f["name"]: f for f in frames}
    added, log = [], []
    nid = 0
    for srf in surfaces:
        top = srf["center"][1] + srf["size"][1] / 2
        foot = shapely.Polygon(srf["footprint"]).buffer(0.05)
        recs = sorted(srf["_frames"].items(), key=lambda kv: -unpack(kv[1]).sum())[:3]
        crops = []
        for nm, rec in recs:
            m = unpack(rec)
            ys, xs = np.nonzero(m)
            if len(ys) < 50:
                continue
            x0, x1 = 2 * xs.min(), 2 * xs.max()
            y0, y1 = 2 * ys.min(), 2 * ys.max()
            hgt = y1 - y0
            box = (max(0, x0 - 20), max(0, int(y0 - 0.8 * hgt)), min(W, x1 + 20), min(H, y1 + 10))
            im = Image.open(byname[nm]["path"]).convert("RGB")
            crops.append((nm, box, im.crop(box)))
        if not crops:
            continue
        want = {}
        for nm, box, c in crops:
            items, _ = vlm.inventory(c, srf["label"])
            for k, v in items.items():
                want[k] = max(want.get(k, 0), v)
        have = {}
        for o in objs + added:
            if o.get("support") == srf["id"]:
                have[o["label"]] = have.get(o["label"], 0) + 1
        for name, n_want in want.items():
            lab = canon(name.split()[-1]) if name.split()[-1] in PROMPTS else name
            n_have = sum(v for k, v in have.items() if k == lab or k in name or name.endswith(k))
            if n_want <= n_have:
                continue
            # search for exactly this thing on this surface, in every crop, at full resolution
            found = []
            for nm, box, c in crops:
                bx0, by0 = box[0], box[1]
                cw, ch = c.size
                ls, ss, ms = det._detect_text(c, [name], (ch // 2, cw // 2), (by0 // 2, bx0 // 2), full=half_hw)
                for sc, mk in zip(ss, ms):
                    P = lift(mk, byname[nm], depth[nm], half_hw, T, rng, 800)
                    if len(P) < 15:
                        continue
                    c3 = np.median(P, 0)
                    bottom = float(np.percentile(P[:, 1], 5))
                    if not foot.contains(Point(c3[0], c3[2])) or abs(bottom - top) > 0.12:
                        continue                                 # not standing on this surface
                    found.append((nm, sc, mk, P, c3))
            clusters = []
            for f in sorted(found, key=lambda f: -f[1]):
                for cl in clusters:
                    if np.linalg.norm(cl["c"][[0, 2]] - f[4][[0, 2]]) < 0.06 and f[0] not in cl["frames"]:
                        cl["frames"][f[0]] = f
                        break
                else:
                    clusters.append({"c": f[4], "frames": {f[0]: f}})
            new = 0
            for cl in sorted(clusters, key=lambda cl: -len(cl["frames"])):
                if new >= n_want - n_have or len(added) >= max_add or len(cl["frames"]) < 2:
                    break
                c3 = cl["c"]
                if any(abs(c3[0] - o["center"][0]) < o["size"][0] / 2 and abs(c3[2] - o["center"][2]) < o["size"][2] / 2
                       and o["center"][1] - o["size"][1] / 2 <= c3[1] <= o["center"][1] + o["size"][1] / 2
                       for o in objs + added if o is not srf):
                    continue                                     # already planned (inside an existing object)
                P = np.concatenate([f[3] for f in cl["frames"].values()])
                box = footprint_rect(P)
                h = box["center"][1] + box["size"][1] / 2 - top
                box["size"][1] = max(h, 0.03)
                box["center"][1] = top + box["size"][1] / 2
                o = {"label": lab, "score": round(float(np.mean([f[1] for f in cl["frames"].values()])), 3),
                     "views": len(cl["frames"]), **box, "static": False, "frames": sorted(cl["frames"]),
                     "_P": P, "_frames": {nm: (f[1], np.packbits(f[2]), f[2].shape) for nm, f in cl["frames"].items()},
                     "on_floor": False, "support": srf["id"], "support_top": top, "added_by": "audit",
                     "audit_name": name, "id": f"a{nid:03d}"}
                apply_priors(o)
                o["center"][1] = top + o["size"][1] / 2
                nid += 1
                new += 1
                added.append(o)
            if new:
                log.append(f"{srf['label']} {srf['id']}: +{new} {name} (saw {n_want}, plan had {n_have})")
    # crops, masks and points for the builder, like every other object
    for o in added:
        mk = {nm: rec[1] for nm, rec in o["_frames"].items()}
        np.savez_compressed(os.path.join(out_dir, "views", f"{o['id']}_masks.npz"), shape=np.array(half_hw),
                            frames=np.array(list(mk)), **{f"m{i}": v for i, v in enumerate(mk.values())})
        np.save(os.path.join(out_dir, "views", f"{o['id']}_points.npy"), o["_P"].astype(np.float32))
        o["best_views"] = []
        for k, (nm, rec) in enumerate(sorted(o["_frames"].items(), key=lambda kv: -kv[1][0])[:2]):
            m = unpack(rec)
            full = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
            fn = f"{o['id']}_{k}.png"
            save_crop(byname[nm]["path"], full, os.path.join(out_dir, "views", fn))
            ys, xs = np.nonzero(full)
            save_context(byname[nm]["path"], [xs.min(), ys.min(), xs.max(), ys.max()],
                         os.path.join(out_dir, "views", fn.replace(".png", "_ctx.jpg")))
            o["best_views"].append({"frame": nm, "file": f"views/{fn}", "edge": False})
        P = o["_P"]
        from shapely.geometry import MultiPoint
        o["footprint"] = np.asarray(MultiPoint(P[:, [0, 2]]).convex_hull.exterior.coords).tolist() if len(P) > 3 else []
    del vlm, det
    import torch
    torch.cuda.empty_cache()
    print(f"[layout] +{time.time() - T_START:.0f}s agent audit ({time.time() - t0:.0f}s): {len(added)} objects added after detector + geometry "
          f"confirmation" + ("".join("\n  " + l for l in log) if log else ""), flush=True)
    return added


# ── 4. room ───────────────────────────────────────────────────────────────────

def ransac_lines(xz, min_pts=150, tol=0.04, max_lines=12, rng=None):
    """Wall lines in the floor plane from observed wall points: [(p0, p1, n_inliers)] with p0/p1 the observed extent."""
    rng = rng or np.random.default_rng(0)
    pts = xz.copy()
    out = []
    for _ in range(max_lines):
        if len(pts) < min_pts:
            break
        best = None
        for _ in range(400):
            i, j = rng.choice(len(pts), 2, replace=False)
            d = pts[j] - pts[i]
            L = np.linalg.norm(d)
            if L < 0.2:
                continue
            nrm = np.array([-d[1], d[0]]) / L
            inl = np.abs((pts - pts[i]) @ nrm) < tol
            if best is None or inl.sum() > best[0].sum():
                best = (inl, pts[i], d / L)
        if best is None or best[0].sum() < min_pts:
            break
        inl, p, u = best
        Q = pts[inl]
        c = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
        u = vt[0]
        t = (Q - c) @ u
        # the observed extent, split at gaps (a wall seen in two places with a doorway between stays two pieces)
        ts = np.sort(t)
        gaps = np.nonzero(np.diff(ts) > 0.35)[0]
        starts = np.r_[0, gaps + 1]
        ends = np.r_[gaps, len(ts) - 1]
        for s0, e0 in zip(starts, ends):
            if e0 - s0 + 1 >= min_pts // 3 and ts[e0] - ts[s0] >= 0.35:
                out.append((c + u * ts[s0], c + u * ts[e0], int(e0 - s0 + 1)))
        pts = pts[~inl]
    return out


def merge_collinear(segs, ang_tol=5, off_tol=0.1, gap=0.6):
    """One wall seen in pieces is one wall."""
    segs = [list(x) for x in segs]
    changed = True
    while changed:
        changed = False
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                a0, a1, na = segs[i]
                b0, b1, nb = segs[j]
                ua = (a1 - a0) / np.linalg.norm(a1 - a0)
                ub = (b1 - b0) / np.linalg.norm(b1 - b0)
                if abs(ua @ ub) < np.cos(np.radians(ang_tol)):
                    continue
                n = np.array([-ua[1], ua[0]])
                if abs((b0 - a0) @ n) > off_tol or abs((b1 - a0) @ n) > off_tol:
                    continue
                ts = [0, (a1 - a0) @ ua, (b0 - a0) @ ua, (b1 - a0) @ ua]
                ia, ib = sorted(ts[:2]), sorted(ts[2:])
                if max(ia[0], ib[0]) - min(ia[1], ib[1]) > gap:
                    continue
                t0, t1 = min(ts), max(ts)
                segs[i] = [a0 + ua * t0, a0 + ua * t1, na + nb]
                del segs[j]
                changed = True
                break
            if changed:
                break
    return segs


def join_walls(segs, poly, reach=0.8, extend=1.5):
    """Observed walls stop where the camera stopped seeing them. Complete them into clean geometry: perpendicular
    walls whose ends are close meet at their corner, and each wall runs on along its own line to the edge of the
    seen floor (never more than `extend` metres, never into unseen space beyond the floor)."""
    import shapely
    segs = [[np.asarray(a, float), np.asarray(b, float), n] for a, b, n in segs]
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a0, a1, _ = segs[i]
            b0, b1, _ = segs[j]
            da, db = a1 - a0, b1 - b0
            den = da[0] * db[1] - da[1] * db[0]
            if abs(den) < 1e-6 * np.linalg.norm(da) * np.linalg.norm(db) * 10:
                continue                                  # parallel
            t = ((b0 - a0)[0] * db[1] - (b0 - a0)[1] * db[0]) / den
            X = a0 + t * da
            ea = min((0, 1), key=lambda k: np.linalg.norm([a0, a1][k] - X))
            eb = min((0, 1), key=lambda k: np.linalg.norm([b0, b1][k] - X))
            if np.linalg.norm([a0, a1][ea] - X) < reach and np.linalg.norm([b0, b1][eb] - X) < reach:
                segs[i][ea] = X.copy()
                segs[j][eb] = X.copy()
    if poly is not None:
        fp = shapely.Polygon(poly).buffer(0.12)
        for sg in segs:
            a, b = sg[0], sg[1]
            u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            for k, sign in ((1, 1), (0, -1)):
                end = sg[k]
                step = 0.0
                while step < extend and fp.contains(shapely.Point(*(end + sign * u * (step + 0.05)))):
                    step += 0.05
                sg[k] = end + sign * u * step
    return [(a, b, n) for a, b, n in segs]


def carve_walls(segs, frames, depth, T, wall_h, H, W, rng, bin_m=0.1, min_piece=0.4):
    """Free-space carving: a camera that saw something *behind* a wall saw through it — so the wall isn't there.
    For every depth ray that crosses a wall's plane inside its extent (0.25 m up to near the ceiling, and ending
    well behind it), count the crossing; stretches of wall that were seen through are removed."""
    if not segs:
        return segs
    rays_o, rays_p = [], []
    for fr in frames[::2]:
        if fr["name"] not in depth:
            continue
        P = G.unproject(*depth[fr["name"]], fr["K"], fr["c2w"], (H, W), conf_q=0.4, max_pts=2500, rng=rng)
        rays_p.append(G.apply(T, P))
        rays_o.append(np.repeat(G.apply(T, fr["c2w"][:3, 3][None]), len(P), 0))
    O, Pt = np.concatenate(rays_o), np.concatenate(rays_p)
    out = []
    for a, b, n_in in segs:
        L = np.linalg.norm(b - a)
        u = (b - a) / max(L, 1e-9)
        nrm = np.array([-u[1], u[0]])
        do = (O[:, [0, 2]] - a) @ nrm
        dp = (Pt[:, [0, 2]] - a) @ nrm
        cross = (np.sign(do) != np.sign(dp)) & (np.abs(dp) > 0.3) & (np.abs(do) > 0.05)
        if not cross.any():
            out.append((a, b, n_in))
            continue
        f = do[cross] / (do[cross] - dp[cross])
        X = O[cross] + (Pt[cross] - O[cross]) * f[:, None]
        t = (X[:, [0, 2]] - a) @ u
        ok = (t > 0) & (t < L) & (X[:, 1] > 0.25) & (X[:, 1] < wall_h - 0.2)
        nb = max(1, int(np.ceil(L / bin_m)))
        hist = np.bincount(np.clip((t[ok] / bin_m).astype(int), 0, nb - 1), minlength=nb)
        seen_through = hist > max(8, 0.002 * len(O) / max(nb, 1))
        # keep the solid stretches
        k = 0
        while k < nb:
            if seen_through[k]:
                k += 1
                continue
            j = k
            while j < nb and not seen_through[j]:
                j += 1
            if (j - k) * bin_m >= min_piece:
                out.append((a + u * k * bin_m, a + u * min(L, j * bin_m), n_in))
            k = j
    removed = sum(np.linalg.norm(b - a) for a, b, _ in segs) - sum(np.linalg.norm(b - a) for a, b, _ in out)
    print(f"[layout] +{time.time() - T_START:.0f}s free-space carving: removed {removed:.1f} m of wall the cameras saw through", flush=True)
    return out


def snap_dir(p0, p1, tol_deg=6):
    d = p1 - p0
    ang = np.degrees(np.arctan2(d[1], d[0]))
    k = np.round(ang / 90) * 90
    if abs(ang - k) < tol_deg:
        c = (p0 + p1) / 2
        L = np.linalg.norm(d)
        u = np.array([np.cos(np.radians(k)), np.sin(np.radians(k))])
        return c - u * L / 2, c + u * L / 2
    return p0, p1


def floor_region(floor_xz, footprints, cell=0.05):
    """Polygon of the floor that was actually seen (plus under the objects standing on it)."""
    import cv2
    pts = [floor_xz] + [np.asarray(f) for f in footprints if len(f) >= 3]
    allp = np.concatenate(pts) if pts else floor_xz
    lo = allp.min(0) - 0.3
    hi = allp.max(0) + 0.3
    W, H = [int(np.ceil(x)) for x in (hi - lo) / cell]
    occ = np.zeros((H, W), np.uint8)
    q = ((floor_xz - lo) / cell).astype(int)
    q = q[(q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)]
    np.add.at(occ, (q[:, 1], q[:, 0]), 1)
    occ = (occ >= 2).astype(np.uint8)
    for f in footprints:
        if len(f) >= 3:
            cv2.fillPoly(occ, [((np.asarray(f) - lo) / cell).astype(np.int32).reshape(-1, 1, 2)], 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))          # ~0.65 m: bridge gaps between seen patches
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, k, iterations=2)
    from scipy import ndimage
    occ = ndimage.binary_fill_holes(occ).astype(np.uint8)                # floor under unseen spots is still floor
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(occ)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    occ = (lab == big).astype(np.uint8)
    cnts, _ = cv2.findContours(occ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.2, True)[:, 0, :]
    return (c + 0.5) * cell + lo


def square_outline(poly, tol=0.15):
    """The seen floor as a clean right-angled outline (rooms are built square; the contour of seen points is not).
    Kept only if it stays faithful (area within 20%, overlap > 85%)."""
    import cv2
    import shapely
    from understand import rectilinear
    try:
        simple = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), tol, True)[:, 0, :].astype(np.float64)
        sq = rectilinear(simple, min_edge=0.4)
        a, b = shapely.Polygon(poly).buffer(0), shapely.Polygon(sq).buffer(0)
        if b.is_valid and b.area > 0 and abs(b.area / a.area - 1) < 0.2 and a.intersection(b).area / a.area > 0.85:
            return sq
    except Exception as e:  # noqa: BLE001
        print(f"[layout] +{time.time() - T_START:.0f}s (outline kept as traced: {e})", flush=True)
    return poly


# ── 5. previews ───────────────────────────────────────────────────────────────

def box_corners(o):
    cx, cy, cz = o["center"]
    w, h, d = o["size"]
    ca, sa = np.cos(o["yaw"]), np.sin(o["yaw"])
    ux, uz = np.array([ca, sa]), np.array([-sa, ca])
    out = []
    for y in (cy - h / 2, cy + h / 2):
        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = np.array([cx, cz]) + ux * sx * w / 2 + uz * sz * d / 2
            out.append([p[0], y, p[1]])
    return np.array(out)


COLORS = {}


def colour(label):
    if label not in COLORS:
        h = (hash(label) % 360) / 360
        import colorsys
        COLORS[label] = tuple(int(255 * v) for v in colorsys.hsv_to_rgb(h, 0.65, 0.85))
    return COLORS[label]


def plan_image(graph, cams, out, px=110):
    room = graph["room"]
    pts = [np.array(room["floor_polygon"])] + [np.array([w["a"], w["b"]]) for w in room["walls"]]
    allp = np.concatenate(pts + [cams])
    lo, hi = allp.min(0) - 0.4, allp.max(0) + 0.4
    W, H = [int(x) for x in (hi - lo) * px]
    im = Image.new("RGB", (W, H), (250, 250, 248))
    dr = ImageDraw.Draw(im)
    tp = lambda p: (float((p[0] - lo[0]) * px), float((p[1] - lo[1]) * px))  # noqa: E731
    dr.polygon([tp(p) for p in room["floor_polygon"]], fill=(232, 230, 224), outline=(190, 186, 178))
    for i in range(0, W, px):
        dr.line([(i, 0), (i, H)], fill=(242, 242, 240))
    for j in range(0, H, px):
        dr.line([(0, j), (W, j)], fill=(242, 242, 240))
    for w in room["walls"]:
        dr.line([tp(w["a"]), tp(w["b"])], fill=(40, 40, 46), width=max(3, int(0.1 * px)))
    dr.line([tp(c) for c in cams], fill=(80, 140, 230), width=2)
    for o in sorted(graph["objects"], key=lambda o: -o["size"][0] * o["size"][2]):
        c = box_corners(o)[:4][:, [0, 2]]
        col = colour(o["label"])
        dr.polygon([tp(p) for p in c], outline=col, fill=tuple(int(0.35 * v + 0.65 * 255) for v in col))
        dr.text(tp(np.array(o["center"])[[0, 2]]), f"{o['label']}", fill=(20, 20, 20), anchor="mm")
    for a in graph["architecture"]:
        c = np.array(a["center"])[[0, 2]]
        dr.ellipse([tp(c - 0.08), tp(c + 0.08)], fill=(52, 168, 83))
    dr.text((10, 10), f"{len(graph['objects'])} objects · {len(room['walls'])} observed walls · "
                      f"{room['floor_area']} m² seen floor · 1 grid = 1 m", fill=(30, 30, 30))
    im.save(out, quality=90)


def reprojection_image(graph, frames, tracks_by_obj, half_hw, out, n=4):
    """The plan drawn back into video frames: box wireframes over the tracked masks — the plan's own check."""
    names = sorted({f for o in graph["objects"] for f in o["frames"]})
    if not names:
        return
    pick = [names[int(i)] for i in np.linspace(0, len(names) - 1, n)]
    byname = {f["name"]: f for f in frames}
    tiles = []
    E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    Tinv = np.linalg.inv(np.array(graph["world_from_vggt"]))
    for nm in pick:
        fr = byname[nm]
        im = Image.open(fr["path"]).convert("RGB")
        ov = np.asarray(im).copy()
        for o in graph["objects"]:
            m = tracks_by_obj.get(o["id"], {}).get(nm)
            if m is not None:
                mm = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(im.size, Image.NEAREST)) > 127
                ov[mm] = (0.6 * ov[mm] + 0.4 * np.array(colour(o["label"]))).astype(np.uint8)
        im = Image.fromarray(ov)
        dr = ImageDraw.Draw(im)
        w2c = np.linalg.inv(fr["c2w"])
        for o in graph["objects"]:
            C = G.apply(Tinv, box_corners(o))
            pc = C @ w2c[:3, :3].T + w2c[:3, 3]
            if (pc[:, 2] < 0.05).any():
                continue
            uv = (pc @ fr["K"].T)[:, :2] / pc[:, 2:3]
            for i, j in E:
                dr.line([tuple(uv[i]), tuple(uv[j])], fill=colour(o["label"]), width=3)
        im.thumbnail((800, 450))
        tiles.append(im)
    S = Image.new("RGB", (800 * 2, 450 * ((len(tiles) + 1) // 2)), "white")
    for i, t in enumerate(tiles):
        S.paste(t, ((i % 2) * 800, (i // 2) * 450))
    S.save(out, quality=85)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview-dir")
    ap.add_argument("--reuse", action="store_true", help="reuse cached tracks")
    ap.add_argument("--no-audit", action="store_true", help="skip the agent's inventory audit of surfaces")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(os.path.join(a.out, "views"), exist_ok=True)
    if a.preview_dir:
        os.makedirs(a.preview_dir, exist_ok=True)
    meta, frames = G.load_dataset(a.processed)
    det_frames = frames[::STRIDE]
    if STRIDE > 1:
        print(f"[layout] +{time.time() - T_START:.0f}s SAM 3 on {len(det_frames)} of {len(frames)} keyframes (every {STRIDE}th; thresholds scaled)", flush=True)
    depth = G.load_depth(a.processed)
    H, W = Image.open(frames[0]["path"]).size[::-1]
    half_hw = (H // 2, W // 2)
    rng = np.random.default_rng(0)
    metric = bool(meta.get("metric"))

    byname = {f["name"]: f for f in frames}
    raw_all = np.concatenate([G.unproject(*depth[f["name"]], f["K"], f["c2w"], (H, W), max_pts=1500, rng=rng)
                              for f in frames[::2] if f["name"] in depth])
    T0, _ = G.world_frame(frames, raw_all, metric=metric)     # coarse frame for associating detections in 3D
    cache = os.path.join(a.out, "tracks.pkl")
    if a.reuse and os.path.exists(cache):
        tracks = pickle.load(open(cache, "rb"))
        print(f"[layout] +{time.time() - T_START:.0f}s reusing {len(tracks)} cached tracks", flush=True)
    else:
        tracks = track(det_frames, half_hw, cache, depth=depth, T=T0, rng=rng,
                       preview=os.path.join(a.preview_dir, "detect.jpg") if a.preview_dir else None)

    # world frame: gravity + floor plane from the observed floor, metric scale (no guess), X/Z along the walls
    surf = {"floor": [], "wall": [], "ceiling": []}
    I = np.eye(4)
    for tid, t in tracks.items():
        lab = canon(t["prompt"])
        if lab in surf:
            for nm, rec in list(t["frames"].items())[::2]:
                if nm in depth:
                    surf[lab].append(lift(unpack(rec), byname[nm], depth[nm], half_hw, I, rng, 1500))
    floor_raw = np.concatenate(surf["floor"]) if surf["floor"] else raw_all
    T, info = G.world_frame(frames, floor_raw if len(floor_raw) > 2000 else raw_all, metric=metric)
    if surf["wall"]:
        Wp = G.apply(T, np.concatenate(surf["wall"]))
        theta = G.dominant_angle(Wp[:, [0, 2]])
        c_, s_ = np.cos(theta), np.sin(theta)
        Ry = np.array([[c_, 0, -s_, 0], [0, 1, 0, 0], [s_, 0, c_, 0], [0, 0, 0, 1]])
        T = Ry @ T
    print(f"[layout] +{time.time() - T_START:.0f}s world: {'metric (MapAnything)' if metric else 'scale from camera height'}, "
          f"floor from {len(floor_raw):,} points", flush=True)

    # lift every object track
    objs = []
    for tid, t in tracks.items():
        lab = canon(t["prompt"])
        if lab in SURFACES or len(t["frames"]) < 2:
            continue
        Ps = []
        for nm, rec in sorted(t["frames"].items(), key=lambda kv: -kv[1][0])[:30]:
            if nm in depth:
                P = lift(unpack(rec), byname[nm], depth[nm], half_hw, T, rng, 2000)
                if len(P) >= 15:
                    Ps.append(P)
        if not Ps:
            continue
        # consensus: frames whose view of the object sits far from where the other frames put it were mis-associated
        # (or saw a neighbour through the mask's edge) — they don't get a vote on its shape
        cs = np.array([np.median(p_, 0) for p_ in Ps])
        med = np.median(cs, 0)
        ext = np.percentile(np.concatenate(Ps), 90, 0) - np.percentile(np.concatenate(Ps), 10, 0)
        dist = np.linalg.norm((cs - med)[:, [0, 2]], axis=1)
        good = dist <= max(0.25, 0.5 * float(np.max(ext[[0, 2]])))
        keep_frames = {nm for (nm, _), g_ in zip([kv for kv in sorted(t["frames"].items(), key=lambda kv: -kv[1][0])[:30]
                                                  if kv[0] in depth], good) if g_}
        Ps = [p_ for p_, g_ in zip(Ps, good) if g_] or Ps
        P = main_cluster(np.concatenate(Ps))
        if len(P) < 40:
            continue
        frames_ok = {nm: r for nm, r in t["frames"].items() if nm in keep_frames or nm not in depth} or dict(t["frames"])
        sc = float(np.mean([r[0] for r in frames_ok.values()]))
        objs.append({"tid": tid, "label": lab, "votes": {lab: sc * len(frames_ok)}, "score": sc,
                     "frames": frames_ok, "P": P, "vox": voxels(P)})
    n0 = len(objs)
    objs = merge_tracks(objs, half_hw)
    print(f"[layout] +{time.time() - T_START:.0f}s {n0} tracks -> {len(objs)} physical objects", flush=True)

    # scale calibration against things of standard size (a surveyor's check): desk tops are 0.72-0.76 m, doors
    # ~2.05 m, a hand-held phone films from ~1.35 m. Robust weighted median of the cues; the plan records them.
    cams_y = G.apply(T, np.array([f["c2w"][:3, 3] for f in frames]))[:, 1]
    cues = []
    for o in objs:
        if len(o["frames"]) < V(6):
            continue
        top = float(np.percentile(o["P"][:, 1], 97))
        if o["label"] in ("table", "desk") and top > 0.2:
            cues += [0.745 / top] * 3
        if o["label"] == "door" and top > 0.8:
            cues += [2.05 / top] * 2
    if np.median(cams_y) > 0.3:
        cues.append(1.35 / float(np.median(cams_y)))
    k = float(np.clip(np.median(cues), 0.5, 2.0)) if cues else 1.0
    if abs(k - 1) > 0.02:
        T = np.diag([k, k, k, 1.0]) @ T
        for o in objs:
            o["P"] = o["P"] * k
            o["vox"] = voxels(o["P"])
    info["scale_calibration"] = {"factor": round(k, 4), "cues": len(cues),
                                 "desk_cues": [round(c, 3) for c in cues[:-1:3]] if cues else []}
    print(f"[layout] +{time.time() - T_START:.0f}s scale calibrated x{k:.3f} from {len(cues)} cues (desk heights, doors, camera height)", flush=True)

    # measure
    floor_y = 0.0
    graph_objs, arch = [], []
    for o in objs:
        P = main_cluster(o["P"])
        box = footprint_rect(P)
        if max(box["size"]) < 0.04 or max(box["size"]) > 6:
            continue
        if o["label"] in RECTILINEAR:
            k90 = np.round(box["yaw"] / (np.pi / 2)) * (np.pi / 2)
            if abs(box["yaw"] - k90) < np.radians(20) or o["label"] in ALWAYS_SQUARE:
                if abs(box["yaw"] - k90) >= np.radians(20):      # ~45°: which way is the long side?
                    w_, d_ = box["size"][0], box["size"][2]
                    box["size"][0] = box["size"][2] = (w_ + d_) / 2 / 1.0
                box["yaw"] = float(k90)       # built against the walls (a partial view's rectangle is noisier)
        if len(o["frames"]) < V(3):
            continue                                   # seen once or twice: a fragment or a false detection
        bottom = box["center"][1] - box["size"][1] / 2
        if o["label"] in FLOOR_STANDING and bottom < 0.6:
            bottom = 0.0                               # legs are too thin to measure; furniture stands on the floor
        rec = {"label": o["label"], "score": round(o["score"], 3), "views": len(o["frames"]), **box,
               "static": o["label"] in STATIC, "frames": sorted(o["frames"]), "_P": P, "_frames": o["frames"],
               "on_floor": bool(bottom < 0.08)}
        if rec["on_floor"]:                          # standing on the floor: exactly on it
            top = box["center"][1] + box["size"][1] / 2
            rec["center"][1] = (floor_y + top) / 2
            rec["size"][1] = top - floor_y
        apply_priors(rec)
        (arch if o["label"] in ARCH else graph_objs).append(rec)

    # evidence check: of the frames where an object should be visible (its centre in view, not hidden behind nearer
    # surfaces), how often was it actually detected? Real objects are found consistently; phantoms and fragments
    # (a seat half-hidden behind another chair, a reflection) are not
    Tinv = np.linalg.inv(T)
    kept = []
    for o in graph_objs:
        c = G.apply(Tinv, np.array([o["center"]]))[0]
        visible = 0
        for fr in det_frames:                            # the frames SAM 3 looked at: the rate stays comparable
            w2c = np.linalg.inv(fr["c2w"])
            pc = w2c[:3, :3] @ c + w2c[:3, 3]
            if pc[2] < 0.2:
                continue
            u, v = (fr["K"] @ pc)[:2] / pc[2]
            if not (0 < u < W and 0 < v < H):
                continue
            d, _ = depth[fr["name"]]
            dz = d[int(v / H * d.shape[0]), int(u / W * d.shape[1])]
            if dz < pc[2] - 0.6 * max(o["size"]) - 0.25:
                continue                                 # something well in front of it hides it here
            visible += 1
        o["visible_frames"] = visible
        o["detection_rate"] = round(o["views"] / max(visible, 1), 3)
        if o["views"] < V(10) and o["detection_rate"] < 0.3:
            continue
        kept.append(o)
    # a weakly seen object right next to a well seen one of the same kind is a fragment of it
    strong = [o for o in kept if o["views"] >= V(10)]
    kept = [o for o in kept if o["views"] >= V(5) or not any(
        s_ is not o and compatible(s_["label"], o["label"]) and
        np.hypot(s_["center"][0] - o["center"][0], s_["center"][2] - o["center"][2]) < max(1.0, 0.8 * max(s_["size"]))
        for s_ in strong)]
    print(f"[layout] +{time.time() - T_START:.0f}s evidence check: kept {len(kept)}/{len(graph_objs)} (dropped objects detected in <30% of the frames "
          f"that show them)", flush=True)
    graph_objs = kept
    graph_objs = merge_ghosts(graph_objs, frames, depth, T, W, H)

    # supports: what each raised object stands on (a desk top), snapped to that surface's measured height
    import shapely
    from shapely.geometry import MultiPoint, Point
    for o in graph_objs:
        o["footprint"] = np.asarray(MultiPoint(o["_P"][:, [0, 2]][::max(1, len(o["_P"]) // 2000)]).convex_hull.exterior.coords).tolist() \
            if len(o["_P"]) > 3 else []
    graph_objs.sort(key=lambda o: -o["size"][0] * o["size"][2])
    for i, o in enumerate(graph_objs):
        o["id"] = f"obj{i:03d}"
    for o in graph_objs:
        o["support"] = "floor" if o["on_floor"] else None
        if o["on_floor"]:
            continue
        bottom = o["center"][1] - o["size"][1] / 2
        best = None
        for s in graph_objs:
            if s is o or len(s["footprint"]) < 3:
                continue
            P = s["_P"]
            top = float(s["center"][1] + s["size"][1] / 2)          # the (prior-checked) top surface
            if abs(top - bottom) < 0.12 and shapely.Polygon(s["footprint"]).buffer(0.03).contains(Point(o["center"][0], o["center"][2])):
                if best is None or abs(top - bottom) < abs(best[1] - bottom):
                    best = (s["id"], top)
        if best:
            o["support"], o["support_top"] = best
            top = o["center"][1] + o["size"][1] / 2
            o["center"][1] = (best[1] + top) / 2
            o["size"][1] = top - best[1]
        else:
            o["support"] = "wall" if o["static"] or o["label"] in ("picture frame", "clock", "whiteboard", "television") else "air"

    # best views + masks + points for the builder
    for o in graph_objs:
        cand = []
        for nm, rec in o["_frames"].items():
            m = unpack(rec)
            edge = m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any()
            cand.append((rec[0] * np.sqrt(m.sum()) * (0.35 if edge else 1.0), nm, m, edge))
        cand.sort(key=lambda c: -c[0])
        o["best_views"] = []
        for k, (_, nm, m, edge) in enumerate(cand[:3]):
            full = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
            fn = f"{o['id']}_{k}.png"
            save_crop(byname[nm]["path"], full, os.path.join(a.out, "views", fn))
            ys, xs = np.nonzero(full)
            save_context(byname[nm]["path"], [xs.min(), ys.min(), xs.max(), ys.max()],
                         os.path.join(a.out, "views", fn.replace(".png", "_ctx.jpg")))
            o["best_views"].append({"frame": nm, "file": f"views/{fn}", "edge": bool(edge)})
        mk = {nm: rec[1] for nm, rec in sorted(o["_frames"].items(), key=lambda kv: -kv[1][0])[:24]}
        np.savez_compressed(os.path.join(a.out, "views", f"{o['id']}_masks.npz"), shape=np.array(half_hw),
                            frames=np.array(list(mk)), **{f"m{i}": v for i, v in enumerate(mk.values())})
        np.save(os.path.join(a.out, "views", f"{o['id']}_points.npy"), o["_P"].astype(np.float32))

    # room: seen floor + observed walls only
    dense = np.concatenate([G.unproject(*depth[f["name"]], f["K"], f["c2w"], (H, W), conf_q=0.3, max_pts=6000, rng=rng)
                            for f in frames if f["name"] in depth])
    Fw = G.apply(T, dense)
    # floor = cells whose LOWEST seen surface is near floor level (furniture above a cell doesn't matter; a gently
    # uneven reconstructed floor still counts) — not just points inside a thin height band
    cellm = 0.05
    q = np.floor(Fw[:, [0, 2]] / cellm).astype(np.int64)
    key = q[:, 0] * 1000003 + q[:, 1]
    order = np.lexsort((Fw[:, 1], key))
    k_sorted = key[order]
    first = np.r_[True, k_sorted[1:] != k_sorted[:-1]]
    lowest = Fw[order][first]
    floor_xz = lowest[(lowest[:, 1] > -0.2) & (lowest[:, 1] < 0.15)][:, [0, 2]]
    floor_xz = np.repeat(floor_xz, 2, 0)                       # floor_region wants >= 2 hits per cell
    poly = floor_region(floor_xz, [o["footprint"] for o in graph_objs if o["on_floor"]])
    walls = []
    wall_h = 2.6
    if surf["wall"]:
        Wp = G.apply(T, np.concatenate(surf["wall"]))
        Wp = Wp[(Wp[:, 1] > 0.15)]
        wall_h = float(np.clip(np.percentile(Wp[:, 1], 99), 2.2, 4.0)) if len(Wp) else 2.6
        segs = []
        for p0, p1, n_in in ransac_lines(Wp[:, [0, 2]], min_pts=400, tol=0.05, rng=rng):
            p0, p1 = snap_dir(p0, p1, tol_deg=12)
            ang = np.degrees(np.arctan2(*(p1 - p0)[::-1])) % 90
            if min(ang, 90 - ang) > 0.5 and n_in < 3000:
                continue                       # off the room's axes and weakly supported: not a wall
            u = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
            nrm = np.array([-u[1], u[0]])
            near = np.abs((Wp[:, [0, 2]] - p0) @ nrm) < 0.06
            t_ = (Wp[near][:, [0, 2]] - p0) @ u
            near_pts = Wp[near][(t_ > -0.05) & (t_ < np.linalg.norm(p1 - p0) + 0.05)]
            if len(near_pts) < 200 or np.ptp(np.percentile(near_pts[:, 1], [3, 97])) < 1.0:
                continue                       # a real wall rises well over a metre; a cabinet front doesn't count
            if np.linalg.norm(p1 - p0) < 0.6:
                continue
            segs.append([p0, p1, n_in])
        segs = merge_collinear(segs, off_tol=0.25)
        segs = join_walls(segs, poly)
        segs = carve_walls(segs, frames, depth, T, wall_h, H, W, rng)
        if poly is not None:
            fp = shapely.Polygon(poly).buffer(0)
            segs = [sg for sg in segs if shapely.LineString([tuple(sg[0]), tuple(sg[1])]).distance(fp) < 0.6
                    and shapely.LineString([tuple(sg[0]), tuple(sg[1])]).intersection(fp.buffer(0.6)).length > 0.5 *
                    np.linalg.norm(sg[1] - sg[0])]   # a wall bounds the floor that was seen (not one seen through glass)
        for p0, p1, n_in in segs:
            walls.append({"a": np.round(p0, 3).tolist(), "b": np.round(p1, 3).tolist(), "height": round(wall_h, 2),
                          "support_points": int(n_in)})
    ceiling_seen = sum(len(t["frames"]) for t in tracks.values() if canon(t["prompt"]) == "ceiling") > 10
    if poly is None:
        poly = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1.0]])
    else:
        poly = square_outline(poly)
    area = float(shapely.Polygon(poly).area)
    if walls:                                         # a floor runs all the way to the walls that bound it
        fp = shapely.Polygon(poly).buffer(0)
        cen = np.array(fp.centroid.coords[0])
        strips = []
        for w_ in walls:
            a_, b_ = np.array(w_["a"]), np.array(w_["b"])
            u_ = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-9)
            n_ = np.array([-u_[1], u_[0]])
            if (cen - a_) @ n_ < 0:
                n_ = -n_
            strips.append(shapely.Polygon([a_, b_, b_ + n_ * 0.9, a_ + n_ * 0.9]))
        grown = fp.union(shapely.unary_union(strips)).buffer(0.05).buffer(-0.05)
        if grown.geom_type == "MultiPolygon":
            grown = max(grown.geoms, key=lambda g_: g_.area)
        poly = square_outline(np.array(grown.exterior.coords)[:-1])
        area = float(shapely.Polygon(poly).area)
    room = {"floor_polygon": np.round(poly, 3).tolist(), "floor_area": round(area, 2), "walls": walls,
            "ceiling_height": round(wall_h, 2), "ceiling": bool(ceiling_seen), "open": True}
    if ACCURATE and not a.no_audit:          # the audit is part of the slow accuracy round
        try:
            added = audit_surfaces(graph_objs, frames, depth, T, half_hw, rng, a.out, W, H)
            graph_objs += added
        except Exception as e:  # noqa: BLE001 — the audit only ever adds; the plan stands without it
            import traceback
            print(f"[layout] +{time.time() - T_START:.0f}s (audit skipped: {e})\n{traceback.format_exc()[-600:]}", flush=True)
    for o in graph_objs + arch:
        for k in ("_P", "_frames", "on_floor"):
            o.pop(k, None)
    graph = {"version": 2, "units": "metres", "up": "+Y", "world_from_vggt": T.round(6).tolist(),
             "frame": {**info, "metric": metric}, "room": room, "objects": graph_objs, "architecture": arch,
             "stats": {"tracks": len(tracks), "keyframes": len(frames), "seconds": round(time.time() - t0)}}
    json.dump(graph, open(os.path.join(a.out, "scene_graph.json"), "w"), indent=1)
    cams = G.apply(T, np.array([f["c2w"][:3, 3] for f in frames]))[:, [0, 2]]
    try:                                              # the top-down photo of the scan (layout editor, floor texture)
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from server import layout_api
        layout_api.background(a.processed, T, os.path.join(a.out, "plan_bg.png"), os.path.join(a.out, "plan_bg.json"))
    except Exception as e:  # noqa: BLE001
        print(f"[layout] +{time.time() - T_START:.0f}s (no scan photo: {e})", flush=True)
    if a.preview_dir:
        plan_image(graph, cams, os.path.join(a.preview_dir, "plan.jpg"))
        masks_by_obj = {}
        for o in graph_objs:
            z = np.load(os.path.join(a.out, "views", f"{o['id']}_masks.npz"))
            sh = tuple(z["shape"])
            masks_by_obj[o["id"]] = {f: np.unpackbits(z[f"m{i}"])[:np.prod(sh)].reshape(sh).astype(bool)
                                     for i, f in enumerate(z["frames"].tolist())}
        reprojection_image(graph, frames, masks_by_obj, half_hw, os.path.join(a.preview_dir, "detect.jpg"))
    counts = {}
    for o in graph_objs:
        counts[o["label"]] = counts.get(o["label"], 0) + 1
    print(f"[layout] +{time.time() - T_START:.0f}s {len(graph_objs)} objects, {len(walls)} observed walls, {len(arch)} doors/windows, {area:.1f} m² of "
          f"seen floor in {time.time() - t0:.0f}s: {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}", flush=True)


def save_context(img_path, box, out, pad=0.35):
    im = Image.open(img_path).convert("RGB")
    x0, y0, x1, y1 = box
    s = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    im.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).save(out, quality=90)


def save_crop(img_path, mask, out, pad=0.12):
    im = np.asarray(Image.open(img_path).convert("RGB"))
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    s = int(max(y1 - y0, x1 - x0) * (1 + pad)) + 1
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    canvas = np.zeros((s, s, 4), np.uint8)
    ya, xa = cy - s // 2, cx - s // 2
    sy0, sx0 = max(0, ya), max(0, xa)
    sy1, sx1 = min(im.shape[0], ya + s), min(im.shape[1], xa + s)
    canvas[sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa, :3] = im[sy0:sy1, sx0:sx1]
    canvas[sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa, 3] = mask[sy0:sy1, sx0:sx1] * 255
    Image.fromarray(canvas).save(out)


if __name__ == "__main__":
    main()
