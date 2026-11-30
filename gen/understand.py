#!/usr/bin/env python3
"""
understand.py — Stage A of the compositional pipeline: find every object in the capture and lay out the room,
before anything is built.

    python gen/understand.py --processed work/x/processed --out work/x/understand

Inputs: the VGGT dataset (frames, transforms.json, depth_prior.npz, sparse_pc.ply).
Steps:
  1. open-vocabulary detection (Grounding DINO) on keyframes, one small category group at a time
  2. masks for every detection (SAM 2.1)
  3. each mask lifted to 3D with the VGGT depth prior
  4. detections of the same object merged across frames (label-compatible + 3D voxel overlap)
  5. per object: label, gravity-aligned box, best views (sharp, large, not cut by the frame), support
  6. room: metric world frame (gravity, floor, scale, wall yaw), floor footprint, ceiling height
Writes scene_graph.json, per-object points and masked view crops (for generation), and preview images.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from gsio import read_ply  # noqa: E402

# Small category groups: Grounding DINO's text attention dilutes over long prompts
GROUPS = [
    "sofa. armchair. chair. stool. bench. ottoman.",
    "table. coffee table. dining table. desk. side table.",
    "bed. pillow. cushion. mattress.",
    "cabinet. wardrobe. shelf. kitchen cabinet. chest of drawers.",
    "refrigerator. microwave. oven. stove. sink. kitchen counter.",
    "water dispenser. washing machine. air conditioner. ceiling fan. lamp.",
    "television. monitor. laptop. speaker. clock.",
    "plant. vase. painting. mirror. curtain. rug.",
    "door. window.",
    "suitcase. backpack. bag. box. basket. bucket. trash can.",
    "bottle. jar. pot. pan. kettle.",
    "shoe. slipper.",
]
CANON = {  # detector phrase -> canonical label
    "couch": "sofa", "armchair": "armchair", "ottoman": "ottoman", "coffee table": "coffee table",
    "dining table": "table", "side table": "table", "desk": "table", "kitchen cabinet": "cabinet",
    "wardrobe": "wardrobe", "chest of drawers": "cabinet", "kitchen counter": "counter", "slipper": "shoe",
    "monitor": "television", "mattress": "bed", "cushion": "pillow", "trash can": "bin",
}
ARCH = {"door", "window", "curtain"}                      # part of the room shell, not free objects
STATIC = {"cabinet", "wardrobe", "counter", "refrigerator", "stove", "sink", "oven", "air conditioner",
          "ceiling fan", "washing machine", "kitchen cabinet", "shelf", "mirror", "painting"}
COMPAT = [{"sofa", "armchair", "chair"}, {"table", "coffee table"}, {"cabinet", "wardrobe", "shelf", "counter"},
          {"bag", "backpack", "suitcase"}, {"pot", "pan", "kettle"}, {"bottle", "jar"}]


VOCAB = [c.strip() for g in GROUPS for c in g.split(".") if c.strip()]


def canon(label):
    """Grounding DINO can return several phrases glued together ("sofa armchair chair"): keep the first full
    vocabulary phrase it contains (longest match first), then map synonyms."""
    label = label.strip().lower()
    hits = [(label.find(v), -len(v), v) for v in VOCAB if v in label]
    if hits:
        label = min(hits)[2]
    elif label in ("coffee",):
        label = "coffee table"
    elif label in ("trash",):
        label = "trash can"
    return CANON.get(label, label)


def compatible(a, b):
    return a == b or any(a in g and b in g for g in COMPAT)


def sharpness(img):
    import cv2
    g = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (640, int(640 * g.shape[0] / g.shape[1])))
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


DETECTOR = {"name": "gdino"}


class Detector:
    def __init__(self, dev="cuda"):
        import torch
        from transformers import AutoProcessor, GroundingDinoForObjectDetection, Sam2Model, Sam2Processor
        self.torch, self.dev = torch, dev
        self.gp = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
        self.gm = GroundingDinoForObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to(dev).eval()
        self.sp = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
        self.sm = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").to(dev).eval()

    def detect(self, im, box_thr=0.3, text_thr=0.25):
        torch = self.torch
        boxes, labels, scores = [], [], []
        for grp in GROUPS:
            inp = self.gp(images=im, text=grp, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                out = self.gm(**inp)
            r = self.gp.post_process_grounded_object_detection(out, inp.input_ids, threshold=box_thr,
                                                               text_threshold=text_thr, target_sizes=[im.size[::-1]])[0]
            labs = r.get("text_labels", r.get("labels"))
            for b, l, s in zip(r["boxes"].cpu().numpy(), labs, r["scores"].cpu().numpy()):
                l = canon(l)
                if not l:
                    continue
                boxes.append(b); labels.append(l); scores.append(float(s))
        if not boxes:
            return [], [], [], []
        boxes = np.array(boxes)
        keep = nms(boxes, np.array(scores), labels, 0.6)
        boxes, labels, scores = boxes[keep], [labels[i] for i in keep], [scores[i] for i in keep]
        si = self.sp(images=im, input_boxes=[[b.tolist() for b in boxes]], return_tensors="pt").to(self.dev)
        with torch.no_grad():
            so = self.sm(**si, multimask_output=False)
        masks = self.sp.post_process_masks(so.pred_masks.cpu(), si["original_sizes"])[0][:, 0].numpy() > 0
        return boxes, labels, scores, masks


SAM3_PROMPTS = ["sofa", "armchair", "chair", "stool", "ottoman", "coffee table", "dining table", "desk", "bed", "pillow",
                "cabinet", "kitchen cabinet", "wardrobe", "shelf", "chest of drawers", "refrigerator", "microwave", "oven",
                "stove", "sink", "kitchen counter", "water dispenser", "washing machine", "air conditioner", "ceiling fan",
                "tube light", "lamp", "television", "laptop", "speaker", "plant", "vase", "painting", "mirror", "curtain",
                "rug", "suitcase", "backpack", "bag", "box", "basket", "bucket", "trash can", "bottle", "jar", "cooking pot",
                "pan", "kettle", "shoe", "slipper", "door", "window"]
SAM3_CANON = {"kitchen cabinet": "cabinet", "chest of drawers": "cabinet", "kitchen counter": "counter", "tube light": "light",
              "cooking pot": "pot", "slipper": "shoe", "dining table": "table"}


class Sam3Detector:
    """SAM 3 (Meta): open-vocabulary instance segmentation from concept prompts. The image is encoded once and every
    category prompt reuses it, so ~50 categories cost about 2-3 s a frame. Finds what Grounding DINO missed (a fridge
    seen side-on, each cabinet door, every shoe) with whole-object masks."""

    def __init__(self, dev="cuda", threshold=0.4):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch, self.dev, self.thr = torch, dev, threshold
        self.proc = Sam3Processor.from_pretrained("facebook/sam3")
        self.model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.bfloat16).to(dev).eval()
        self.text = self.proc(text=SAM3_PROMPTS, return_tensors="pt").to(dev)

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

    def detect(self, im, chunk=16):
        torch = self.torch
        pv = self.proc(images=im, return_tensors="pt")["pixel_values"].to(self.dev, torch.bfloat16)
        boxes, labels, scores, masks = [], [], [], []
        with torch.no_grad():
            for c0 in range(0, len(SAM3_PROMPTS), chunk):
                cats = SAM3_PROMPTS[c0:c0 + chunk]
                ve = self._expand(self.model.get_vision_features(pixel_values=pv), len(cats))
                out = self.model(vision_embeds=ve, input_ids=self.text["input_ids"][c0:c0 + chunk],
                                 attention_mask=self.text["attention_mask"][c0:c0 + chunk])
                res = self.proc.post_process_instance_segmentation(out, threshold=self.thr, mask_threshold=0.5,
                                                                   target_sizes=[im.size[::-1]] * len(cats))
                for c, r in zip(cats, res):
                    lab = canon(SAM3_CANON.get(c, c))
                    for m, b, sc in zip(r["masks"], r["boxes"], r["scores"]):
                        boxes.append(b.float().cpu().numpy()); labels.append(lab); scores.append(float(sc))
                        masks.append(m.cpu().numpy().astype(bool))
        if not boxes:
            return [], [], [], []
        boxes = np.array(boxes)
        keep = nms(boxes, np.array(scores), labels, 0.6)
        return boxes[keep], [labels[i] for i in keep], [scores[i] for i in keep], np.array([masks[i] for i in keep])


def nms(boxes, scores, labels, thr):
    order = np.argsort(-scores)
    keep = []
    for i in order:
        ok = True
        for j in keep:
            if iou(boxes[i], boxes[j]) > thr and (compatible(labels[i], labels[j]) or iou(boxes[i], boxes[j]) > 0.85):
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keyframes", type=int, default=80)
    ap.add_argument("--capture-height", type=float, default=1.4)
    ap.add_argument("--voxel", type=float, default=0.06, help="metres, for merging detections across frames")
    ap.add_argument("--reuse", action="store_true", help="reuse cached raw detections (iterate on merging only)")
    ap.add_argument("--preview-dir", help="where live-view images go (default <out>/preview)")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(os.path.join(a.out, "views"), exist_ok=True)
    a.preview_dir = a.preview_dir or os.path.join(a.out, "preview")
    os.makedirs(a.preview_dir, exist_ok=True)
    rng = np.random.default_rng(0)

    meta, frames = G.load_dataset(a.processed)
    depth = G.load_depth(a.processed)
    v = read_ply(os.path.join(a.processed, meta.get("ply_file_path", "sparse_pc.ply")))
    seed = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    T, info = G.world_frame(frames, seed, a.capture_height)
    print(f"[understand] world: {info}", flush=True)

    step = max(1, len(frames) // a.keyframes)
    keys = frames[::step]
    cache = os.path.join(a.out, "detections.pkl")
    dets = []  # one per (frame, detection)
    raw = []
    if a.reuse and os.path.exists(cache):
        import pickle
        with open(cache, "rb") as f:
            raw = pickle.load(f)
        meta_p = os.path.join(a.out, "detections_meta.json")
        DETECTOR["name"] = json.load(open(meta_p)).get("detector", "gdino") if os.path.exists(meta_p) else "gdino"
        print(f"[understand] reusing {len(raw)} cached {DETECTOR['name']} detections", flush=True)
    else:
        det = None
        if os.environ.get("PARALLAX_DETECTOR", "sam3") == "sam3":
            try:
                det = Sam3Detector()
                DETECTOR["name"] = "sam3"
            except Exception as e:  # noqa: BLE001 — no access / old transformers: the open-model path
                print(f"[understand] SAM 3 unavailable ({str(e)[:120]}) — using Grounding DINO + SAM 2.1", flush=True)
        if det is None:
            det = Detector()
            DETECTOR["name"] = "gdino"
        print(f"[understand] {DETECTOR['name']} loaded ({time.time() - t0:.0f}s)", flush=True)
    for n, fr in enumerate(keys if not raw else []):
        im = Image.open(fr["path"]).convert("RGB")
        boxes, labels, scores, masks = det.detect(im)
        sharp = sharpness(im)
        for b, l, s, m in zip(boxes, labels, scores, masks):
            raw.append({"frame": fr["name"], "label": l, "score": s, "box": list(map(float, b)), "shape": m.shape,
                        "bits": np.packbits(m), "sharp": sharp, "hw": (im.height, im.width)})
        print(f"step {n + 1}/{len(keys)} ({100 * (n + 1) / len(keys):.1f}%) {fr['name']}: "
              f"{', '.join(sorted(set(labels))) or '-'}", flush=True)
        if n % 6 == 0:
            overlay(im, boxes, labels, scores, masks).save(os.path.join(a.preview_dir, "detect.jpg"), quality=82)
    if not a.reuse or not os.path.exists(cache):
        import pickle
        with open(cache, "wb") as f:
            pickle.dump(raw, f)
        json.dump({"detector": DETECTOR["name"]}, open(os.path.join(a.out, "detections_meta.json"), "w"))
    byname = {fr["name"]: fr for fr in frames}
    for r in raw:
        fr = byname[r["frame"]]
        m = np.unpackbits(r["bits"])[:np.prod(r["shape"])].reshape(r["shape"]).astype(bool)
        b, l, s, sharp = np.array(r["box"]), r["label"], r["score"], r["sharp"]
        d, c = depth[fr["name"]]
        H, W = r["hw"]
        if m.sum() < 400:
            continue
        core = erode(m, max(2, int(0.006 * W)))  # mask rims pick up the wall behind (depth blur)
        if core.sum() < 200:
            core = m
        P = G.unproject(d, c, fr["K"], fr["c2w"], (H, W), mask=core, max_pts=4000, rng=rng)
        if len(P) < 30:
            continue
        zc = (P - fr["c2w"][:3, 3]) @ fr["c2w"][:3, 2]          # depth along the view axis
        med, mad = np.median(zc), np.median(np.abs(zc - np.median(zc))) + 1e-6
        P = P[np.abs(zc - med) < 3.0 * mad + 0.02 * med]
        if len(P) < 30:
            continue
        Pw = G.apply(T, P)
        edge = m[:3].any() or m[-3:].any() or m[:, :3].any() or m[:, -3:].any()
        dets.append({"frame": fr["name"], "label": canon(l), "score": s, "box": b.tolist(), "mask": m, "P": Pw,
                     "area": int(m.sum()), "edge": bool(edge), "sharp": sharp})

    # Merge across frames: label-compatible and overlapping in 3D. An inverted voxel index keeps this linear in the
    # number of detections (comparing every detection against every instance never finished on 150+ keyframes).
    owner = {}                                                    # voxel -> instance indices
    inst = []
    for dd in sorted(dets, key=lambda x: -x["score"] * np.sqrt(x["area"])):
        # robust core of the lifted points: depth edges bleed background into masks
        P = dd["P"]
        med = np.median(P, 0)
        r = np.linalg.norm(P - med, axis=1)
        P = P[r < np.percentile(r, 85) * 1.5]
        V = set(map(tuple, np.floor(P / a.voxel).astype(int)))
        hits = {}
        for v in V:
            for i in owner.get(v, ()):
                hits[i] = hits.get(i, 0) + 1
        best, bo = None, 0.0
        for i, h in hits.items():
            o = inst[i]
            if not compatible(o["label"], dd["label"]):
                continue
            ov = h / max(1, min(len(V), len(o["vox"])))
            if ov > bo:
                best, bo = i, ov
        if best is not None and bo > 0.2:
            o = inst[best]
            o["P"].append(P)
            o["dets"].append(dd)
            o["votes"][dd["label"]] = o["votes"].get(dd["label"], 0) + dd["score"]
        else:
            best = len(inst)
            o = {"label": dd["label"], "vox": set(), "P": [P], "dets": [dd], "votes": {dd["label"]: dd["score"]}}
            inst.append(o)
        for v in V - o["vox"]:
            owner.setdefault(v, []).append(best)
        o["vox"] |= V
    print(f"[understand] {len(dets)} detections -> {len(inst)} instances", flush=True)

    inst = merge_by_box(inst)
    inst = absorb_parts(inst)
    objects, arch = [], []
    for o in inst:
        label = max(o["votes"], key=o["votes"].get)
        P = main_component(np.concatenate(o["P"]), a.voxel)
        nseen = len({d["frame"] for d in o["dets"]})
        box = G.oriented_box(P)
        big = max(box["size"]) > 0.6
        if nseen < 2 and not big:
            continue  # one-off small detection: likely a false positive
        if max(box["size"]) > 6 or min(box["size"][0], box["size"][2]) < 0.02:
            continue
        if not plausible(label, box, info):
            continue
        tot = sum(o["votes"].values())
        rec = {"label": label, "score": round(float(np.mean([d["score"] for d in o["dets"]])), 3), "views": nseen,
               "det_votes": {k: round(v / tot, 3) for k, v in o["votes"].items()},
               **box, "static": label in STATIC}
        if label in ARCH:
            arch.append(rec)
            continue
        rec["id"] = f"obj{len(objects):03d}"
        # best views for generation: big, sharp, confident, not cut by the frame edge
        cands = sorted(o["dets"], key=lambda d: -(d["score"] * np.sqrt(d["area"]) * np.sqrt(d["sharp"]) * (0.3 if d["edge"] else 1)))
        rec["best_views"] = []
        used = set()
        for d in cands:
            if d["frame"] in used:
                continue
            used.add(d["frame"])
            fn = f"{rec['id']}_{len(rec['best_views'])}.png"
            save_crop(os.path.join(a.processed, "images", d["frame"]), d["mask"], os.path.join(a.out, "views", fn))
            save_context(os.path.join(a.processed, "images", d["frame"]), d["box"], os.path.join(a.out, "views", fn.replace(".png", "_ctx.jpg")))
            rec["best_views"].append({"frame": d["frame"], "file": f"views/{fn}", "box": [round(v, 1) for v in d["box"]],
                                      "edge": d["edge"]})
            if len(rec["best_views"]) == 3:
                break
        rec["frames"] = sorted({d["frame"] for d in o["dets"]})
        # per-frame masks (half resolution) so the builder colours the object only from its own pixels
        mk = {}
        for d in sorted(o["dets"], key=lambda d: -d["area"]):
            if d["frame"] not in mk and len(mk) < 24:
                mk[d["frame"]] = np.packbits(d["mask"][::2, ::2])
        np.savez_compressed(os.path.join(a.out, "views", f"{rec['id']}_masks.npz"), shape=np.array(d["mask"][::2, ::2].shape),
                            frames=np.array(list(mk)), **{f"m{i}": v for i, v in enumerate(mk.values())})
        np.save(os.path.join(a.out, "views", f"{rec['id']}_points.npy"), P.astype(np.float32))
        objects.append(rec)

    relabel(objects, a.out)
    supports(objects)
    fp = [np.load(os.path.join(a.out, "views", f"{o['id']}_points.npy"))[:, [0, 2]] for o in objects
          if o["support"] == "floor" and o["center"][1] - o["size"][1] / 2 < 0.3]
    room = room_layout(seed, T, frames, extra_xz=np.concatenate(fp) if fp else None)
    graph = {"version": 1, "units": "metres", "up": "+Y", "world_from_vggt": T.round(6).tolist(), "frame": info,
             "room": room, "objects": objects, "architecture": arch,
             "stats": {"keyframes": len(keys), "detections": len(dets), "seconds": round(time.time() - t0)}}
    with open(os.path.join(a.out, "scene_graph.json"), "w") as f:
        json.dump(graph, f, indent=1)
    plan_preview(graph, G.apply(T, seed), os.path.join(a.preview_dir, "plan.jpg"))
    counts = {}
    for o in objects:
        counts[o["label"]] = counts.get(o["label"], 0) + 1
    print(f"[understand] {len(objects)} objects, {len(arch)} doors/windows from {len(dets)} detections in "
          f"{time.time() - t0:.0f}s: {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}", flush=True)


def erode(m, r):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.erode(m.astype(np.uint8), k) > 0


def main_component(P, voxel):
    """Keep the connected part(s) of an object's points that hold most of them (drops stray depth bleed)."""
    from scipy import ndimage
    q = np.floor(P / voxel).astype(int)
    q -= q.min(0)
    grid = np.zeros(q.max(0) + 1, bool)
    grid[tuple(q.T)] = True
    lab, n = ndimage.label(ndimage.binary_dilation(grid))
    if n <= 1:
        return P
    ids = lab[tuple(q.T)]
    counts = np.bincount(ids, minlength=n + 1)
    counts[0] = 0
    keep = counts >= 0.25 * counts.max()
    return P[keep[ids]]


def aabb(P):
    return np.percentile(P, 3, 0), np.percentile(P, 97, 0)


def merge_by_box(inst):
    """Second pass: the same object seen from far-apart frames can miss the voxel overlap test. Merge compatible
    instances whose 3D boxes overlap a lot or contain each other's centre. Box stats are cached per instance and only
    recomputed for the instance that grew."""
    def stats(o):
        P = np.concatenate(o["P"])
        if len(P) > 20000:
            P = P[np.random.default_rng(0).choice(len(P), 20000, replace=False)]
        lo, hi = aabb(P)
        o["_s"] = (lo, hi, np.prod(hi - lo), np.median(P, 0), max(o["votes"], key=o["votes"].get))
    for o in inst:
        stats(o)
    alive = [True] * len(inst)
    changed = True
    while changed:
        changed = False
        for i in range(len(inst)):
            if not alive[i]:
                continue
            for j in range(i + 1, len(inst)):
                if not alive[j]:
                    continue
                a0, a1, va, ca, la = inst[i]["_s"]
                b0, b1, vb, cb, lb = inst[j]["_s"]
                if not compatible(la, lb):
                    continue
                inter = np.prod(np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None))
                if inter <= 0 and not (np.all(ca >= b0) and np.all(ca <= b1)) and not (np.all(cb >= a0) and np.all(cb <= a1)):
                    continue
                inside = (np.all(ca >= b0) and np.all(ca <= b1)) or (np.all(cb >= a0) and np.all(cb <= a1))
                if inter / max(1e-9, min(va, vb)) > 0.4 or inside:
                    a, b = inst[i], inst[j]
                    a["P"] += b["P"]
                    a["dets"] += b["dets"]
                    a["vox"] |= b["vox"]
                    for k, v in b["votes"].items():
                        a["votes"][k] = a["votes"].get(k, 0) + v
                    alive[j] = False
                    stats(a)
                    changed = True
    out = [o for o, k in zip(inst, alive) if k]
    for o in out:
        o.pop("_s", None)
    return out


FURNITURE = {"sofa", "bed", "table", "coffee table", "cabinet", "wardrobe", "counter", "refrigerator", "ottoman"}


def absorb_parts(inst):
    """Fragments of a big piece of furniture detected under other names ("bed", "pillow" for a sofa's chaise and
    backrest) become part of it: most of the fragment lies inside the furniture's box and it is not small relative
    to it. Genuinely separate items on top (a cushion, a bag) are small and stay separate."""
    def lab(o):
        return max(o["votes"], key=o["votes"].get)
    Ps = [np.concatenate(o["P"]) for o in inst]
    box = [aabb(P) for P in Ps]
    order = sorted(range(len(inst)), key=lambda i: -np.prod(np.ptp(Ps[i], 0)))
    gone = set()
    for bi in order:
        if bi in gone or lab(inst[bi]) not in FURNITURE:
            continue
        b0, b1 = box[bi]
        vb = np.prod(b1 - b0)
        for si in order:
            if si == bi or si in gone:
                continue
            PS = Ps[si]
            s0, s1 = box[si]
            inside = np.mean(np.all((PS >= b0 - 0.05) & (PS <= b1 + 0.05), axis=1))
            if inside > 0.6 and np.prod(s1 - s0) > 0.12 * vb and lab(inst[si]) not in ("bag", "backpack", "laptop", "box"):
                inst[bi]["P"] += inst[si]["P"]
                inst[bi]["dets"] += inst[si]["dets"]
                gone.add(si)
    return [o for i, o in enumerate(inst) if i not in gone]


RELABEL = ["sofa", "armchair", "chair", "stool", "ottoman", "coffee table", "table", "bed", "pillow", "cabinet",
           "wardrobe", "shelf", "kitchen counter", "refrigerator", "microwave", "stove", "sink", "water dispenser",
           "washing machine", "air conditioner", "ceiling fan", "tube light", "lamp", "television", "speaker", "laptop",
           "plant", "vase", "painting", "mirror", "curtain", "rug", "suitcase", "backpack", "bag", "box", "basket",
           "bucket", "trash can", "bottle", "jar", "cooking pot", "pan", "kettle", "shoe", "slipper", "clothes",
           "door", "window", "wall", "floor", "ceiling"]
RELABEL_MAP = {"kitchen counter": "counter", "slipper": "shoe", "cooking pot": "pot", "tube light": "light"}


def relabel(objects, out_dir):
    """Second opinion from SigLIP 2 on each object's best crop: Grounding DINO knows a fridge, not a fridge with a
    flower print. A confident SigLIP answer overrides; 'wall/floor/ceiling' marks a false detection."""
    import torch
    from transformers import AutoModel, AutoProcessor
    name = "google/siglip2-so400m-patch14-384"
    proc, model = AutoProcessor.from_pretrained(name), AutoModel.from_pretrained(name).to("cuda").eval()
    texts = [f"a photo of a {c}" for c in RELABEL]
    for o in objects:
        ims = []
        for v in o["best_views"][:3]:
            im = Image.open(os.path.join(out_dir, v["file"])).convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            bg.alpha_composite(im)
            ims.append(bg.convert("RGB"))
        ctx = [Image.open(os.path.join(out_dir, v["file"].replace(".png", "_ctx.jpg"))).convert("RGB")
               for v in o["best_views"][:3] if os.path.exists(os.path.join(out_dir, v["file"].replace(".png", "_ctx.jpg")))]
        inp = proc(text=texts, images=ims + ctx, padding="max_length", max_length=64, return_tensors="pt").to("cuda")
        with torch.no_grad():
            pr = torch.softmax(model(**inp).logits_per_image, -1)  # [views, labels]
        p = pr[:len(ims)].mean(0)
        if ctx:  # what it looks like, plus a little of where it is (surroundings would otherwise win: a pillow's
            # context crop is mostly sofa)
            wc = 0.15 if max(o["size"]) < 0.8 else 0.3
            p = (1 - wc) * p + wc * pr[len(ims):].mean(0)
        p = p.cpu().numpy()
        sig = {}
        for c, pc in zip(RELABEL, p):
            c = RELABEL_MAP.get(c, c)
            sig[c] = max(sig.get(c, 0.0), float(pc))
        o["detector_label"] = o["label"]
        top = max(sig, key=sig.get)
        if top in ("wall", "floor", "ceiling") and sig[top] > 0.6:
            o["label"] = top   # false detection, removed below
            o["label_confidence"] = round(sig[top], 3)
            continue
        # one decision from both opinions (detector votes across frames + SigLIP), among labels that make physical
        # sense for this object's measured size and position (a 1.4 m thing standing on the floor isn't a painting)
        det = o.get("det_votes", {o["label"]: 1.0})
        cands = {c for c in set(sig) | set(det) if c not in ("wall", "floor", "ceiling", "door", "window")}
        # geometric fusion: a label needs support from both opinions — SigLIP saying ~0 for the detector's label
        # (a "painting" that looks like a fridge in context) sinks it, however unanimous the detector was
        wd = 0.6 if DETECTOR["name"] == "sam3" else 0.35   # SAM 3's own labels are much more reliable
        scored = sorted((((det.get(c, 0.0) + 0.05) ** wd * (sig.get(c, 0.0) + 0.05) ** (1 - wd), c) for c in cands
                         if fits(c, o)), reverse=True)
        if scored:
            o["label"] = scored[0][1]
            o["label_confidence"] = round(float(scored[0][0]), 3)
            o["label_scores"] = [[c, round(float(v), 3)] for v, c in scored[:3]]
    before = len(objects)
    objects[:] = [o for o in objects if o["label"] not in ("wall", "floor", "ceiling")]
    for i, o in enumerate(objects):
        o["static"] = o["label"] in STATIC or o["label"] in ("light",)
    print(f"[understand] SigLIP relabelled {sum(o['label'] != o['detector_label'] for o in objects)} objects, "
          f"dropped {before - len(objects)} wall/floor false detections", flush=True)


WALL_ITEMS = {"painting", "mirror", "television", "curtain", "clock"}
FLOOR_STANDING = {"sofa", "armchair", "chair", "bed", "table", "coffee table", "ottoman", "stool", "bench",
                  "refrigerator", "washing machine", "wardrobe", "plant", "trash can", "bin", "bucket", "suitcase"}


def fits(label, o):
    """Can an object of this measured size and position be a <label>?"""
    bottom = o["center"][1] - o["size"][1] / 2
    top = o["center"][1] + o["size"][1] / 2
    h = o["size"][1]
    if label in WALL_ITEMS and bottom < 0.3 and h > 0.9:
        return False            # standing on the floor and tall: furniture or an appliance, not a wall item
    if label == "ceiling fan":
        return top > 1.9
    if label in ("light", "lamp") and top < 0.5:
        return False            # reflection of a light in a glossy floor
    if label in FLOOR_STANDING and bottom > 0.6:
        return False
    if label in ("shoe", "slipper") and bottom > 0.5:
        return False
    return True


def plausible(label, box, info):
    """Common-sense checks on where things can be (metres, floor at 0)."""
    bottom = box["center"][1] - box["size"][1] / 2
    top = box["center"][1] + box["size"][1] / 2
    if label == "ceiling fan":
        return top > 1.9
    if label in ("lamp", "light") and top < 0.4:
        return False  # a light "on the floor" is its reflection in a glossy floor
    if label in ("sofa", "armchair", "chair", "bed", "table", "coffee table", "ottoman", "stool", "bench",
                 "refrigerator", "washing machine", "suitcase", "bucket", "trash can", "bin", "plant", "shoe"):
        return bottom < 0.6  # furniture and floor items stand on (or near) the floor
    return True


def save_context(img_path, box, out, pad=0.35):
    """The object in its surroundings (unmasked): a fridge is recognisable next to the kitchen counter, much less as a
    cut-out dark panel."""
    im = Image.open(img_path).convert("RGB")
    x0, y0, x1, y1 = box
    s = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    im.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).save(out, quality=90)


def save_crop(img_path, mask, out, pad=0.12):
    im = np.asarray(Image.open(img_path).convert("RGB"))
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    s = int(max(y1 - y0, x1 - x0) * (1 + pad))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    canvas = np.zeros((s, s, 4), np.uint8)
    ya, xa = cy - s // 2, cx - s // 2
    sy0, sx0 = max(0, ya), max(0, xa)
    sy1, sx1 = min(im.shape[0], ya + s), min(im.shape[1], xa + s)
    canvas[sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa, :3] = im[sy0:sy1, sx0:sx1]
    canvas[sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa, 3] = mask[sy0:sy1, sx0:sx1] * 255
    Image.fromarray(canvas).save(out)


def supports(objects):
    """What each object rests on: the floor, or the object whose top is just under its bottom."""
    for o in objects:
        bottom = o["center"][1] - o["size"][1] / 2
        o["support"] = "floor"
        if bottom < 0.12:
            continue
        best = None
        for p in objects:
            if p is o:
                continue
            top = p["center"][1] + p["size"][1] / 2
            dx = abs(o["center"][0] - p["center"][0]) < (p["size"][0] + p["size"][2]) / 2
            dz = abs(o["center"][2] - p["center"][2]) < (p["size"][0] + p["size"][2]) / 2
            if dx and dz and abs(top - bottom) < 0.15 and (best is None or top > best[1]):
                best = (p["id"], top)
        o["support"] = best[0] if best else ("wall" if o["static"] else "floor")


def room_layout(seed, T, frames, cell=0.05, extra_xz=None):
    """Floor footprint polygon (Manhattan-snapped) and ceiling height from the dense depth points."""
    import cv2
    W = G.apply(T, seed)
    cams = G.apply(T, np.array([f["c2w"][:3, 3] for f in frames]))
    floor = W[np.abs(W[:, 1]) < 0.08]
    pts = np.vstack([floor[:, [0, 2]], cams[:, [0, 2]]] + ([extra_xz] if extra_xz is not None else []))
    # (furniture footprints are included: the floor under a sofa is never seen, but the sofa is inside the room)
    lo = pts.min(0) - 0.5   # full extent: percentiles clipped off whole rooms seen in few frames (the kitchen)
    hi = pts.max(0) + 0.5
    shape = (int((hi[1] - lo[1]) / cell) + 1, int((hi[0] - lo[0]) / cell) + 1)
    occ = np.zeros(shape, np.uint8)
    q = ((pts - lo) / cell).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < shape[0])
    occ[q[ok, 1], q[ok, 0]] = 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    occ = cv2.morphologyEx(cv2.dilate(occ, k, iterations=2), cv2.MORPH_CLOSE, k, iterations=3)
    occ = cv2.erode(occ, k, iterations=1)
    cnts, _ = cv2.findContours(occ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 4, True)[:, 0, :].astype(float)
    poly = c * cell + lo
    poly = rectilinear(poly)
    up = W[:, 1]
    ceiling = float(np.percentile(up[up > 1.6], 90)) if (up > 1.6).sum() > 100 else 2.8
    area = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))
    return {"floor_polygon": np.round(poly, 3).tolist(), "ceiling_height": round(min(max(ceiling, 2.2), 4.0), 3),
            "floor_area": round(float(area), 2)}


def rectilinear(poly, min_edge=0.25):
    """Right-angled floor plan: every edge becomes the nearest axis-aligned wall, consecutive parallel walls merge
    (length-weighted), corners are where consecutive walls meet. Apartments are built from right angles; a slanted
    slab across a room is the contour tracer's approximation, not a wall."""
    n = len(poly)
    edges = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        d = b - a
        L = float(np.hypot(*d))
        if L < 1e-6:
            continue
        horiz = abs(d[0]) >= abs(d[1])                 # runs along X: a wall at constant z
        edges.append([horiz, (a[1] + b[1]) / 2 if horiz else (a[0] + b[0]) / 2, L])
    merged = []
    for e in edges:
        if merged and merged[-1][0] == e[0]:
            m = merged[-1]
            m[1] = (m[1] * m[2] + e[1] * e[2]) / (m[2] + e[2])
            m[2] += e[2]
        else:
            merged.append(e)
    if len(merged) > 1 and merged[0][0] == merged[-1][0]:
        m, e = merged[0], merged.pop()
        m[1] = (m[1] * m[2] + e[1] * e[2]) / (m[2] + e[2])
        m[2] += e[2]
    # drop very short jogs (merge their neighbours) until stable
    changed = True
    while changed and len(merged) > 4:
        changed = False
        for i, e in enumerate(merged):
            if e[2] < min_edge:
                prv, nxt = merged[i - 1], merged[(i + 1) % len(merged)]
                if prv[0] == nxt[0]:
                    w = prv[2] + nxt[2]
                    prv[1] = (prv[1] * prv[2] + nxt[1] * nxt[2]) / w
                    prv[2] = w
                    for j in sorted({i, (i + 1) % len(merged)}, reverse=True):
                        merged.pop(j)
                    changed = True
                    break
    if len(merged) < 4:
        return manhattan(poly)
    corners = []
    for i in range(len(merged)):
        e, f = merged[i], merged[(i + 1) % len(merged)]
        if e[0] == f[0]:
            continue
        corners.append([f[1], e[1]] if e[0] else [e[1], f[1]])   # (x from the vertical wall, z from the horizontal)
    return np.array(corners)


def manhattan(poly, tol_deg=20):
    """Snap near-axis polygon edges to the X/Z axes (walls are straight and square)."""
    p = poly.copy()
    n = len(p)
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        d = b - a
        ang = np.degrees(np.arctan2(d[1], d[0])) % 180
        if min(ang, 180 - ang) < tol_deg:      # ~horizontal (along X): share z
            z = (a[1] + b[1]) / 2
            p[i][1] = p[(i + 1) % n][1] = z
        elif abs(ang - 90) < tol_deg:          # ~along Z: share x
            x = (a[0] + b[0]) / 2
            p[i][0] = p[(i + 1) % n][0] = x
    return p


def overlay(im, boxes, labels, scores, masks):
    ov = np.asarray(im).astype(float)
    rng = np.random.default_rng(1)
    for m in masks:
        col = rng.integers(40, 255, 3)
        ov[m] = ov[m] * 0.45 + col * 0.55
    o = Image.fromarray(ov.astype(np.uint8))
    d = ImageDraw.Draw(o)
    for b, l, s in zip(boxes, labels, scores):
        d.rectangle(list(map(float, b)), outline=(255, 40, 40), width=3)
        d.text((b[0] + 5, b[1] + 4), f"{l} {s:.2f}", fill=(255, 255, 0))
    o.thumbnail((1400, 800))
    return o


def plan_preview(graph, W, out, px=80):
    """Top-down plan: floor footprint, points, labelled object boxes."""
    import cv2
    poly = np.array(graph["room"]["floor_polygon"])
    allxz = np.vstack([poly, W[:, [0, 2]]])
    lo, hi = np.percentile(allxz, 1, 0) - 0.5, np.percentile(allxz, 99, 0) + 0.5
    size = ((hi - lo) * px).astype(int) + 1
    img = np.full((size[1], size[0], 3), 250, np.uint8)
    to = lambda xz: ((np.asarray(xz) - lo) * px).astype(int)  # noqa: E731
    sel = (W[:, 1] > 0.1) & (W[:, 1] < 2.0)
    q = to(W[sel][:, [0, 2]])
    ok = (q >= 0).all(1) & (q[:, 0] < size[0]) & (q[:, 1] < size[1])
    img[q[ok, 1], q[ok, 0]] = (200, 200, 200)
    cv2.polylines(img, [to(poly).reshape(-1, 1, 2)], True, (90, 90, 90), 2)
    for o in graph["objects"] + graph["architecture"]:
        c, s, yaw = np.array(o["center"])[[0, 2]], np.array(o["size"])[[0, 2]] / 2, o["yaw"]
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * s @ R.T + c
        col = (60, 140, 220) if o.get("id") else (60, 180, 90)
        cv2.polylines(img, [to(corners).reshape(-1, 1, 2)], True, col, 2)
        cv2.putText(img, o["label"], tuple(int(v) for v in to(c)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
