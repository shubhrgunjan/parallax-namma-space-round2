#!/usr/bin/env python3
"""
compare_plans.py — object recall of one layout plan against a reference plan of the same capture (same cameras).

    python scripts/compare_plans.py --reference work/x/understand_full/scene_graph.json \
                                    --candidate work/x/understand/scene_graph.json [--out recall.json]

Used to check the fast build (SAM 3 on every 4th keyframe) against SAM 3 on every keyframe: an object counts as found
when the candidate has one of a compatible label whose footprint overlaps it (or whose centre is close, for things
with no footprint). Prints recall, precision and the missed objects; exits non-zero when recall is below --min-recall.
"""

import argparse
import json
import sys

import numpy as np

# labels the layout treats as the same kind of thing (gen/layout.py COMPAT, kept in step by hand)
COMPAT = [{"chair", "armchair", "sofa", "bean bag", "stool"}, {"table", "coffee table", "counter", "desk"},
          {"television", "whiteboard", "monitor"}, {"stand", "shelf"}, {"cabinet", "wardrobe", "shelf"},
          {"monitor", "television", "laptop"}, {"bag", "backpack", "suitcase"}, {"cup", "bottle"}, {"robot", "box"},
          {"book", "box"}]


def compatible(a, b):
    return a == b or any(a in g and b in g for g in COMPAT)


def box_xz(o):
    fp = np.asarray(o.get("footprint") or [], np.float64)
    if len(fp) >= 3:
        return fp.min(0), fp.max(0)
    c, s = np.array([o["center"][0], o["center"][2]]), max(o["size"][0], o["size"][2]) / 2
    return c - s, c + s


def overlap(a, b):
    """Intersection over the smaller box, footprints' axis-aligned bounds in x, z."""
    (alo, ahi), (blo, bhi) = box_xz(a), box_xz(b)
    inter = np.clip(np.minimum(ahi, bhi) - np.maximum(alo, blo), 0, None).prod()
    small = min(np.prod(ahi - alo), np.prod(bhi - blo))
    return float(inter / max(small, 1e-6))


def same(a, b):
    if not compatible(a["label"], b["label"]):
        return False
    d = np.hypot(a["center"][0] - b["center"][0], a["center"][2] - b["center"][2])
    return overlap(a, b) >= 0.3 or d < max(0.25, 0.5 * max(a["size"][0], a["size"][2]))


def match(ref, cand):
    """Greedy one-to-one matching, nearest centres first."""
    pairs = sorted(((np.hypot(r["center"][0] - c["center"][0], r["center"][2] - c["center"][2]), i, j)
                    for i, r in enumerate(ref) for j, c in enumerate(cand) if same(r, c)))
    used_r, used_c, out = set(), set(), {}
    for _, i, j in pairs:
        if i not in used_r and j not in used_c:
            used_r.add(i)
            used_c.add(j)
            out[i] = j
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out")
    ap.add_argument("--min-recall", type=float, default=0.9)
    a = ap.parse_args()
    ref = json.load(open(a.reference))["objects"]
    cand = json.load(open(a.candidate))["objects"]
    m = match(ref, cand)
    missed = [r for i, r in enumerate(ref) if i not in m]
    extra = [c for j, c in enumerate(cand) if j not in set(m.values())]
    recall = len(m) / max(len(ref), 1)
    precision = len(m) / max(len(cand), 1)
    by_label = {}
    for r in missed:
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1
    report = {"reference_objects": len(ref), "candidate_objects": len(cand), "matched": len(m),
              "recall": round(recall, 3), "precision": round(precision, 3),
              "missed_by_label": dict(sorted(by_label.items(), key=lambda kv: -kv[1])),
              "missed": [{"id": r["id"], "label": r["label"], "views": r.get("views"),
                          "size": [round(v, 2) for v in r["size"]]} for r in missed],
              "extra": [{"id": c["id"], "label": c["label"], "views": c.get("views")} for c in extra]}
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)
    print(f"[recall] {len(m)}/{len(ref)} reference objects found (recall {recall:.0%}), "
          f"{len(extra)} extra in the candidate (precision {precision:.0%})")
    if missed:
        print("[recall] missed: " + ", ".join(f"{k} ×{v}" for k, v in report["missed_by_label"].items()))
    sys.exit(0 if recall >= a.min_recall else 1)


if __name__ == "__main__":
    main()
