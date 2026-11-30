"""Asset library: every object we generate is kept, and a new object that looks like one we already have reuses it
instead of being generated again (~90 s of image clean-up + TRELLIS.2 on the Thor, versus a file copy).

A reused asset still goes through the normal build: it is fitted to this object's measured box and checked against
this video (fit.register), and its colours are matched to this object's own video crop, so only the shape is
borrowed. Matching asks for the same kind of thing, similar proportions and a similar-looking video crop (SigLIP 2).

    python gen/library.py --add-work ~/parallax/work/<space>      # backfill from a finished replica build
    python gen/library.py --stats
"""
import argparse
import json
import os
import shutil
import time

import numpy as np

LIB = os.environ.get("PARALLAX_LIBRARY_DIR", os.path.expanduser("~/parallax/library"))
ENABLED = os.environ.get("PARALLAX_LIBRARY", "1") != "0"
# same kind: a chair asset may stand in for an armchair seen alike, not for a table
KINDS = [{"sofa", "armchair", "couch"}, {"chair", "stool", "office chair"}, {"table", "coffee table", "desk"},
         {"cabinet", "wardrobe", "dresser", "shelf", "bookshelf"}, {"bag", "backpack", "suitcase"}, {"lamp", "light"}]
MIN_SIM = 0.86          # SigLIP 2 cosine between video crops; copies of one model score ~0.9+, different models < 0.8
MAX_ASPECT = 0.25       # proportions (height/width, depth/width) within 25%: the fit stretches, it doesn't redesign


def _same_kind(a, b):
    return a == b or any(a in k and b in k for k in KINDS)


def _ratios(size):
    w, h, d = (max(float(x), 1e-3) for x in size)
    return np.array([h / w, d / w])


class Library:
    def __init__(self, root=LIB):
        self.root = root
        self.index_path = os.path.join(root, "index.jsonl")
        self.items = []
        if os.path.exists(self.index_path):
            self.items = [json.loads(line) for line in open(self.index_path) if line.strip()]
        self.emb = np.array([it["emb"] for it in self.items], np.float32) if self.items else np.zeros((0, 1))

    def find(self, label, size, emb):
        """Best reusable asset for an object, or None: (item, similarity)."""
        if not self.items:
            return None
        sims = self.emb @ np.asarray(emb, np.float32)
        r = _ratios(size)
        best = None
        for i in np.argsort(-sims):
            if sims[i] < MIN_SIM:
                break
            it = self.items[i]
            if not _same_kind(it["label"], label):
                continue
            if np.any(np.abs(_ratios(it["size"]) - r) > MAX_ASPECT * np.maximum(r, _ratios(it["size"]))):
                continue
            best = (it, float(sims[i]))
            break
        return best

    def add(self, label, size, emb, raw, clean, source):
        """Keep a generated asset: its raw mesh (before colour matching) and clean reference."""
        key = f"{label.replace(' ', '_')}-{int(time.time() * 1000) % 10**10:010d}"
        d = os.path.join(self.root, key)
        os.makedirs(d, exist_ok=True)
        shutil.copy(raw, os.path.join(d, "mesh.glb"))
        if clean and os.path.exists(clean):
            shutil.copy(clean, os.path.join(d, "clean.png"))
        it = {"key": key, "label": label, "size": [round(float(x), 3) for x in size],
              "emb": [round(float(x), 5) for x in np.asarray(emb).ravel()], "source": source}
        with open(self.index_path, "a") as f:
            f.write(json.dumps(it) + "\n")
        self.items.append(it)
        self.emb = np.array([x["emb"] for x in self.items], np.float32)
        return key

    def files(self, it):
        d = os.path.join(self.root, it["key"])
        return os.path.join(d, "mesh.glb"), os.path.join(d, "clean.png")

    def has_source(self, source):
        return any(it["source"] == source for it in self.items)


def crop_embedding(judge, understand, o):
    """SigLIP 2 embedding of the object's best video crop on white (what share_groups and the library compare)."""
    from PIL import Image
    im = Image.open(os.path.join(understand, o["best_views"][0]["file"])).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    return judge.embed([bg.convert("RGB")])[0].cpu().numpy()


def add_work(work, lib, judge):
    """Backfill from a finished replica build: each generated asset (first candidate) with its object's crop."""
    understand, comp = os.path.join(work, "understand"), os.path.join(work, "composed")
    g = json.load(open(os.path.join(understand, "scene_graph.json")))
    n = 0
    for o in g["objects"]:
        raw = os.path.join(comp, "raw", f"{o['id']}_s1.glb")
        source = f"{os.path.basename(work.rstrip('/'))}/{o['id']}"
        if not os.path.exists(raw) or not o.get("best_views") or lib.has_source(source):
            continue
        lib.add(o["label"], o["size"], crop_embedding(judge, understand, o), raw,
                os.path.join(comp, "clean", f"{o['id']}.png"), source)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--add-work", nargs="*", default=[], help="work dirs of finished replica builds")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    lib = Library()
    if a.add_work:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import polish as PL
        judge = PL.Judge()
        for w in a.add_work:
            print(f"{w}: +{add_work(w, lib, judge)} assets", flush=True)
    from collections import Counter
    print(f"library {lib.root}: {len(lib.items)} assets", dict(Counter(it["label"] for it in lib.items).most_common()))


if __name__ == "__main__":
    main()
