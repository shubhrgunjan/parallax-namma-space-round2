"""
clean_image.py — turn an object's crop from the walkthrough (blurry, partly hidden, things lying on it, cut by the
frame) into a clean, complete product shot of the same object, so the 3D generator gets the kind of image it was
trained on. This is the step that makes generated assets look like catalogue models instead of melted scans.

Qwen-Image-Edit-2511 (Apache-2.0) with the 8-step Lightning LoRA (Apache-2.0): ~20B, about a minute per image on Thor.
"""

import math

import numpy as np
from PIL import Image

MODEL = "Qwen/Qwen-Image-Edit-2511"
LORA = ("lightx2v/Qwen-Image-Edit-2511-Lightning", "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors")

# what usually sits on / in front of each kind of object and must go
LOOSE = "bags, backpacks, clothes, papers, books, bottles, cables, shoes and any other loose items"
KEEP = {"sofa": "its own seat and back cushions", "armchair": "its own seat cushion", "bed": "its mattress and headboard",
        "table": "nothing on top", "coffee table": "nothing on top", "refrigerator": "its doors and handles",
        "cabinet": "its doors, drawers and handles", "wardrobe": "its doors and handles",
        "counter": "a clean empty worktop", "shelf": "empty shelves"}


def prompt(label, strict=False):
    if label == "rug":
        return ("Show only this rug, laid perfectly flat, seen straight from above so it fills the whole image edge to "
                "edge, as a clean rectangular texture. Remove all furniture, feet, objects and shadows on it and complete "
                "any hidden parts with the same pattern. Same pattern, colours and material, even lighting, sharp.")
    keep = KEEP.get(label)
    keep = f", keeping {keep}" if keep else ""
    return (f"Turn this into a professional studio product photo of the {label} alone{keep}. Remove {LOOSE} that are "
            f"on it, in front of it or around it. Show the entire {label}, complete and undamaged, nothing cut off, "
            f"seen from a three-quarter front view at slightly above eye level. Keep exactly the same design, shape, "
            f"proportions, colours and materials as the original. Clean new condition, even soft studio lighting, "
            f"plain pure white background, no floor, no shadow, sharp focus, high detail."
            + (f" The {label} is completely empty and clear: absolutely nothing on top of it, on it or attached to it."
               if strict else ""))


def prepare(rgba, size=1024, pad=0.08):
    """Masked crop on white, square, object centred — the edit model sees only this object."""
    a = np.asarray(rgba.convert("RGBA")).astype(np.float32) / 255
    rgb = a[..., :3] * a[..., 3:] + (1 - a[..., 3:])
    ys, xs = np.nonzero(a[..., 3] > 0.5)
    if len(ys):
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        s = int(max(y1 - y0, x1 - x0) * (1 + 2 * pad)) + 1
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        canvas = np.ones((s, s, 3), np.float32)
        ya, xa = cy - s // 2, cx - s // 2
        sy0, sx0, sy1, sx1 = max(0, ya), max(0, xa), min(rgb.shape[0], ya + s), min(rgb.shape[1], xa + s)
        canvas[sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa] = rgb[sy0:sy1, sx0:sx1]
        rgb = canvas
    return Image.fromarray((rgb * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)


class CleanImager:
    def __init__(self, steps=8):
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
        from huggingface_hub import hf_hub_download
        self.torch, self.steps = torch, steps
        sched = FlowMatchEulerDiscreteScheduler.from_config({   # Lightning's distillation schedule
            "base_image_seq_len": 256, "base_shift": math.log(3), "invert_sigmas": False, "max_image_seq_len": 8192,
            "max_shift": math.log(3), "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
            "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
            "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False})
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL, scheduler=sched, torch_dtype=torch.bfloat16)
        self.pipe.load_lora_weights(hf_hub_download(*LORA))
        self.pipe.fuse_lora()
        self.pipe.to("cuda")
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, rgba, label, seed=0, context=None, strict=False, prompt_override=None, size=768):
        """rgba: the object's masked crop. context: optional unmasked crop around it (helps with what was hidden).
        size: output side. 768 for objects: TRELLIS.2 conditions on 518 px, and 768 is ~1.8x faster than 1024."""
        img = prepare(rgba)
        images = [img] + ([context.convert("RGB").resize((768, 768))] if context is not None else [])
        p = prompt_override or prompt(label, strict)
        if context is not None:
            p = "The first image shows the object; the second shows it in its room for reference. " + p
        with self.torch.inference_mode():
            out = self.pipe(image=images, prompt=p, negative_prompt=" ", true_cfg_scale=1.0,
                            num_inference_steps=self.steps, height=size, width=size,
                            generator=self.torch.Generator("cuda").manual_seed(seed)).images[0]
        return out

    def close(self):
        del self.pipe
        self.torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("crop")
    ap.add_argument("label")
    ap.add_argument("out")
    ap.add_argument("--context")
    a = ap.parse_args()
    t = time.time()
    ci = CleanImager()
    print(f"loaded {time.time() - t:.0f}s", flush=True)
    t = time.time()
    ci(Image.open(a.crop), a.label, context=Image.open(a.context) if a.context else None).save(a.out)
    print(f"edited {time.time() - t:.0f}s", flush=True)
