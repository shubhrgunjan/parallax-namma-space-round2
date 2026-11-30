#!/usr/bin/env python3
"""Stand-ins for ffmpeg/COLMAP/nerfstudio so the GPU orchestration can be tested on any laptop.
Each tool produces the files the real one would, from test/sample_scene."""
import os, sys, json, shutil, time
import numpy as np
tool = os.path.basename(sys.argv[0]); args = sys.argv[1:]
SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sample_scene")
def arg(flag): return args[args.index(flag) + 1]
if tool == "nvidia-smi":
    print("Fake GPU")
elif tool == "ffprobe":
    print("30.0")
elif tool == "ffmpeg":
    import cv2
    out = args[-1]
    rng = np.random.default_rng(0)
    for i in range(60):
        img = (rng.random((240, 320)) * 255).astype(np.uint8)  # noisy = sharp
        cv2.imwrite(out % (i + 1), img)
        print(f"out_time_us={int((i + 1) / 60 * 30e6)}", flush=True)
    print("progress=end")
elif tool == "ns-process-data":
    out = arg("--output-dir"); os.makedirs(out, exist_ok=True)
    for m in ["Starting feature extraction", "Done extracting COLMAP features.", "Done matching COLMAP features.", "Done COLMAP bundle adjustment."]:
        print(m, flush=True); time.sleep(0.2)
    for f in ("transforms.json",): shutil.copy(os.path.join(SAMPLE, "processed", f), out)
elif tool == "ns-train":
    out = os.path.join(arg("--output-dir"), "processed", "splatfacto", "2026-10-12_000000")
    os.makedirs(os.path.join(out, "nerfstudio_models"), exist_ok=True)
    iters = int(arg("--max-num-iterations"))
    for k in range(1, 6):
        print(f"{iters * k // 5}       ({k * 20:.2f}%)       10 ms     1 s", flush=True)
        time.sleep(float(os.environ.get("FAKE_TRAIN_STEP_S", "0.2")))
    open(os.path.join(out, "config.yml"), "w").write("fake: true\n")
    open(os.path.join(out, "nerfstudio_models", "step-000006999.ckpt"), "w").write("x")
    shutil.copy(os.path.join(SAMPLE, "processed", "dataparser_transforms.json"), out)
elif tool == "ns-export":
    shutil.copy(os.path.join(SAMPLE, "splat.ply"), os.path.join(arg("--output-dir"), "splat.ply"))
elif tool == "colmap":
    print("COLMAP fake  global_mapper")
    if args and args[0] in ("mapper", "global_mapper"):
        import struct
        model = os.path.join(arg("--output_path"), "0"); os.makedirs(model, exist_ok=True)
        with open(os.path.join(model, "images.bin"), "wb") as f:
            f.write(struct.pack("<Q", len(os.listdir(arg("--image_path")))))
