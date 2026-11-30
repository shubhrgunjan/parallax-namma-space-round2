#!/bin/bash
# Parallax "Clean 3D" toolchain — object understanding + generation + physics, in its own environment (genv) so its
# dependencies never disturb the splat pipeline. Called by setup_thor.sh; safe to re-run.
#
#   genv (micromamba, python 3.12) torch cu130 + transformers (Grounding DINO, SAM 2.1, SigLIP 2), TripoSG (VAST-AI,
#                                  MIT), nvdiffrast, trimesh/pymeshlab/shapely, pybullet (V-HACD), fast-simplification
#   weights (official, ungated)    IDEA-Research/grounding-dino-base, facebook/sam2.1-hiera-large,
#                                  google/siglip2-so400m-patch14-384, VAST-AI/TripoSG
#   ~/parallax/genv.sh             activation used by server/pipeline.py for the gen/ scripts
set -eo pipefail
ROOT=${PARALLAX_HOME:-$HOME/parallax}
[ -z "$PARALLAX_HOME" ] && [ ! -d "$ROOT" ] && [ -d "$HOME/namma" ] && ROOT=$HOME/namma
CODE=$(cd "$(dirname "$0")/.." && pwd)
MM=$ROOT/bin/micromamba
export MAMBA_ROOT_PREFIX=$ROOT/mamba
log() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }

log "generation env"
[ -d "$ROOT/genv" ] || $MM create -y -q -p "$ROOT/genv" -c conda-forge python=3.12
PY=$ROOT/genv/bin/python
NV=$ROOT/genv/lib/python3.12/site-packages/nvidia
cat > "$ROOT/genv.sh" <<EOF
# source this for the object-generation toolchain (Clean 3D) — separate from the splat env
export PATH=$ROOT/genv/bin:$ROOT/env/bin:\$PATH
unset LDFLAGS CFLAGS CXXFLAGS CPPFLAGS LD
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export CUDA_HOME=$ROOT/env TORCH_CUDA_ARCH_LIST=11.0 MAX_JOBS=12
export CPATH=$ROOT/env/targets/sbsa-linux/include:$NV/cu13/include LIBRARY_PATH=$ROOT/env/targets/sbsa-linux/lib:$ROOT/env/lib:$NV/cu13/lib
export LD_LIBRARY_PATH=$ROOT/env/lib:\$LD_LIBRARY_PATH
EOF
# shellcheck disable=SC1091
source "$ROOT/genv.sh"

log "PyTorch (same build as the splat env)"
TV=$("$ROOT/env/bin/python" -c "import torch,torchvision;print(torch.__version__.split('+')[0], torchvision.__version__.split('+')[0])")
set -- $TV
$PY -c "import torch" 2>/dev/null || $PY -m pip install -q "torch==$1" "torchvision==$2" --index-url https://download.pytorch.org/whl/cu130

log "Python packages"
$PY -m pip install -q -U pip wheel setuptools
$PY -m pip install -q "transformers>=5.19" "diffusers>=0.41" "huggingface_hub>=1.33" safetensors einops opencv-python-headless \
    "trimesh>=5.1" "pymeshlab>=2025.7" "shapely>=2.2" mapbox_earcut scipy "scikit-image>=0.26" pillow omegaconf peft \
    jaxtyping typeguard pybullet fast_simplification ninja xatlas kornia   # kornia: BiRefNet (TRELLIS.2 background removal)
$PY -m pip install -q diso --no-build-isolation

log "nvdiffrast (compiled for this GPU)"
X=$ROOT/third_party/ext
mkdir -p "$X"
[ -d "$X/nvdiffrast" ] || git clone -q -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git "$X/nvdiffrast"
$PY -c "import nvdiffrast.torch" 2>/dev/null || $PY -m pip install -q "$X/nvdiffrast" --no-build-isolation

log "MapAnything (metric scale for the VGGT reconstruction; facebook/map-anything-apache weights)"
MA=$ROOT/third_party/map-anything
[ -d "$MA/.git" ] || git clone -q --depth 1 https://github.com/facebookresearch/map-anything.git "$MA"
# torch stays the build above: pip only adds what MapAnything needs on top
$PY -c "import mapanything" 2>/dev/null || $PY -m pip install -q -e "$MA" "torch==$1" "torchvision==$2" \
    --extra-index-url https://download.pytorch.org/whl/cu130

# MapAnything's encoder loads DINOv2 through torch.hub, which first asks the GitHub API to validate the repo; on
# rate-limited or slow GitHub networks that fails (HTTP 403) and the scale silently falls back to a guess. A populated
# hub cache is used as-is, with no API call: put the repo and the ViT-g/14 weights there directly.
HUB=$HOME/.cache/torch/hub
if [ ! -d "$HUB/facebookresearch_dinov2_main" ]; then
  mkdir -p "$HUB/checkpoints"
  curl -fsSL --retry 5 -o /tmp/dinov2_main.zip https://codeload.github.com/facebookresearch/dinov2/zip/refs/heads/main
  rm -rf "$HUB/dinov2-main" && unzip -q -o /tmp/dinov2_main.zip -d "$HUB" && mv "$HUB/dinov2-main" "$HUB/facebookresearch_dinov2_main"
  rm -f /tmp/dinov2_main.zip
fi
[ -f "$HUB/checkpoints/dinov2_vitg14_pretrain.pth" ] || curl -fsSL --retry 5 -C - -o "$HUB/checkpoints/dinov2_vitg14_pretrain.pth" \
    https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_pretrain.pth

log "TripoSG (VAST-AI, MIT)"
T3=$ROOT/third_party/TripoSG
[ -d "$T3" ] || git clone -q https://github.com/VAST-AI-Research/TripoSG.git "$T3"
git -C "$T3" checkout -q fc5c409

log "model weights (official, ungated)"
$PY - <<'EOF'
from huggingface_hub import snapshot_download
for repo in ["IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-large",
             "google/siglip2-so400m-patch14-384", "VAST-AI/TripoSG"]:
    snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.yaml"])
    print("  ", repo)
EOF

log "gated models (SAM 3 detector, TRELLIS.2 via DINOv3) — need 'hf auth login' + approved access"
if $PY -c "from huggingface_hub import hf_hub_download as d; d('facebook/sam3','config.json'); d('facebook/dinov3-vitl16-pretrain-lvd1689m','config.json')" 2>/dev/null; then
  $PY -c "from huggingface_hub import snapshot_download as s; s('facebook/sam3', allow_patterns=['*.json','*.safetensors','*.txt']); s('facebook/dinov3-vitl16-pretrain-lvd1689m'); s('ZhengPeng7/BiRefNet'); s('microsoft/TRELLIS-image-large', allow_patterns=['ckpts/ss_dec_conv3d_16l8_fp16*','pipeline.json']); print('  ', s('microsoft/TRELLIS.2-4B'))"
  TR=$ROOT/third_party/TRELLIS.2
  [ -d "$TR" ] || git clone -q --recursive https://github.com/microsoft/TRELLIS.2.git "$TR"
  git -C "$TR" checkout -q 75fbf01
  # transformers >= 5 moved DINOv3's layers under .model
  grep -q "self.model.model.layer" "$TR/trellis2/modules/image_feature_extractor.py" || sed -i \
    's/        for i, layer_module in enumerate(self.model.layer):/        layers = self.model.layer if hasattr(self.model, "layer") else self.model.model.layer\n        for i, layer_module in enumerate(layers):/' \
    "$TR/trellis2/modules/image_feature_extractor.py"
  for repo in JeffreyXiang/FlexGEMM JeffreyXiang/CuMesh; do
    d=$X/$(basename $repo); [ -d "$d" ] || git clone -q --recursive https://github.com/$repo.git "$d"
  done
  rm -rf "$X/o-voxel"; cp -r "$TR/o-voxel" "$X/o-voxel"
  for d in FlexGEMM CuMesh o-voxel; do
    sed -i 's/c++17/c++20/g' "$X/$d/setup.py"          # current PyTorch headers need C++20
    $PY -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec({'FlexGEMM':'flex_gemm','CuMesh':'cumesh','o-voxel':'o_voxel'}['$d']) else 1)" \
      || $PY -m pip install -q "$X/$d" --no-build-isolation
  done
  L=$ROOT/third_party/trellis2_local; mkdir -p "$L"
  SNAP=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('microsoft/TRELLIS.2-4B'))")
  ln -sfn "$SNAP/ckpts" "$L/ckpts"
  $PY -c "import json; c=json.load(open('$SNAP/pipeline.json')); c['args']['rembg_model']['args']['model_name']='ZhengPeng7/BiRefNet'; json.dump(c, open('$L/pipeline.json','w'), indent=1)"
  echo "  SAM 3 + TRELLIS.2 ready"
  # polished build: clean product-shot references (Qwen-Image-Edit-2511 + 8-step Lightning LoRA, both Apache-2.0, ~58 GB)
  $PY -c "from huggingface_hub import snapshot_download as s, hf_hub_download as d; s('Qwen/Qwen-Image-Edit-2511'); d('lightx2v/Qwen-Image-Edit-2511-Lightning', 'Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors'); print('   Qwen-Image-Edit-2511 ready')"
else
  echo "  no access yet: Clean 3D uses Grounding DINO + SAM 2.1 and TripoSG"
fi

$PY -c "import torch, transformers, trimesh, pybullet, nvdiffrast.torch, xatlas; assert torch.cuda.is_available(); print('Clean 3D toolchain ready')"
