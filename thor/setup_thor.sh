#!/bin/bash
# Parallax — one-shot setup for an NVIDIA Jetson AGX Thor (aarch64, JetPack 7, CUDA 13 driver).
# No sudo, no Docker: everything goes into ~/parallax (override with PARALLAX_HOME).
#
#   bash thor/setup_thor.sh          # ~20–30 min the first time, safe to re-run
#
# What it installs and why:
#   micromamba env  ~/parallax/env       python 3.12, CUDA 13.0 nvcc + headers (to compile gsplat for sm_110),
#                                     ffmpeg, nodejs (web UI), rust (fpsample)
#   micromamba env  ~/parallax/colmapenv COLMAP 4.2.1 built with CUDA (conda-forge), kept separate because its
#                                     CUDA 12.9 deps would downgrade nvcc in the main env
#   pip             torch/torchvision cu130 (aarch64 wheels support Thor sm_110), nerfstudio 1.1.5, gsplat 1.4
set -eo pipefail
ROOT=${PARALLAX_HOME:-$HOME/parallax}
# Installs made before the rename live in ~/parallax: keep using one until ~/parallax exists
[ -z "$PARALLAX_HOME" ] && [ ! -d "$ROOT" ] && [ -d "$HOME/namma" ] && ROOT=$HOME/namma
CODE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/bin"
cd "$ROOT"
export MAMBA_ROOT_PREFIX=$ROOT/mamba
MM=$ROOT/bin/micromamba
log() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }

log "micromamba"
[ -x "$MM" ] || curl -Ls https://micro.mamba.pm/api/micromamba/linux-aarch64/latest | tar -xj -C "$ROOT" bin/micromamba

log "main env (python, CUDA 13.0 compiler, ffmpeg, node, rust)"
[ -d "$ROOT/env" ] || $MM create -y -p "$ROOT/env" -c conda-forge python=3.12
$MM install -y -p "$ROOT/env" -c conda-forge "cuda-nvcc=13.0" "cuda-cudart-dev=13.0" "cuda-cccl=13.0" \
    "cuda-version=13.0" ninja ffmpeg "nodejs>=20.9" rust

# glibc >= 2.42 declares rsqrt/rsqrtf noexcept; CUDA 13.0's crt/math_functions.h does not, so every gsplat/nvdiffrast
# kernel fails with "exception specification is incompatible". Match glibc in C++ mode (idempotent).
if [ "$(ldd --version | head -1 | grep -oE '[0-9]+\.[0-9]+$' | awk -F. '{print ($1 > 2 || $2 >= 42)}')" = 1 ]; then
  F="$ROOT/env/targets/sbsa-linux/include/crt/math_functions.h"
  grep -q PARALLAX_GLIBC_NOEXCEPT "$F" || sed -i \
    -e '0,/^extern __DEVICE_FUNCTIONS_DECL__/s//#if defined(__cplusplus)\n#define PARALLAX_GLIBC_NOEXCEPT noexcept(true)\n#else\n#define PARALLAX_GLIBC_NOEXCEPT\n#endif\nextern __DEVICE_FUNCTIONS_DECL__/' \
    -e 's/\(__device_builtin__ double  *rsqrt(double x)\);/\1 PARALLAX_GLIBC_NOEXCEPT;/' \
    -e 's/\(__device_builtin__ float  *rsqrtf(float x)\);/\1 PARALLAX_GLIBC_NOEXCEPT;/' "$F"
fi

log "COLMAP 4 with CUDA (separate env; libopenimageio pinned — the conda package declares it wrong)"
[ -d "$ROOT/colmapenv" ] || $MM create -y -p "$ROOT/colmapenv" -c conda-forge "colmap=*=cuda*" "libopenimageio=3.1"
"$ROOT/colmapenv/bin/colmap" -h | head -1

log "activate.sh"
cat > "$ROOT/activate.sh" <<EOF
# source this to get the Parallax toolchain
export MAMBA_ROOT_PREFIX=$ROOT/mamba
source <($ROOT/bin/micromamba shell hook -s bash)
micromamba activate $ROOT/env
unset LDFLAGS CFLAGS CXXFLAGS CPPFLAGS LD          # conda compiler flags break pip/JIT builds
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export CUDA_HOME=$ROOT/env TORCH_CUDA_ARCH_LIST=11.0 MAX_JOBS=8
export CPATH=$ROOT/env/targets/sbsa-linux/include LIBRARY_PATH=$ROOT/env/targets/sbsa-linux/lib:$ROOT/env/lib
EOF
# shellcheck disable=SC1091
source "$ROOT/activate.sh"

log "colmap wrapper (COLMAP 4 renamed Sift* GPU options that nerfstudio still passes)"
rm -f "$ROOT/env/bin/colmap"
cat > "$ROOT/env/bin/colmap" <<EOF
#!/bin/bash
args=()
for a in "\$@"; do
  case "\$a" in
    --SiftExtraction.use_gpu|--SiftExtraction.gpu_index) a="--FeatureExtraction.\${a#--SiftExtraction.}";;
    --SiftMatching.use_gpu|--SiftMatching.gpu_index) a="--FeatureMatching.\${a#--SiftMatching.}";;
  esac
  args+=("\$a")
done
exec $ROOT/colmapenv/bin/colmap "\${args[@]}"
EOF
chmod +x "$ROOT/env/bin/colmap"

log "PyTorch (CUDA 13, aarch64)"
python -m pip install -q -U pip wheel setuptools
python -c "import torch" 2>/dev/null || python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"
echo "torch==$(python -c "import torch;print(torch.__version__.split('+')[0])")" > "$ROOT/constraints.txt"
C="-c $ROOT/constraints.txt"

log "nerfstudio (without the deps that have no aarch64 build and aren't used: pyliblzfse, rawpy, …)"
python -m pip install -q --no-deps nerfstudio==1.1.5
python - > "$ROOT/ns_reqs.txt" <<'EOF'
import importlib.metadata as m, re
skip = {"pyliblzfse", "torch", "torchvision", "viser", "rawpy", "newrawpy", "pymeshlab", "nuscenes-devkit",
        "comet-ml", "wandb", "jupyterlab", "fpsample", "xatlas"}
for r in m.requires("nerfstudio"):
    if "extra ==" in r:
        continue
    if re.split(r"[ <>=!;\[]", r)[0].lower() not in skip:
        print(r.split(";")[0])
EOF
python -m pip install -q -r "$ROOT/ns_reqs.txt" -r "$CODE/server/requirements.txt" scikit-learn pymeshlab $C
python -m pip install -q --no-deps viser==0.2.7
python -c "
import importlib.metadata as m
print('\n'.join(r.split(';')[0] for r in m.requires('viser') if 'extra ==' not in r and not r.lower().startswith('pyliblzfse')))
" > "$ROOT/viser_reqs.txt"
python -m pip install -q -r "$ROOT/viser_reqs.txt" $C
python -m pip install -q fpsample xatlas $C          # built from source with the system gcc (see activate.sh)

# RAW photo support is optional; nerfstudio imports it unconditionally
F=$(python -c "import nerfstudio, os; print(os.path.dirname(nerfstudio.__file__))")/process_data/process_data_utils.py
python - "$F" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
old = "try:\n    import rawpy\nexcept ImportError:\n    import newrawpy as rawpy  # type: ignore\n"
new = ("try:\n    import rawpy\nexcept Exception:  # parallax: RAW photos optional\n    try:\n"
       "        import newrawpy as rawpy  # type: ignore\n    except Exception:\n        rawpy = None\n")
if old in s:
    open(p, "w").write(s.replace(old, new)); print("patched rawpy import")
EOF

python -m pip install -q websockets $C

log "gsplat CUDA kernels for Thor (sm_110) — compiled once, cached in ~/.cache/torch_extensions"
python -c "from gsplat.cuda._backend import _C; assert _C is not None; print('gsplat kernels ready')"

log "web UI"
(cd "$CODE/web" && npm ci --no-audit --no-fund && npm run build)


log "parallax command"
mkdir -p "$HOME/.local/bin"
ln -sf "$CODE/thor/parallax" "$HOME/.local/bin/parallax"
grep -q '.local/bin' "$HOME/.bashrc" 2>/dev/null || echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"

ns-train --help > /dev/null && which colmap ffmpeg ns-process-data ns-export > /dev/null
log "Done. Start it with:  parallax start"
