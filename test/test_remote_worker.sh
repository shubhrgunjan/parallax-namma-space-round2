#!/bin/bash
# Integration test for the GPU-worker path, runnable on any laptop:
#   a "Mac" server (no GPU) forwards a video job to a "Colab" worker server whose
#   GPU tools are stubs (test/fake_gpu). Checks the scene comes back and is viewable.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
T=$(mktemp -d)
cleanup() { kill $W $M 2>/dev/null || true; rm -rf "$T"; }
trap cleanup EXIT

PARALLAX_POSES=colmap PARALLAX_TRAINER=splatfacto FAKE_TRAIN_STEP_S=${FAKE_TRAIN_STEP_S:-0.2} PATH="$PWD/test/fake_gpu:$PWD/.venv/bin:$PATH" NAMMA_SPACES_DIR=$T/worker NAMMA_WORK_DIR=$T/wwork NAMMA_TOKEN=secret \
    $PY -m uvicorn server.app:app --port 8101 --log-level warning & W=$!
NAMMA_SPACES_DIR=$T/mac NAMMA_WORK_DIR=$T/mwork $PY -m uvicorn server.app:app --port 8102 --log-level warning & M=$!
sleep 3

j() { $PY -c "import sys,json;d=json.load(sys.stdin);print($1)"; }
echo "worker capabilities: $(curl -s localhost:8101/api/health | j 'd["capabilities"]["canReconstruct"]')"
echo "link worker: $(curl -s -XPUT localhost:8102/api/settings -H 'content-type: application/json' \
    -d '{"gpuWorkerUrl":"http://localhost:8101","gpuWorkerToken":"secret"}' | j 'd["worker"]')"
echo "unauthenticated write to worker: $(curl -s -o /dev/null -w '%{http_code}' -XPOST localhost:8101/api/spaces -d '{}')"

ID=$(curl -s -XPOST localhost:8102/api/spaces -H 'content-type: application/json' -d '{"name":"Remote test","preset":"fast"}' | j 'd["id"]')
head -c 2000000 /dev/urandom > $T/walk.mp4
curl -s -XPUT "localhost:8102/api/spaces/$ID/upload?filename=walk.mp4" --data-binary @$T/walk.mp4 >/dev/null
curl -s -XPOST localhost:8102/api/spaces/$ID/start >/dev/null
for i in $(seq 1 60); do
    S=$(curl -s localhost:8102/api/spaces/$ID | j 'd["job"]["state"]+" "+" ".join(k[:2]+":"+v["state"][:4] for k,v in d["job"]["stages"].items())')
    echo "  $S"
    case "$S" in done*|failed*) break;; esac
    sleep 1
done
curl -s localhost:8102/api/spaces/$ID | j '"\n".join(d["job"]["log"][-6:])'
[ "$(curl -s localhost:8102/api/spaces/$ID | j 'd["ready"]')" = "True" ] || { echo "❌ scene not ready"; exit 1; }
CODE=$(curl -s -o /dev/null -w '%{http_code}' localhost:8102/scenes/$ID/scene.splat)
[ "$CODE" = 200 ] || { echo "❌ scene.splat not served"; exit 1; }
echo "✅ video → GPU worker → scene back on the local server"

# ── cancel: a job cancelled on the laptop must stop on the worker too, then delete cleanly
if [ "${FAKE_TRAIN_STEP_S:-0.2}" != "0.2" ]; then
    C=$(curl -s -XPOST localhost:8102/api/spaces -H 'content-type: application/json' -d '{"name":"Cancel test"}' | j 'd["id"]')
    curl -s -XPUT "localhost:8102/api/spaces/$C/upload?filename=walk.mp4" --data-binary @$T/walk.mp4 >/dev/null
    curl -s -XPOST localhost:8102/api/spaces/$C/start >/dev/null
    for i in $(seq 1 30); do
        [ "$(curl -s localhost:8102/api/spaces/$C | j 'd["job"]["stages"]["train"]["state"]')" = running ] && break; sleep 1
    done
    curl -s -XPOST localhost:8102/api/spaces/$C/cancel >/dev/null
    sleep 6
    echo "after cancel (laptop): $(curl -s localhost:8102/api/spaces/$C | j 'd["job"]["state"]')"
    echo "after cancel (worker): $(curl -s localhost:8101/api/spaces | j '",".join(s["job"]["state"] for s in d if not s["sample"])')"
    pgrep -f "fake_gpu/ns-train" >/dev/null && { echo "❌ ns-train still running"; exit 1; }
    curl -s -XDELETE localhost:8102/api/spaces/$C | grep -q ok && echo "✅ cancel stops the job on the worker; delete works"
fi
