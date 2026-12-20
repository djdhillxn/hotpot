#!/usr/bin/env bash
# Google Colab helpers, used by notebooks/hotpot_colab.ipynb. Run from the repository root.
#
#   bash scripts/colab.sh setup                       Java 21 and two virtual environments
#   bash scripts/colab.sh serve                       start vLLM in the background, wait until ready
#   bash scripts/colab.sh save-indexes DIR            indexes/fullwiki -> DIR (4 GB tar parts)
#   bash scripts/colab.sh restore-indexes DIR         DIR -> indexes/fullwiki
#   bash scripts/colab.sh sync-results DIR [SECONDS]  copy eval_results/ to DIR (every SECONDS)
#
# vLLM gets its own environment because it pins its own torch; the hotpot environment
# holds this repository's requirements, Pyserini and the CUDA build of torch.
set -euo pipefail

VENVS=${VENVS:-/content/venvs}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
VLLM_GPU_MEMORY=${VLLM_GPU_MEMORY:-0.70}  # of the GPU's memory; 0.70 of an A100 80 GB is 56 GB
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-16384}
VLLM_PORT=${VLLM_PORT:-8000}
VLLM_LOG=${VLLM_LOG:-/tmp/vllm.log}
export JAVA_HOME=${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}
export PATH="$JAVA_HOME/bin:$PATH"

setup() {
  if ! "$JAVA_HOME/bin/java" -version 2>&1 | grep -q 'version "21'; then
    apt-get -qq update
    apt-get -qq install -y openjdk-21-jdk-headless rsync > /dev/null
  fi
  pip install -q -U uv
  # --torch-backend auto: the PyTorch build that matches the machine's NVIDIA driver
  [ -x "$VENVS/hotpot/bin/python" ] || uv venv -q --python 3.11 "$VENVS/hotpot"
  uv pip install -q --python "$VENVS/hotpot/bin/python" --torch-backend auto \
    -r requirements.txt -r requirements-fullwiki.txt
  if [ ! -x "$VENVS/vllm/bin/vllm" ]; then
    uv venv -q --python 3.12 "$VENVS/vllm"
    uv pip install -q --python "$VENVS/vllm/bin/python" --torch-backend auto vllm
  fi
  "$JAVA_HOME/bin/java" -version 2>&1 | head -n 1
  "$VENVS/hotpot/bin/python" -c "import faiss, pyserini, torch; print('hotpot env: torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
  "$VENVS/vllm/bin/python" -c "import vllm; print('vllm env: vllm', vllm.__version__)"
}

serve() {
  local url="http://localhost:$VLLM_PORT/v1/models"
  if curl -sf "$url" > /dev/null; then
    echo "vLLM is already serving on port $VLLM_PORT."
    return
  fi
  nohup "$VENVS/vllm/bin/vllm" serve "$MODEL" --dtype bfloat16 --max-model-len "$VLLM_MAX_MODEL_LEN" \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY" --port "$VLLM_PORT" > "$VLLM_LOG" 2>&1 < /dev/null &
  local pid=$!
  echo "Starting vLLM for $MODEL (log: $VLLM_LOG)..."
  for _ in $(seq 180); do
    if curl -sf "$url" > /dev/null; then
      echo "vLLM is ready."
      return
    fi
    if ! kill -0 "$pid" 2> /dev/null; then
      echo "vLLM exited:" && tail -n 40 "$VLLM_LOG"
      exit 1
    fi
    sleep 5
  done
  echo "vLLM did not start within 15 minutes:" && tail -n 40 "$VLLM_LOG"
  exit 1
}

save_indexes() {
  local dest=${1:?usage: save-indexes DIR}
  [ -f indexes/fullwiki/manifest.json ] || { echo "No finished index at indexes/fullwiki."; exit 1; }
  rm -rf "$dest.partial" && mkdir -p "$dest.partial"
  tar -cf - indexes/fullwiki | split -b 4G -d -a 2 - "$dest.partial/fullwiki.tar.part-"
  cp indexes/fullwiki/manifest.json "$dest.partial/"  # last: marks a complete copy
  rm -rf "$dest" && mv "$dest.partial" "$dest"
  ls -lh "$dest"
}

restore_indexes() {
  local src=${1:?usage: restore-indexes DIR}
  [ -f "$src/manifest.json" ] || { echo "No complete index copy in $src."; exit 1; }
  if cmp -s "$src/manifest.json" indexes/fullwiki/manifest.json; then
    echo "indexes/fullwiki already matches $src."
    return
  fi
  rm -rf indexes/fullwiki
  cat "$src"/fullwiki.tar.part-* | tar -xf -
  du -sh indexes/fullwiki
}

sync_results() {
  local dest=${1:?usage: sync-results DIR [SECONDS]} every=${2:-}
  mkdir -p "$dest"
  while true; do
    rsync -a --exclude '*.tmp' eval_results/ "$dest/"
    [ -n "$every" ] || return 0
    sleep "$every"
  done
}

command=${1:-}
shift || true
case "$command" in
  setup) setup ;;
  serve) serve ;;
  save-indexes) save_indexes "$@" ;;
  restore-indexes) restore_indexes "$@" ;;
  sync-results) sync_results "$@" ;;
  *) sed -n '2,8p' "$0" && exit 1 ;;
esac
