#!/usr/bin/env bash
# Install Nsight Systems + Nsight Compute into the persistent
# /workspace/a100_demo/tools (the node image ships without them), and
# pip-install nvidia-ml-py for NVML board-energy counters.
#
# Tries known-good releases in order and records which one worked. If every
# download fails the script exits 3 and the caller must fall back to
# torch.profiler (CUPTI) and label the measurement "substitute".
#
# Usage: install_nsight.sh
set -uo pipefail
TOOLS=/workspace/a100_demo/tools
mkdir -p "$TOOLS"
log() { echo "[install_nsight] $*"; }
have() { command -v "$1" >/dev/null 2>&1; }

# --- Nsight Systems ---------------------------------------------------------
if have nsys; then
  log "nsys already present: $(nsys --version 2>&1 | head -1)"
else
  ok=1
  for v in 2025.1.1 2024.3.3 2024.2.2; do
    for url in \
      "https://developer.nvidia.com/downloads/assets/nsight/${v}/nsight-systems-${v}_linux-x86_64.tar.gz" \
      "https://downloads.nvidia.com/devzone/ngc/nvidia/nsight-systems/${v}/nsight-systems-${v}_linux-x86_64.tar.gz"; do
      log "trying nsys $v: $url"
      if timeout 600 curl -fL --retry 2 -o "$TOOLS/nsys.tar.gz" "$url"; then
        tar xzf "$TOOLS/nsys.tar.gz" -C "$TOOLS" && ok=0
        break 2
      fi
    done
  done
  if [[ $ok -ne 0 ]]; then
    log "ERROR: all Nsight Systems downloads failed"
    exit 3
  fi
  d=$(ls -d "$TOOLS"/nsight-systems-* 2>/dev/null | head -1)
  ln -sf "$d/target-linux-x86_64/nsys" /usr/local/bin/nsys 2>/dev/null || true
  ln -sf "$d/target-linux-x86_64/nsys" "$TOOLS/nsys"
  export PATH="$TOOLS:$PATH"
  log "installed: $(nsys --version 2>&1 | head -1)"
fi

# --- Nsight Compute ----------------------------------------------------------
if have ncu; then
  log "ncu already present: $(ncu --version 2>&1 | grep -m1 Version)"
else
  ok=1
  for v in 2025.1.1 2024.3.3 2024.2.2; do
    for url in \
      "https://developer.nvidia.com/downloads/assets/nsight-compute/${v}/nsight-compute-${v}_linux-x86_64.tar.gz" \
      "https://downloads.nvidia.com/devzone/ngc/nvidia/nsight-compute/${v}/nsight-compute-${v}_linux-x86_64.tar.gz"; do
      log "trying ncu $v: $url"
      if timeout 600 curl -fL --retry 2 -o "$TOOLS/ncu.tar.gz" "$url"; then
        tar xzf "$TOOLS/ncu.tar.gz" -C "$TOOLS" && ok=0
        break 2
      fi
    done
  done
  if [[ $ok -ne 0 ]]; then
    log "ERROR: all Nsight Compute downloads failed"
    exit 3
  fi
  d=$(ls -d "$TOOLS"/nsight-compute-* 2>/dev/null | head -1)
  ln -sf "$d/ncu" /usr/local/bin/ncu 2>/dev/null || true
  ln -sf "$d/ncu" "$TOOLS/ncu"
  export PATH="$TOOLS:$PATH"
  log "installed: $(ncu --version 2>&1 | grep -m1 Version)"
fi

# --- nvidia-ml-py (NVML board energy) ----------------------------------------
if python3 -c "import pynvml" 2>/dev/null; then
  log "pynvml already installed"
else
  timeout 300 python3 -m pip install --quiet nvidia-ml-py \
    && log "pynvml installed" \
    || log "WARNING: nvidia-ml-py install failed (board energy will be null)"
fi
exit 0
