#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ollama="$root/build-deps/ollama/bin/ollama"
if [[ ! -x "$ollama" ]]; then
  printf '%s\n' "Missing project-local Ollama: $ollama. See README for installation." >&2
  exit 1
fi
if [[ $# -eq 0 ]]; then
  printf '%s\n' 'Usage: bash assistant.sh {serve|pull qwen3:8b|list|show qwen3:8b|ps|stop qwen3:8b|--version}' >&2
  exit 1
fi
case "$1" in
  serve|pull|list|show|ps|stop|--version) ;;
  *) printf '%s\n' 'Unsupported command. Use serve, pull, list, show, ps, stop or --version.' >&2; exit 1 ;;
esac

export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_MODELS="$root/models/assistant"
export OLLAMA_NO_CLOUD=1
export HOME="$root/build-deps/ollama/home"
export CUDA_VISIBLE_DEVICES=-1
export OLLAMA_VULKAN=0
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
mkdir -p "$OLLAMA_MODELS" "$HOME"
exec "$ollama" "$@"
