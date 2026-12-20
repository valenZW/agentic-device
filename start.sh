#!/usr/bin/env bash
# AgenticDevice Launcher (Linux / macOS)
# Usage: ./start.sh [gan|silicon] [zh|en] [port]
set -u
cd "$(dirname "$0")"

MODEL="${1:-}"
LANG="${2:-}"
PORT="${3:-8090}"

if [ -z "$MODEL" ]; then
  printf '\nSelect model family:\n  1) GaN HEMT (AgenticDevice-GaN)\n  2) Silicon CMOS (planned)\n\n'
  read -r -p "Enter 1 or 2 [1]: " c
  case "${c:-1}" in 1) MODEL=gan;; *) MODEL=silicon;; esac
fi
if [ -z "$LANG" ]; then
  printf '\nSelect language:\n  1) Chinese (zh)\n  2) English (en)\n\n'
  read -r -p "Enter 1 or 2 [1]: " c2
  case "${c2:-1}" in 1) LANG=zh;; *) LANG=en;; esac
fi

case "$MODEL" in
  gan)
    AGENTIC_GAN_PROMPT_LANG="$LANG" python modules/gan/webui/server.py --port "$PORT"
    ;;
  silicon)
    echo "[!] Silicon module (AgenticDevice-Si) is planned but not implemented yet."
    exit 1
    ;;
  *)
    echo "[!] Unknown model family: $MODEL (use gan or silicon)"
    exit 1
    ;;
esac
