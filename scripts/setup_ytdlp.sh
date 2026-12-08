#!/usr/bin/env bash
# Create .venv-ytdlp at the repo root with the latest yt-dlp[default] and deno (config tools.yt_dlp points here).
#
# Why not the system yt-dlp: the system one (2025.10) fails on YouTube ("The page needs to be reloaded",
# SABR-only formats). Current yt-dlp solves YouTube's player JS challenges with an external JavaScript runtime
# (deno) plus the EJS solver scripts that the [default] extra installs. Keeping both in a private venv
# leaves the system Python untouched; deno sits in the same bin dir, which autolabel puts first on PATH.
#
# Network: ~50 MB once from PyPI (deno wheel ~40 MB, yt-dlp + deps ~10 MB), one pip stream.
# Idempotent: re-running is a no-op unless --upgrade is given (YouTube breaks old yt-dlp every few weeks,
# so upgrade when searches or downloads start failing). Pass --yes to skip the confirmation prompt.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv-ytdlp"
PY="${PYTHON:-/usr/bin/python3}"
UPGRADE=0
YES=0
for a in "$@"; do
  case "$a" in
    --upgrade) UPGRADE=1 ;;
    --yes|-y) YES=1 ;;
    *) echo "usage: $0 [--upgrade] [--yes]" >&2; exit 2 ;;
  esac
done

if [[ -x "$VENV/bin/yt-dlp" && -x "$VENV/bin/deno" && $UPGRADE -eq 0 ]]; then
  echo "already set up: yt-dlp $("$VENV/bin/yt-dlp" --version) + deno $("$VENV/bin/deno" --version | head -1 | cut -d' ' -f2) in $VENV"
  echo "(run with --upgrade to update)"
  exit 0
fi

echo "This downloads ~50 MB from PyPI (deno ~40 MB + yt-dlp[default] ~10 MB) into $VENV"
echo "over the shared 100 Mbps uplink (a few seconds, one stream)."
if [[ $YES -eq 0 && -t 0 ]]; then
  read -r -p "Continue? [y/N] " ok
  [[ "$ok" == [yY]* ]] || { echo "aborted"; exit 1; }
fi

[[ -d "$VENV" ]] || "$PY" -m venv "$VENV"
"$VENV/bin/pip" install --disable-pip-version-check --progress-bar off --upgrade "yt-dlp[default]" deno

echo "yt-dlp $("$VENV/bin/yt-dlp" --version) + deno $("$VENV/bin/deno" --version | head -1 | cut -d' ' -f2) ready in $VENV"
