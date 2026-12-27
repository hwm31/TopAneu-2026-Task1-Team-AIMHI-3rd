#!/usr/bin/env bash
# Download the model weights from the GitHub release, unpack them into ./model, verify them.
#   ./download_weights.sh             download both archives, then unpack
#   ./download_weights.sh <folder>    unpack archives you already have in <folder>
set -euo pipefail
cd "$(dirname "$0")"
URL=https://github.com/hwm31/TopAneu-2026-Task1-Team-AIMHI-3rd/releases/download/v1.0
FILES=(topaneu26-task1-aimhi-weights-1.tar topaneu26-task1-aimhi-weights-2.tar)
SHA=(240f057bec29cb26cac4d09af243c6c1f5ceaa98b98b052c6cd34d0f44d8726f
     95d9950be9b47c28ef3edc31b6ed3957b51b62201bb8e4a232c9a5718f5d318c)
DIR="${1:-.}"
for i in 0 1; do
  f="$DIR/${FILES[$i]}"
  [ $# -ge 1 ] || curl -fL --retry 3 -C - -o "$f" "$URL/${FILES[$i]}"
  echo "${SHA[$i]}  $f" | sha256sum -c -
  tar -xf "$f"
done
md5sum -c weights.md5
echo "Weights ready. The .tar archives can be deleted."
