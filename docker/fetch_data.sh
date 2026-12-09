#!/usr/bin/env bash
# Download the authors' public dataset zips (New College, City Centre, Bicocca; ~840 MB total,
# images + ground_truth.txt) from their Google Drive folder anonymously with gdown and unzip them.
# Usage: bash docker/fetch_data.sh <data_dir> [NC CC BI]
set -euo pipefail
DIR=${1:?usage: fetch_data.sh <data_dir> [NC CC BI]}; shift || true
[ $# -eq 0 ] && set -- NC CC BI
mkdir -p "$DIR"; cd "$DIR"
command -v gdown >/dev/null || { python3 -m venv .venv && .venv/bin/pip -q install gdown; export PATH="$PWD/.venv/bin:$PATH"; }
declare -A ID=( [NC]=1a9w5FpAOb1cNl1UUfOQ-UrftX-BV15xZ [CC]=1VECn5z_nMh9C9A1d1wnrB9BvQ7EoEyPZ [BI]=1NcccZjvGeyVLSD8CqO3nOKP3tJswb8p- )
declare -A NAME=( [NC]=New_College [CC]=City_Centre [BI]=Bicocca )
for ds in "$@"; do
  z=${NAME[$ds]}.zip
  [ -f "$z" ] || gdown --no-cookies -O "$z" "${ID[$ds]}"
  unzip -q -o "$z"
done
ls "$DIR"
