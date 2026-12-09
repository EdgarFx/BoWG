#!/usr/bin/env bash
# Headless BoWG demo: run the paper's demo detector on each dataset (NC, CC, BI) present under
# $DATA_DIR (default /data), with the upstream per-dataset configs (only the paths are rewritten).
# Writes <out>/<DS>_config.yaml, <DS>_output.txt (detected loops), <DS>_log.txt and prints a summary.
set -u
DATA_DIR=${DATA_DIR:-/data}
OUT_DIR=${OUT_DIR:-/out}
BOWG=/bowg
mkdir -p "$OUT_DIR"
[ $# -eq 0 ] && set -- NC CC BI

declare -A NAME=( [NC]=New_College [CC]=City_Centre [BI]=Bicocca )
ran=0; ok=0; summary=""
for ds in "$@"; do
  name=${NAME[$ds]:-}
  if [ -z "$name" ]; then echo "[demo] unknown dataset '$ds' (use NC|CC|BI)"; continue; fi
  root="$DATA_DIR/$name"
  if [ ! -d "$root/images" ]; then echo "[demo] $name: $root/images not found, skipping"; continue; fi
  ran=$((ran+1))
  cfg="$OUT_DIR/${ds}_config.yaml"
  sed -e "s#^image_path:.*#image_path: \"$root/images\"#" \
      -e "s#^results_path:.*#results_path: \"$OUT_DIR/${ds}_output.txt\"#" \
      -e "s#^gt_path:.*#gt_path: \"$root/ground_truth.txt\"#" \
      -e "s#\.\./support_files#$BOWG/support_files#" \
      "$BOWG/config/demo_${ds}.yaml" > "$cfg"
  nimg=$(ls "$root/images" | wc -l)
  echo "[demo] ===== $name ($nimg images) ====="
  log="$OUT_DIR/${ds}_log.txt"
  ( cd "$BOWG/build" && ./demo --config "$cfg" ) > "$log" 2>&1
  rc=$?
  t=$(grep -oP '^time = \K[0-9.]+' "$log" | tail -1)
  p=$(grep -oP '^Precision: \K[0-9.]+' "$log" | tail -1)
  r=$(grep -oP '^Recall: \K[0-9.]+' "$log" | tail -1)
  grep -E '^(Loop Events Num|True Positives|False Positives|Wrong Matching Num|Precision|Recall|time =)' "$log"
  if [ $rc -eq 0 ] && [ -n "$p" ] && [ -n "$r" ]; then
    ms=$(python3 -c "print(f'{1000*$t/$nimg:.2f}')")
    line="$name: precision=${p}% recall=${r}% total=${t}s per_image=${ms}ms"
    ok=$((ok+1))
  else
    line="$name: FAILED (rc=$rc), see $log"; tail -5 "$log"
  fi
  echo "[demo] $line"; summary+="[demo]   $line"$'\n'
done
echo "[demo] ===== summary ====="
printf "%s" "$summary"
if [ $ran -gt 0 ] && [ $ok -eq $ran ]; then echo "[demo] RESULT: PASS ($ok/$ran datasets)"; exit 0
else echo "[demo] RESULT: FAIL ($ok/$ran datasets)"; exit 1; fi
