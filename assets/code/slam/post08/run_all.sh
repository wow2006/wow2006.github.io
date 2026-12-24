#!/bin/bash
# Post 08: every run of the posts, in order. Needs the feature cache of V1_01_easy (post 07, every 2nd frame) in $CACHE.
# Usage: PY=~/slamvenv/bin/python bash run_all.sh <output_dir>      (about 15 minutes on 10 cores)
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # 10 runs at once: no thread oversubscription
export PY=${PY:-python3}
export OUT=${1:-$HOME/slamcache/p08}
export CACHE=${CACHE:-$HOME/slamcache/V1_01_easy}
DATA=${DATA:-$HOME/source/orb_slam2/data/euroc}
export SEQ=$DATA/V1_01_easy/mav0
export SET=$DATA/EuRoC.yaml
FIGS=${FIGS:-../../../../static/images/slam/post08}
cd "$(dirname "$0")"
mkdir -p "$OUT" "$FIGS"

# 1. every mode, five start frames (a start one frame = 0.1 s later), 1,420 frames = 142 s of the 145 s sequence
for first in 11 12 13 14 15; do
  for mode in tracking cull triangulate ba-poses-only ba full-no-ba full-no-cull full-orientation full; do
    echo "$mode $first"
  done
done | xargs -P 10 -L 1 bash -c 'taskset -c 0-9 $PY run_mapper.py $CACHE $SEQ $SET $1 1420 $0 $OUT > $OUT/$0_$1.out 2>&1'

# 2. local BA against ground truth: joint, poses only
$PY ba_variants.py "$CACHE" "$SEQ" "$SET" 11 1420 "$OUT" 40 | tee "$OUT/ba_variants.out"

# 3. the tables and figures
$PY summarize.py "$OUT" "$FIGS" | tee "$OUT/summary.out"
$PY figures.py "$CACHE" "$SEQ" "$SET" "$OUT" "$FIGS" | tee "$OUT/figures.out"
