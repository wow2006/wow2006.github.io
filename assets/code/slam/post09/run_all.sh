#!/bin/bash
# Post 09: every run of the posts, in order. Needs the feature caches of post 07 in ~/slamcache (V1_01_easy every 2nd frame,
# V1_02_medium and V2_01_easy every 10th), the ORBvoc.txt of ORB-SLAM2, and for the C++ part the build of orb_slam2.
# Usage: PY=~/slamvenv/bin/python bash run_all.sh <output_dir>      (about 10 minutes, plus the C++ runs)
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PY=${PY:-python3}
export OUT=${1:-$HOME/slamcache/p09}
export CACHE=${CACHE:-$HOME/slamcache/V1_01_easy}
DATA=${DATA:-$HOME/source/orb_slam2/data/euroc}
SEQ=$DATA/V1_01_easy/mav0
SET=$DATA/EuRoC.yaml
VOC=${VOC:-$HOME/source/orb_slam2/data/ORBvoc.txt}
NPZ=${NPZ:-$HOME/slamcache/ORBvoc.npz}
FIGS=${FIGS:-../../../../static/images/slam/post09}
cd "$(dirname "$0")"
mkdir -p "$OUT" "$FIGS"

# 1. synthetic PnP and RANSAC, and the check of our EPnP against OpenCV's
$PY pnp_demo.py "$FIGS" | tee "$OUT/pnp_demo.out"
$PY check_epnp.py | tee "$OUT/check_epnp.out"

# 2. the events (a lost camera at every 10th frame from frame 150, gaps of 10, 30 and 90 frames), the other sequences, a map that is too small
$PY reloc_events.py "$CACHE" "$SEQ" "$SET" "$VOC" "$NPZ" "$OUT/events.pkl" 11 1420 10 10,30,90 > "$OUT/events.out" &
$PY reloc_other.py "$CACHE" "$SEQ" "$SET" "$VOC" "$NPZ" "$OUT/other.pkl" \
    V1_02_medium=$HOME/slamcache/V1_02_medium,$DATA/V1_02_medium/mav0 V2_01_easy=$HOME/slamcache/V2_01_easy,$DATA/V2_01_easy/mav0 > "$OUT/other.out" &
$PY reloc_early_map.py "$CACHE" "$SEQ" "$SET" "$VOC" "$NPZ" "$OUT/early300.pkl" 300 > "$OUT/early300.out" &
$PY reloc_early_map.py "$CACHE" "$SEQ" "$SET" "$VOC" "$NPZ" "$OUT/early600.pkl" 600 > "$OUT/early600.out" &
wait

# 3. the tables and the figures
$PY reloc_figures.py "$CACHE" "$SEQ" "$SET" "$VOC" "$NPZ" "$OUT" "$FIGS" | tee "$OUT/figures.out"

# 4. the C++ system with a gap of black frames (--drop-frames START,COUNT, see the post), if the binary is there:
#    no gap, then 30 and 100 frames lost from frames 400, 800, 1200, 1600, 2000, 2400, and 30 frames without the vocabulary.
#    4 runs at once: the binary starts several threads each (12 at once made the load average pass 70).
BIN=${BIN:-$HOME/source/orb_slam2/build/gcc-release/src/app/stereo_euroc}
BINVOC=${BINVOC:-$HOME/source/orb_slam2/build/compare/ORBvoc.bin}
ATE=${ATE:-$HOME/source/orb_slam2/src/tools/eval/ate.py}
if [ -x "$BIN" ]; then
  mkdir -p "$OUT/cpp"
  export BIN BINVOC ATE SET DATA SEQ OUT
  { echo "vocab 0 0"; for s in 400 800 1200 1600 2000 2400; do echo "vocab $s 30"; echo "vocab $s 100"; done; echo "novocab 1000 30"; } |
    xargs -P 4 -L 1 bash -c '
      name=$0_$1_$2; voc="--vocab $BINVOC"; [ $0 = novocab ] && voc=""; drop=""; [ $2 != 0 ] && drop="--drop-frames $1,$2"
      taskset -c 0-9 $BIN -s $SET -d $DATA/V1_01_easy --track --local-mapping $voc $drop --trajectory $OUT/cpp/$name.tum > $OUT/cpp/$name.log 2>&1
      $PY $ATE $OUT/cpp/$name.tum $SEQ/state_groundtruth_estimate0/data.csv $SEQ/cam0/sensor.yaml > $OUT/cpp/$name.ate'
  grep -H "relocalized\|tracked" "$OUT"/cpp/*.log | cut -c1-200
  grep -H RMSE "$OUT"/cpp/*.ate
fi
