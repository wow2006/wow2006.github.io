#!/bin/bash
# Post 10: our C++ system on the five EuRoC sequences that have all images, without and with loop closing, and the ATE of each
# trajectory. (V2_03_difficult is not here: its cam1 images are missing in our copy of the data.)
# Usage: bash run_cpp.sh <output_dir>      (10 runs, 4 at a time: about 15 minutes)
# Needs the build of orb_slam2 (BIN), the binary vocabulary (BINVOC, made by its vocab_convert) and tools/eval/ate.py.
set -e
export PY=${PY:-$HOME/slamvenv/bin/python}
OUT=${1:-$HOME/slamcache/p10/cpp}
DATA=${DATA:-$HOME/source/orb_slam2/data/euroc}
export BIN=${BIN:-$HOME/source/orb_slam2/build/gcc-release/src/app/stereo_euroc}
export BINVOC=${BINVOC:-$HOME/source/orb_slam2/build/compare/ORBvoc.bin}
export ATE=${ATE:-$HOME/source/orb_slam2/src/tools/eval/ate.py}
export CORES=${CORES:-0-9}
export SET=$DATA/EuRoC.yaml DATA OUT
mkdir -p "$OUT"
for seq in V1_01_easy V1_02_medium V1_03_difficult V2_01_easy V2_02_medium; do
  echo "noloop $seq"; echo "loop $seq"
done | xargs -P 4 -L 1 bash -c '
  mode=$0; seq=$1; name=${seq}_$mode; flag=""; [ $mode = loop ] && flag="--loop-closing"
  taskset -c $CORES $BIN -s $SET -d $DATA/$seq --track --local-mapping --vocab $BINVOC $flag --trajectory $OUT/$name.tum > $OUT/$name.log 2>&1
  $PY $ATE $OUT/$name.tum $DATA/$seq/mav0/state_groundtruth_estimate0/data.csv $DATA/$seq/mav0/cam0/sensor.yaml > $OUT/$name.ate
  [ $mode = loop ] && $PY $ATE $OUT/$name.online.tum $DATA/$seq/mav0/state_groundtruth_estimate0/data.csv $DATA/$seq/mav0/cam0/sensor.yaml > $OUT/$name.online.ate || true'
grep -H "loop closed\|loops closed\|final map" "$OUT"/*.log | cut -c1-260
grep -H RMSE "$OUT"/*.ate
