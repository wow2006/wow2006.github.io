#!/bin/bash
# Post 10: every run of the posts, in order. Needs the ORBvoc.txt of ORB-SLAM2 and its npz (post 07), the EuRoC data, and for the
# C++ part the build of orb_slam2. The feature caches are made here, OUTSIDE the repository.
#   - step 1 (every frame, 20 Hz) caches of V2_02_medium and V1_02_medium: the Python tracker loses track on step 2;
#   - step 2 (every second frame) caches of V2_02_medium and V1_02_medium for the pairs of sim3_real.py;
#   - V1_01_easy is run from its post-07 cache (every second frame, ~/slamcache/V1_01_easy).
# Usage: PY=~/slamvenv/bin/python bash run_all.sh <output_dir>
#        (about 1.5 hours with 9 processes at once; the C++ part, run_cpp.sh, about 15 minutes more)
# Never run more than 12 processes at once on a 16-core machine.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PY=${PY:-python3}
O=${1:-$HOME/slamcache/p10}
DATA=${DATA:-$HOME/source/orb_slam2/data/euroc}
SET=$DATA/EuRoC.yaml
VOC=${VOC:-$HOME/source/orb_slam2/data/ORBvoc.txt}
NPZ=${NPZ:-$HOME/slamcache/ORBvoc.npz}
FIGS=${FIGS:-../../../../static/images/slam/post10}
CACHE_SCRIPT=../post07/cache_features.py
cd "$(dirname "$0")"
mkdir -p "$O/runs" "$FIGS"

# 0. the caches (step 1 for the runs, step 2 for the pairs; 10 = the number of worker processes of cache_features.py)
for s in V2_02_medium V1_02_medium; do
  $PY $CACHE_SCRIPT $DATA/$s/mav0 $SET $HOME/slamcache/p10s1/$s 1 10
  $PY $CACHE_SCRIPT $DATA/$s/mav0 $SET $O/$s 2 10
done

# 1. synthetic: the Sim3 solver (Horn, RANSAC), the essential graph on a ring, the pipeline figure
$PY sim3_demo.py "$FIGS" | tee "$O/sim3_demo.out"
$PY pose_graph_demo.py "$FIGS" | tee "$O/pose_graph_demo.out"
$PY pipeline_figure.py "$FIGS"

# 2. real frame pairs: matches, the RANSAC pose and the refined pose against the ground truth (40 revisit + 40 other pairs each)
$PY sim3_real.py $O/V2_02_medium $DATA/V2_02_medium/mav0 $SET $O/sim3_real_v202.json 40 > $O/sim3_real_v202.out &
$PY sim3_real.py $O/V1_02_medium $DATA/V1_02_medium/mav0 $SET $O/sim3_real_v102.json 40 > $O/sim3_real_v102.out &
wait
$PY sim3_figure.py "$FIGS" V2_02=$O/sim3_real_v202.json V1_02=$O/sim3_real_v102.json

# 3. the whole Python system, with and without loop closing (modes loop | noloop | nogba; the last argument is the output)
C2=$HOME/slamcache/p10s1/V2_02_medium
C1=$HOME/slamcache/p10s1/V1_02_medium
run() {  # name cache sequence first count mode seed
  $PY run_loop.py $2 $DATA/$3/mav0 $SET $VOC $NPZ $4 $5 $6 $7 $O/runs/$1.pkl > $O/runs/$1.out 2>&1 &
}
run v202_loop    $C2 V2_02_medium 25 2309 loop   0
run v202_noloop  $C2 V2_02_medium 25 2309 noloop 0
run v202_loop_s1 $C2 V2_02_medium 25 2309 loop   1
run v202_loop_s2 $C2 V2_02_medium 25 2309 loop   2
run v202_nogba   $C2 V2_02_medium 25 2309 nogba  0
run v102_loop    $C1 V1_02_medium 20 1671 loop   0
run v102_noloop  $C1 V1_02_medium 20 1671 noloop 0
run v101_loop    $HOME/slamcache/V1_01_easy V1_01_easy 11 1435 loop   0
run v101_noloop  $HOME/slamcache/V1_01_easy V1_01_easy 11 1435 noloop 0
wait

# 4. the analysis (the funnel, the attempts, the stages of the correction; figures for the runs the posts show) and the table
R=$O/runs
$PY loop_analysis.py $DATA/V2_02_medium/mav0 $SET $R/v202_noloop.pkl $R/v202_loop.pkl    $FIGS v202   > $R/v202_analysis.out
$PY loop_analysis.py $DATA/V2_02_medium/mav0 $SET $R/v202_noloop.pkl $R/v202_loop_s1.pkl $FIGS v202s1 > $R/v202s1_analysis.out
$PY loop_analysis.py $DATA/V2_02_medium/mav0 $SET $R/v202_noloop.pkl $R/v202_loop_s2.pkl $FIGS v202s2 > $R/v202s2_analysis.out
$PY loop_analysis.py $DATA/V1_02_medium/mav0 $SET $R/v102_noloop.pkl $R/v102_loop.pkl    $FIGS v102   > $R/v102_analysis.out
$PY loop_analysis.py $DATA/V1_01_easy/mav0   $SET $R/v101_noloop.pkl $R/v101_loop.pkl    $FIGS v101   > $R/v101_analysis.out
$PY loop_table.py v202_none=$R/v202_noloop.pkl v202_seed0=$R/v202_loop.pkl v202_seed1=$R/v202_loop_s1.pkl v202_seed2=$R/v202_loop_s2.pkl \
    v202_nogba=$R/v202_nogba.pkl v102_none=$R/v102_noloop.pkl v102_loop=$R/v102_loop.pkl v101_none=$R/v101_noloop.pkl \
    v101_loop=$R/v101_loop.pkl | tee $R/table.out
# (the posts show the figures of v202 and v101 only; the others are made for the numbers in the .out files)

# 5. our C++ system on five sequences, without and with loop closing (needs the build of orb_slam2)
if [ -x "${BIN:-$HOME/source/orb_slam2/build/gcc-release/src/app/stereo_euroc}" ]; then
  bash run_cpp.sh $O/cpp | tee $O/cpp_all.out
fi
