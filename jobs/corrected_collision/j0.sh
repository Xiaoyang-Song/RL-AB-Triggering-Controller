#!/bin/bash
#SBATCH --account=sunwbgt0
#SBATCH --job-name=RL-AB-CorrectedCollision
#SBATCH --nodes=1
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --mem-per-gpu=16GB
#SBATCH --time=5:00:00
#SBATCH --output=/nfs/turbo/coe-sunwbgt/xysong/RL-AB-Triggering-Controller/checkpoints/logs/corrected_collision_j0.log

# =========================
# First run of the corrected-collision-ground-truth pipeline.
#
# collision.csv fires on ANY vehicle impact, not specifically contact with
# the tracked pedestrian: audited across the full dataset
# (results/collision_audit.csv), 581/2177 (26.7%) of collision.csv="collision"
# trajectories show the pedestrian and vehicle never actually close. This run
# uses our own geometric detector (detect_collision.py, 3.5m threshold,
# calibrated from the confirmed-real collision population) instead.
#
# This is a fully parallel pipeline — separate scripts
# (data/transform_reward_corrected.py, testing_v2_corrected.py), separate
# data/checkpoint/plot/results directories. Nothing from the original
# pipeline is touched or overwritten.
#
# Config: all-5.0 reward weights + the winning hyperparameters from
# jobs/gforce_sweep_allfive/ (lr=0.002, hidden_dim=256, target_update_freq=5),
# so results are directly comparable to the known baseline
# (sweep_allfive/j1, built on collision.csv ground truth): Type-I 12.96%,
# Type-II 4.62%.
# =========================
B1=5.0
C1=5.0
B2=5.0
C2=5.0
C3=5.0
ETA=0.20

TRIGGER_PROB=0.005
THRESHOLD_M=3.5

LR=0.002
HIDDEN_DIM=256
TARGET_UPDATE_FREQ=5
LR_STEP_SIZE=100
LR_GAMMA=0.5
NUM_EPOCHS=1000
BATCH_SIZE=20000

REPO=/nfs/turbo/coe-sunwbgt/xysong/RL-AB-Triggering-Controller
DATA_DIR=$REPO/data/aggregated_corrected
CKPT_DIR=$REPO/checkpoints/model/corrected/j0
PLOT_DIR=$REPO/plots/corrected/j0
RESULTS_DIR=$REPO/results/corrected/j0
mkdir -p "$DATA_DIR" "$CKPT_DIR" "$PLOT_DIR" "$RESULTS_DIR"

# =========================
# 1) Dataset generation (corrected collision ground truth, 5D state w/ gforce)
# =========================
python $REPO/data/transform_reward_corrected.py \
    --b1 $B1 --c1 $C1 --b2 $B2 --c2 $C2 --c3 $C3 --eta $ETA \
    --trigger_prob $TRIGGER_PROB \
    --threshold_m $THRESHOLD_M \
    --include_gforce \
    --output_dir "$DATA_DIR"

# =========================
# 2) Training
# =========================
python $REPO/training_v2.py \
    --b1 $B1 --c1 $C1 --b2 $B2 --c2 $C2 --c3 $C3 --eta $ETA \
    --include_gforce \
    --num_epochs $NUM_EPOCHS --lr $LR --hidden_dim $HIDDEN_DIM \
    --batch_size $BATCH_SIZE --target_update_freq $TARGET_UPDATE_FREQ \
    --lr_step_size $LR_STEP_SIZE --lr_gamma $LR_GAMMA \
    --data_dir "$DATA_DIR" \
    --checkpoint_dir "$CKPT_DIR" --loss_plot_dir "$PLOT_DIR"

# =========================
# 3) Evaluation — final-epoch checkpoint
# =========================
python $REPO/testing_v2_corrected.py \
    --b1 $B1 --c1 $C1 --b2 $B2 --c2 $C2 --c3 $C3 --eta $ETA \
    --include_gforce --threshold_m $THRESHOLD_M \
    --checkpoint_dir "$CKPT_DIR" --output_dir "$RESULTS_DIR"

python $REPO/visualize.py \
    --b1 $B1 --c1 $C1 --b2 $B2 --c2 $C2 --c3 $C3 --eta $ETA \
    --include_gforce --corrected \
    --results_dir "$RESULTS_DIR"

# Evaluation — best (lowest val Type-I+Type-II error) checkpoint
python $REPO/testing_v2_corrected.py \
    --b1 $B1 --c1 $C1 --b2 $B2 --c2 $C2 --c3 $C3 --eta $ETA \
    --include_gforce --use_best --threshold_m $THRESHOLD_M \
    --checkpoint_dir "$CKPT_DIR" --output_dir "$RESULTS_DIR"

python $REPO/visualize.py \
    --b1 $B1 --c1 $C1 --b2 $B2 --c2 $C2 --c3 $C3 --eta $ETA \
    --include_gforce --use_best --corrected \
    --results_dir "$RESULTS_DIR"
