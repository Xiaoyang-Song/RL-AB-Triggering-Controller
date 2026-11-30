#!/bin/bash
#SBATCH --account=sunwbgt0
#SBATCH --job-name=physsim-injury-gp
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/nfs/turbo/coe-sunwbgt/xysong/RL-AB-Triggering-Controller/checkpoints/logs/extract_injury_gp.log

cd /nfs/turbo/coe-sunwbgt/xysong/RL-AB-Triggering-Controller
/home/xysong/.conda/envs/RL/bin/python simulation/physics_sim/tools/extract_injury_gp.py
