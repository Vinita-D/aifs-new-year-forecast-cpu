#!/bin/bash
#SBATCH --job-name=aifs_cpu
#SBATCH --partition=general
#SBATCH --constraint=zen4          # AMD nodes jet10-19 (1152 GB RAM each)
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=10:00:00
#SBATCH --output=aifs_%j.log

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
$(cat aifs_python.txt) run_aifs_cpu.py --until 2027-01-01T00
