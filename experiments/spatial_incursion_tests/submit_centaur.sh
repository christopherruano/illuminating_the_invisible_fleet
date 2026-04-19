#!/bin/bash
#SBATCH -J centaur_behavioral    # job name
#SBATCH -p gpu                   # partition (gpu has A100s)
#SBATCH --gres=gpu:1             # 1 GPU
#SBATCH --constraint=a100        # specifically request A100
#SBATCH -c 4                     # 4 CPU cores
#SBATCH --mem=80G                # 80 GB RAM (for model loading)
#SBATCH -t 0-02:00               # 2 hour time limit (generous)
#SBATCH -o centaur_%j.out        # stdout
#SBATCH -e centaur_%j.err        # stderr

# ── Load modules ──
module load python
module load cuda/12.2.0-fasrc01  # adjust if different CUDA version available

# ── Activate conda env ──
source activate centaur_env

# ── Run ──
# Start with 8B to verify everything works:
# python centaur_fasrc.py --model 8b --n 5 --outdir .

# Full 70B run:
python centaur_fasrc.py --model 70b --n 30 --seed 42 --outdir .
