#!/bin/bash
# PPO on slab_env.py, one CPU node. The simulation is CPU-bound, so a GPU would sit idle.
#   sbatch tools/train_snellius.sbatch            (from ~/ctrl-hackathon on Snellius)
#   STEPS=8000000 sbatch tools/train_snellius.sbatch
# Progress lines go to runs/slab_ppo-<job>.out; policies to runs/slab_ppo_<job>/best.zip and latest.zip.
#SBATCH --job-name=slab-ppo
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --time=03:30:00
#SBATCH --output=runs/slab_ppo-%j.out
cd "$HOME/ctrl-hackathon"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python slab_env.py train --steps "${STEPS:-4000000}" --workers "${WORKERS:-180}" --report 20000 \
    --out "runs/slab_ppo_${SLURM_JOB_ID}"
