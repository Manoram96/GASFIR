#!/bin/bash -l
# SiO2_TBmBJ fit on one A100 of a shared Raven GPU node (4 host cores, 32 GB).
# Submit from the repository root:   sbatch Data/results/SiO2_TBmBJ/fit.sbatch
# Extra arguments go to fit.py, e.g. --phases global,local
# Setup (once, on a login node): the venv from benchmarks/raven_cpu.sbatch,
# plus the fit's extras (cma, h5py, pandas, matplotlib, corner):
#   source ~/venvs/gasfir_jax/bin/activate && pip install -e ".[inference,plots]"
#SBATCH -J SiO2_TBmBJ
#SBATCH -o ./Data/results/SiO2_TBmBJ/fit-%j.out
#SBATCH -e ./Data/results/SiO2_TBmBJ/fit-%j.out
#SBATCH -D ./
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4   # the GPU needs 1 host core; 4 speed up compilation
#SBATCH --mem=32000
#SBATCH --time=12:00:00

module purge
module load gcc/16 impi/2021.18 python-waterboa/2025.06
source ~/venvs/gasfir_jax/bin/activate
export OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
# The chunk planner budgets 25 % of device memory by default, which splits
# SiO2's long-wavelength buckets in two (14 GB unsplit, 9 GB budget).  60 %
# of the 36 GB above keeps every bucket in one pass, with margin, and also
# sizes the MCMC walker batches.
export GASFIR_JAX_MEM_FRACTION=0.60

nvidia-smi --query-gpu=name,memory.total --format=csv
python -u Data/results/SiO2_TBmBJ/fit.py "$@"
