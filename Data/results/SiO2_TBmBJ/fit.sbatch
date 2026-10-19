#!/bin/bash -l
# SiO2_TBmBJ fit on one A100 of a shared Raven GPU node (1 host core, 32 GB).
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
#SBATCH --cpus-per-task=1   # the GPU needs 1 host core; compiles are ~1 s without constant folding
#SBATCH --mem=32000
#SBATCH --time=24:00:00   # dT halved (763428c) roughly doubles the cost; MCMC ran 8.2 h at the old dT

module purge
module load gcc/16 impi/2021.18 python-waterboa/2025.06
source ~/venvs/gasfir_jax/bin/activate
export OMP_NUM_THREADS=1
# 75 %, not 90 %: compiled programs live outside this pool, and with only
# 4 GB left the first MCMC step of a SiO2 run failed to load a kernel
# (CUDA_ERROR_OUT_OF_MEMORY).
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75
# The chunk planner budgets 25 % of device memory by default, which splits
# SiO2's long-wavelength buckets in two (14 GB unsplit, 7.5 GB budget).  60 %
# of the 30 GB above keeps every bucket in one pass, with margin, and also
# sizes the MCMC walker batches.
export GASFIR_JAX_MEM_FRACTION=0.60
# The pulse data is captured in the compiled objective as constants, and
# XLA's constant folding then precomputes the kernel's gathers into it: GBs
# of baked-in arrays.  On the GPU that program failed to load next to the
# 90 % preallocation (CUDA_ERROR_OUT_OF_MEMORY loading the CUBIN).  Measured
# on CPU without the pass: compile 26.5 -> 0.9 s, evaluation 0.83 -> 0.39 s,
# chi2 identical to 5e-14.
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_disable_hlo_passes=constant_folding"

nvidia-smi --query-gpu=name,memory.total --format=csv
python -u Data/results/SiO2_TBmBJ/fit.py "$@"
