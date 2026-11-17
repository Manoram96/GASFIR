#!/bin/bash -l
# One A100 on a shared Raven GPU node.  Run raven_cpu.sbatch first, so the
# speed-up column has its 1-core reference.
# Submit from the repository root:   sbatch benchmarks/raven_gpu.sbatch
# Appends 2 rows to benchmarks/RESULTS_raven.md: the GPU driven by 1 host core
# and by all 18.  If the times match, the GPU needs only one core and the other
# 17 are free for other work during a fit.  Setup: see raven_cpu.sbatch.
#SBATCH -J gasfir-gpu
#SBATCH -o ./raven-%x-%j.out
#SBATCH -e ./raven-%x-%j.out
#SBATCH -D ./
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:30:00

module purge
module load gcc/16 impi/2021.18 python-waterboa/2025.06
source ~/venvs/gasfir_jax/bin/activate
export OMP_NUM_THREADS=1

nvidia-smi --query-gpu=name,memory.total --format=csv
python benchmarks/raven_bench.py --device gpu --cores 1
python benchmarks/raven_bench.py --device gpu --cores 18
