#!/bin/bash -l
# CPU core scaling, 1..10 physical cores, on a shared Raven CPU node.
# Submit from the repository root:   sbatch benchmarks/raven_cpu.sbatch
# Appends 10 rows to benchmarks/RESULTS_raven.md.
#
# One-time setup on a Raven login node (batch jobs have no internet); the same
# venv serves the CPU and the GPU job:
#   module load gcc/16 impi/2021.18 python-waterboa/2025.06
#   python3 -m venv ~/venvs/gasfir_jax && source ~/venvs/gasfir_jax/bin/activate
#   pip install "jax[cuda12]==0.11.2" && pip install -e .
#SBATCH -J gasfir-cpu
#SBATCH -o ./raven-%x-%j.out
#SBATCH -e ./raven-%x-%j.out
#SBATCH -D ./
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32000
#SBATCH --time=01:00:00

module purge
module load gcc/16 impi/2021.18 python-waterboa/2025.06
source ~/venvs/gasfir_jax/bin/activate
export OMP_NUM_THREADS=1   # XLA sizes its own thread pool from --cores

for k in 1 2 3 4 5 6 7 8 9 10; do
  python benchmarks/raven_bench.py --device cpu --cores "$k"
done
