import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

import argon_config as cfg
from gasfir_jax.datasets import build_dataset
from gasfir_jax.kernel import kernel_matrices, KernelParams, _apply_medium
from gasfir_jax.quadrature import integrate_oscillating

def make_params(theta) -> KernelParams:
    d = dict(cfg.FIXED)
    d.update({k: v for k, v in zip(cfg.VARY, theta)})
    return KernelParams(**d)

def profile_config(name, dt, dT, dT_sparse=None, T_sparse_threshold=50.0, sparse_schedule=None):
    print(f"\n{'='*50}")
    print(f"Profiling: {name}")
    print(f"{'='*50}")
    
    cfg.DT = dt
    cfg.DTT = dT
    cfg.DTT_SPARSE = dT_sparse
    cfg.T_SPARSE_THRESHOLD = T_sparse_threshold
    cfg.SPARSE_SCHEDULE = sparse_schedule
    
    os.environ["GASFIR_BENCH_N"] = "100"
    cfg.N_POINTS = 100
    sub = cfg.load_sample()
    
    # We will just put everything in one bucket for profiling a batch of 100
    print("Precomputing fields...")
    ds = build_dataset(
        sub, dt=cfg.DT, dT=cfg.DTT, refine=cfg.REFINE, progress=False,
        dT_sparse=cfg.DTT_SPARSE, T_sparse_threshold=cfg.T_SPARSE_THRESHOLD,
        sparse_schedule=cfg.SPARSE_SCHEDULE
    )
    
    theta0 = [cfg.START[k] for k in cfg.VARY]
    params = make_params(theta0)
    
    @jax.jit(static_argnums=(1,))
    def run_kernel(fields, grid, p):
        return jax.lax.map(lambda f: kernel_matrices(f, grid, p), fields, batch_size=20)
        
    @jax.jit
    def run_integration(f0, phase0, T_grid):
        return jax.lax.map(lambda args: integrate_oscillating(T_grid, args[0], args[1]), (f0, phase0), batch_size=20)
        
    print("Compiling functions...")
    _ = jax.block_until_ready(run_kernel(ds.fields, ds.grid, params))
    f0, phase0 = run_kernel(ds.fields, ds.grid, params)
    _ = jax.block_until_ready(run_integration(f0, phase0, ds.grid.T_grid))
    
    n_rep = 5
    
    t0 = time.perf_counter()
    for _ in range(n_rep):
        f0, phase0 = run_kernel(ds.fields, ds.grid, params)
        jax.block_until_ready(f0)
    t_kernel = (time.perf_counter() - t0) / n_rep
    
    t0 = time.perf_counter()
    for _ in range(n_rep):
        r = run_integration(f0, phase0, ds.grid.T_grid)
        jax.block_until_ready(r)
    t_integ = (time.perf_counter() - t0) / n_rep
    
    print(f"Elements in dense grid: {ds.grid.n_dense}")
    print(f"Elements in sparse T_grid: {ds.grid.n_T}")
    print(f"Total time (kernel + integration): {(t_kernel + t_integ)*1e3:.1f} ms")
    
    return {
        "name": name,
        "n_dense": ds.grid.n_dense,
        "n_T": ds.grid.n_T,
        "t_kernel": t_kernel * 1e3,
        "t_integ": t_integ * 1e3,
        "t_total": (t_kernel + t_integ) * 1e3
    }

def main():
    results = []
    
    # 1. Standard dT=0.5
    res = profile_config("Standard dT=0.5", dt=2.0, dT=0.5)
    results.append(res)
    
    # 2. Standard dT=0.25
    res = profile_config("Standard dT=0.25", dt=2.0, dT=0.25)
    results.append(res)
    
    # 3. Detailed Sparse Grid
    # 0.125/2 = 0.0625 till 10, then 0.125 till 20, 0.25 till 40, 0.5 till 80, 1.0 after
    schedule = (
        (10.0, 0.125),
        (20.0, 0.25),
        (40.0, 0.5),
        (80.0, 1.0),
    )
    res = profile_config("Detailed Sparse Schedule", dt=2.0, dT=0.0625, sparse_schedule=schedule)
    results.append(res)
    
    print("\n\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"{'Method':<30} | {'dense_len':<10} | {'T_grid_len':<10} | {'Total Time (ms)'}")
    print("-" * 80)
    for r in results:
        print(f"{r['name']:<30} | {r['n_dense']:<10} | {r['n_T']:<10} | {r['t_total']:.1f}")

if __name__ == "__main__":
    main()
