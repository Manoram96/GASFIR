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

def main():
    print("Loading 100 pulses...")
    os.environ["GASFIR_BENCH_N"] = "100"
    cfg.N_POINTS = 100
    sub = cfg.load_sample()
    
    # We will just put everything in one bucket for profiling a batch of 100
    print("Precomputing fields...")
    ds = build_dataset(sub, dt=cfg.DT, dT=cfg.DTT, refine=cfg.REFINE, progress=True,
                       dT_sparse=cfg.DTT_SPARSE, T_sparse_threshold=cfg.T_SPARSE_THRESHOLD,
                       sparse_schedule=getattr(cfg, "SPARSE_SCHEDULE", None))
    
    theta0 = [cfg.START[k] for k in cfg.VARY]
    params = make_params(theta0)
    
    # JIT individual parts
    # 1. apply_medium
    @jax.jit
    def run_medium(fields, p):
        return jax.vmap(_apply_medium, in_axes=(0, None))(fields, p)
    
    # 2. kernel_matrices (without medium, to isolate)
    # Actually kernel_matrices calls _apply_medium internally. 
    # Let's just time the full kernel_matrices and the integration separately.
    @jax.jit(static_argnums=(1,))
    def run_kernel(fields, grid, p):
        return jax.vmap(kernel_matrices, in_axes=(0, None, None))(fields, grid, p)
        
    @jax.jit
    def run_integration(f0, phase0, T_grid):
        # T_grid is not batched, f0 and phase0 are batched over axis 0
        return jax.vmap(integrate_oscillating, in_axes=(None, 0, 0))(T_grid, f0, phase0)
        
    print("Compiling functions...")
    _ = jax.block_until_ready(run_kernel(ds.fields, ds.grid, params))
    f0, phase0 = run_kernel(ds.fields, ds.grid, params)
    _ = jax.block_until_ready(run_integration(f0, phase0, ds.grid.T_grid))
    
    n_rep = 10
    
    # Time kernel_matrices
    t0 = time.perf_counter()
    for _ in range(n_rep):
        f0, phase0 = run_kernel(ds.fields, ds.grid, params)
        jax.block_until_ready(f0)
    t_kernel = (time.perf_counter() - t0) / n_rep
    
    # Time integration
    t0 = time.perf_counter()
    for _ in range(n_rep):
        r = run_integration(f0, phase0, ds.grid.T_grid)
        jax.block_until_ready(r)
    t_integ = (time.perf_counter() - t0) / n_rep
    
    # Time medium (since it's cheap, just to see)
    t0 = time.perf_counter()
    for _ in range(n_rep):
        c = run_medium(ds.fields, params)
        jax.block_until_ready(c)
    t_med = (time.perf_counter() - t0) / n_rep
    
    print("\nTiming Results for a batch of 100 pulses (Averaged over 10 runs):")
    print(f"  apply_medium (Layer 2)      : {t_med*1e3:6.1f} ms")
    print(f"  kernel_matrices (incl med)  : {t_kernel*1e3:6.1f} ms")
    print(f"  kernel purely math          : {(t_kernel - t_med)*1e3:6.1f} ms")
    print(f"  integrate_oscillating       : {t_integ*1e3:6.1f} ms")
    print(f"  TOTAL per residual          : {(t_kernel + t_integ)*1e3:6.1f} ms")

if __name__ == "__main__":
    main()
