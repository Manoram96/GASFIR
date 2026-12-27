"""System-aware execution planning: how wide to batch, and on which axis.

The kernel has three independent parallel axes, and they do **not** compete for
the same resource:

===============  ==========================  ==============================
axis             what it parallelises        the resource it consumes
===============  ==========================  ==============================
``t``/``T``      the ``(n_T, n_t)`` array    cores / SMs, inside one op
pulses           ``vmap`` within a bucket    memory
outer            CMA population, MCMC        memory, or whole devices
                 walkers
===============  ==========================  ==============================

The distinction that matters: **cores are consumed by the innermost axis
alone.**  Every element of a single pulse's ``(n_T, n_t)`` array can be
computed independently, and a typical grid has far more elements than any CPU
has cores, so XLA (the compiler JAX runs on) keeps every core busy on that one
array by itself.  Batching pulses
or walkers on top of that does not add usable threads on a CPU -- it only
multiplies the live footprint.  That is why the plan below drives the outer
axes from *memory* and from *device count*, never from core count.

On an accelerator the picture changes: a single grid may not fill the device,
so widening the pulse axis does buy occupancy, and the outer axis becomes the
natural thing to shard across devices because its items are fully independent
(no communication between CMA candidates or between MCMC walkers within a
half-sweep).

So the allocation rule is:

* **across devices** -- the outer axis.  Independent, zero communication.
* **within a device** -- the pulse axis, up to the memory budget.  Pulses in a
  bucket share one grid, one set of index arrays, and one compiled executable.
* **cores** -- left to XLA on the innermost array.  Never explicitly divided.

Everything is overridable: a planner that guesses wrong on an unfamiliar
machine should be correctable without a code change.

    GASFIR_MEM_BUDGET          bytes, overrides the detected budget
    GASFIR_MEM_FRACTION        fraction of detected memory to use
    GASFIR_BYTES_PER_ELEMENT   working bytes per kernel element
    GASFIR_PULSE_CHUNK         force the pulse chunk
    GASFIR_OUTER_CHUNK         force the outer chunk
    GASFIR_DELAY_CHUNK         force the delay chunk of a pump-probe precompute
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

__all__ = [
    "SystemProfile",
    "ExecutionPlan",
    "detect",
    "plan_kernel",
    "plan_delay_chunk",
    "set_tangent_width",
    "get_tangent_width",
    "jacobian_mode",
    "enable_fast_math",
    "keep_loops_parallel",
    "LOOP_THRESHOLD_OPTION",
    "FAST_MATH_FLAGS",
    "FAST_MATH_FLAGS_SAFE",
    "BYTES_PER_KERNEL_ELEMENT",
    "Calibration",
    "calibrate_bytes_per_element",
    "get_bytes_per_element",
    "set_bytes_per_element",
    "peak_rss_while",
]

#: Live bytes per kernel element at peak, counting the temporaries that
#: ``kernel_matrices`` and ``integrate_oscillating`` hold simultaneously:
#: roughly a dozen ``(n_T, n_t)`` float64 arrays and half a dozen complex128
#: ones, minus the intermediates XLA eliminates by merging ("fusing")
#: consecutive operations into one pass.  Counted from the source rather than
#: measured, and *intended* to be pessimistic -- but it can under-predict the
#: real process footprint, which is the dangerous direction.  Prefer
#: :func:`calibrate_bytes_per_element`, which measures XLA's own figure on the
#: machine that will do the work and only ever raises this estimate; the
#: constant is only the fallback.
BYTES_PER_KERNEL_ELEMENT = 256

#: Fraction of *total* memory to commit when only a total is known.  The rest
#: covers cached field arrays, compiled executables, the framework, and
#: whatever else shares the node.
DEFAULT_MEMORY_FRACTION = 0.25

#: Extra live copies of the kernel working set that forward-mode AD carries.
#: ``jacfwd`` propagates one tangent per differentiated parameter *alongside*
#: the primal, so a Jacobian evaluation holds ``1 + n_params`` copies.  Sizing
#: chunks for the primal alone under-counts a 5-parameter Jacobian six-fold,
#: enough to turn a chunk that fits comfortably into one that exhausts RAM.
#:
#: Set once, before residuals are built -- ``chunk_size="auto"`` is resolved
#: when ``jax.jit`` first compiles the function, so changing it later has no
#: effect on a function that has already been compiled.
_TANGENT_WIDTH = 0


def set_tangent_width(n: int) -> None:
    """Declare that residuals will be differentiated w.r.t. ``n`` parameters.

    Call before building the residual functions.  Over-declaring is cheap:
    on a CPU one pulse already keeps every core busy (see the module
    docstring), so a smaller pulse chunk costs little throughput, while an
    under-declared one can exceed RAM and push the machine into swap.
    """
    global _TANGENT_WIDTH
    _TANGENT_WIDTH = max(0, int(n))


def get_tangent_width() -> int:
    return _TANGENT_WIDTH


#: Fraction of *available* memory to commit when psutil can report it.  Higher
#: than the total-based figure because `available` already excludes memory in
#: use, so the headroom does not need to be re-reserved.
AVAILABLE_FRACTION = 0.6


def _env_int(name: str) -> Optional[int]:
    v = os.environ.get(name)
    if not v and name.startswith("GASFIR_") and not name.startswith("GASFIR_JAX_"):
        v = os.environ.get(name.replace("GASFIR_", "GASFIR_JAX_", 1))
    if not v:
        return None
    try:
        return int(float(v))
    except ValueError:
        return None


@dataclass(frozen=True)
class SystemProfile:
    """What the planner believes about the machine.

    Attributes:
        platform: ``"cpu"``, ``"gpu"`` or ``"tpu"``.
        n_devices: Local devices visible to this process.
        n_processes: JAX processes in the job (>1 on a multi-node cluster).
        cores: Usable CPU cores, honouring a SLURM allocation if present.
        memory_bytes: Memory available *to this process, per device*.
        source: Where the memory figure came from, for the run log.
    """

    platform: str
    n_devices: int
    n_processes: int
    cores: int
    memory_bytes: int
    source: str

    @property
    def total_devices(self) -> int:
        return self.n_devices * self.n_processes

    def describe(self) -> str:
        gb = self.memory_bytes / 1e9
        return (
            f"{self.platform}: {self.n_devices} device(s) x "
            f"{self.n_processes} process(es), {self.cores} cores, "
            f"{gb:.1f} GB budget ({self.source})"
        )


def _detect_cores() -> int:
    # A SLURM allocation is authoritative: os.cpu_count() reports the whole
    # node, which on a shared node is not what this job may use.
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        v = _env_int(var)
        if v:
            return v
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def _cgroup_memory_limit(
    root: str = "/sys/fs/cgroup", self_cgroup: str = "/proc/self/cgroup"
) -> Optional[int]:
    """Hard memory ceiling imposed on this process by cgroups, if any.

    This matters far more on a cluster than the node's free memory.  SLURM often
    enforces ``--mem`` through a cgroup without exporting
    ``SLURM_MEM_PER_NODE``; when that happens the psutil fallback reports the
    *node's* available memory, so a job limited to 8 GB on a 512 GB node would
    budget from 512 GB and be killed long before it noticed.  A cgroup limit is
    a real ceiling and takes precedence over anything psutil can see.

    Returns:
        The limit in bytes, or ``None`` when unlimited or unavailable (which is
        the normal case on macOS, where no cgroup filesystem exists).
    """
    base = Path(root)
    candidates = []
    # cgroup v2: resolve this process's own cgroup, then walk up to the root,
    # since the binding limit may be set on an ancestor rather than on the leaf.
    try:
        with open(self_cgroup) as fh:
            for line in fh:
                parts = line.strip().split(":", 2)
                if len(parts) == 3 and parts[0] == "0":
                    node = base / parts[2].lstrip("/")
                    while True:
                        candidates += [node / "memory.max", node / "memory.high"]
                        if node == base or node.parent == node:
                            break
                        node = node.parent
    except OSError:
        pass
    candidates += [
        base / "memory.max",
        base / "memory.high",
        base / "memory" / "memory.limit_in_bytes",
    ]

    limits = []
    for p in candidates:
        try:
            raw = p.read_text().strip()
        except OSError:
            continue
        if raw in ("max", ""):
            continue
        try:
            v = int(raw)
        except ValueError:
            continue
        # v1 signals "unlimited" with a value near 2**63; anything at or above
        # physical RAM is not a real constraint either.
        if 0 < v < 2**62:
            limits.append(v)
    return min(limits) if limits else None


def _detect_memory(platform: str, devices, n_local: int) -> tuple[int, str]:
    for budget_var in ("GASFIR_MEM_BUDGET", "GASFIR_JAX_MEM_BUDGET"):
        if os.environ.get(budget_var):
            forced = _env_int(budget_var)
            if forced:
                return forced, budget_var

    env_frac = os.environ.get("GASFIR_MEM_FRACTION") or os.environ.get(
        "GASFIR_JAX_MEM_FRACTION"
    )
    frac = float(env_frac or DEFAULT_MEMORY_FRACTION)
    # The psutil/cgroup paths use a larger default (see AVAILABLE_FRACTION),
    # but an explicit GASFIR_MEM_FRACTION applies there too.
    avail_frac = float(env_frac) if env_frac else AVAILABLE_FRACTION

    if platform in ("gpu", "tpu") and devices:
        try:
            stats = devices[0].memory_stats() or {}
            limit = stats.get("bytes_limit")
            if limit:
                return int(limit * frac), "device memory_stats"
        except Exception:
            pass

    # SLURM reports MB for the whole node; share it between the processes
    # that this job places on that node.
    mb = _env_int("SLURM_MEM_PER_NODE")
    if mb:
        per_node = mb * 1024 * 1024
        tasks = _env_int("SLURM_NTASKS_PER_NODE") or 1
        return int(per_node * frac / max(tasks, 1)), "SLURM_MEM_PER_NODE"
    mb = _env_int("SLURM_MEM_PER_CPU")
    if mb:
        return int(mb * 1024 * 1024 * _detect_cores() * frac), "SLURM_MEM_PER_CPU"

    # psutil reports memory that is actually free right now, which is the
    # honest base: sysconf gives *total*, so budgeting a fraction of it
    # over-promises on a loaded node, where much of the total is already in
    # use.  A larger fraction of `available` is therefore safer than a small
    # fraction of `total`.
    cgroup = _cgroup_memory_limit()
    try:
        import psutil

        avail = psutil.virtual_memory().available
        if cgroup is not None and cgroup < avail:
            # The cgroup binds: node-wide free memory is irrelevant inside it.
            return (
                int(cgroup * avail_frac / max(n_local, 1)),
                "cgroup memory limit",
            )
        return (
            int(avail * avail_frac / max(n_local, 1)),
            "psutil available memory",
        )
    except Exception:
        pass
    if cgroup is not None:
        return (
            int(cgroup * avail_frac / max(n_local, 1)),
            "cgroup memory limit",
        )

    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        # Local devices share host RAM on CPU; do not promise it twice.
        return int(total * frac / max(n_local, 1)), "sysconf total memory"
    except (ValueError, OSError):
        return int(2e9 * frac), "fallback 2 GB"


def detect() -> SystemProfile:
    """Inspect devices, cores and memory.  Cheap; safe to call per run."""
    import jax

    devices = jax.devices()
    platform = jax.default_backend()
    n_local = jax.local_device_count()
    try:
        n_proc = jax.process_count()
    except Exception:
        n_proc = 1
    mem, source = _detect_memory(platform, devices, n_local)
    return SystemProfile(
        platform=platform,
        n_devices=n_local,
        n_processes=n_proc,
        cores=_detect_cores(),
        memory_bytes=mem,
        source=source,
    )


@dataclass(frozen=True)
class ExecutionPlan:
    """How to lay a batched evaluation out on this machine.

    Attributes:
        pulse_chunk: Pulses per ``vmap`` within a device.
        outer_chunk: Outer items (population members, walkers) per ``vmap``
            within a device.  ``1`` on CPU by design -- see module docstring.
        outer_devices: Devices to shard the outer axis across.
        slots: Simultaneous pulse-evaluations the memory budget allows.
        note: One-line explanation, worth printing in a run log.
    """

    pulse_chunk: int
    outer_chunk: int
    outer_devices: int
    slots: int
    note: str


def plan_kernel(
    grid_elements: int,
    n_pulses: int,
    n_outer: int = 1,
    profile: Optional[SystemProfile] = None,
    n_tangents: Optional[int] = None,
) -> ExecutionPlan:
    """Choose chunk widths for a bucket of ``n_pulses`` on a given grid.

    Args:
        grid_elements: ``n_T * n_t`` for the bucket -- the per-pulse kernel size.
        n_pulses: Pulses in the bucket.
        n_outer: Independent outer items (CMA population, MCMC walkers).  ``1``
            for a plain residual evaluation.
        profile: Override the detected machine.
        n_tangents: Parameters the evaluation will be differentiated against.
            Defaults to :func:`get_tangent_width`.  The budget is divided by
            ``1 + n_tangents`` because that many copies of the working set are
            live at once under ``jacfwd``.

    Returns:
        An :class:`ExecutionPlan`.
    """
    p = profile or detect()
    bpe = get_bytes_per_element()
    tang = _TANGENT_WIDTH if n_tangents is None else max(0, int(n_tangents))
    # 1 primal + one tangent per differentiated parameter, all live together.
    per_item = max(1, grid_elements * bpe * (1 + tang))
    slots = max(1, int(p.memory_bytes // per_item))

    forced_pulse = _env_int("GASFIR_PULSE_CHUNK")
    forced_outer = _env_int("GASFIR_OUTER_CHUNK")

    # The outer axis is embarrassingly parallel, so it is what gets spread
    # across devices; nothing has to be communicated between its items.
    outer_devices = max(1, min(p.n_devices, n_outer))
    outer_per_device = math.ceil(n_outer / outer_devices)

    if p.platform == "cpu":
        # One grid already over-subscribes every core, so an outer vmap here is
        # pure memory cost with no throughput return.  Give the whole budget to
        # the pulse axis, which at least shares the grid and the executable.
        pulse_chunk = min(n_pulses, slots)
        outer_chunk = 1
        note = (
            f"cpu: {slots} slots (x{1+tang} for AD), all to pulses; "
            f"outer axis serial (one grid saturates {p.cores} cores)"
        )
    else:
        # Fill pulses first -- they share the grid, the index arrays and the
        # compiled executable, so they are the cheaper way to spend a slot.
        pulse_chunk = max(1, min(n_pulses, slots))
        remaining = max(1, slots // pulse_chunk)
        outer_chunk = max(1, min(outer_per_device, remaining))
        note = (
            f"{p.platform}: {slots} slots -> {pulse_chunk} pulses x "
            f"{outer_chunk} outer, sharded over {outer_devices} device(s)"
        )

    if forced_pulse:
        pulse_chunk, note = forced_pulse, note + " [pulse chunk forced]"
    if forced_outer:
        outer_chunk, note = forced_outer, note + " [outer chunk forced]"

    return ExecutionPlan(
        pulse_chunk=max(1, int(pulse_chunk)),
        outer_chunk=max(1, int(outer_chunk)),
        outer_devices=outer_devices,
        slots=slots,
        note=note,
    )


#: Working-set multiplier of the field precompute, per refined grid sample and
#: polarization-squared component: the A/E evaluations, the ``A_i A_j`` /
#: ``E_i E_j`` outer products, their cumulative integrals, and XLA's live
#: temporaries during the scans.  Deliberately conservative -- the cost of a
#: chunk that is 2x too small is a second dispatch; the cost of one 2x too
#: large is the operating system's out-of-memory (OOM) killer ending the
#: process mid-run.
PRECOMPUTE_OVERHEAD = 6.0


def plan_delay_chunk(
    n_dense: int,
    refine: int,
    n_pol: int,
    n_delays: int,
    profile: Optional[SystemProfile] = None,
) -> int:
    """Delay-batch width for a vectorised pump--probe field precompute.

    :func:`plan_kernel` budgets the ``(n_T, n_t)`` kernel evaluation, but a
    pump--probe ``precompute`` is dominated by a different working set: each
    delay carries the *refined dense-grid* field pipeline (``n_dense * refine``
    samples of ``A``, ``E``, their tensor products and cumulative integrals).
    Vectorising thousands of delays through that pipeline in one call is what
    exhausts process memory, so the delay axis must be chunked against the
    same budget the kernel planner uses.

    Args:
        n_dense: Dense-grid samples of the shared :class:`~gasfir.grids.Grid`.
        refine: Oversampling factor of the precompute integrator.
        n_pol: Polarization dimension of the combined field.
        n_delays: Length of the delay array.
        profile: Override the detected machine.

    Returns:
        Delays per :func:`jax.lax.map` batch, at least 1, at most ``n_delays``.
        ``GASFIR_DELAY_CHUNK`` forces the value.
    """
    forced = _env_int("GASFIR_DELAY_CHUNK")
    if forced:
        return max(1, min(int(forced), max(1, n_delays)))

    p = profile or detect()
    n_refined = max(1, int(n_dense) * max(1, int(refine)))
    # float64 arrays on the refined axis: A and E (n_pol each), the two tensor
    # products and their running integrals (n_pol^2 each).
    per_delay = n_refined * (2 * n_pol + 4 * n_pol * n_pol) * 8 * PRECOMPUTE_OVERHEAD
    chunk = int(p.memory_bytes // max(1.0, per_delay))
    return max(1, min(chunk, max(1, n_delays)))


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
#
# BYTES_PER_KERNEL_ELEMENT is counted from the source and every chunking
# decision scales with it, so when it is wrong the whole plan is wrong in the
# same proportion.  It can *under*-predict, and that is the bad direction -- it
# over-commits and the job is killed hours in, which on a cluster means the
# queue time is lost too.
#
# So measure it, on the machine that will do the work, before committing; the
# measurement can only raise the estimate (see calibrate_bytes_per_element).

#: Set by :func:`calibrate_bytes_per_element`; overrides the compiled-in
#: constant for every subsequent plan.
_BYTES_PER_ELEMENT: Optional[float] = None


def get_bytes_per_element() -> float:
    """Working bytes per kernel element: env override, calibration, or default."""
    forced = _env_int("GASFIR_BYTES_PER_ELEMENT")
    if forced:
        return float(forced)
    if _BYTES_PER_ELEMENT is not None:
        return _BYTES_PER_ELEMENT
    return float(BYTES_PER_KERNEL_ELEMENT)


def set_bytes_per_element(value: Optional[float]) -> None:
    """Override the per-element cost; ``None`` restores the default."""
    global _BYTES_PER_ELEMENT
    _BYTES_PER_ELEMENT = None if value is None else float(value)


@dataclass(frozen=True)
class Calibration:
    """Outcome of :func:`calibrate_bytes_per_element`."""

    bytes_per_element: float
    #: What the plan would have used without calibrating.
    previous: float
    #: Always 0; kept for compatibility with the earlier RSS-based calibration.
    baseline_bytes: int
    #: Largest per-element figure from ``memory_analysis`` (bytes per element,
    #: before the safety factor).
    peak_bytes: int
    grid_elements: int
    n_tangents: int
    safety: float
    applied: bool

    def describe(self) -> str:
        ratio = self.bytes_per_element / max(self.previous, 1e-30)
        return (
            f"calibrated {self.bytes_per_element:.0f} B/element "
            f"(was {self.previous:.0f}, x{ratio:.2f}) from a "
            f"{self.grid_elements/1e6:.2f}M-element probe with "
            f"{self.n_tangents} tangent(s): memory_analysis "
            f"{self.peak_bytes} B/element, "
            f"safety x{self.safety:g}" + ("" if self.applied else " [not applied]")
        )


def _current_rss() -> int:
    """This process's resident set size in bytes, or 0 if unavailable.

    Factored out so the calibration arithmetic can be tested against a known
    figure instead of against allocator noise.
    """
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def peak_rss_while(fn: Callable, poll_s: float = 0.005):
    """Run ``fn`` while sampling this process's RSS; return ``(result, peak)``.

    RSS rather than any JAX-reported figure, because RSS is what the OOM killer
    and the cgroup accountant actually look at.  Sampled from a thread: XLA
    allocates and frees inside one call, so the interesting number is a
    transient that a before/after comparison cannot see.
    """
    import threading

    if _current_rss() == 0:  # pragma: no cover - psutil missing
        return fn(), 0

    peak = [_current_rss()]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], _current_rss())
            stop.wait(poll_s)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    try:
        result = fn()
    finally:
        stop.set()
        t.join(timeout=1.0)
    return result, max(peak[0], _current_rss())


def calibrate_bytes_per_element(
    compiled_probes,
    n_tangents: int = 0,
    safety: float = 1.25,
    min_bytes: float = 16.0,
    apply: bool = True,
    verbose: bool = True,
) -> Calibration:
    """Measure the per-element footprint from XLA's own accounting.

    Args:
        compiled_probes: ``[(grid_elements, pulses, compiled), ...]`` -- compiled
            executables of the code path the run will use, with the grid size and
            pulse chunk each was compiled for.
        n_tangents: Tangents the probe propagates (0 for a plain residual).
        safety: Multiplier on the measured figure.
        min_bytes: Hard floor.  A complex128 kernel cannot hold less than one
            complex number per grid point, so anything below this is a broken
            measurement, not a fast machine.
        apply: Install the result for subsequent planning.

    Returns:
        A :class:`Calibration`.

    Note:
        **The result can only raise the estimate, never lower it.**
        Over-predicting memory costs throughput; under-predicting gets the job
        killed.  The measurement is also a lower bound: ``memory_analysis``
        reports the buffers of one compiled program, while the planner
        predicts peak *process* memory, which also holds constant arrays
        stored inside the compiled programs, the precomputed fields and the
        other buckets' programs.  The whole process can need many times what
        one program reports, which is why calibration may raise the built-in
        estimate but never lower it.  ``min_bytes`` rejects measurements that
        are implausibly small.
    """
    previous = get_bytes_per_element()
    per_element = []
    for grid_elements, pulses, compiled in compiled_probes:
        try:
            ma = compiled.memory_analysis()
        except Exception:  # noqa: BLE001
            continue
        total = 0
        for attr in (
            "temp_size_in_bytes",
            "argument_size_in_bytes",
            "output_size_in_bytes",
            "generated_code_size_in_bytes",
        ):
            total += int(getattr(ma, attr, 0) or 0)
        denom = (
            max(1, int(grid_elements))
            * max(1, int(pulses))
            * (1 + max(0, int(n_tangents)))
        )
        per_element.append(total / denom)

    measured = max(per_element) * safety if per_element else 0.0
    ok = bool(per_element) and math.isfinite(measured) and measured >= min_bytes
    # One-sided: only ever raise.
    value = max(measured, previous) if ok else previous
    cal = Calibration(
        bytes_per_element=float(value),
        previous=float(previous),
        baseline_bytes=0,
        peak_bytes=int(max(per_element) * 1) if per_element else 0,
        grid_elements=int(compiled_probes[0][0]) if compiled_probes else 0,
        n_tangents=int(n_tangents),
        safety=float(safety),
        applied=bool(apply and value != previous),
    )
    if apply and value != previous:
        set_bytes_per_element(value)
    if verbose:
        raw = f"{max(per_element):.1f}" if per_element else "n/a"
        print(
            f"  calibrated: measured {raw} B/element from "
            f"{len(per_element)} probe(s) with {n_tangents} tangent(s); "
            f"x{safety:g} safety -> {measured:.1f}",
            flush=True,
        )
        if not ok:
            print(
                f"    rejected (below the {min_bytes:g} B/element floor or "
                f"unavailable); keeping {previous:.0f}",
                flush=True,
            )
        elif value == previous:
            print(
                f"    keeping {previous:.0f} B/element: calibration only "
                f"raises, never lowers (memory_analysis covers one "
                f"executable, the planner predicts the whole process)",
                flush=True,
            )
        else:
            print(f"    raised {previous:.0f} -> {value:.0f} B/element", flush=True)
    return cal


def jacobian_mode(
    grid_elements: int, n_free: int, profile: Optional[SystemProfile] = None
) -> tuple[str, str]:
    """Choose between a batched and a column-by-column Jacobian.

    Forward mode costs one pass per parameter either way, so this is purely
    about peak memory against what the machine has:

    * ``jacfwd`` propagates all ``n_free`` tangents at once -- one pass, peak
      ``(1 + n_free)`` x the primal working set.
    * ``n_free`` separate ``jvp`` calls -- same arithmetic, ``n_free`` passes,
      peak ``2`` x the primal.

    Batched is preferred whenever it fits, because a single fused pass keeps
    more of the machine busy; on an accelerator that difference is large.  It is
    only abandoned when it would not fit, which is a property of the node, not
    of the problem -- so this must be decided per machine rather than by a
    parameter-count rule (a fixed rule such as ``n_free > 2`` would force
    sequential passes on a large-memory node that could batch).

    Args:
        grid_elements: Largest ``n_T * n_t`` in the dataset.
        n_free: Parameters being differentiated.
        profile: Override the detected machine.

    Returns:
        ``(mode, reason)`` with ``mode`` in ``{"batched", "columnwise"}``.
    """
    p = profile or detect()
    bpe = get_bytes_per_element()
    # Cheapest possible batched evaluation is a single pulse at a time.
    peak_batched = grid_elements * bpe * (1 + max(1, n_free))
    peak_column = grid_elements * bpe * 2
    fits = peak_batched <= p.memory_bytes
    gb = 1e9
    if fits:
        return (
            "batched",
            f"batched peak {peak_batched/gb:.1f} GB fits the "
            f"{p.memory_bytes/gb:.1f} GB budget",
        )
    return (
        "columnwise",
        f"batched peak {peak_batched/gb:.1f} GB exceeds the "
        f"{p.memory_bytes/gb:.1f} GB budget; columnwise peaks at "
        f"{peak_column/gb:.1f} GB over {n_free} passes",
    )


# ---------------------------------------------------------------------------
# XLA fast-math
# ---------------------------------------------------------------------------

#: The flag set enabled by :func:`enable_fast_math`.  "Fast-math" relaxes
#: strict IEEE floating-point rules for speed: the compiler may reorder
#: operations (reassociation: ``(a + b) + c`` computed as ``a + (b + c)``),
#: multiply by a reciprocal instead of dividing, use faster approximations of
#: division and elementary functions, and assume no NaN or Inf occurs.  On
#: finite values this changes results only by rounding-level amounts.  It
#: covers what v1's numba kernel already compiles with (``reassoc``, ``arcp``,
#: ``nsz``); without it the JAX port did the same arithmetic 1.39x slower per
#: element (``benchmarks/RESULTS_argon_step1.md``).
#:
#: The ``honor_*`` flags do nothing on their own -- they only refine what
#: ``enable_fast_math`` turns on -- so this is close to all-or-nothing.  The
#: master switch is where reassociation enters, and XLA offers no way to disable
#: reassociation while keeping the rest.
FAST_MATH_FLAGS = (
    "--xla_cpu_enable_fast_math=true",
    "--xla_cpu_fast_math_honor_nans=false",
    "--xla_cpu_fast_math_honor_infs=false",
    "--xla_cpu_fast_math_honor_division=false",
    "--xla_cpu_fast_math_honor_functions=false",
    "--xla_cpu_enable_fast_min_max=true",
)

#: Same, minus the two that relax IEEE special-value semantics, so NaN and Inf
#: behave as usual.  Gives up part of the speed-up; the conservative choice
#: when a new parameter regime has not been checked.
FAST_MATH_FLAGS_SAFE = (
    "--xla_cpu_enable_fast_math=true",
    "--xla_cpu_fast_math_honor_division=false",
    "--xla_cpu_fast_math_honor_functions=false",
    "--xla_cpu_enable_fast_min_max=true",
)


def enable_fast_math(safe: bool = False, force: bool = False) -> Optional[str]:
    """Add the fast-math flags to ``XLA_FLAGS``.  Returns the flags added.

    Fast-math speeds up the kernel; the rounding differences it introduces in
    the ionization probability are far below the 1e-3 relative accuracy the
    grid is sized for.

    Must run **before the XLA backend initialises**, which happens on the first
    computation.  Importing ``gasfir`` does this for you, so a later call
    finds the flags already in ``XLA_FLAGS`` and returns ``None``.  It warns
    only if the backend has started and the flags are not yet set.

    Args:
        safe: Use :data:`FAST_MATH_FLAGS_SAFE`, leaving NaN/Inf semantics alone.
        force: Add the flags even if a backend already exists (they will not
            take effect for already-compiled executables).

    Returns:
        The flag string appended, or ``None`` if nothing was done.
    """
    import warnings

    if _truthy(
        os.environ.get("GASFIR_NO_FAST_MATH")
        or os.environ.get("GASFIR_JAX_NO_FAST_MATH")
    ):
        return None

    existing = os.environ.get("XLA_FLAGS", "")
    if "xla_cpu_enable_fast_math" in existing:
        return None  # caller already chose; do not second-guess

    if not force and _backend_started():
        warnings.warn(
            "gasfir: XLA backend already initialised, so fast-math "
            "flags will not take effect.  Import gasfir before "
            "running any JAX computation, or set XLA_FLAGS yourself.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    flags = FAST_MATH_FLAGS_SAFE if safe else FAST_MATH_FLAGS
    added = " ".join(flags)
    os.environ["XLA_FLAGS"] = (existing + " " + added).strip()
    return added


def _truthy(value: Optional[str]) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _backend_started() -> bool:
    """Whether a JAX backend exists, i.e. ``XLA_FLAGS`` has already been read."""
    import sys

    if "jax" not in sys.modules:
        return False
    try:
        import jax

        return bool(jax.lib.xla_bridge.backends.cache_info().currsize)  # type: ignore[attr-defined]
    except Exception:
        return False  # cannot tell; proceed rather than silently skip


# ---------------------------------------------------------------------------
# XLA:CPU loop threshold (jax >= 0.12)
# ---------------------------------------------------------------------------

#: On a CPU, XLA runs a compiled loop (``lax.map``, ``lax.scan``, ``fori_loop``)
#: whose body moves fewer bytes per step than this option as one sequential
#: call, on one core.  jax 0.12 raised the default from 1024 to 1e9
#: (openxla/xla#50040), so every loop counts as small, including gasfir's
#: loops over pulses and MCMC walkers, whose bodies are large: TIPTOE scans,
#: batch fits and sampling ran about 5x slower on a CPU.  Setting it back to
#: 1024, the value jax 0.11 uses, restores the speed
#: (``benchmarks/RESULTS_jax_loop_threads.md``).
LOOP_THRESHOLD_OPTION = "xla_cpu_small_while_loop_byte_threshold"
LOOP_THRESHOLD_BYTES = 1024
_EXTRA_OPTIONS = "--xla_backend_extra_options="


def _jaxlib_version() -> Optional[Tuple[int, int]]:
    """``(major, minor)`` of the installed jaxlib, without importing it."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        major, minor = version("jaxlib").split(".")[:2]
        return int(major), int(minor)
    except (PackageNotFoundError, ValueError):
        return None


def keep_loops_parallel(force: bool = False) -> Optional[str]:
    """Set :data:`LOOP_THRESHOLD_OPTION` back to 1024 bytes under jax 0.12.

    Without it, jax 0.12 runs the body of every compiled loop on one CPU core.
    Does nothing on older jaxlib, which already uses 1024 (or lacks the option:
    XLA aborts on an option it does not know), or if ``XLA_FLAGS`` already
    names the option, so a value of your own wins.  Adds the option to an
    existing ``--xla_backend_extra_options`` entry rather than a second one,
    since XLA keeps only the last.

    Like :func:`enable_fast_math`, it must run before the XLA backend
    initialises; importing ``gasfir`` does this for you.

    Args:
        force: Add the option even if a backend already exists (it will not
            take effect for that backend).

    Returns:
        The ``key=value`` option added, or ``None`` if nothing was done.
    """
    import warnings

    existing = os.environ.get("XLA_FLAGS", "")
    if LOOP_THRESHOLD_OPTION in existing:
        return None
    jaxlib = _jaxlib_version()
    if jaxlib is None or jaxlib < (0, 12):
        return None
    if not force and _backend_started():
        warnings.warn(
            "gasfir: XLA backend already initialised, so compiled loops may "
            "run on one CPU core under jax 0.12.  Import gasfir before "
            "running any JAX computation.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    option = f"{LOOP_THRESHOLD_OPTION}={LOOP_THRESHOLD_BYTES}"
    tokens = existing.split()
    for i in reversed(range(len(tokens))):  # XLA reads the last entry
        if tokens[i].startswith(_EXTRA_OPTIONS):
            value = tokens[i][len(_EXTRA_OPTIONS) :].strip(",")
            tokens[i] = _EXTRA_OPTIONS + (f"{value},{option}" if value else option)
            break
    else:
        tokens.append(_EXTRA_OPTIONS + option)
    os.environ["XLA_FLAGS"] = " ".join(tokens)
    return option
