"""Speed-first compiler switches shared by every pipeline stage.

The competition runner sets ARCBENCH_OUTPUT_DIR/ARCBENCH_TASK_DIR, so uploaded
agents default to FAST_MODE. Local runs and unit tests keep the quality path
unless FAST_MODE=1 or --fast is passed. Every limit is configurable so a slow
task can be tightened without another code change.
"""

import os
from pathlib import Path

# The runner mounts the requirement copy and the workspace at fixed paths whatever
# variables it injects. 2026-11-25 runs passed paths as arguments only, so the
# compiler silently fell back to the slow staged pipeline inside the container.
RUNNER_PATHS = ("/tmp/arcbench", "/workspace/template")


def _flag(value: str | None) -> bool | None:
    if value is None or not value.strip():
        return None
    return value.strip().lower() not in {"0", "false", "no", "off", "quality"}


def fast_mode() -> bool:
    """Return True when the compiler should trade verification depth for speed."""
    configured = _flag(os.getenv("FAST_MODE"))
    if configured is not None:
        return configured
    # The ARC-Bench runner always injects these paths. Local invocations do not.
    if any(os.getenv(name, "").strip() for name in ("ARCBENCH_OUTPUT_DIR", "ARCBENCH_TASK_DIR",
            "ARCBENCH_PROJECT_DIR", "ARCBENCH_RUNNER")):
        return True
    return any(Path(path).exists() for path in RUNNER_PATHS)


def _positive(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(1, value)


def clamp_turns(default: int) -> int:
    """Limit edit rounds in fast mode; keep the caller's budget otherwise."""
    return min(default, _positive("FAST_MAX_TURNS", 3)) if fast_mode() else default


def clamp_attempts(default: int) -> int:
    """Limit design-proposal attempts in fast mode."""
    return min(default, _positive("FAST_MAX_ATTEMPTS", 3)) if fast_mode() else default


def clamp_tests(default: int) -> int:
    """Limit generated E2E cases per requirement in fast mode."""
    return min(default, _positive("FAST_MAX_TESTS", 1)) if fast_mode() else default


def ultra_fast_mode(leaf_count: int | None = None) -> bool:
    """One-shot compilation in every fast/competition run.

    The staged pipeline is reachable only through an explicit --quality
    (FAST_MODE=0) or ULTRA_FAST=0. It used to run whenever a pack exceeded 100
    leaves, which silently sent a large task down a slower, costlier path that
    the platform's browser tests never exercised.
    """
    configured = _flag(os.getenv("ULTRA_FAST"))
    if configured is not None:
        return configured
    return fast_mode()


def skip_independent_acceptance() -> bool:
    """The independent acceptance authoring loop is the largest model cost."""
    return fast_mode()


def skip_generated_tests() -> bool:
    """Fast mode implements code directly instead of authoring tests first."""
    return fast_mode()


def parallel_workers() -> int:
    """Bounded concurrency for independent model calls."""
    return _positive("FAST_PARALLEL_WORKERS", 4)


def model_timeout_seconds() -> int:
    """Do not let one stalled model call hold a stage for ten minutes.

    An explicit FAST_MODEL_TIMEOUT_SECONDS wins in every mode: the ultra-fast
    compiler sets it once to match the competition runner, and raises it just
    for the refine pass, so local runs must observe the same limits.
    """
    if os.getenv("FAST_MODEL_TIMEOUT_SECONDS", "").strip():
        return _positive("FAST_MODEL_TIMEOUT_SECONDS", 120)
    return 120 if fast_mode() else 600
