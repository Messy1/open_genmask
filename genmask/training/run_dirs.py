"""Run directory helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


def make_timestamped_run_dir(base_dir: str, prefix: str = "run") -> str:
    """Create a timestamped run directory under base_dir."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(base_dir) / f"{prefix}_{timestamp}"
    suffix = 1
    while run_dir.exists():
        run_dir = Path(base_dir) / f"{prefix}_{timestamp}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return str(run_dir)

