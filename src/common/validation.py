"""Reusable validation helpers for PharmaSmart AI."""
from pathlib import Path
from typing import Iterable


def validate_split_ratios(ratios: dict[str, float]) -> None:
    required = {"train", "validation", "test"}
    if set(ratios) != required:
        raise ValueError(f"Split keys must be exactly {sorted(required)}; received {sorted(ratios)}")
    if any(value <= 0 or value >= 1 for value in ratios.values()):
        raise ValueError("Every split ratio must be greater than 0 and less than 1.")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0; received {sum(ratios.values()):.6f}.")


def validate_required_files(folder: Path, filenames: Iterable[str]) -> tuple[list[str], list[str]]:
    present, missing = [], []
    for filename in filenames:
        (present if (folder / filename).is_file() else missing).append(filename)
    return present, missing
