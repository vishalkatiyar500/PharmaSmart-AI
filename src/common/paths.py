"""Project path helpers shared by all PharmaSmart AI phases."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (  # noqa: E402
    RAW_DIR, PROCESSED_DIR, MODEL_DATA_DIR, MODELS_DIR, REPORTS_DIR,
    FIGURES_DIR, PHASE_SUMMARIES_DIR, AUDIT_DIR, APP_DIR, LOGS_DIR,
)


def ensure_project_directories() -> None:
    """Create all standard output directories if they do not exist."""
    for folder in (
        RAW_DIR, PROCESSED_DIR, MODEL_DATA_DIR, MODELS_DIR, REPORTS_DIR,
        FIGURES_DIR, PHASE_SUMMARIES_DIR, AUDIT_DIR, APP_DIR, LOGS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def require_file(path: Path, description: str = "Required file") -> Path:
    """Return an existing file path or raise an actionable error."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path
