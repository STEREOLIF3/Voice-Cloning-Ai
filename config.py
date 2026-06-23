"""Central configuration for the Voice Cloning & AI Cover Studio.

Keeping paths and audio constants in one place avoids the magic numbers and
duplicated literals that were previously scattered across ``app.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"
TEMP_DIR = BASE_DIR / "temp"

# Audio / mastering targets
SAMPLE_RATE = 44_100
BIT_DEPTH = 24
TARGET_LUFS = -14.0
TRUE_PEAK_CEILING_DB = -1.0

# Minimum amount of clean speech required to train a usable voice profile.
MIN_TRAINING_DURATION_S = 10.0

# Pitch class names used for key estimation.
PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def get_device() -> str:
    """Return ``"cuda"`` when a GPU is available, otherwise ``"cpu"``.

    Imported lazily so that configuration can be read without importing torch.
    """
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # torch missing or broken -> safe default
        return "cpu"


@dataclass(frozen=True)
class AppConfig:
    """Immutable bundle of runtime settings passed to the engine modules."""

    base_dir: Path = BASE_DIR
    models_dir: Path = MODELS_DIR
    output_dir: Path = OUTPUT_DIR
    temp_dir: Path = TEMP_DIR
    sample_rate: int = SAMPLE_RATE
    bit_depth: int = BIT_DEPTH
    target_lufs: float = TARGET_LUFS
    true_peak_ceiling_db: float = TRUE_PEAK_CEILING_DB
    device: str = field(default_factory=get_device)

    @property
    def managed_dirs(self) -> tuple[Path, ...]:
        return (self.models_dir, self.output_dir, self.temp_dir)
