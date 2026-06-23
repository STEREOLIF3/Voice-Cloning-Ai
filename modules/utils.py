"""Shared utility helpers for I/O, validation and light-weight audio analysis."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from config import PITCH_CLASSES, SAMPLE_RATE

logger = logging.getLogger(__name__)

# Container/extension allow-list for uploaded audio.
SUPPORTED_EXTENSIONS = frozenset(
    {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".aiff", ".aif", ".wma"}
)


def ensure_directories(directories: list[Path] | tuple[Path, ...]) -> None:
    """Create each directory (and parents) if it does not yet exist."""
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as ``M:SS`` (or ``H:MM:SS`` when >= 1h)."""
    seconds = int(round(max(0.0, seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def validate_audio_file(path: str, min_duration: float = 0.0) -> tuple[bool, str]:
    """Validate that ``path`` is a readable audio file of sufficient length.

    Returns ``(is_valid, message)``. ``message`` is empty on success.
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        return False, "Datei wurde nicht gefunden."
    if audio_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False, f"Nicht unterstütztes Format: {audio_path.suffix}"
    try:
        duration = librosa.get_duration(path=str(audio_path))
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        return False, f"Audio konnte nicht gelesen werden: {exc}"
    if duration < min_duration:
        return (
            False,
            f"Audio ist zu kurz ({format_duration(duration)}). "
            f"Mindestens {format_duration(min_duration)} benötigt.",
        )
    return True, ""


def convert_to_wav(
    path: str, sample_rate: int = SAMPLE_RATE, output_dir: str | Path | None = None
) -> str:
    """Convert any supported audio file to a mono/stereo-preserving WAV.

    Uses ``ffmpeg`` when available (robust for exotic containers) and falls back
    to a librosa/soundfile round-trip otherwise. Returns the WAV path.
    """
    src = Path(path)
    out_dir = Path(output_dir) if output_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{src.stem}_{sample_rate}.wav"

    if _ffmpeg_available():
        cmd = [
            "ffmpeg", "-y", "-i", str(src),
            "-ar", str(sample_rate), "-ac", "1",
            "-c:a", "pcm_s16le", str(dst),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and dst.exists():
            return str(dst)
        logger.warning("ffmpeg conversion failed, falling back to librosa: %s", result.stderr)

    audio, _ = librosa.load(str(src), sr=sample_rate, mono=True)
    sf.write(str(dst), audio, sample_rate)
    return str(dst)


def get_available_models(models_dir: str | Path) -> list[str]:
    """List trained voice models (directories containing ``voice_model.pth``)."""
    base = Path(models_dir)
    if not base.is_dir():
        return []
    return sorted(
        d.name for d in base.iterdir() if d.is_dir() and (d / "voice_model.pth").exists()
    )


def estimate_tempo(y: np.ndarray, sr: int) -> float:
    """Return a single scalar BPM estimate, robust to librosa array returns."""
    tempo = librosa.beat.beat_track(y=y, sr=sr)[0]
    tempo = np.atleast_1d(tempo)
    if tempo.size == 0 or not np.isfinite(tempo[0]) or tempo[0] <= 0:
        return 120.0
    return float(tempo[0])


def estimate_key(y: np.ndarray, sr: int) -> str:
    """Estimate the musical key (pitch class) using a chroma profile."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    return PITCH_CLASSES[int(np.argmax(chroma.mean(axis=1)))]


def _ffmpeg_available() -> bool:
    from shutil import which

    return which("ffmpeg") is not None
