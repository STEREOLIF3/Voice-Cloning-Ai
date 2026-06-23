"""Voice analysis and lightweight voice-profile "training".

The analyzer extracts an interpretable acoustic fingerprint of a voice (F0,
formants, MFCC timbre, dynamics) and persists it as a voice *profile* that the
:class:`~modules.cover_engine.CoverEngine` can later use to steer a conversion.

This is intentionally backend-agnostic: the saved ``voice_model.pth`` is a torch
checkpoint of the extracted features, so a neural RVC trainer can be dropped in
behind the same interface without changing the UI.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import torch

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]


def _noop_progress(_fraction: float, _desc: str) -> None:
    pass


class VoiceAnalyzer:
    def __init__(self, device: str = "cpu", sample_rate: int = 44_100) -> None:
        self.device = device
        self.sample_rate = sample_rate

    # ------------------------------------------------------------------ F0
    def extract_f0(
        self, audio: np.ndarray, fmin: float = 65.0, fmax: float = 1000.0
    ) -> np.ndarray:
        """Estimate the fundamental frequency contour (Hz), 0 where unvoiced.

        Uses librosa's probabilistic YIN (pyin). RMVPE can be substituted here
        when its checkpoint is available; the return contract stays identical.
        """
        f0, _voiced_flag, _voiced_prob = librosa.pyin(
            audio, fmin=fmin, fmax=fmax, sr=self.sample_rate
        )
        return np.nan_to_num(f0, nan=0.0)

    # ------------------------------------------------------------- Formants
    def extract_formants(self, audio: np.ndarray) -> dict[str, float]:
        """Estimate the first three formants (F1-F3) via LPC root analysis."""
        # Pre-emphasis flattens the spectral tilt for cleaner LPC peaks.
        emphasized = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])
        order = 2 + self.sample_rate // 1000
        try:
            lpc = librosa.lpc(emphasized, order=order)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LPC formant estimation failed: %s", exc)
            return {"F1": 0.0, "F2": 0.0, "F3": 0.0}

        roots = [r for r in np.roots(lpc) if np.imag(r) >= 0]
        angles = np.arctan2(np.imag(roots), np.real(roots))
        freqs = sorted(angles * (self.sample_rate / (2 * np.pi)))
        formants = [f for f in freqs if 90.0 < f < 4000.0][:3]
        formants += [0.0] * (3 - len(formants))
        return {"F1": float(formants[0]), "F2": float(formants[1]), "F3": float(formants[2])}

    # ----------------------------------------------------------------- MFCC
    def extract_mfcc(self, audio: np.ndarray, n_mfcc: int = 40) -> np.ndarray:
        """Return the per-coefficient mean MFCC vector (timbre fingerprint)."""
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=n_mfcc)
        return mfcc.mean(axis=1)

    # ------------------------------------------------------------- Dynamics
    def extract_dynamics(self, audio: np.ndarray) -> dict[str, float]:
        """Compute RMS-based loudness statistics and dynamic range."""
        rms = librosa.feature.rms(y=audio)[0]
        rms_nonzero = rms[rms > 0]
        if rms_nonzero.size == 0:
            return {"rms_mean": 0.0, "rms_std": 0.0, "dynamic_range_db": 0.0}
        rms_db = 20.0 * np.log10(rms_nonzero)
        return {
            "rms_mean": float(rms.mean()),
            "rms_std": float(rms.std()),
            "dynamic_range_db": float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5)),
        }

    # -------------------------------------------------------------- Plots
    def plot_waveform(self, audio: np.ndarray, sr: int):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 2.5))
        times = np.arange(len(audio)) / sr
        ax.plot(times, audio, linewidth=0.5, color="#7c3aed")
        ax.set_title("Wellenform")
        ax.set_xlabel("Zeit (s)")
        ax.set_ylabel("Amplitude")
        ax.margins(x=0)
        fig.tight_layout()
        return fig

    def plot_mel_spectrogram(self, audio: np.ndarray, sr: int):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        fig, ax = plt.subplots(figsize=(8, 2.5))
        img = librosa.display.specshow(
            mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap="magma"
        )
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set_title("Mel-Spektrogramm")
        fig.tight_layout()
        return fig

    # -------------------------------------------------------------- Train
    def train_voice_model(
        self,
        audio: np.ndarray,
        model_name: str,
        model_dir: str,
        f0_data: np.ndarray,
        formants: dict[str, float],
        mfcc_data: np.ndarray,
        dynamics: dict[str, float],
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[str, str]:
        """Persist the extracted voice profile as a torch checkpoint + index.

        Returns ``(model_path, index_path)``.
        """
        progress = progress_callback or _noop_progress
        model_path = Path(model_dir) / "voice_model.pth"
        index_path = Path(model_dir) / "voice_model.index"

        progress(0.2, "Aggregiere Stimm-Features...")
        f0_voiced = f0_data[f0_data > 0]
        f0_median = float(np.median(f0_voiced)) if f0_voiced.size else 0.0

        # A compact, searchable timbre index: sliding-window MFCC frames.
        progress(0.5, "Erzeuge Timbre-Index...")
        mfcc_frames = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=40).T

        progress(0.8, "Speichere Modell...")
        checkpoint = {
            "format": "voice-profile-v1",
            "model_name": model_name,
            "sample_rate": self.sample_rate,
            "f0_median": f0_median,
            "f0_min": float(f0_voiced.min()) if f0_voiced.size else 0.0,
            "f0_max": float(f0_voiced.max()) if f0_voiced.size else 0.0,
            "formants": formants,
            "mfcc_mean": torch.tensor(mfcc_data, dtype=torch.float32),
            "dynamics": dynamics,
        }
        torch.save(checkpoint, model_path)
        np.save(index_path.with_suffix(".index.npy"), mfcc_frames.astype(np.float32))
        # Keep a stable ``.index`` path for the UI / cover engine.
        index_path.write_bytes((index_path.with_suffix(".index.npy")).read_bytes())

        progress(1.0, "Modell gespeichert.")
        return str(model_path), str(index_path)
