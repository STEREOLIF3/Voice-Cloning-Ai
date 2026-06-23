"""Voice conversion engine.

The default backend is a DSP voice converter built on WORLD (``pyworld``): it
decomposes the source vocals into F0, spectral envelope and aperiodicity, then
re-synthesises them with the target speaker's pitch register and formant
characteristics taken from the trained voice profile. A librosa pitch-shift
fallback is used when WORLD is unavailable.

The public interface (``convert_voice`` / ``apply_anti_artifact``) matches what
a neural RVC backend would expose, so swapping in RVC requires no UI changes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]


def _noop_progress(_fraction: float, _desc: str) -> None:
    pass


class CoverEngine:
    def __init__(self, device: str = "cpu", sample_rate: int = 44_100) -> None:
        self.device = device
        self.sample_rate = sample_rate

    def convert_voice(
        self,
        vocals_path: str,
        model_path: str,
        index_path: str | None = None,
        pitch_shift: int = 0,
        progress_callback: ProgressCallback | None = None,
    ) -> str:
        """Convert ``vocals_path`` toward the target voice. Returns output path."""
        progress = progress_callback or _noop_progress

        progress(0.05, "Lade Stimmprofil...")
        profile = torch.load(model_path, map_location="cpu", weights_only=False)
        target_f0_median = float(profile.get("f0_median", 0.0))
        target_formants = profile.get("formants", {})

        progress(0.2, "Lade Vocals...")
        audio, _sr = librosa.load(vocals_path, sr=self.sample_rate, mono=True)

        try:
            progress(0.35, "Voice Conversion (WORLD)...")
            converted = self._convert_world(
                audio, target_f0_median, target_formants, pitch_shift, progress
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("WORLD conversion failed (%s); using librosa fallback.", exc)
            progress(0.5, "WORLD nicht verfügbar - Fallback Pitch-Shift...")
            converted = self._convert_fallback(audio, target_f0_median, pitch_shift)

        out_path = str(Path(vocals_path).with_name(Path(vocals_path).stem + "_converted.wav"))
        sf.write(out_path, converted, self.sample_rate)
        progress(1.0, "Voice Conversion fertig.")
        return out_path

    # ----------------------------------------------------------- WORLD path
    def _convert_world(
        self,
        audio: np.ndarray,
        target_f0_median: float,
        target_formants: dict[str, float],
        pitch_shift: int,
        progress: ProgressCallback,
    ) -> np.ndarray:
        import pyworld as pw

        audio64 = audio.astype(np.float64)
        f0, time_axis = pw.harvest(audio64, self.sample_rate)
        sp = pw.cheaptrick(audio64, f0, time_axis, self.sample_rate)
        ap = pw.d4c(audio64, f0, time_axis, self.sample_rate)

        progress(0.55, "Passe Tonhöhe & Register an...")
        f0_shifted = f0 * (2.0 ** (pitch_shift / 12.0))
        f0_shifted = self._retarget_f0(f0_shifted, target_f0_median)

        progress(0.7, "Morphe Formanten/Timbre...")
        sp_warped = self._warp_spectral_envelope(sp, target_formants)

        progress(0.85, "Resynthese...")
        out = pw.synthesize(f0_shifted, sp_warped, ap, self.sample_rate)
        return self._normalize(out.astype(np.float32))

    def _retarget_f0(self, f0: np.ndarray, target_median: float) -> np.ndarray:
        if target_median <= 0:
            return f0
        voiced = f0[f0 > 0]
        if voiced.size == 0:
            return f0
        ratio = target_median / float(np.median(voiced))
        # Limit correction to +-1 octave to avoid chipmunk/monster artifacts.
        ratio = float(np.clip(ratio, 0.5, 2.0))
        shifted = f0.copy()
        shifted[f0 > 0] = f0[f0 > 0] * ratio
        return shifted

    def _warp_spectral_envelope(
        self, sp: np.ndarray, target_formants: dict[str, float]
    ) -> np.ndarray:
        """Frequency-warp the spectral envelope toward the target formants."""
        f1 = float(target_formants.get("F1", 0.0)) if target_formants else 0.0
        if f1 <= 0:
            return sp
        # Reference neutral F1 ~ 500 Hz; gently warp the frequency axis.
        warp = float(np.clip(500.0 / f1, 0.8, 1.25))
        n_bins = sp.shape[1]
        src_axis = np.linspace(0, 1, n_bins)
        warped_axis = np.clip(src_axis ** warp, 0, 1)
        warped = np.empty_like(sp)
        for i in range(sp.shape[0]):
            warped[i] = np.interp(src_axis, warped_axis, sp[i])
        return warped

    # -------------------------------------------------------- Fallback path
    def _convert_fallback(
        self, audio: np.ndarray, target_f0_median: float, pitch_shift: int
    ) -> np.ndarray:
        steps = float(pitch_shift)
        if target_f0_median > 0:
            f0 = self._convert_fallback_f0(audio)
            if f0 > 0:
                steps += float(np.clip(12.0 * np.log2(target_f0_median / f0), -12, 12))
        shifted = librosa.effects.pitch_shift(
            audio, sr=self.sample_rate, n_steps=steps
        )
        return self._normalize(shifted)

    def _convert_fallback_f0(self, audio: np.ndarray) -> float:
        f0, _vf, _vp = librosa.pyin(audio, fmin=65, fmax=1000, sr=self.sample_rate)
        voiced = f0[~np.isnan(f0)]
        return float(np.median(voiced)) if voiced.size else 0.0

    # ------------------------------------------------------- Anti-artifact
    def apply_anti_artifact(
        self,
        vocals_path: str,
        filter_strength: float = 0.5,
        progress_callback: ProgressCallback | None = None,
    ) -> str:
        """Reduce metallic/robotic conversion artifacts via spectral smoothing."""
        progress = progress_callback or _noop_progress
        progress(0.2, "Lade konvertierte Vocals...")
        audio, _sr = librosa.load(vocals_path, sr=self.sample_rate, mono=True)

        strength = float(np.clip(filter_strength, 0.0, 1.0))
        if strength <= 0:
            return vocals_path

        progress(0.5, "Spektrales Glätten (Anti-Artifact)...")
        stft = librosa.stft(audio)
        mag, phase = np.abs(stft), np.angle(stft)
        # Median-smooth the magnitude across frequency to tame metallic ringing.
        kernel = max(1, int(round(strength * 5)) | 1)  # odd kernel size
        smoothed = self._median_smooth(mag, kernel)
        mag_out = (1 - strength) * mag + strength * smoothed
        out = librosa.istft(mag_out * np.exp(1j * phase), length=len(audio))

        progress(0.9, "Schreibe geglättete Vocals...")
        out_path = str(Path(vocals_path).with_name(Path(vocals_path).stem + "_clean.wav"))
        sf.write(out_path, self._normalize(out), self.sample_rate)
        progress(1.0, "Anti-Artifact fertig.")
        return out_path

    @staticmethod
    def _median_smooth(mag: np.ndarray, kernel: int) -> np.ndarray:
        from scipy.ndimage import median_filter

        return median_filter(mag, size=(kernel, 1))

    @staticmethod
    def _normalize(audio: np.ndarray, peak: float = 0.97) -> np.ndarray:
        max_abs = float(np.max(np.abs(audio))) if audio.size else 0.0
        if max_abs > 0:
            audio = audio / max_abs * peak
        return audio.astype(np.float32)
