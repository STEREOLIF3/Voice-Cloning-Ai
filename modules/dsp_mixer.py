"""Professional DSP mixing & mastering for the final cover.

Handles level matching, reverb, bus compression, loudness normalisation to a
target LUFS, a true-peak ceiling, and MP3 export.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]


def _noop_progress(_fraction: float, _desc: str) -> None:
    pass


class DSPMixer:
    def __init__(self, sample_rate: int = 44_100) -> None:
        self.sample_rate = sample_rate
        self._meter = pyln.Meter(sample_rate)

    def mix_cover(
        self,
        vocals_path: str,
        instrumental_path: str,
        output_path: str,
        original_vocals_path: str | None = None,
        reverb_amount: float = 0.3,
        target_lufs: float = -14.0,
        true_peak_ceiling_db: float = -1.0,
        progress_callback: ProgressCallback | None = None,
    ) -> str:
        """Mix converted vocals over the instrumental and master. Returns path."""
        progress = progress_callback or _noop_progress

        progress(0.1, "Lade Stems...")
        vocals = self._load_mono(vocals_path)
        instrumental = self._load_stereo(instrumental_path)
        length = instrumental.shape[1]
        vocals = self._fit_length(vocals, length)

        progress(0.3, "Reverb auf Vocals...")
        wet = self._apply_reverb(vocals, float(np.clip(reverb_amount, 0.0, 1.0)))

        progress(0.5, "Level-Matching & Bus...")
        vocals_stereo = self._level_match(np.stack([wet, wet]), instrumental)
        mix = instrumental + vocals_stereo

        progress(0.7, "Bus-Kompression...")
        mix = self._soft_compress(mix)

        progress(0.85, f"Loudness auf {target_lufs} LUFS...")
        mix = self._normalize_loudness(mix, target_lufs)
        mix = self._limit_true_peak(mix, true_peak_ceiling_db)

        progress(0.95, "Exportiere WAV (24-bit)...")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), mix.T, self.sample_rate, subtype="PCM_24")
        progress(1.0, "Mix fertig.")
        return str(out)

    def export_mp3(self, wav_path: str, bitrate: int = 320) -> str:
        """Export a WAV to MP3 via pydub/ffmpeg. Returns the MP3 path."""
        from pydub import AudioSegment

        mp3_path = str(Path(wav_path).with_suffix(".mp3"))
        AudioSegment.from_wav(wav_path).export(
            mp3_path, format="mp3", bitrate=f"{bitrate}k"
        )
        return mp3_path

    # ------------------------------------------------------------- helpers
    def _load_mono(self, path: str) -> np.ndarray:
        audio, _sr = librosa.load(path, sr=self.sample_rate, mono=True)
        return audio

    def _load_stereo(self, path: str) -> np.ndarray:
        audio, _sr = librosa.load(path, sr=self.sample_rate, mono=False)
        if audio.ndim == 1:
            audio = np.stack([audio, audio])
        return audio

    @staticmethod
    def _fit_length(audio: np.ndarray, length: int) -> np.ndarray:
        if audio.shape[-1] >= length:
            return audio[..., :length]
        pad = length - audio.shape[-1]
        return np.pad(audio, [(0, 0)] * (audio.ndim - 1) + [(0, pad)])

    def _apply_reverb(self, audio: np.ndarray, amount: float) -> np.ndarray:
        if amount <= 0:
            return audio
        # Exponentially decaying impulse response (~0.4 s room).
        ir_len = int(0.4 * self.sample_rate)
        decay = np.exp(-np.linspace(0, 6, ir_len))
        impulse = decay * np.random.randn(ir_len) * 0.1
        impulse[0] = 1.0
        wet = signal.fftconvolve(audio, impulse, mode="full")[: len(audio)]
        wet = wet / (np.max(np.abs(wet)) + 1e-8) * (np.max(np.abs(audio)) + 1e-8)
        return (1 - amount) * audio + amount * wet

    def _level_match(self, vocals: np.ndarray, instrumental: np.ndarray) -> np.ndarray:
        """Scale vocals so they sit ~3 dB above the instrumental RMS."""
        v_rms = np.sqrt(np.mean(vocals**2)) + 1e-8
        i_rms = np.sqrt(np.mean(instrumental**2)) + 1e-8
        gain = (i_rms / v_rms) * (10 ** (3.0 / 20.0))
        return vocals * gain

    @staticmethod
    def _soft_compress(audio: np.ndarray, threshold: float = 0.5, ratio: float = 3.0) -> np.ndarray:
        sign = np.sign(audio)
        mag = np.abs(audio)
        over = mag > threshold
        mag[over] = threshold + (mag[over] - threshold) / ratio
        return sign * mag

    def _normalize_loudness(self, audio: np.ndarray, target_lufs: float) -> np.ndarray:
        loudness = self._meter.integrated_loudness(audio.T)
        if not np.isfinite(loudness):
            return audio
        return pyln.normalize.loudness(audio.T, loudness, target_lufs).T

    def _limit_true_peak(self, audio: np.ndarray, ceiling_db: float) -> np.ndarray:
        """Hard-limit oversampled true peaks below the ceiling."""
        ceiling = 10 ** (ceiling_db / 20.0)
        oversampled = librosa.resample(
            audio, orig_sr=self.sample_rate, target_sr=self.sample_rate * 4, axis=-1
        )
        peak = float(np.max(np.abs(oversampled))) if oversampled.size else 0.0
        if peak > ceiling:
            audio = audio * (ceiling / peak)
        return audio
