"""Vocal / instrumental separation.

Primary backend is Demucs v4 (``htdemucs``). When Demucs (or its weights) are
unavailable, a librosa HPSS + soft-mask fallback keeps the pipeline functional.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]


def _noop_progress(_fraction: float, _desc: str) -> None:
    pass


class VocalSeparator:
    def __init__(self, device: str = "cpu", sample_rate: int = 44_100) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self._model = None  # lazily loaded Demucs model

    def separate(
        self,
        audio_path: str,
        output_dir: str,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[str, str]:
        """Split ``audio_path`` into vocals + instrumental WAVs.

        Returns ``(vocals_path, instrumental_path)``.
        """
        progress = progress_callback or _noop_progress
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(audio_path).stem

        vocals_path = out_dir / f"{stem}_vocals.wav"
        instrumental_path = out_dir / f"{stem}_instrumental.wav"

        try:
            progress(0.1, "Lade Demucs v4 Modell...")
            vocals, instrumental = self._separate_demucs(audio_path, progress)
        except Exception as exc:  # noqa: BLE001 - graceful degradation
            logger.warning("Demucs unavailable (%s); using HPSS fallback.", exc)
            progress(0.3, "Demucs nicht verfügbar - nutze HPSS-Fallback...")
            vocals, instrumental = self._separate_fallback(audio_path)

        progress(0.95, "Schreibe Stems...")
        sf.write(str(vocals_path), vocals.T, self.sample_rate)
        sf.write(str(instrumental_path), instrumental.T, self.sample_rate)
        progress(1.0, "Separation fertig.")
        return str(vocals_path), str(instrumental_path)

    # --------------------------------------------------------------- Demucs
    def _separate_demucs(
        self, audio_path: str, progress: ProgressCallback
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from demucs.apply import apply_model
        from demucs.audio import convert_audio
        from demucs.pretrained import get_model

        if self._model is None:
            self._model = get_model("htdemucs")
            self._model.to(self.device)
            self._model.eval()

        wav, sr = sf.read(audio_path, always_2d=True)
        wav_t = torch.tensor(wav.T, dtype=torch.float32)
        wav_t = convert_audio(wav_t, sr, self._model.samplerate, self._model.audio_channels)

        progress(0.4, "Trenne Stems (Demucs)...")
        ref = wav_t.mean(0)
        wav_t = (wav_t - ref.mean()) / (ref.std() + 1e-8)
        with torch.no_grad():
            sources = apply_model(
                self._model, wav_t[None], device=self.device, progress=False
            )[0]
        sources = sources * ref.std() + ref.mean()

        sources_by_name = dict(zip(self._model.sources, sources))
        vocals = sources_by_name["vocals"].cpu().numpy()
        instrumental = sum(
            v for k, v in sources_by_name.items() if k != "vocals"
        ).cpu().numpy()

        vocals = self._to_target_sr(vocals, self._model.samplerate)
        instrumental = self._to_target_sr(instrumental, self._model.samplerate)
        return vocals, instrumental

    # ------------------------------------------------------------- Fallback
    def _separate_fallback(self, audio_path: str) -> tuple[np.ndarray, np.ndarray]:
        """Center-channel + harmonic extraction approximation of vocals."""
        y, _sr = librosa.load(audio_path, sr=self.sample_rate, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y])

        # Mid/side: vocals usually sit in the mid (center) channel.
        mid = (y[0] + y[1]) / 2
        side = (y[0] - y[1]) / 2

        harmonic, _percussive = librosa.effects.hpss(mid)
        vocals_mono = harmonic
        instrumental_mid = mid - vocals_mono

        vocals = np.stack([vocals_mono, vocals_mono])
        instrumental = np.stack([instrumental_mid + side, instrumental_mid - side])
        return vocals, instrumental

    def _to_target_sr(self, audio: np.ndarray, sr: int) -> np.ndarray:
        if sr == self.sample_rate:
            return audio
        return librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
