# 🎤 Voice Cloning & AI Cover Studio

A fully local voice cloning and AI cover generation pipeline with a Gradio UI.

- **Voice Training** — analyze a voice (F0, formants, MFCC timbre, dynamics),
  visualize it (waveform + mel-spectrogram) and persist a reusable voice profile.
- **Vocal Separation** — split a song into vocals + instrumental with
  [Demucs v4](https://github.com/facebookresearch/demucs) (htdemucs), with a
  librosa HPSS fallback.
- **AI Cover** — convert separated vocals toward a trained voice and mix/master
  the result (reverb, bus compression, −14 LUFS, −1 dBTP, WAV + 320 kbps MP3).

## Architecture

```
app.py                 # Gradio UI + pipeline orchestration
config.py              # paths, audio constants, device detection
modules/
  utils.py             # I/O, validation, key/tempo estimation
  voice_analyzer.py    # feature extraction + voice-profile training
  vocal_separator.py   # Demucs v4 (+ HPSS fallback)
  cover_engine.py      # WORLD-based voice conversion (+ librosa fallback)
  dsp_mixer.py         # mixing, mastering, LUFS/true-peak, MP3 export
```

The voice-conversion backend is a DSP engine built on WORLD (`pyworld`). It is
intentionally hidden behind `CoverEngine.convert_voice`, so a neural RVC backend
can be dropped in without touching the UI. A GPU is used automatically when
available (`torch.cuda`); everything also runs on CPU.

## Setup

```bash
pip install -r requirements.txt   # ffmpeg must be installed and on PATH
python app.py                     # serves http://localhost:7860
```

## Notes

- `pyworld` imports `pkg_resources`, so `setuptools<81` is pinned.
- Gradio 4.x imports `HfFolder`, removed in `huggingface_hub` 1.x, so
  `huggingface_hub<0.26` is pinned.
- First Demucs run downloads the `htdemucs` weights (~80 MB).
