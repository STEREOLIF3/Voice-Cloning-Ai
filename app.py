#!/usr/bin/env python3
"""Voice Cloning & AI Cover Studio.

A fully local voice cloning and AI cover generation pipeline with a Gradio UI:
voice analysis & profile training, Demucs vocal separation, voice conversion and
professional DSP mixing/mastering.

Run: ``python app.py``
"""

from __future__ import annotations

import json
import logging
import warnings

import gradio as gr
import librosa
import numpy as np
import torch

from config import (
    BIT_DEPTH,
    MIN_TRAINING_DURATION_S,
    MODELS_DIR,
    OUTPUT_DIR,
    SAMPLE_RATE,
    TARGET_LUFS,
    TRUE_PEAK_CEILING_DB,
    get_device,
)
from modules.cover_engine import CoverEngine
from modules.dsp_mixer import DSPMixer
from modules.vocal_separator import VocalSeparator
from modules.voice_analyzer import VoiceAnalyzer
from modules.utils import (
    convert_to_wav,
    ensure_directories,
    estimate_key,
    estimate_tempo,
    format_duration,
    get_available_models,
    validate_audio_file,
)

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

DEVICE = get_device()

ensure_directories([MODELS_DIR, OUTPUT_DIR])

voice_analyzer = VoiceAnalyzer(device=DEVICE, sample_rate=SAMPLE_RATE)
vocal_separator = VocalSeparator(device=DEVICE, sample_rate=SAMPLE_RATE)
cover_engine = CoverEngine(device=DEVICE, sample_rate=SAMPLE_RATE)
dsp_mixer = DSPMixer(sample_rate=SAMPLE_RATE)


def analyze_voice(audio_path, model_name, progress=gr.Progress()):
    """Full voice analysis and model-training pipeline."""
    if audio_path is None:
        return None, None, "❌ Bitte lade eine Audiodatei hoch.", None, None
    if not model_name or not model_name.strip():
        return None, None, "❌ Bitte gib einen Modellnamen ein.", None, None

    model_name = model_name.strip().replace(" ", "_")
    try:
        progress(0.05, desc="Validiere Audiodatei...")
        is_valid, msg = validate_audio_file(
            str(audio_path), min_duration=MIN_TRAINING_DURATION_S
        )
        if not is_valid:
            return None, None, f"❌ {msg}", None, None

        progress(0.1, desc="Konvertiere zu WAV...")
        wav_path = convert_to_wav(str(audio_path), SAMPLE_RATE)

        progress(0.15, desc="Lade Audio...")
        audio, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
        duration = len(audio) / sr

        progress(0.2, desc="Analysiere Grundfrequenz (F0)...")
        f0_data = voice_analyzer.extract_f0(audio)

        progress(0.35, desc="Analysiere Formanten (F1-F3)...")
        formants = voice_analyzer.extract_formants(audio)

        progress(0.45, desc="Erstelle Timbre-Fingerprint (40 MFCC)...")
        mfcc_data = voice_analyzer.extract_mfcc(audio, n_mfcc=40)

        progress(0.55, desc="Analysiere Dynamik-Profil...")
        dynamics = voice_analyzer.extract_dynamics(audio)

        progress(0.65, desc="Erstelle Visualisierungen...")
        waveform_fig = voice_analyzer.plot_waveform(audio, sr)
        mel_spec_fig = voice_analyzer.plot_mel_spectrogram(audio, sr)

        progress(0.75, desc="Trainiere Stimmmodell...")
        model_dir = MODELS_DIR / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path, index_path = voice_analyzer.train_voice_model(
            audio=audio,
            model_name=model_name,
            model_dir=str(model_dir),
            f0_data=f0_data,
            formants=formants,
            mfcc_data=mfcc_data,
            dynamics=dynamics,
            progress_callback=lambda p, d: progress(0.75 + p * 0.2, desc=d),
        )

        f0_valid = f0_data[f0_data > 0]
        report = _format_analysis_report(
            model_name, duration, sr, f0_valid, formants, dynamics, model_path, index_path
        )

        report_data = {
            "model_name": model_name,
            "duration": duration,
            "sample_rate": sr,
            "f0_median": float(np.median(f0_valid)) if f0_valid.size else 0.0,
            "formants": formants,
            "dynamics": dynamics,
        }
        (model_dir / "analysis.json").write_text(json.dumps(report_data, indent=2))

        progress(1.0, desc="Fertig!")
        return waveform_fig, mel_spec_fig, report, str(model_path), str(index_path)

    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        logger.error("Voice analysis failed: %s", exc, exc_info=True)
        return None, None, f"❌ Fehler: {exc}", None, None


def separate_vocals(song_path, progress=gr.Progress()):
    """Separate vocals from instrumental using Demucs v4."""
    if song_path is None:
        return None, None, "❌ Bitte lade einen Song hoch.", None
    try:
        progress(0.05, desc="Validiere Song...")
        is_valid, msg = validate_audio_file(str(song_path))
        if not is_valid:
            return None, None, f"❌ {msg}", None

        wav_path = convert_to_wav(str(song_path), SAMPLE_RATE)

        progress(0.1, desc="Starte Vocal Separation (Demucs v4)...")
        vocals_path, instrumental_path = vocal_separator.separate(
            wav_path,
            output_dir=str(OUTPUT_DIR),
            progress_callback=lambda p, d: progress(0.1 + p * 0.8, desc=d),
        )

        progress(0.9, desc="Analysiere Vocals...")
        vocals, sr = librosa.load(vocals_path, sr=SAMPLE_RATE)
        bpm = estimate_tempo(vocals, sr)
        estimated_key = estimate_key(vocals, sr)

        info = (
            f"✅ Vocal Separation abgeschlossen!\n\n"
            f"🥁 BPM: ~{bpm:.0f}\n"
            f"🎵 Key: {estimated_key}\n"
            f"⏱️  Dauer: {format_duration(len(vocals) / sr)}"
        )
        progress(1.0, desc="Fertig!")
        return vocals_path, instrumental_path, info, {"bpm": bpm, "key": estimated_key}

    except Exception as exc:  # noqa: BLE001
        logger.error("Vocal separation failed: %s", exc, exc_info=True)
        return None, None, f"❌ Fehler: {exc}", None


def generate_cover(
    vocals_path,
    instrumental_path,
    model_name,
    pitch_shift,
    reverb_amount,
    artifact_filter,
    progress=gr.Progress(),
):
    """Generate an AI cover using a trained voice model."""
    if vocals_path is None or instrumental_path is None:
        return None, "❌ Bitte erst Vocals separieren."
    if not model_name:
        return None, "❌ Bitte wähle ein Stimmmodell aus."

    try:
        model_dir = MODELS_DIR / model_name
        model_path = model_dir / "voice_model.pth"
        index_path = model_dir / "voice_model.index"
        if not model_path.exists():
            return None, f"❌ Modell nicht gefunden: {model_path}"

        progress(0.05, desc="Lade Stimmmodell...")
        converted_vocals_path = cover_engine.convert_voice(
            vocals_path=str(vocals_path),
            model_path=str(model_path),
            index_path=str(index_path) if index_path.exists() else None,
            pitch_shift=int(pitch_shift),
            progress_callback=lambda p, d: progress(0.05 + p * 0.4, desc=d),
        )

        progress(0.45, desc="Anti-Artifact Processing...")
        cleaned_vocals_path = cover_engine.apply_anti_artifact(
            converted_vocals_path,
            filter_strength=float(artifact_filter) / 100.0,
            progress_callback=lambda p, d: progress(0.45 + p * 0.15, desc=d),
        )

        progress(0.6, desc="Mixing & Mastering...")
        final_path = dsp_mixer.mix_cover(
            vocals_path=cleaned_vocals_path,
            instrumental_path=str(instrumental_path),
            original_vocals_path=str(vocals_path),
            output_path=str(OUTPUT_DIR / f"cover_{model_name}_final.wav"),
            reverb_amount=float(reverb_amount) / 100.0,
            target_lufs=TARGET_LUFS,
            true_peak_ceiling_db=TRUE_PEAK_CEILING_DB,
            progress_callback=lambda p, d: progress(0.6 + p * 0.3, desc=d),
        )

        progress(0.9, desc="Exportiere MP3...")
        mp3_path = dsp_mixer.export_mp3(final_path, bitrate=320)

        progress(1.0, desc="Fertig!")
        report = (
            f"✅ AI Cover erstellt!\n\n"
            f"🎭 Modell: {model_name}\n"
            f"🎵 Pitch: {int(pitch_shift):+d} Halbtöne\n"
            f"🌊 Reverb: {reverb_amount}%\n"
            f"🛡️ Filter: {artifact_filter}%\n\n"
            f"💾 WAV: {final_path}\n"
            f"💾 MP3: {mp3_path}"
        )
        return final_path, report

    except Exception as exc:  # noqa: BLE001
        logger.error("Cover generation failed: %s", exc, exc_info=True)
        return None, f"❌ Fehler: {exc}"


def _format_analysis_report(
    model_name, duration, sr, f0_valid, formants, dynamics, model_path, index_path
) -> str:
    f0_median = np.median(f0_valid) if f0_valid.size else 0.0
    f0_min = np.min(f0_valid) if f0_valid.size else 0.0
    f0_max = np.max(f0_valid) if f0_valid.size else 0.0
    return (
        f"✅ Stimmmodell erfolgreich erstellt!\n\n"
        f"━━━ VOICE ANALYSIS REPORT ━━━\n"
        f"📁 Modell: {model_name}\n"
        f"⏱️  Dauer: {format_duration(duration)}\n"
        f"🎵 Sample Rate: {sr} Hz\n\n"
        f"🔊 Grundfrequenz (F0):\n"
        f"   Median: {f0_median:.1f} Hz\n"
        f"   Bereich: {f0_min:.1f} – {f0_max:.1f} Hz\n\n"
        f"🎭 Formanten:\n"
        f"   F1: {formants.get('F1', 0):.0f} Hz\n"
        f"   F2: {formants.get('F2', 0):.0f} Hz\n"
        f"   F3: {formants.get('F3', 0):.0f} Hz\n\n"
        f"📈 Dynamik:\n"
        f"   RMS Mean: {dynamics.get('rms_mean', 0):.4f}\n"
        f"   Dynamic Range: {dynamics.get('dynamic_range_db', 0):.1f} dB\n\n"
        f"💾 Gespeichert:\n"
        f"   Modell: {model_path}\n"
        f"   Index: {index_path}"
    )


def build_ui() -> gr.Blocks:
    available_models = get_available_models(str(MODELS_DIR))

    with gr.Blocks(
        title="🎤 Voice Cloning & AI Cover Studio",
        theme=gr.themes.Soft(
            primary_hue="violet", secondary_hue="blue", neutral_hue="slate"
        ),
    ) as app:
        gr.Markdown("# 🎤 Voice Cloning & AI Cover Studio")
        gr.Markdown("Klone jede Stimme und erstelle professionelle AI Covers — komplett lokal.")
        device_info = f"🖥️ Device: **{DEVICE.upper()}**"
        if DEVICE == "cuda":
            device_info += f" ({torch.cuda.get_device_name(0)})"
        gr.Markdown(device_info)

        with gr.Tab("🎙️ Voice Training"):
            gr.Markdown("### Stimme hochladen, analysieren & Modell trainieren")
            with gr.Row():
                with gr.Column(scale=1):
                    voice_input = gr.Audio(
                        label="🎙️ Sprachaufnahme",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )
                    model_name_input = gr.Textbox(
                        label="📁 Modellname", placeholder="z.B. meine_stimme"
                    )
                    train_btn = gr.Button(
                        "🚀 Analysieren & Trainieren", variant="primary", size="lg"
                    )
                with gr.Column(scale=2):
                    with gr.Row():
                        waveform_plot = gr.Plot(label="📊 Wellenform")
                        mel_plot = gr.Plot(label="📊 Mel-Spektrogramm")
                    analysis_report = gr.Textbox(
                        label="📋 Report", lines=18, interactive=False
                    )
                    with gr.Row():
                        model_file = gr.File(label="💾 Modell (.pth)")
                        index_file = gr.File(label="💾 Index (.index)")
            train_btn.click(
                fn=analyze_voice,
                inputs=[voice_input, model_name_input],
                outputs=[waveform_plot, mel_plot, analysis_report, model_file, index_file],
            )

        with gr.Tab("🎵 Song Cover"):
            gr.Markdown("### Song → Vocals extrahieren → AI Cover generieren")
            gr.Markdown("#### 1️⃣ Vocal Separation")
            with gr.Row():
                with gr.Column(scale=1):
                    song_input = gr.Audio(label="🎵 Song hochladen", type="filepath")
                    separate_btn = gr.Button("🔀 Vocals separieren", variant="primary")
                with gr.Column(scale=2):
                    with gr.Row():
                        vocals_output = gr.Audio(label="🎤 Vocals", type="filepath")
                        instrumental_output = gr.Audio(
                            label="🎸 Instrumental", type="filepath"
                        )
                    separation_info = gr.Textbox(
                        label="📋 Analyse", lines=8, interactive=False
                    )
                    song_metadata = gr.State(value=None)
            separate_btn.click(
                fn=separate_vocals,
                inputs=[song_input],
                outputs=[vocals_output, instrumental_output, separation_info, song_metadata],
            )

            gr.Markdown("---")
            gr.Markdown("#### 2️⃣ Cover generieren")
            with gr.Row():
                with gr.Column(scale=1):
                    model_selector = gr.Dropdown(
                        label="🎭 Stimmmodell", choices=available_models, interactive=True
                    )
                    refresh_btn = gr.Button("🔄 Modelle aktualisieren", size="sm")
                    pitch_slider = gr.Slider(
                        label="🎵 Pitch (Halbtöne)", minimum=-12, maximum=12, step=1, value=0
                    )
                    reverb_slider = gr.Slider(
                        label="🌊 Reverb %", minimum=0, maximum=100, step=1, value=30
                    )
                    artifact_slider = gr.Slider(
                        label="🛡️ Artifact Filter %", minimum=0, maximum=100, step=1, value=50
                    )
                    generate_btn = gr.Button(
                        "🎤 Cover generieren", variant="primary", size="lg"
                    )
                with gr.Column(scale=2):
                    cover_output = gr.Audio(label="🎵 Finaler Mix", type="filepath")
                    cover_report = gr.Textbox(
                        label="📋 Report", lines=12, interactive=False
                    )

            refresh_btn.click(fn=_refresh_models, outputs=[model_selector])
            generate_btn.click(
                fn=generate_cover,
                inputs=[
                    vocals_output,
                    instrumental_output,
                    model_selector,
                    pitch_slider,
                    reverb_slider,
                    artifact_slider,
                ],
                outputs=[cover_output, cover_report],
            )

        with gr.Tab("⚙️ Settings"):
            gr.Markdown("### System Info")
            gr.Markdown(
                f"- **Device:** {DEVICE.upper()}\n"
                f"- **PyTorch:** {torch.__version__}\n"
                f"- **CUDA:** {'✅' if torch.cuda.is_available() else '❌'}\n"
                f"- **Sample Rate:** {SAMPLE_RATE} Hz / {BIT_DEPTH} bit"
            )
            gr.Markdown("### Qualitäts-Garantien")
            gr.Markdown(
                "✅ Kein metallischer Klang · ✅ Breath preserved · "
                "✅ 44.1kHz/24bit · ✅ -1 dBTP max · ✅ -14 LUFS · ✅ 100% lokal"
            )
    return app


def _refresh_models():
    return gr.Dropdown(choices=get_available_models(str(MODELS_DIR)))


if __name__ == "__main__":
    logger.info("Starting on %s", DEVICE.upper())
    app = build_ui()
    app.queue()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        allowed_paths=[str(OUTPUT_DIR), str(MODELS_DIR)],
    )
