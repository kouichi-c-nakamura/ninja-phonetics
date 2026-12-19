"""
prosody_curve.py: Two-stage Prosody Biofeedback Engine (text2speech & speech2curve)
for NinjaPhonetics.
"""
import io
import json
import os
import re
import tempfile
import wave
import base64
from pathlib import Path

from google import genai
from google.genai import types
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np
import parselmouth
import requests
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
import streamlit as st
import torch
import torchaudio

VOICE_PRESETS = {
    "Archer (US)": "Fahco4VZzobUeiPqni1S",
    "Alice (UK)": "Xb7hH8MSUJpSbSDYk0k2",
    "Rachel (US)": "21m00Tcm4TlvDq8ikWAM",
    "George (UK)": "JBFqnCBsd6RMkjVDRZzb",
}


def resolve_api_key(name: str, override: str = "") -> str:
    """Resolve API key from explicit override -> st.secrets -> os.environ."""
    if override and override.strip():
        return override.strip()
    try:
        val = str(st.secrets.get(name, "")).strip()
        if val:
            return val
    except Exception:
        pass
    return os.getenv(name, "").strip()


# =====================================================================
# WAV helpers (stdlib `wave` + numpy; no torchaudio/torchcodec I/O)
# =====================================================================
def pcm16_to_wav_bytes(pcm: bytes, sr: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return buf.getvalue()


def wav_bytes_to_tensor(wav_bytes: bytes) -> tuple[torch.Tensor, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    x = x.reshape(-1, ch).T  # (channels, samples)
    return torch.from_numpy(x.copy()), sr


def tensor_to_wav_bytes(waveform: torch.Tensor, sr: int) -> bytes:
    x = np.clip(waveform.detach().cpu().numpy(), -1.0, 1.0)  # (ch, samples)
    pcm = (x.T * 32767.0).astype(np.int16).tobytes()
    return pcm16_to_wav_bytes(pcm, sr, channels=waveform.shape[0])



# =====================================================================
# Stage 1: Breath-Group Phrasing & Nuclear Focus Tagging (Gemini)
# =====================================================================
def analyze_prosody_structure(
    text: str,
    user_context: str = "",
    gemini_api_key: str = "",
) -> dict:
    api_key = resolve_api_key("GEMINI_API_KEY", gemini_api_key)
    if not api_key:
        raise ValueError("GEMINI_API_KEY が設定されていません。")

    client = genai.Client(api_key=api_key)

    prompt = f"""
    Analyze the following English sentence for prosody and time-aligned visual coaching.
    1. Split the text into 1 to 3 short, natural breath-group lines.
    2. For every word on each line, break its orthographic letters into exact syllables matching the word's spelling (joining the syllable strings must reproduce the exact word spelling, keeping punctuation on the final syllable).
    3. Assign each syllable a stress level:
       - 2: Nuclear focus syllable (primary sentence stress in that breath group)
       - 1: Lexical stress of a content word
       - 0: Unstressed / reduced syllable
    4. Provide a 1-sentence situational intent note.

    Context hint: {user_context or 'Natural conversational delivery'}
    Text: "{text}"

    Return strictly valid JSON with schema:
    {{
      "intent_note": "...",
      "lines": [
        {{
          "words": [
            {{
              "word": "yesterday.",
              "syllables": [
                {{"text": "yes", "stress": 2}},
                {{"text": "ter", "stress": 0}},
                {{"text": "day.", "stress": 0}}
              ]
            }}
          ]
        }}
      ]
    }}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    return json.loads(response.text)


# =====================================================================
# Stage 2A: Reference Audio Synthesis (ElevenLabs -> Mono WAV bytes)
# =====================================================================
def synthesize_elevenlabs_wav_bytes(
    text: str,
    voice_name: str = "Archer (US)",
    model_id: str = "eleven_turbo_v2_5",
    stability: float = 0.45,
    similarity_boost: float = 0.75,
    style: float = 0.25,
    elevenlabs_api_key: str = "",
) -> bytes:
    api_key = resolve_api_key("ELEVENLABS_API_KEY", elevenlabs_api_key)
    if not api_key:
        raise ValueError("ELEVENLABS_API_KEY が設定されていません。")

    voice_id = VOICE_PRESETS.get(voice_name, voice_name)
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"

    headers = {
        "Content-Type": "application/json",
        "xi-api-key": api_key,
    }
    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": {
            "stability": stability,
            "similarity_boost": similarity_boost,
            "style": style,
            "use_speaker_boost": True,
        },
    }

    resp = requests.post(
        url,
        json=payload,
        headers=headers,
        params={"output_format": "pcm_24000"},
        timeout=30,
    )
    resp.raise_for_status()
    return pcm16_to_wav_bytes(resp.content, 24000)


# =====================================================================
# Stage 2B: MMS_FA Forced Alignment & Acoustic Extraction (speech2curve)
# =====================================================================
@st.cache_resource(show_spinner=False)
def get_mms_fa_components(device: str = "cpu"):
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).to(device)
    model.eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    return bundle, model, tokenizer, aligner


def clean_for_mms(text: str) -> str:
    return re.sub(r"[^a-z']", "", text.lower())


def align_syllables_mms_fa(wav_bytes: bytes, prosody_plan: dict) -> list[list[dict]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle, model, tokenizer, aligner = get_mms_fa_components(device)

    waveform, sr = wav_bytes_to_tensor(wav_bytes)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, bundle.sample_rate)

    flat_words = []
    for line in prosody_plan["lines"]:
        for w_obj in line["words"]:
            clean_w = clean_for_mms(w_obj["word"])
            if clean_w:
                flat_words.append((w_obj, clean_w))

    if not flat_words:
        raise ValueError("アライメント対象の英単語が見つかりませんでした。")

    transcript = [cw for _, cw in flat_words]
    with torch.inference_mode():
        emission, _ = model(waveform.to(device))
        tokens = tokenizer(transcript)
        token_spans = aligner(emission[0], tokens)

    num_frames = emission.shape[1]
    total_duration = waveform.shape[1] / bundle.sample_rate
    ratio = total_duration / max(num_frames, 1)

    word_records = {}
    for (w_obj, _), spans in zip(flat_words, token_spans):
        char_cursor = 0
        syl_records = []
        for syl in w_obj["syllables"]:
            clean_s = clean_for_mms(syl["text"])
            n_chars = len(clean_s)
            if n_chars > 0 and char_cursor < len(spans):
                end_idx = min(char_cursor + n_chars - 1, len(spans) - 1)
                t0 = spans[char_cursor].start * ratio
                t1 = max(spans[end_idx].end * ratio, t0 + 0.015)
                char_cursor += n_chars
            else:
                t0 = spans[0].start * ratio
                t1 = spans[-1].end * ratio
            syl_records.append({
                "text": syl.get("text", ""),
                "stress": int(syl.get("stress", 0)),
                "start": float(t0),
                "end": float(t1),
            })
        word_records[id(w_obj)] = {
            "word": w_obj["word"],
            "start": float(spans[0].start * ratio),
            "end": float(spans[-1].end * ratio),
            "syllables": syl_records,
        }

    aligned_lines = []
    for line in prosody_plan["lines"]:
        line_words = [word_records[id(w)] for w in line["words"] if id(w) in word_records]
        if line_words:
            aligned_lines.append(line_words)
    return aligned_lines


def extract_high_res_prosody(
    wav_bytes: bytes,
    f0_min: float = 45.0,
    f0_max: float = 360.0,
    voicing_threshold: float = 0.30,
) -> dict:
    """
    Extract normalized waveform, 5 ms semitone F0 contour, and power-scaled linear RMS energy.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_path = tmp.name

    try:
        snd = parselmouth.Sound(tmp_path)
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass

    sr = snd.sampling_frequency
    samples = snd.values[0]
    duration = snd.get_total_duration()
    sample_times = np.arange(len(samples)) / sr

    peak_amp = np.max(np.abs(samples)) + 1e-8
    norm_samples = samples / peak_amp

    dt = 0.005  # 5 ms grid
    times = np.arange(0, duration, dt)

    pre_emph = np.append(samples[0], samples[1:] - 0.95 * samples[:-1])
    hybrid_wave = 0.75 * norm_samples + 0.25 * (pre_emph / (np.max(np.abs(pre_emph)) + 1e-8))

    win_samples = max(int(0.010 * sr), 16)
    half_win = win_samples // 2
    rms_env = np.zeros_like(times)
    for i, t in enumerate(times):
        center = int(t * sr)
        i0 = max(0, center - half_win)
        i1 = min(len(hybrid_wave), center + half_win)
        if i1 > i0:
            rms_env[i] = np.sqrt(np.mean(hybrid_wave[i0:i1] ** 2))

    rms_smooth = gaussian_filter1d(rms_env, sigma=0.7)
    rms_hi = np.percentile(rms_smooth, 99.5) if rms_smooth.size else 1.0
    norm_energy = np.clip(rms_smooth / max(rms_hi, 1e-6), 0.0, 1.0) ** 0.75

    pitch_obj = snd.to_pitch_cc(
        time_step=dt,
        pitch_floor=f0_min,
        pitch_ceiling=f0_max,
        voicing_threshold=voicing_threshold,
        octave_cost=0.01,
    )
    raw_f0 = np.array([pitch_obj.get_value_at_time(t) for t in times])
    voiced_mask = ~np.isnan(raw_f0) & (raw_f0 > 0)

    if np.sum(voiced_mask) >= 2:
        semitones = 12.0 * np.log2(raw_f0[voiced_mask] / 100.0)
        f_interp = interp1d(
            times[voiced_mask],
            semitones,
            kind="linear",
            bounds_error=False,
            fill_value=(semitones[0], semitones[-1]),
        )
        interp_st = gaussian_filter1d(f_interp(times), sigma=1.4)
    else:
        interp_st = np.zeros_like(times)

    st_lo = np.percentile(interp_st, 1) if interp_st.size else 0.0
    st_hi = np.percentile(interp_st, 99) if interp_st.size else 1.0
    norm_pitch = np.clip((interp_st - st_lo) / max(st_hi - st_lo, 1e-6), 0.0, 1.0)

    return {
        "times": times,
        "sample_times": sample_times,
        "norm_samples": norm_samples,
        "norm_pitch": norm_pitch,
        "norm_energy": norm_energy,
        "semitones": interp_st,
        "voiced_mask": voiced_mask,
        "st_range": float(st_hi - st_lo),
    }


def speech_to_curve(
    wav_bytes: bytes,
    prosody_plan: dict,
    f0_min: float = 45.0,
    f0_max: float = 360.0,
    voicing_threshold: float = 0.30,
) -> tuple[list[list[dict]], dict]:
    """Run forced alignment + acoustic extraction on any WAV audio bytes."""
    aligned_lines = align_syllables_mms_fa(wav_bytes, prosody_plan)
    prosody_data = extract_high_res_prosody(
        wav_bytes,
        f0_min=f0_min,
        f0_max=f0_max,
        voicing_threshold=voicing_threshold,
    )
    return aligned_lines, prosody_data


# =====================================================================
# Stage 3: Matplotlib Scope Figure Builder (Returns fig for st.pyplot)
# =====================================================================
def build_prosody_scope_figure(
    ref_aligned_lines: list[list[dict]],
    ref_prosody: dict,
    intent_note: str = "",
    learner_aligned_lines: list[list[dict]] | None = None,
    learner_prosody: dict | None = None,
    show_waveform: bool = True,
    min_lw: float = 0.8,
    max_lw: float = 9.0,
    title_prefix: str = "True Time-Axis Scope",
) -> plt.Figure:
    n_lines = max(1, len(ref_aligned_lines))
    row_height = 3.35 if show_waveform else 2.65
    fig, ax = plt.subplots(figsize=(12.2, row_height * n_lines + 1.0), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    COLOR_TEAL = "#1E8494"
    COLOR_ORANGE = "#F26419"
    COLOR_LEARNER = "#D90429"
    COLOR_TEXT_DARK = "#2B2D42"
    COLOR_WAVE = "#8D99AE"
    COLOR_GUIDE = "#E9ECEF"

    line_spans = []
    for line_words in ref_aligned_lines:
        t0 = max(0.0, line_words[0]["start"] - 0.04)
        t1 = line_words[-1]["end"] + 0.06
        line_spans.append((t0, t1, t1 - t0))
    max_dur = max(span[2] for span in line_spans)
    x_left_margin = 0.70
    plot_width = 10.6
    px_per_sec = plot_width / max(max_dur, 0.5)

    times = ref_prosody["times"]
    y_pitch_all = ref_prosody["norm_pitch"]
    w_energy_all = ref_prosody["norm_energy"]
    s_times = ref_prosody["sample_times"]
    s_amps = ref_prosody["norm_samples"]

    for line_idx, (line_words, (t_start, t_end, _)) in enumerate(zip(ref_aligned_lines, line_spans)):
        y_base = (n_lines - 1 - line_idx) * row_height
        y_text = y_base + 0.20
        y_pitch_floor = y_text + 0.62
        pitch_span_y = 1.05

        def t_to_x(t_val, _t0=t_start):
            return x_left_margin + (t_val - _t0) * px_per_sec

        ax.scatter([0.24], [y_text + 0.20], s=230, color=COLOR_TEAL, zorder=4)
        ax.text(
            0.24,
            y_text + 0.20,
            str(line_idx + 1),
            color="white",
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )

        x_line_0 = t_to_x(t_start)
        x_line_1 = t_to_x(t_end)

        if show_waveform:
            y_wave_center = y_pitch_floor + pitch_span_y + 0.52
            wave_half_h = 0.38
            w_mask = (s_times >= t_start) & (s_times <= t_end)
            if np.sum(w_mask) > 10:
                wt = s_times[w_mask]
                wa = s_amps[w_mask]
                step = max(1, len(wt) // 2500)
                wx = t_to_x(wt[::step])
                wy = y_wave_center + wave_half_h * wa[::step]
                ax.plot([x_line_0, x_line_1], [y_wave_center, y_wave_center], color="#F1F3F5", lw=0.8, zorder=1)
                ax.plot(wx, wy, color=COLOR_WAVE, lw=0.65, alpha=0.85, zorder=2)
                ax.text(x_line_0 - 0.06, y_wave_center, "WAV", fontsize=7.5, color="#ADB5BD", ha="right", va="center")

        ax.plot([x_line_0, x_line_1], [y_pitch_floor, y_pitch_floor], color=COLOR_GUIDE, lw=1.2, zorder=1)
        ax.plot([x_line_0, x_line_1], [y_pitch_floor + pitch_span_y, y_pitch_floor + pitch_span_y], color=COLOR_GUIDE, lw=0.8, ls=":", zorder=1)
        ax.text(x_line_0 - 0.06, y_pitch_floor + 0.5 * pitch_span_y, "F0", fontsize=7.5, color="#ADB5BD", ha="right", va="center")

        tick_times = np.arange(np.ceil(t_start * 4) / 4, t_end, 0.25)
        for tt in tick_times:
            xt = t_to_x(tt)
            ax.plot([xt, xt], [y_pitch_floor - 0.04, y_pitch_floor + 0.04], color="#CED4DA", lw=1.0, zorder=1)
            ax.text(xt, y_base - 0.02, f"{tt:.2f}s", fontsize=7.5, color="#ADB5BD", ha="center", va="top")

        focus_t_intervals = []

        for w_item in line_words:
            wx0 = t_to_x(w_item["start"])
            wx1 = t_to_x(w_item["end"])
            w_dur_ms = (w_item["end"] - w_item["start"]) * 1000.0

            ax.plot([wx0, wx1], [y_text - 0.03, y_text - 0.03], color="#DEE2E6", lw=1.5, zorder=2)

            font_sz = 14 if w_dur_ms < 110 else (16 if w_dur_ms < 180 else 19)
            syls = w_item["syllables"]

            syl_centers_x = []
            for syl in syls:
                sx_mid = t_to_x(0.5 * (syl["start"] + syl["end"]))
                syl_centers_x.append(sx_mid)
                is_nuc = syl["stress"] == 2
                is_sec = syl["stress"] == 1
                if is_nuc:
                    focus_t_intervals.append((syl["start"] - 0.015, syl["end"] + 0.015))

                ax.text(
                    sx_mid,
                    y_text + 0.03,
                    syl["text"],
                    fontsize=font_sz,
                    fontweight="bold" if (is_nuc or is_sec) else "normal",
                    color=COLOR_ORANGE if is_nuc else (COLOR_TEXT_DARK if is_sec else "#6C757D"),
                    ha="center",
                    va="bottom",
                    family="sans-serif",
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none"),
                    zorder=4,
                )

            if len(syl_centers_x) >= 2:
                for c_left, c_right in zip(syl_centers_x[:-1], syl_centers_x[1:]):
                    if (c_right - c_left) > 0.42:
                        ax.plot(
                            [c_left + 0.12, c_right - 0.12],
                            [y_text + 0.14, y_text + 0.14],
                            color="#ADB5BD",
                            linestyle=":",
                            linewidth=1.8,
                            zorder=3,
                        )

        mask = (times >= t_start) & (times <= t_end)
        if np.sum(mask) > 2:
            t_sub = times[mask]
            x_sub = t_to_x(t_sub)
            y_sub = y_pitch_floor + pitch_span_y * y_pitch_all[mask]
            lw_sub = min_lw + (max_lw - min_lw) * w_energy_all[mask]

            points = np.array([x_sub, y_sub]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            seg_widths = 0.5 * (lw_sub[:-1] + lw_sub[1:])
            seg_colors = [
                COLOR_ORANGE if any(ft0 <= tm <= ft1 for ft0, ft1 in focus_t_intervals) else COLOR_TEAL
                for tm in 0.5 * (t_sub[:-1] + t_sub[1:])
            ]

            lc = LineCollection(
                segments,
                colors=seg_colors,
                linewidths=seg_widths,
                capstyle="round",
                joinstyle="round",
                zorder=3,
            )
            ax.add_collection(lc)

        if learner_aligned_lines is not None and learner_prosody is not None and line_idx < len(learner_aligned_lines):
            lrn_line = learner_aligned_lines[line_idx]
            ref_syls = [s for w in line_words for s in w["syllables"]]
            lrn_syls = [s for w in lrn_line for s in w["syllables"]]
            if len(ref_syls) == len(lrn_syls) and len(ref_syls) > 0:
                t_lrn_anchors = []
                x_ref_anchors = []
                for rs, ls in zip(ref_syls, lrn_syls):
                    t_lrn_anchors.extend([ls["start"], ls["end"]])
                    x_ref_anchors.extend([t_to_x(rs["start"]), t_to_x(rs["end"])])
                t_lrn_anchors = np.maximum.accumulate(np.array(t_lrn_anchors) + np.arange(len(t_lrn_anchors)) * 1e-5)
                x_ref_anchors = np.array(x_ref_anchors)

                lt = learner_prosody["times"]
                l_mask = (lt >= t_lrn_anchors[0]) & (lt <= t_lrn_anchors[-1])
                if np.sum(l_mask) > 2:
                    lt_sub = lt[l_mask]
                    lx_sub = np.interp(lt_sub, t_lrn_anchors, x_ref_anchors)
                    ly_sub = y_pitch_floor + pitch_span_y * learner_prosody["norm_pitch"][l_mask]
                    llw_sub = min_lw + (max_lw - min_lw) * 0.75 * learner_prosody["norm_energy"][l_mask]

                    l_pts = np.array([lx_sub, ly_sub]).T.reshape(-1, 1, 2)
                    l_segs = np.concatenate([l_pts[:-1], l_pts[1:]], axis=1)
                    lc_l = LineCollection(
                        l_segs,
                        colors=COLOR_LEARNER,
                        linewidths=0.5 * (llw_sub[:-1] + llw_sub[1:]),
                        linestyles="dashed",
                        alpha=0.82,
                        zorder=4,
                    )
                    ax.add_collection(lc_l)
                    if line_idx == 0:
                        ax.plot([], [], color=COLOR_LEARNER, ls="--", lw=2.5, label="Learner Overlay")

    ax.set_xlim(0, x_left_margin + plot_width + 0.5)
    ax.set_ylim(-0.25, n_lines * row_height + 0.25)
    ax.axis("off")

    title_str = (
        f"{title_prefix}  |  Top = Raw WAV  |  Curve Height = Pitch F0 ({ref_prosody['st_range']:.1f} st)  |  "
        f"Thickness = Linear RMS Energy"
    )
    if intent_note:
        title_str += f"\nIntent: {intent_note}"
    ax.set_title(title_str, fontsize=10.0, color="#495057", loc="left", pad=10)

    if learner_prosody is not None:
        ax.legend(loc="upper right", frameon=True, facecolor="#F8F9FA", edgecolor="none", fontsize=9)

    fig.tight_layout()
    return fig


def extract_radical_prosody_gated_bytes(
    wav_bytes: bytes,
    f0_min: float = 55.0,
    f0_max: float = 360.0,
) -> dict:
    """
    Energy-gated F0 extraction:
    - Requires both Praat voicing correlation AND minimum RMS energy threshold
      so silent stop closures never produce false pitch spikes.
    - Distinguishes true voiced frames ('voiced_mask') for dashed bridging.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_path = tmp.name

    try:
        snd = parselmouth.Sound(tmp_path)
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass

    sr = snd.sampling_frequency
    samples = snd.values[0]
    duration = snd.get_total_duration()
    sample_times = np.arange(len(samples)) / sr

    peak_amp = np.max(np.abs(samples)) + 1e-8
    norm_samples = samples / peak_amp

    dt = 0.0025
    times = np.arange(0, duration, dt)

    d1 = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])
    high_freq = np.append(d1[0], d1[1:] - 0.90 * d1[:-1])
    high_freq_norm = high_freq / (np.max(np.abs(high_freq)) + 1e-8)

    win_samples = max(int(0.008 * sr), 12)
    half_win = win_samples // 2
    rms_broad = np.zeros_like(times)
    rms_high = np.zeros_like(times)

    for i, t in enumerate(times):
        center = int(t * sr)
        i0 = max(0, center - half_win)
        i1 = min(len(norm_samples), center + half_win)
        if i1 > i0:
            rms_broad[i] = np.sqrt(np.mean(norm_samples[i0:i1] ** 2))
            rms_high[i] = np.sqrt(np.mean(high_freq_norm[i0:i1] ** 2))

    b_norm = np.clip(rms_broad / max(float(np.percentile(rms_broad, 99)) if rms_broad.size else 1.0, 1e-6), 0.0, 1.0)
    h_norm = np.clip(rms_high / max(float(np.percentile(rms_high, 98.5)) if rms_high.size else 1.0, 1e-6), 0.0, 1.0)
    radical_energy = np.maximum(b_norm, 0.92 * h_norm) ** 1.35

    pitch_obj = snd.to_pitch_cc(
        time_step=dt,
        pitch_floor=f0_min,
        pitch_ceiling=f0_max,
        voicing_threshold=0.45,
        silence_threshold=0.04,
        octave_cost=0.02,
    )
    raw_f0 = np.array([pitch_obj.get_value_at_time(t) for t in times], dtype=float)

    energy_gate = b_norm > 0.06
    voiced_mask = (~np.isnan(raw_f0)) & (raw_f0 > 0) & energy_gate

    # Reject isolated octave-jump / sub-harmonic glitches (e.g., sudden drops to ~73Hz)
    if np.sum(voiced_mask) >= 5:
        raw_st = np.full_like(raw_f0, np.nan, dtype=float)
        raw_st[voiced_mask] = 12.0 * np.log2(raw_f0[voiced_mask] / 100.0)
        global_med_st = float(np.nanmedian(raw_st[voiced_mask]))
        # Drop extreme sub-harmonic outliers more than 10 semitones below speaker median
        # and also reject sudden single-frame jumps vs. local 5-frame neighborhood
        outlier_mask = np.zeros_like(voiced_mask, dtype=bool)
        v_indices = np.where(voiced_mask)[0]
        for idx in v_indices:
            if raw_st[idx] < global_med_st - 10.0 or raw_st[idx] > global_med_st + 14.0:
                outlier_mask[idx] = True
                continue
            nb_lo = max(0, idx - 6)
            nb_hi = min(len(raw_st), idx + 7)
            nb_vals = raw_st[nb_lo:nb_hi]
            nb_valid = nb_vals[~np.isnan(nb_vals)]
            if nb_valid.size >= 3:
                local_med = float(np.median(nb_valid))
                if abs(raw_st[idx] - local_med) > 7.0:
                    outlier_mask[idx] = True
        voiced_mask = voiced_mask & (~outlier_mask)

    if np.sum(voiced_mask) >= 2:
        semitones = 12.0 * np.log2(raw_f0[voiced_mask] / 100.0)
        f_interp = interp1d(
            times[voiced_mask],
            semitones,
            kind="linear",
            bounds_error=False,
            fill_value=(semitones[0], semitones[-1]),
        )
        interp_st = gaussian_filter1d(f_interp(times), sigma=2.2)
        st_mid = float(np.median(semitones))
        hz_mid = float(100.0 * (2.0 ** (st_mid / 12.0)))
        st_lo_raw = float(np.percentile(interp_st[voiced_mask], 1))
        st_hi_raw = float(np.percentile(interp_st[voiced_mask], 99))
        # Add headroom padding so peaks (like "pudding") don't flat-clip at 304Hz
        span_pad = max(1.0, (st_hi_raw - st_lo_raw) * 0.08)
        st_lo = st_lo_raw - span_pad
        st_hi = st_hi_raw + span_pad
    else:
        interp_st = np.zeros_like(times)
        st_mid, hz_mid = 0.0, 100.0
        st_lo, st_hi = 0.0, 1.0

    hz_lo = float(100.0 * (2.0 ** (st_lo / 12.0)))
    hz_hi = float(100.0 * (2.0 ** (st_hi / 12.0)))
    norm_pitch = np.clip((interp_st - st_lo) / max(st_hi - st_lo, 1e-6), 0.0, 1.0)
    norm_mid = float(np.clip((st_mid - st_lo) / max(st_hi - st_lo, 1e-6), 0.0, 1.0))

    return {
        "times": times,
        "sample_times": sample_times,
        "norm_samples": norm_samples,
        "norm_pitch": norm_pitch,
        "norm_mid": norm_mid,
        "norm_energy": radical_energy,
        "semitones": interp_st,
        "voiced_mask": voiced_mask,
        "st_range": float(st_hi - st_lo),
        "hz_bounds": (hz_lo, hz_mid, hz_hi),
    }


def extract_radical_prosody_gated(
    wav_path: str,
    f0_min: float = 55.0,
    f0_max: float = 360.0,
) -> dict:
    with open(wav_path, "rb") as f:
        return extract_radical_prosody_gated_bytes(f.read(), f0_min=f0_min, f0_max=f0_max)


def extract_sonogram_slice_png_b64(
    sample_times: np.ndarray,
    norm_samples: np.ndarray,
    t_start: float,
    t_end: float,
    max_freq_hz: float = 5000.0,
    nfft: int = 512,
) -> str:
    """Render a grayscale spectrogram slice as a base64 PNG string."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask = (sample_times >= t_start) & (sample_times <= t_end)
    if np.sum(mask) < 64:
        return ""

    t_seg = sample_times[mask]
    seg = norm_samples[mask]
    dt = float(np.median(np.diff(t_seg))) if len(t_seg) > 1 else 0.0
    if dt <= 0.0:
        return ""
    fs = 1.0 / dt

    nfft_val = max(64, int(nfft))
    if len(seg) < nfft_val:
        return ""
    noverlap_val = min(nfft_val - 1, int(round(nfft_val * 0.75)))

    fig = plt.figure(figsize=(6.0, 1.6), dpi=100)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.axis("off")
    try:
        ax.specgram(
            seg,
            NFFT=nfft_val,
            Fs=fs,
            noverlap=noverlap_val,
            cmap="gray_r",
            vmin=-85.0,
            vmax=-20.0,
        )
        ax.set_ylim(0.0, min(max_freq_hz, fs * 0.5))
        ax.set_xlim(0.0, max(t_end - t_start, 0.01))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, pad_inches=0.0, transparent=False)
        return (
            base64.b64encode(buf.getvalue()).decode("ascii")
            if "base64" in globals()
            else __import__("base64").b64encode(buf.getvalue()).decode("ascii")
        )
    finally:
        plt.close(fig)


def extract_formants_bytes(
    wav_bytes: bytes,
    max_formant_hz: float = 5000.0,
    time_step: float = 0.010,
    energy_gate_thresh: float = 0.07,
) -> dict:
    """
    Extract F1, F2, F3 formant tracks using Parselmouth (Burg method),
    gated by RMS energy so unvoiced/silent pauses stay clean.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_path = tmp.name

    try:
        snd = parselmouth.Sound(tmp_path)
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass

    sr = snd.sampling_frequency
    samples = snd.values[0]
    duration = snd.get_total_duration()
    peak = np.max(np.abs(samples)) + 1e-8
    norm_s = samples / peak

    formant_obj = snd.to_formant_burg(
        time_step=time_step,
        max_number_of_formants=5,
        maximum_formant=max_formant_hz,
        window_length=0.025,
        pre_emphasis_from=50.0,
    )

    times = np.arange(0.0, duration, time_step)
    win_half = max(int(0.010 * sr), 8)
    f1_list, f2_list, f3_list = [], [], []
    valid_mask = []

    for t in times:
        c = int(t * sr)
        i0 = max(0, c - win_half)
        i1 = min(len(norm_s), c + win_half)
        rms = float(np.sqrt(np.mean(norm_s[i0:i1] ** 2))) if i1 > i0 else 0.0
        is_active = rms >= energy_gate_thresh
        valid_mask.append(is_active)

        f1 = formant_obj.get_value_at_time(1, float(t))
        f2 = formant_obj.get_value_at_time(2, float(t))
        f3 = formant_obj.get_value_at_time(3, float(t))

        f1_list.append(float(f1) if (is_active and not np.isnan(f1) and 100.0 <= f1 <= 1200.0) else np.nan)
        f2_list.append(float(f2) if (is_active and not np.isnan(f2) and 500.0 <= f2 <= 3200.0) else np.nan)
        f3_list.append(float(f3) if (is_active and not np.isnan(f3) and 1200.0 <= f3 <= 4500.0) else np.nan)

    return {
        "times": times,
        "f1": np.array(f1_list, dtype=float),
        "f2": np.array(f2_list, dtype=float),
        "f3": np.array(f3_list, dtype=float),
        "max_freq_hz": float(max_formant_hz),
    }