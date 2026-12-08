"""
prosody_tutor_app.py: Local Streamlit App for Intonation / Prosody Coaching
Run with: streamlit run prosody_tutor_app.py
"""
import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import wave

from google import genai
from google.genai import types
import numpy as np
import requests
import streamlit as st
import torchaudio

from prosody_curve import (
    align_syllables_mms_fa,
    extract_radical_prosody_gated_bytes,
    pcm16_to_wav_bytes,
    resolve_api_key,
    tensor_to_wav_bytes,
    wav_bytes_to_tensor,
)

st.set_page_config(
    page_title="Prosody Tutor (Local)",
    layout="wide",
)

try:
    from dotenv import load_dotenv

    for candidate in (
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / ".env",
        Path.cwd() / ".env",
    ):
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=True)
            break
except ImportError:
    pass


# =====================================================================
# Models, Accent / Voice Catalog & Fixed Ninja Sequence
# =====================================================================
GEMINI_MODEL_ID = "gemini-3.5-flash-lite"
ELEVENLABS_MODEL_ID = "eleven_turbo_v2_5"

VOICE_CATALOG: dict[str, dict[str, str]] = {
    "US (Conversational)": {
        "Roger (US)": "CwhRBWXzGAHq8TQ4Fs17",
        "Jessica (US)": "cgSgspJ2msm6clMCkdW9",
        "Eric (US)": "cjVigY5qzO86Huf0OWal",
    },
    "UK (Conversational)": {
        "Archer (UK)": "Fahco4VZzobUeiPqni1S",
        "Blondie (UK)": "exsUS4vynmxd379XN4yO",
        "Tyler (UK)": "uiwrDUnxv7K5Wwe9eO35",
    },
}

SPEED_OPTIONS = [round(0.5 + 0.1 * i, 1) for i in range(8)]  # 0.5 .. 1.2
MAX_WINDOW_SEC = 30.0
FIXED_NINJA_SEQUENCE = [0.6, 0.6, 0.6] + [round(0.7 + 0.1 * i, 1) for i in range(14)]  # 0.6x x3, 0.7x..2.0x (0.1x step)


def transcribe_wav_with_whisper(wav_bytes: bytes, model_size: str = "base") -> str:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_path = tmp.name

    try:
        try:
            from faster_whisper import WhisperModel  # type: ignore

            model = WhisperModel(model_size, device="cpu", compute_type="int8")
            segments, _ = model.transcribe(tmp_path, beam_size=5)
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            if text:
                return text
        except ImportError:
            pass

        try:
            import whisper  # type: ignore

            model = whisper.load_model(model_size)
            result = model.transcribe(tmp_path)
            text = str(result.get("text", "")).strip()
            if text:
                return text
        except ImportError:
            pass

        raise RuntimeError(
            "Whisper パッケージが見つかりません（`pip install faster-whisper` または `pip install openai-whisper`）。"
            "「テキスト入力」モードで英文を入力してください。"
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def analyze_prosody_and_ipa(
    text: str,
    accent_label: str,
    user_context: str = "",
    gemini_api_key: str = "",
) -> dict:
    api_key = resolve_api_key("GEMINI_API_KEY", gemini_api_key)
    if not api_key:
        raise ValueError("GEMINI_API_KEY が見つかりません（.env / 環境変数 / 入力欄を確認してください）。")

    client = genai.Client(api_key=api_key)
    prompt = f"""
    Analyze the following short English passage (1-2 sentences) for prosody coaching and key vocabulary IPA.
    Target accent for IPA: {accent_label}
    Context hint: {user_context or "Natural conversational delivery"}
    Text: "{text}"

    1. Split into 1 to 3 natural breath-group lines.
    2. For every word on each line, split orthographic letters into syllables that join back to the exact word (keeping punctuation on the final syllable).
    3. Assign syllable stress: 2 = nuclear focus, 1 = lexical stress of content word, 0 = unstressed/reduced.
    4. Provide a 1-sentence situational intent_note.
    5. Pick up to 5 challenging or phonetically notable words from the text and provide their IPA transcription ("ipa") and a brief Japanese/concise tip ("tip").

    Return strictly valid JSON matching:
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
      ],
      "key_ipa": [
        {{"word": "...", "ipa": "/.../", "tip": "..."}}
      ]
    }}
    """
    resp = client.models.generate_content(
        model=GEMINI_MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    return json.loads(resp.text)


def synthesize_with_voice_id(
    text: str,
    voice_id: str,
    model_id: str = ELEVENLABS_MODEL_ID,
    elevenlabs_api_key: str = "",
) -> bytes:
    api_key = resolve_api_key("ELEVENLABS_API_KEY", elevenlabs_api_key)
    if not api_key:
        raise ValueError("ELEVENLABS_API_KEY が見つかりません。")

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "Content-Type": "application/json",
        "xi-api-key": api_key,
    }
    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": {
            "stability": 0.45,
            "similarity_boost": 0.75,
            "style": 0.25,
            "use_speaker_boost": True,
        },
    }
    r = requests.post(
        url,
        json=payload,
        headers=headers,
        params={"output_format": "pcm_24000"},
        timeout=30,
    )
    r.raise_for_status()
    return pcm16_to_wav_bytes(r.content, 24000)


def uploaded_audio_to_wav_bytes(uploaded_file) -> bytes:
    raw = uploaded_file.getvalue()
    if not raw:
        raise ValueError("アップロードされた音声ファイルが空です。")
    suffix = Path(uploaded_file.name or "audio.wav").suffix.lower()
    if suffix == ".wav":
        try:
            waveform, sr = wav_bytes_to_tensor(raw)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            return tensor_to_wav_bytes(waveform, sr)
        except Exception:
            pass

    fmt_map = {
        ".mp3": "mp3",
        ".m4a": "m4a",
        ".mp4": "mp4",
        ".ogg": "ogg",
        ".flac": "flac",
        ".wav": "wav",
    }
    kwargs = {"format": fmt_map[suffix]} if suffix in fmt_map else {}
    waveform, sr = torchaudio.load(io.BytesIO(raw), **kwargs)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return tensor_to_wav_bytes(waveform, sr)


def adjust_speed_and_slice_wav(
    wav_bytes: bytes,
    start_sec: float,
    end_sec: float,
    speed: float,
) -> bytes:
    waveform, sr = wav_bytes_to_tensor(wav_bytes)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    total_dur = waveform.shape[1] / max(sr, 1)
    s = max(0.0, min(start_sec, total_dur))
    e = max(s + 0.05, min(end_sec, total_dur))
    if (e - s) > MAX_WINDOW_SEC:
        e = s + MAX_WINDOW_SEC

    seg = waveform[:, int(s * sr) : int(e * sr)]
    target_sr = max(1000, int(round(sr * speed)))
    stretched = torchaudio.functional.resample(seg, orig_freq=target_sr, new_freq=sr)
    return tensor_to_wav_bytes(stretched, sr)


def get_wav_duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.getnframes() / max(wf.getframerate(), 1)


def render_overview_soundwave_svg(
    wav_bytes: bytes,
    win_start: float,
    win_end: float,
    height_px: int = 68,
) -> None:
    """
    Renders the full-audio overview waveform as crisp SVG on a dark background
    with a light-blue selection band and vertical cursor bars synced to (win_start, win_end).
    """
    waveform, sr = wav_bytes_to_tensor(wav_bytes)
    mono = waveform.mean(dim=0).numpy()
    dur = max(len(mono) / max(sr, 1), 1e-3)
    peak = max(float(np.max(np.abs(mono))), 1e-8)
    norm_w = mono / peak

    vb_w = 1200
    vb_h = max(44, int(height_px))
    mid_y = vb_h * 0.5
    amp_y = vb_h * 0.44

    n_bins = min(len(norm_w), 2400)
    if n_bins > 1:
        indices = np.linspace(0, len(norm_w) - 1, n_bins, dtype=int)
        xs = (indices / max(len(norm_w) - 1, 1)) * vb_w
        ys = mid_y - norm_w[indices] * amp_y
        d_wave = " ".join(
            f"{'M' if k == 0 else 'L'}{xs[k]:.1f},{ys[k]:.1f}"
            for k in range(len(xs))
        )
    else:
        d_wave = f"M0,{mid_y:.1f} L{vb_w},{mid_y:.1f}"

    x0 = float(np.clip(win_start / dur, 0.0, 1.0)) * vb_w
    x1 = float(np.clip(win_end / dur, 0.0, 1.0)) * vb_w
    sel_w = max(2.0, x1 - x0)

    svg_html = f"""
    <div style="width:100%;background:#111827;border:1px solid #334155;border-radius:8px;padding:4px 8px;box-sizing:border-box;margin:4px 0 6px 0;">
      <svg viewBox="0 0 {vb_w} {vb_h}" preserveAspectRatio="none" style="width:100%;height:{vb_h}px;display:block;background:#111827;border-radius:4px;">
        <!-- Dimmed regions outside selected window -->
        <rect x="0" y="0" width="{x0:.1f}" height="{vb_h}" fill="#030712" fill-opacity="0.65"/>
        <rect x="{x1:.1f}" y="0" width="{max(0.0, vb_w - x1):.1f}" height="{vb_h}" fill="#030712" fill-opacity="0.65"/>
        <!-- Light-blue selected window highlight -->
        <rect x="{x0:.1f}" y="0" width="{sel_w:.1f}" height="{vb_h}" fill="#38BDF8" fill-opacity="0.18"/>
        <!-- Zero baseline -->
        <line x1="0" y1="{mid_y:.1f}" x2="{vb_w}" y2="{mid_y:.1f}" stroke="#334155" stroke-width="1"/>
        <!-- Crisp vector waveform -->
        <path d="{d_wave}" fill="none" stroke="#2DD4BF" stroke-width="0.95" stroke-opacity="0.9"/>
        <!-- Light-blue vertical boundary bars synced to range slider -->
        <line x1="{x0:.1f}" y1="0" x2="{x0:.1f}" y2="{vb_h}" stroke="#38BDF8" stroke-width="2.6"/>
        <line x1="{x1:.1f}" y1="0" x2="{x1:.1f}" y2="{vb_h}" stroke="#38BDF8" stroke-width="2.6"/>
        <circle cx="{x0:.1f}" cy="6" r="3.5" fill="#38BDF8"/>
        <circle cx="{x1:.1f}" cy="6" r="3.5" fill="#38BDF8"/>
      </svg>
    </div>
    """
    st.markdown(svg_html, unsafe_allow_html=True)


def refine_word_boundaries_by_energy(
    aligned_lines: list[list[dict]],
    prosody: dict,
) -> list[list[dict]]:
    times = np.asarray(prosody["times"], dtype=float)
    energy = np.asarray(prosody["norm_energy"], dtype=float)
    active_thresh = 0.08

    refined_lines = []
    for line_words in aligned_lines:
        new_words = []
        for w in line_words:
            t0, t1 = float(w["start"]), float(w["end"])
            mask = (times >= t0) & (times <= t1) & (energy > active_thresh)
            if np.any(mask):
                active_t = times[mask]
                new_t0 = max(t0, float(active_t[0]) - 0.01)
                new_t1 = min(t1, float(active_t[-1]) + 0.015)
                if new_t1 - new_t0 < 0.04:
                    new_t0, new_t1 = t0, t1
            else:
                new_t0, new_t1 = t0, t1

            orig_dur = max(t1 - t0, 1e-4)
            new_dur = max(new_t1 - new_t0, 1e-4)
            new_syls = []
            for s in w["syllables"]:
                rel0 = float(np.clip((s["start"] - t0) / orig_dur, 0.0, 1.0))
                rel1 = float(np.clip((s["end"] - t0) / orig_dur, 0.0, 1.0))
                new_syls.append({
                    "text": s["text"],
                    "stress": int(s["stress"]),
                    "start": float(new_t0 + rel0 * new_dur),
                    "end": float(new_t0 + rel1 * new_dur),
                })

            new_words.append({
                "word": w["word"],
                "start": float(new_t0),
                "end": float(new_t1),
                "syllables": new_syls,
            })
        refined_lines.append(new_words)
    return refined_lines


def regroup_lines_by_max_duration(
    aligned_lines: list[list[dict]],
    max_line_sec: float,
) -> list[list[dict]]:
    flat_words = [w for line in aligned_lines for w in line if w]
    if not flat_words:
        return aligned_lines

    limit = max(0.3, float(max_line_sec))
    grouped: list[list[dict]] = []
    current_line: list[dict] = []
    line_start = float(flat_words[0]["start"])

    for w in flat_words:
        w_start = float(w["start"])
        w_end = float(w["end"])
        if current_line and (w_end - line_start) > limit:
            grouped.append(current_line)
            current_line = [w]
            line_start = w_start
        else:
            current_line.append(w)

    if current_line:
        grouped.append(current_line)
    return grouped


def _svg_escape(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_svg_prosody_html(
    wav_bytes: bytes,
    aligned_lines: list[list[dict]],
    prosody: dict,
    title_text: str = "",
    intent_note: str = "",
    key_ipa: list[dict] | None = None,
    x_scale: float = 1.0,
    pitch_y_scale: float = 1.0,
    wave_y_scale: float = 1.5,
    font_px: int = 26,
    show_pitch: bool = True,
    show_wave: bool = True,
    show_text: bool = True,
    show_ipa: bool = False,
    ninja_sequence: list[float] | None = None,
    standalone_page: bool = False,
) -> str:
    snapped_lines = refine_word_boundaries_by_energy(aligned_lines, prosody)
    valid_lines = [lw for lw in snapped_lines if lw]
    n_lines = max(1, len(valid_lines))
    seq = ninja_sequence if ninja_sequence else FIXED_NINJA_SEQUENCE

    line_spans = []
    for lw in valid_lines:
        t0 = max(0.0, lw[0]["start"] - 0.05)
        t1 = lw[-1]["end"] + 0.06
        line_spans.append((t0, t1, max(0.2, t1 - t0)))
    max_dur = max((sp[2] for sp in line_spans), default=1.0)

    base_plot_w = 960.0 * float(x_scale)
    left_m = 74.0
    right_m = 28.0
    vb_w = int(round(left_m + base_plot_w + right_m))
    px_per_sec = base_plot_w / max(max_dur, 0.5)

    has_scope_lane = bool(show_pitch or show_wave)
    y_span = 110.0 * float(pitch_y_scale)
    wave_amp_px = 58.0 * float(wave_y_scale)
    text_block_h = (font_px * 2.35 + 16.0) if show_text else 12.0
    row_h = (y_span + text_block_h + 34.0) if has_scope_lane else (text_block_h + 30.0)
    top_pad = 44.0 if (title_text or (intent_note and show_text)) else 14.0
    vb_h = int(round(top_pad + row_h * n_lines + 16.0))

    p_times = np.asarray(prosody["times"], dtype=float)
    p_norm = np.asarray(prosody["norm_pitch"], dtype=float)
    p_voiced = np.asarray(prosody.get("voiced_mask", np.ones_like(p_times, dtype=bool)), dtype=bool)
    s_times = np.asarray(prosody["sample_times"], dtype=float)
    s_amps = np.asarray(prosody["norm_samples"], dtype=float)
    hz_lo, hz_mid, hz_hi = prosody.get("hz_bounds", (75.0, 150.0, 300.0))
    norm_mid = float(prosody.get("norm_mid", 0.5))

    svg_parts: list[str] = []
    js_lines: list[dict] = []
    js_words: list[dict] = []

    if title_text:
        svg_parts.append(
            f'<text x="{left_m}" y="16" font-size="12" font-weight="600" fill="#495057">{_svg_escape(title_text)}</text>'
        )
    if intent_note and show_text:
        svg_parts.append(
            f'<text class="text-layer" x="{left_m}" y="32" font-size="11.5" font-style="italic" fill="#1E8494">'
            f'Intent: {_svg_escape(intent_note)}</text>'
        )

    for l_idx, (line_words, (t_start, t_end, _)) in enumerate(zip(valid_lines, line_spans)):
        y_base = top_pad + l_idx * row_h
        y_floor = (y_base + y_span + 14.0) if has_scope_lane else (y_base + 18.0)
        y_text_top_row = y_floor + font_px + 8.0
        y_text_bot_row = y_text_top_row + font_px * 1.18

        def t_to_x(t_val: float, _t0: float = t_start) -> float:
            return left_m + (t_val - _t0) * px_per_sec

        x0 = t_to_x(t_start)
        x1 = t_to_x(t_end)
        badge_y = (y_floor - y_span * 0.45) if has_scope_lane else (y_base + row_h * 0.45)

        svg_parts.append(
            f'<circle cx="20" cy="{badge_y:.1f}" r="11" fill="#1E8494"/>'
            f'<text x="20" y="{badge_y + 0.5:.1f}" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle" dominant-baseline="middle">{l_idx + 1}</text>'
        )

        box_top = (y_floor - y_span - 8.0) if has_scope_lane else (y_base + 6.0)
        box_bot = (y_text_bot_row + 8.0) if show_text else (y_floor + 8.0)
        focus_intervals: list[tuple[float, float]] = []

        # 1. Background: Word boundary boxes drawn FIRST
        for w_i, w_item in enumerate(line_words):
            wx0 = t_to_x(float(w_item["start"]))
            wx1 = t_to_x(float(w_item["end"]))
            box_w = max(4.0, wx1 - wx0)
            syls = w_item.get("syllables", [])
            has_nuc = any(s.get("stress") == 2 for s in syls)
            for s in syls:
                if s.get("stress") == 2:
                    focus_intervals.append((float(s["start"]) - 0.015, float(s["end"]) + 0.015))

            fill_c = "#FFF4EC" if has_nuc else ("#F8F9FA" if w_i % 2 == 0 else "#FFFFFF")
            stroke_c = "#F4A261" if has_nuc else "#CED4DA"
            svg_parts.append(
                f'<rect class="word-box" data-t0="{float(w_item["start"]):.4f}" '
                f'x="{wx0:.1f}" y="{box_top:.1f}" width="{box_w:.1f}" height="{max(6.0, box_bot - box_top):.1f}" '
                f'fill="{fill_c}" stroke="{stroke_c}" stroke-width="0.9" fill-opacity="0.82" style="cursor:pointer;"/>'
            )

        # 2. Midground: Horizontal reference lines drawn ABOVE word boxes
        if has_scope_lane:
            y_top = y_floor - y_span
            y_mid = y_floor - y_span * norm_mid
            y_flat_zero = y_floor - y_span * 0.5
            pitch_disp = "inline" if show_pitch else "none"
            flat_disp = "inline" if (not show_pitch and show_wave) else "none"

            svg_parts.append(
                f'<g class="pitch-ref-layer" style="display:{pitch_disp};">'
                f'<line x1="{x0:.1f}" y1="{y_top:.1f}" x2="{x1:.1f}" y2="{y_top:.1f}" stroke="#CED4DA" stroke-width="1.0" stroke-dasharray="2,3"/>'
                f'<line x1="{x0:.1f}" y1="{y_mid:.1f}" x2="{x1:.1f}" y2="{y_mid:.1f}" stroke="#ADB5BD" stroke-width="1.1" stroke-dasharray="4,4"/>'
                f'<line x1="{x0:.1f}" y1="{y_floor:.1f}" x2="{x1:.1f}" y2="{y_floor:.1f}" stroke="#CED4DA" stroke-width="1.1"/>'
                f'<text x="{x0 - 6:.1f}" y="{y_top:.1f}" font-size="9.5" fill="#868E96" text-anchor="end" dominant-baseline="middle">{hz_hi:.0f}Hz</text>'
                f'<text x="{x0 - 6:.1f}" y="{y_mid:.1f}" font-size="10" font-weight="700" fill="#495057" text-anchor="end" dominant-baseline="middle">{hz_mid:.0f}Hz</text>'
                f'<text x="{x0 - 6:.1f}" y="{y_floor:.1f}" font-size="9.5" fill="#868E96" text-anchor="end" dominant-baseline="middle">{hz_lo:.0f}Hz</text>'
                f'</g>'
                f'<g class="flat-ref-layer" style="display:{flat_disp};">'
                f'<line x1="{x0:.1f}" y1="{y_flat_zero:.1f}" x2="{x1:.1f}" y2="{y_flat_zero:.1f}" stroke="#ADB5BD" stroke-width="1.1" stroke-dasharray="4,4"/>'
                f'<text x="{x0 - 6:.1f}" y="{y_flat_zero:.1f}" font-size="9.5" fill="#868E96" text-anchor="end" dominant-baseline="middle">0</text>'
                f'</g>'
            )

        # 3. Foreground: Word labels + Soundwave + Pitch curve
        tier_right_x = [-1e9, -1e9]
        for w_item in line_words:
            wx0 = t_to_x(float(w_item["start"]))
            wx1 = t_to_x(float(w_item["end"]))
            wx_mid = 0.5 * (wx0 + wx1)
            syls = w_item.get("syllables", [])
            has_nuc = any(s.get("stress") == 2 for s in syls)
            has_lex = any(s.get("stress") == 1 for s in syls)

            if show_text:
                w_text = w_item["word"]
                w_color = "#F26419" if has_nuc else ("#2B2D42" if has_lex else "#6C757D")
                w_weight = "700" if (has_nuc or has_lex) else "400"
                w_size = float(font_px) + (2.0 if has_nuc else 0.0)

                est_half_w = 0.5 * len(w_text) * (w_size * 0.58) + 5.0
                left_edge = wx_mid - est_half_w
                right_edge = wx_mid + est_half_w

                if left_edge > tier_right_x[0]:
                    chosen_tier = 0
                elif left_edge > tier_right_x[1]:
                    chosen_tier = 1
                else:
                    chosen_tier = 0 if tier_right_x[0] <= tier_right_x[1] else 1

                tier_right_x[chosen_tier] = right_edge
                y_word = y_text_top_row if chosen_tier == 0 else y_text_bot_row

                svg_parts.append(
                    f'<text class="word-label text-layer" data-t0="{float(w_item["start"]):.4f}" data-t1="{float(w_item["end"]):.4f}" '
                    f'x="{wx_mid:.1f}" y="{y_word:.1f}" font-size="{w_size:.1f}" font-weight="{w_weight}" '
                    f'fill="{w_color}" text-anchor="middle" dominant-baseline="auto" style="cursor:pointer;">'
                    f'{_svg_escape(w_text)}</text>'
                )

            js_words.append({
                "t0": float(w_item["start"]),
                "t1": float(w_item["end"]),
                "x0": float(wx0),
                "x1": float(wx1),
                "y0": float(box_top),
                "y1": float(box_bot),
            })

        if has_scope_lane:
            w_mask = (s_times >= t_start) & (s_times <= t_end)
            if np.sum(w_mask) > 10:
                wt = s_times[w_mask]
                wa = s_amps[w_mask]
                step = max(1, len(wt) // 5000)
                wt_s = wt[::step]
                wa_s = wa[::step]
                p_at_w = np.interp(wt_s, p_times, p_norm)
                wx_s = left_m + (wt_s - t_start) * px_per_sec

                wy_pitch_mod = (y_floor - y_span * p_at_w) - wave_amp_px * wa_s
                y_flat_center = y_floor - y_span * 0.5
                wy_flat = y_flat_center - wave_amp_px * wa_s

                d_wave_mod = " ".join(
                    f"{'M' if k == 0 else 'L'}{wx_s[k]:.1f},{wy_pitch_mod[k]:.1f}"
                    for k in range(len(wx_s))
                )
                d_wave_flat = " ".join(
                    f"{'M' if k == 0 else 'L'}{wx_s[k]:.1f},{wy_flat[k]:.1f}"
                    for k in range(len(wx_s))
                )
                mod_disp = "inline" if (show_wave and show_pitch) else "none"
                flat_w_disp = "inline" if (show_wave and not show_pitch) else "none"
                svg_parts.append(
                    f'<path class="wave-mod-layer" d="{d_wave_mod}" fill="none" stroke="#495057" stroke-width="0.75" stroke-opacity="0.62" style="display:{mod_disp};"/>'
                    f'<path class="wave-flat-layer" d="{d_wave_flat}" fill="none" stroke="#1E8494" stroke-width="0.85" stroke-opacity="0.78" style="display:{flat_w_disp};"/>'
                )

            p_mask = (p_times >= t_start) & (p_times <= t_end)
            if np.sum(p_mask) > 2:
                pt_s = p_times[p_mask]
                px_s = left_m + (pt_s - t_start) * px_per_sec
                py_s = y_floor - y_span * p_norm[p_mask]
                pv_s = p_voiced[p_mask]
                pitch_g_disp = "inline" if show_pitch else "none"

                pitch_segs = [f'<g class="pitch-curve-layer" style="display:{pitch_g_disp};">']
                for k in range(len(pt_s) - 1):
                    tm = 0.5 * (pt_s[k] + pt_s[k + 1])
                    is_nuc = any(f0 <= tm <= f1 for f0, f1 in focus_intervals)
                    col = "#F26419" if is_nuc else "#1E8494"
                    dash = "" if (pv_s[k] and pv_s[k + 1]) else ' stroke-dasharray="4,4" stroke-opacity="0.5"'
                    pitch_segs.append(
                        f'<line x1="{px_s[k]:.1f}" y1="{py_s[k]:.1f}" x2="{px_s[k+1]:.1f}" y2="{py_s[k+1]:.1f}" '
                        f'stroke="{col}" stroke-width="2.2" stroke-linecap="round"{dash}/>'
                    )
                pitch_segs.append("</g>")
                svg_parts.append("".join(pitch_segs))

        p_mask = (p_times >= t_start) & (p_times <= t_end)
        if np.sum(p_mask) > 1:
            pt_s = p_times[p_mask]
            px_s = left_m + (pt_s - t_start) * px_per_sec
            py_s = y_floor - y_span * p_norm[p_mask]
            y_flat_center = y_floor - y_span * 0.5
            svg_parts.append(
                f'<line id="ph_line_{l_idx}" x1="{x0:.1f}" y1="{box_top:.1f}" x2="{x0:.1f}" y2="{box_bot:.1f}" '
                f'stroke="#D90429" stroke-width="1.4" stroke-opacity="0.55" visibility="hidden"/>'
                f'<circle id="ph_dot_{l_idx}" cx="{px_s[0]:.1f}" cy="{py_s[0]:.1f}" r="5.5" '
                f'fill="#D90429" stroke="#FFFFFF" stroke-width="1.8" visibility="hidden"/>'
            )
            js_lines.append({
                "idx": l_idx,
                "t0": float(t_start),
                "t1": float(t_end),
                "ts": [round(float(v), 4) for v in pt_s],
                "xs": [round(float(v), 2) for v in px_s],
                "ys": [round(float(v), 2) for v in py_s],
                "y_flat": round(float(y_flat_center), 2),
            })

    b64_wav = base64.b64encode(wav_bytes).decode("ascii")
    ipa_block = ""
    if key_ipa:
        cards = "".join(
            f"<div class='ipa-card'><b>{_svg_escape(it.get('word', ''))}</b> "
            f"<code>{_svg_escape(it.get('ipa', ''))}</code>"
            f"<div class='ipa-tip'>{_svg_escape(it.get('tip', ''))}</div></div>"
            for it in key_ipa
        )
        ipa_disp = "block" if show_ipa else "none"
        ipa_block = (
            f"<div id='pt_ipa_wrap' class='ipa-wrap text-layer' style='display:{ipa_disp};'>"
            f"<div class='ipa-title'>Key Vocabulary IPA</div><div class='ipa-grid'>{cards}</div></div>"
        )

    svg_css_width = f"{max(20, int(round(float(x_scale) * 100)))}%"
    svg_markup = (
        f'<svg id="pt_svg" viewBox="0 0 {vb_w} {vb_h}" '
        f'style="display:block;width:{svg_css_width};min-width:{svg_css_width};height:auto;background:#FFFFFF;border-radius:6px;">'
        + "".join(svg_parts)
        + "</svg>"
    )

    chk_pitch = "checked" if show_pitch else ""
    chk_wave = "checked" if show_wave else ""
    chk_text = "checked" if show_text else ""
    seq_label = f"{seq[0]:.1f}x×3 → {seq[3]:.1f}x..{seq[-1]:.1f}x ({len(seq)} steps)"

    body_html = f"""
    <div class="pt-card">
      <div class="pt-controls">
        <audio id="pt_audio" controls src="data:audio/wav;base64,{b64_wav}"></audio>
        <button id="pt_ninja_btn" type="button" class="ninja-btn">🥷 Play Ninja</button>
        <span id="pt_ninja_status" class="ninja-status">Ready ({seq_label})</span>
      </div>
      <div class="pt-toggles">
        <label><input type="checkbox" id="chk_pitch" {chk_pitch}> Pitch</label>
        <label><input type="checkbox" id="chk_wave" {chk_wave}> Soundwave</label>
        <label><input type="checkbox" id="chk_text" {chk_text}> Text</label>
      </div>
      <div class="pt-svg-stage">{svg_markup}</div>
      {ipa_block}
    </div>
    <script>
    (() => {{
      const audio = document.getElementById("pt_audio");
      const svg = document.getElementById("pt_svg");
      const ninjaBtn = document.getElementById("pt_ninja_btn");
      const ninjaStatus = document.getElementById("pt_ninja_status");
      const chkPitch = document.getElementById("chk_pitch");
      const chkWave = document.getElementById("chk_wave");
      const chkText = document.getElementById("chk_text");
      const ipaWrap = document.getElementById("pt_ipa_wrap");

      const LINES = {json.dumps(js_lines)};
      const WORDS = {json.dumps(js_words)};
      const NINJA_SEQ = {json.dumps(seq)};

      let ninjaActive = false;
      let ninjaStep = 0;
      let userTextPref = chkText ? chkText.checked : true;

      function applyLayerVisibility() {{
        const pOn = chkPitch ? chkPitch.checked : true;
        const wOn = chkWave ? chkWave.checked : true;
        const tOn = chkText ? chkText.checked : true;

        svg.querySelectorAll(".pitch-curve-layer, .pitch-ref-layer").forEach(el => {{
          el.style.display = pOn ? "inline" : "none";
        }});
        svg.querySelectorAll(".flat-ref-layer").forEach(el => {{
          el.style.display = (!pOn && wOn) ? "inline" : "none";
        }});
        svg.querySelectorAll(".wave-mod-layer").forEach(el => {{
          el.style.display = (wOn && pOn) ? "inline" : "none";
        }});
        svg.querySelectorAll(".wave-flat-layer").forEach(el => {{
          el.style.display = (wOn && !pOn) ? "inline" : "none";
        }});
        svg.querySelectorAll(".text-layer").forEach(el => {{
          el.style.display = tOn ? "inline" : "none";
        }});
        if (ipaWrap) {{
          ipaWrap.style.display = (tOn && {json.dumps(bool(show_ipa))}) ? "block" : "none";
        }}
      }}

      if (chkPitch) chkPitch.addEventListener("change", applyLayerVisibility);
      if (chkWave) chkWave.addEventListener("change", applyLayerVisibility);
      if (chkText) chkText.addEventListener("change", () => {{
        userTextPref = chkText.checked;
        applyLayerVisibility();
      }});

      function stopNinja(statusMsg) {{
        ninjaActive = false;
        ninjaBtn.textContent = "🥷 Play Ninja";
        ninjaBtn.classList.remove("active");
        audio.playbackRate = 1.0;
        if (chkText) {{
          chkText.checked = userTextPref;
          applyLayerVisibility();
        }}
        if (statusMsg) ninjaStatus.textContent = statusMsg;
      }}

      function runNinjaStep(idx) {{
        if (!ninjaActive) return;
        if (idx >= NINJA_SEQ.length) {{
          stopNinja("✅ Ninja Complete!");
          return;
        }}
        ninjaStep = idx;
        const rate = NINJA_SEQ[idx];
        const hideSub = rate >= 1.0;
        if (chkText) {{
          chkText.checked = hideSub ? false : userTextPref;
          applyLayerVisibility();
        }}
        ninjaStatus.textContent = `Step ${{idx + 1}}/${{NINJA_SEQ.length}} · ${{rate.toFixed(1)}}x · ${{hideSub ? "Subtitles OFF" : "Subtitles ON"}}`;
        audio.playbackRate = rate;
        audio.currentTime = 0;
        audio.play();
        requestAnimationFrame(syncVisuals);
      }}

      ninjaBtn.addEventListener("click", () => {{
        if (ninjaActive) {{
          audio.pause();
          stopNinja("Stopped");
        }} else {{
          userTextPref = chkText ? chkText.checked : true;
          ninjaActive = true;
          ninjaBtn.textContent = "⏹ Stop Ninja";
          ninjaBtn.classList.add("active");
          runNinjaStep(0);
        }}
      }});

      audio.addEventListener("ended", () => {{
        if (ninjaActive) {{
          setTimeout(() => runNinjaStep(ninjaStep + 1), 350);
        }}
      }});

      function interpXY(line, t) {{
        const ts = line.ts;
        if (!ts || ts.length === 0) return null;
        if (t <= ts[0]) return {{ x: line.xs[0], y: line.ys[0] }};
        if (t >= ts[ts.length - 1]) return {{ x: line.xs[ts.length - 1], y: line.ys[ts.length - 1] }};
        let lo = 0, hi = ts.length - 1;
        while (hi - lo > 1) {{
          const mid = (lo + hi) >> 1;
          if (ts[mid] <= t) lo = mid; else hi = mid;
        }}
        const a = (t - ts[lo]) / Math.max(ts[hi] - ts[lo], 1e-6);
        return {{
          x: line.xs[lo] + a * (line.xs[hi] - line.xs[lo]),
          y: line.ys[lo] + a * (line.ys[hi] - line.ys[lo])
        }};
      }}

      function syncVisuals() {{
        const t = audio.currentTime || 0;
        const pOn = chkPitch ? chkPitch.checked : true;
        LINES.forEach(ln => {{
          const lineEl = document.getElementById("ph_line_" + ln.idx);
          const dotEl = document.getElementById("ph_dot_" + ln.idx);
          if (!lineEl || !dotEl) return;
          if (t >= ln.t0 && t <= ln.t1) {{
            const pt = interpXY(ln, t);
            if (pt) {{
              lineEl.setAttribute("x1", pt.x);
              lineEl.setAttribute("x2", pt.x);
              lineEl.setAttribute("visibility", "visible");
              dotEl.setAttribute("cx", pt.x);
              dotEl.setAttribute("cy", pOn ? pt.y : ln.y_flat);
              dotEl.setAttribute("visibility", "visible");
            }}
          }} else {{
            lineEl.setAttribute("visibility", "hidden");
            dotEl.setAttribute("visibility", "hidden");
          }}
        }});

        svg.querySelectorAll(".word-label").forEach(el => {{
          const w0 = parseFloat(el.getAttribute("data-t0") || "0");
          const w1 = parseFloat(el.getAttribute("data-t1") || "0");
          if (!audio.paused && t >= w0 && t <= w1) {{
            el.setAttribute("text-decoration", "underline");
          }} else {{
            el.removeAttribute("text-decoration");
          }}
        }});

        if (!audio.paused && !audio.ended) {{
          requestAnimationFrame(syncVisuals);
        }}
      }}

      svg.addEventListener("click", (ev) => {{
        const ctm = svg.getScreenCTM();
        if (!ctm) return;
        const pt = svg.createSVGPoint();
        pt.x = ev.clientX;
        pt.y = ev.clientY;
        const loc = pt.matrixTransform(ctm.inverse());
        for (const w of WORDS) {{
          if (loc.x >= w.x0 && loc.x <= w.x1 && loc.y >= w.y0 && loc.y <= w.y1) {{
            if (ninjaActive) stopNinja("Ready");
            audio.currentTime = Math.max(0, w.t0 - 0.02);
            audio.play();
            requestAnimationFrame(syncVisuals);
            return;
          }}
        }}
      }});

      ["play", "timeupdate", "seeked", "pause", "ended"].forEach(evName => {{
        audio.addEventListener(evName, syncVisuals);
      }});
      applyLayerVisibility();
      syncVisuals();
    }})();
    </script>
    """

    style_css = """
    <style>
      body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 6px; background: #f8f9fa; }
      .pt-card { background: #ffffff; border: 1px solid #dee2e6; border-radius: 8px; padding: 10px; }
      .pt-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 6px; }
      .pt-controls audio { flex: 1 1 260px; height: 34px; }
      .ninja-btn { padding: 6px 14px; border-radius: 6px; border: 1px solid #1E8494; background: #1E8494; color: #fff; font-weight: 600; font-size: 13px; cursor: pointer; }
      .ninja-btn.active { background: #D90429; border-color: #D90429; }
      .ninja-status { font-size: 12px; color: #495057; font-weight: 500; }
      .pt-toggles { display: flex; gap: 14px; font-size: 12px; color: #495057; margin-bottom: 6px; }
      .pt-toggles label { cursor: pointer; display: inline-flex; align-items: center; gap: 4px; }
      .pt-svg-stage { width: 100%; overflow-x: auto; }
      .ipa-wrap { margin-top: 8px; }
      .ipa-title { font-size: 12px; font-weight: 600; color: #495057; margin-bottom: 4px; }
      .ipa-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 6px; }
      .ipa-card { padding: 6px 8px; background: #f8f9fa; border: 1px solid #e9ecef; border-radius: 6px; font-size: 13px; }
      .ipa-tip { font-size: 12px; color: #495057; margin-top: 2px; }
    </style>
    """

    if standalone_page:
        safe_title = _svg_escape(title_text or "Prosody Tutor Handout")
        return (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{safe_title}</title>{style_css}</head><body>{body_html}</body></html>"
        )
    return f"{style_css}{body_html}"


def main() -> None:
    st.title("🎙️ Prosody Tutor (Local)")
    st.session_state.setdefault("tutor_cache", {})
    st.session_state.setdefault("tutor_analysis_cache", {})
    st.session_state.setdefault("tutor_active_key", "")
    st.session_state.setdefault("whisper_draft_text", "")

    has_g = bool(resolve_api_key("GEMINI_API_KEY"))
    has_e = bool(resolve_api_key("ELEVENLABS_API_KEY"))
    byok_g = ""
    byok_e = ""
    if not (has_g and has_e):
        with st.expander("⚠️ .env に未設定の API Key を一時入力", expanded=True):
            c1, c2 = st.columns(2)
            byok_g = c1.text_input("GEMINI_API_KEY", type="password", key="tutor_byok_g")
            byok_e = c2.text_input("ELEVENLABS_API_KEY", type="password", key="tutor_byok_e")

    origin_mode = st.radio(
        "入力の起点",
        options=["1. テキスト起点（Voice メニュー）", "2. 音声起点（テキスト入力 / Whisper）"],
        horizontal=True,
        key="tutor_origin_mode",
    )

    context_hint = st.text_input(
        "ニュアンス・状況メモ（任意）",
        value="Contrasting what was ordered vs. what was actually requested.",
        key="tutor_ctx",
    )

    if origin_mode.startswith("1."):
        col_txt, col_voice = st.columns([2.4, 1.6])
        with col_txt:
            sample_text = st.text_area(
                "例文を入力（1〜2文・短め推奨）",
                value="I didn't order the spicy one. I asked for the mild version.",
                height=90,
                max_chars=320,
                key="tutor_text_origin",
            )
        with col_voice:
            st.markdown("**Voice メニュー**")
            accent_group = st.radio(
                "アクセント",
                options=list(VOICE_CATALOG.keys()),
                horizontal=True,
                key="tutor_accent",
            )
            voices_in_accent = VOICE_CATALOG[accent_group]
            voice_label = st.selectbox(
                "話者",
                options=list(voices_in_accent.keys()),
                key="tutor_voice",
            )

        if st.button("生成して解析", type="primary", use_container_width=True, key="btn_generate_analyze"):
            txt = sample_text.strip()
            if not txt:
                st.warning("例文を入力してください。")
            else:
                vid = voices_in_accent[voice_label]
                key_hash = hashlib.sha256(f"tts|{txt}|{vid}|{context_hint}".encode()).hexdigest()[:16]
                if key_hash not in st.session_state["tutor_cache"]:
                    try:
                        with st.spinner(f"Gemini ({GEMINI_MODEL_ID}) で強勢・IPA を解析中..."):
                            plan = analyze_prosody_and_ipa(txt, accent_group, context_hint, byok_g)
                        with st.spinner(f"ElevenLabs ({ELEVENLABS_MODEL_ID}) で音声を生成中..."):
                            raw_wav = synthesize_with_voice_id(txt, vid, elevenlabs_api_key=byok_e)
                        st.session_state["tutor_cache"][key_hash] = {
                            "text": txt,
                            "accent": accent_group,
                            "voice_label": voice_label,
                            "plan": plan,
                            "raw_wav": raw_wav,
                        }
                    except Exception as err:
                        st.error(f"エラー: {err}")
                        st.stop()
                st.session_state["tutor_active_key"] = key_hash

    else:
        col_audio, col_sub = st.columns([2.0, 2.0])
        with col_audio:
            uploaded_audio = st.file_uploader(
                "音声ファイルをドロップ / 選択",
                type=["wav", "mp3", "m4a", "ogg", "flac"],
                key="tutor_audio_upload",
            )
            audio_sub_mode = st.radio(
                "テキスト取得方法",
                options=["2-1. テキスト入力", "2-2. 音声から Whisper"],
                horizontal=True,
                key="tutor_audio_sub_mode",
            )
            ipa_accent = st.selectbox(
                "IPA 基準アクセント",
                options=list(VOICE_CATALOG.keys()),
                key="tutor_audio_ipa_accent",
            )

        with col_sub:
            if audio_sub_mode.startswith("2-2."):
                whisper_size = st.selectbox(
                    "Whisper モデルサイズ",
                    options=["tiny", "base", "small"],
                    index=1,
                    key="tutor_whisper_size",
                )
                if st.button("Whisper で文字起こし", use_container_width=True, key="btn_whisper_transcribe"):
                    if not uploaded_audio:
                        st.warning("先に音声ファイルをドロップまたは選択してください。")
                    else:
                        try:
                            with st.spinner("WAV 変換と Whisper 文字起こし中..."):
                                wav_tmp = uploaded_audio_to_wav_bytes(uploaded_audio)
                                st.session_state["whisper_draft_text"] = transcribe_wav_with_whisper(wav_tmp, whisper_size)
                        except Exception as err:
                            st.error(f"Whisper 文字起こしエラー: {err}")

                sample_text = st.text_area(
                    "文字起こし結果（必要なら修正可）",
                    value=st.session_state["whisper_draft_text"],
                    height=85,
                    max_chars=320,
                    key="tutor_text_whisper",
                )
                st.session_state["whisper_draft_text"] = sample_text
            else:
                sample_text = st.text_area(
                    "テキスト入力（音声に対応する英文）",
                    value=st.session_state["whisper_draft_text"] or "I didn't order the spicy one. I asked for the mild version.",
                    height=115,
                    max_chars=320,
                    key="tutor_text_manual",
                )

        if st.button("音声とテキストで解析", type="primary", use_container_width=True, key="btn_analyze_upload"):
            txt = sample_text.strip()
            if not uploaded_audio:
                st.warning("先に音声ファイルをドロップまたは選択してください。")
            elif not txt:
                st.warning("英文テキストを入力するか、Whisper で文字起こししてください。")
            else:
                up_bytes = uploaded_audio.getvalue()
                up_hash = hashlib.sha256(up_bytes).hexdigest()[:12]
                key_hash = hashlib.sha256(f"up|{txt}|{ipa_accent}|{context_hint}|{up_hash}".encode()).hexdigest()[:16]
                if key_hash not in st.session_state["tutor_cache"]:
                    try:
                        with st.spinner(f"Gemini ({GEMINI_MODEL_ID}) で強勢・IPA を解析中..."):
                            plan = analyze_prosody_and_ipa(txt, ipa_accent, context_hint, byok_g)
                        with st.spinner("アップロード音声を WAV 変換中..."):
                            raw_wav = uploaded_audio_to_wav_bytes(uploaded_audio)
                        st.session_state["tutor_cache"][key_hash] = {
                            "text": txt,
                            "accent": ipa_accent,
                            "voice_label": f"Uploaded ({uploaded_audio.name})",
                            "plan": plan,
                            "raw_wav": raw_wav,
                        }
                    except Exception as err:
                        st.error(f"アップロード解析エラー: {err}")
                        st.stop()
                st.session_state["tutor_active_key"] = key_hash

    active = st.session_state["tutor_cache"].get(st.session_state["tutor_active_key"])
    if not active:
        return

    st.divider()

    raw_wav = active["raw_wav"]
    full_dur = get_wav_duration(raw_wav)

    st.markdown("**音声全体バー & 練習区間（start 〜 end / 最長30秒）**")
    st.audio(raw_wav, format="audio/wav")

    # Initialize or clamp window slider values before rendering the synced overview SVG
    st.session_state.setdefault("tutor_window", (0.0, float(round(min(full_dur, MAX_WINDOW_SEC), 2))))
    cur_s, cur_e = st.session_state["tutor_window"]
    cur_s = max(0.0, min(float(cur_s), float(round(full_dur, 2))))
    cur_e = max(cur_s, min(float(cur_e), float(round(full_dur, 2))))
    if (cur_e - cur_s) > MAX_WINDOW_SEC:
        cur_e = round(cur_s + MAX_WINDOW_SEC, 2)
    st.session_state["tutor_window"] = (cur_s, cur_e)

    render_overview_soundwave_svg(raw_wav, win_start=cur_s, win_end=cur_e, height_px=68)

    win_start, win_end = st.slider(
        "区間 (秒)",
        min_value=0.0,
        max_value=float(round(full_dur, 2)),
        step=0.05,
        key="tutor_window",
    )
    if (win_end - win_start) > MAX_WINDOW_SEC:
        win_end = round(win_start + MAX_WINDOW_SEC, 2)
        st.caption(f"最長 {MAX_WINDOW_SEC:.0f} 秒に制限して切り出しています（終了: {win_end:.2f}s）。")

    dl_col1, dl_col2 = st.columns(2)
    dl_col1.download_button(
        label="🔊 全体 WAV をダウンロード",
        data=raw_wav,
        file_name=f"prosody_full_{st.session_state['tutor_active_key']}.wav",
        mime="audio/wav",
        use_container_width=True,
        key="btn_dl_full_wav",
    )

    # Row 1: Layer toggles + Speed
    r1_c1, r1_c2, r1_c3, r1_c4, r1_c5 = st.columns([0.65, 0.85, 0.65, 0.85, 1.4])
    show_pitch = r1_c1.toggle("Pitch", value=True, key="tog_pitch")
    show_wave = r1_c2.toggle("Soundwave", value=True, key="tog_wave")
    show_text = r1_c3.toggle("Text", value=True, key="tog_text")
    show_ipa = r1_c4.toggle("IPA symbols", value=False, key="tog_ipa")
    speed = r1_c5.select_slider(
        "基準再生速度（プレビュー連動）",
        options=SPEED_OPTIONS,
        value=1.0,
        key="tutor_speed",
    )

    # Row 2: Independent Pitch/Wave vertical scales, X-scale, font size, line duration
    r2_c1, r2_c2, r2_c3, r2_c4, r2_c5 = st.columns(5)
    x_scale = r2_c1.slider(
        "横スケール",
        min_value=0.1,
        max_value=3.0,
        value=1.0,
        step=0.1,
        key="tutor_x_scale",
    )
    pitch_y_scale = r2_c2.slider(
        "Pitch縦スケール",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1,
        key="tutor_pitch_y_scale",
    )
    wave_y_scale = r2_c3.slider(
        "音波縦スケール",
        min_value=0.2,
        max_value=3.0,
        value=1.5,
        step=0.1,
        key="tutor_wave_y_scale",
    )
    font_px = r2_c4.slider(
        "文字サイズ",
        min_value=14,
        max_value=40,
        value=26,
        step=1,
        key="tutor_font_px",
    )
    max_line_sec = r2_c5.slider(
        "1行の長さ(秒)",
        min_value=0.6,
        max_value=6.0,
        value=2.0,
        step=0.1,
        key="tutor_max_line_sec",
    )

    window_wav = adjust_speed_and_slice_wav(raw_wav, win_start, win_end, speed)

    dl_col2.download_button(
        label=f"✂️ プレビュー区間 WAV をダウンロード ({speed:.1f}x)",
        data=window_wav,
        file_name=f"prosody_clip_{st.session_state['tutor_active_key']}_{speed:.1f}x.wav",
        mime="audio/wav",
        use_container_width=True,
        key="btn_dl_clip_wav",
    )

    plan = active["plan"]
    if show_pitch or show_wave or show_text or show_ipa:
        try:
            analysis_key = f"{st.session_state['tutor_active_key']}|{win_start:.2f}|{win_end:.2f}|{speed:.1f}"
            cached_analysis = st.session_state["tutor_analysis_cache"].get(analysis_key)
            if cached_analysis is None:
                aligned_lines = align_syllables_mms_fa(window_wav, plan)
                gated_prosody = extract_radical_prosody_gated_bytes(window_wav)
                cached_analysis = {
                    "aligned_lines": aligned_lines,
                    "gated_prosody": gated_prosody,
                }
                st.session_state["tutor_analysis_cache"][analysis_key] = cached_analysis

            regrouped_lines = regroup_lines_by_max_duration(
                cached_analysis["aligned_lines"],
                max_line_sec=max_line_sec,
            )

            hdr_title = f"{active['accent']} / {active['voice_label']} ({win_start:.2f}–{win_end:.2f}s, {speed:.1f}x)"
            preview_html = build_svg_prosody_html(
                wav_bytes=window_wav,
                aligned_lines=regrouped_lines,
                prosody=cached_analysis["gated_prosody"],
                title_text=hdr_title,
                intent_note=plan.get("intent_note", ""),
                key_ipa=plan.get("key_ipa", []),
                x_scale=x_scale,
                pitch_y_scale=pitch_y_scale,
                wave_y_scale=wave_y_scale,
                font_px=font_px,
                show_pitch=show_pitch,
                show_wave=show_wave,
                show_text=show_text,
                show_ipa=show_ipa,
                ninja_sequence=FIXED_NINJA_SEQUENCE,
                standalone_page=False,
            )
            n_lines = max(1, len(regrouped_lines))
            est_h = int(max(660, (220 * pitch_y_scale if (show_pitch or show_wave) else 130) * n_lines + (150 if show_ipa else 120)))
            st.iframe(preview_html, height=est_h)

            handout_html = build_svg_prosody_html(
                wav_bytes=window_wav,
                aligned_lines=regrouped_lines,
                prosody=cached_analysis["gated_prosody"],
                title_text=hdr_title,
                intent_note=plan.get("intent_note", ""),
                key_ipa=plan.get("key_ipa", []),
                x_scale=x_scale,
                pitch_y_scale=pitch_y_scale,
                wave_y_scale=wave_y_scale,
                font_px=font_px,
                show_pitch=show_pitch,
                show_wave=show_wave,
                show_text=show_text,
                show_ipa=show_ipa,
                ninja_sequence=FIXED_NINJA_SEQUENCE,
                standalone_page=True,
            )
            st.download_button(
                label="📄 生徒配布用 HTML をダウンロード（Play Ninja 内蔵）",
                data=handout_html.encode("utf-8"),
                file_name=f"prosody_handout_{st.session_state['tutor_active_key']}.html",
                mime="text/html",
                use_container_width=True,
                key="btn_dl_handout_html",
            )
        except Exception as err:
            st.error(f"描画エラー: {err}")


if __name__ == "__main__":
    main()