"""
prosody_tutor_app.py: Local Streamlit App for Intonation / Prosody Coaching
Run with: streamlit run prosody_tutor_app.py
"""
import base64
from datetime import date, datetime
import hashlib
import io
import json
from pathlib import Path
import re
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
    extract_formants_bytes,
    extract_radical_prosody_gated_bytes,
    extract_sonogram_slice_png_b64,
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
# Models, Pricing, Paths, Accent / Voice Catalog & Fixed Ninja Sequence
# =====================================================================
GEMINI_MODEL_ID = "gemini-3.5-flash-lite"
ELEVENLABS_MODEL_ID = "eleven_turbo_v2_5"

GEMINI_INPUT_USD_PER_M = 0.30
GEMINI_OUTPUT_USD_PER_M = 2.50
APP_DIR = Path(__file__).resolve().parent
USAGE_LOG_PATH = APP_DIR / ".api_usage_log.json"
SNAPSHOT_DIR = APP_DIR / "saved_snapshots"

VOICE_CATALOG: dict[str, dict[str, str]] = {
    "US (Conversational)": {
        "Mark (US, M)": "1SM7GgM6IMuvQlz2BwM3",
        "Jessica (US, F)": "cgSgspJ2msm6clMCkdW9",
        "Adam (US, M)": "s3TPKV1kjDlVtZbl4Ksh",
    },
    "UK (Conversational)": {
        "Archer (UK, M)": "Fahco4VZzobUeiPqni1S",
        "Alana (UK, F)": "GNNHfA70qSrbkQtRy6bh",
        "Ollie (UK, M)": "jRAAK67SEFE9m7ci5DhD",
    },
}

MAX_WINDOW_SEC = 60.0
FIXED_NINJA_SEQUENCE = [0.6, 0.6, 0.6] + [round(0.7 + 0.1 * i, 1) for i in range(14)]

COMMON_WORD_IPA_FALLBACK: dict[str, str] = {
    "i": "/aɪ/",
    "didn't": "/ˈdɪd.ənt/",
    "order": "/ˈɔːr.dər/",
    "the": "/ðiː/",
    "spicy": "/ˈspaɪ.si/",
    "one": "/wʌn/",
    "asked": "/æskt/",
    "for": "/fər/",
    "mild": "/maɪld/",
    "version": "/ˈvɜːr.ʒən/",
    "of": "/əv/",
    "to": "/tə/",
    "a": "/ə/",
    "an": "/ən/",
    "and": "/ənd/",
    "but": "/bət/",
    "is": "/ɪz/",
    "was": "/wʌz/",
    "were": "/wɜːr/",
    "have": "/həv/",
    "has": "/həz/",
    "had": "/həd/",
    "in": "/ɪn/",
    "on": "/ɑːn/",
    "at": "/ət/",
    "it": "/ɪt/",
    "you": "/juː/",
    "we": "/wiː/",
    "they": "/ðeɪ/",
    "he": "/hiː/",
    "she": "/ʃiː/",
}


# =====================================================================
# Snapshot Serialization / Deserialization (Zero-API Save & Load)
# =====================================================================
def _serialize_prosody_dict(prosody: dict) -> dict:
    out: dict = {}
    for k, v in prosody.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (tuple, list)):
            out[k] = [float(x) if isinstance(x, (np.floating, float)) else x for x in v]
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def _deserialize_prosody_dict(raw_prosody: dict) -> dict:
    out: dict = {}
    float_keys = {"times", "norm_pitch", "norm_energy", "sample_times", "norm_samples"}
    for k, v in raw_prosody.items():
        if k in float_keys:
            out[k] = np.asarray(v, dtype=float)
        elif k == "voiced_mask":
            out[k] = np.asarray(v, dtype=bool)
        elif k == "hz_bounds" and isinstance(v, list):
            out[k] = tuple(float(x) for x in v)
        else:
            out[k] = v
    return out


def build_snapshot_json_bytes(
    active_entry: dict,
    win_start: float,
    win_end: float,
    aligned_lines: list[list[dict]],
    gated_prosody: dict,
    ui_settings: dict,
) -> bytes:
    payload = {
        "schema_version": 1,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "text": active_entry["text"],
        "accent": active_entry["accent"],
        "voice_label": active_entry["voice_label"],
        "plan": active_entry["plan"],
        "raw_wav_b64": base64.b64encode(active_entry["raw_wav"]).decode("ascii"),
        "window": {
            "start": round(float(win_start), 2),
            "end": round(float(win_end), 2),
        },
        "aligned_lines": aligned_lines,
        "gated_prosody": _serialize_prosody_dict(gated_prosody),
        "ui_settings": ui_settings,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def restore_snapshot_into_session(snapshot_bytes: bytes) -> str:
    data = json.loads(snapshot_bytes.decode("utf-8"))
    if "raw_wav_b64" not in data or "plan" not in data:
        raise ValueError("無効なスナップショット形式です（raw_wav_b64 または plan がありません）。")

    raw_wav = base64.b64decode(data["raw_wav_b64"])
    full_dur = get_wav_duration(raw_wav)
    text = str(data.get("text", ""))
    accent = str(data.get("accent", "US (Conversational)"))
    voice_label = str(data.get("voice_label", "Loaded Snapshot"))
    plan = data["plan"]

    key_hash = hashlib.sha256(
        f"snap|{text}|{accent}|{voice_label}|{hashlib.sha256(raw_wav).hexdigest()[:12]}".encode()
    ).hexdigest()[:16]

    st.session_state["tutor_cache"][key_hash] = {
        "text": text,
        "accent": accent,
        "voice_label": voice_label,
        "plan": plan,
        "raw_wav": raw_wav,
    }

    win = data.get("window", {})
    w_start = round(max(0.0, min(float(win.get("start", 0.0)), full_dur)), 2)
    w_end = round(max(w_start, min(float(win.get("end", full_dur)), full_dur)), 2)
    st.session_state["tutor_window"] = (w_start, w_end)

    if "aligned_lines" in data and "gated_prosody" in data:
        analysis_key = f"{key_hash}|{w_start:.2f}|{w_end:.2f}"
        st.session_state["tutor_analysis_cache"][analysis_key] = {
            "aligned_lines": data["aligned_lines"],
            "gated_prosody": _deserialize_prosody_dict(data["gated_prosody"]),
        }

    ui = data.get("ui_settings", {})
    if "font_px" in ui:
        st.session_state["tutor_font_px"] = int(max(14, min(40, int(ui["font_px"]))))
    if "max_words_line" in ui:
        st.session_state["tutor_max_words_line"] = int(max(6, min(20, int(ui["max_words_line"]))))
    if "max_line_sec" in ui:
        st.session_state["tutor_max_line_sec"] = float(max(1.0, min(8.0, float(ui["max_line_sec"]))))

    st.session_state["tutor_active_key"] = key_hash
    st.session_state["last_gemini_usage"] = {
        "model": GEMINI_MODEL_ID,
        "input_tokens": 0,
        "output_tokens": 0,
        "usd": 0.0,
        "cached": True,
    }
    return key_hash


def _list_saved_snapshots() -> list[Path]:
    if not SNAPSHOT_DIR.is_dir():
        return []
    return sorted(SNAPSHOT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)


# =====================================================================
# Gemini Cost Ledger
# =====================================================================
def _load_daily_gemini_usage() -> dict:
    today_str = date.today().isoformat()
    default_val = {
        "date": today_str,
        "usd": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "calls": 0,
    }
    if USAGE_LOG_PATH.is_file():
        try:
            data = json.loads(USAGE_LOG_PATH.read_text(encoding="utf-8"))
            if data.get("date") == today_str:
                return {**default_val, **data}
        except Exception:
            pass
    return default_val


def _record_daily_gemini_usage(usd: float, in_tok: int, out_tok: int) -> dict:
    usage = _load_daily_gemini_usage()
    usage["usd"] = round(float(usage["usd"]) + float(usd), 8)
    usage["input_tokens"] = int(usage["input_tokens"]) + int(in_tok)
    usage["output_tokens"] = int(usage["output_tokens"]) + int(out_tok)
    usage["calls"] = int(usage["calls"]) + 1
    try:
        USAGE_LOG_PATH.write_text(json.dumps(usage, indent=2), encoding="utf-8")
    except Exception:
        pass
    return usage


def transcribe_wav_with_whisper(wav_bytes: bytes, model_size: str = "base") -> str:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_path = tmp.name

    try:
        try:
            import whisper  # type: ignore

            model = whisper.load_model(model_size)
            result = model.transcribe(tmp_path)
            text = str(result.get("text", "")).strip()
            if text:
                return text
        except ImportError:
            pass

        try:
            from faster_whisper import WhisperModel  # type: ignore

            model = WhisperModel(model_size, device="cpu", compute_type="int8")
            segments, _ = model.transcribe(tmp_path, beam_size=5)
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            if text:
                return text
        except Exception as err:
            raise RuntimeError(
                f"faster-whisper でエラーが発生しました（{err}）。"
                "`pip install openai-whisper` を入れるか、「2-1. テキスト入力」を使ってください。"
            ) from err

        raise RuntimeError(
            "Whisper パッケージが見つかりません（`pip install openai-whisper` または `pip install faster-whisper`）。"
            "「2-1. テキスト入力」モードで英文を入力してください。"
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def analyze_prosody_and_ipa(
    text: str,
    accent_label: str,
    user_context: str = "",
    gemini_api_key: str = "",
) -> tuple[dict, dict]:
    api_key = resolve_api_key("GEMINI_API_KEY", gemini_api_key)
    if not api_key:
        raise ValueError("GEMINI_API_KEY が見つかりません（.env / 環境変数 / 入力欄を確認してください）。")

    has_explicit_newlines = "\n" in text.strip()
    line_split_rule = (
        "1. Preserve the user's explicit line breaks (newlines) in the input text as separate entries in `lines`."
        if has_explicit_newlines
        else "1. Split into 1 to 3 natural breath-group lines."
    )

    client = genai.Client(api_key=api_key)
    prompt = f"""
    Analyze the following English passage for prosody coaching, word-level IPA, and key vocabulary IPA.
    Target accent for IPA: {accent_label}
    Context hint: {user_context or "Natural conversational delivery"}
    Text:
\"\"\"
{text}
\"\"\"

    {line_split_rule}
    2. For every word on each line, split orthographic letters into syllables that join back to the exact word (keeping punctuation on the final syllable).
    3. Assign syllable stress: 2 = nuclear focus, 1 = lexical stress of content word, 0 = unstressed/reduced.
    4. Provide a 1-sentence situational intent_note.
    5. Provide an IPA transcription ("ipa") for EVERY word in the passage reflecting connected/weak/strong realization in context (e.g., "of" -> "/əv/").
    6. Pick up to 5 challenging or phonetically notable words from the text and provide their IPA transcription ("ipa") and a brief Japanese/concise tip ("tip").

    Return strictly valid JSON matching:
    {{
      "intent_note": "...",
      "lines": [
        {{
          "words": [
            {{
              "word": "yesterday.",
              "ipa": "/ˈjes.tər.deɪ/",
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
    um = getattr(resp, "usage_metadata", None)
    in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
    cand_tok = int(getattr(um, "candidates_token_count", 0) or 0)
    think_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
    out_tok = cand_tok + think_tok
    usd = (in_tok / 1_000_000.0) * GEMINI_INPUT_USD_PER_M + (out_tok / 1_000_000.0) * GEMINI_OUTPUT_USD_PER_M

    return json.loads(resp.text), {
        "model": GEMINI_MODEL_ID,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "usd": usd,
    }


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


def slice_wav_window(
    wav_bytes: bytes,
    start_sec: float,
    end_sec: float,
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
    return tensor_to_wav_bytes(seg, sr)


def get_wav_duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.getnframes() / max(wf.getframerate(), 1)


def render_overview_soundwave_svg(
    wav_bytes: bytes,
    win_start: float,
    win_end: float,
    height_px: int = 68,
) -> None:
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
        <rect x="0" y="0" width="{x0:.1f}" height="{vb_h}" fill="#030712" fill-opacity="0.65"/>
        <rect x="{x1:.1f}" y="0" width="{max(0.0, vb_w - x1):.1f}" height="{vb_h}" fill="#030712" fill-opacity="0.65"/>
        <rect x="{x0:.1f}" y="0" width="{sel_w:.1f}" height="{vb_h}" fill="#38BDF8" fill-opacity="0.18"/>
        <line x1="0" y1="{mid_y:.1f}" x2="{vb_w}" y2="{mid_y:.1f}" stroke="#334155" stroke-width="1"/>
        <path d="{d_wave}" fill="none" stroke="#2DD4BF" stroke-width="0.95" stroke-opacity="0.9"/>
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
                "ipa": w.get("ipa", ""),
                "start": float(new_t0),
                "end": float(new_t1),
                "syllables": new_syls,
            })
        refined_lines.append(new_words)
    return refined_lines


def _regroup_single_block(
    words_block: list[dict],
    max_words_per_line: int = 14,
    max_line_sec: float = 4.2,
    pause_gap_sec: float = 0.28,
) -> list[list[dict]]:
    if not words_block:
        return []

    max_w = max(3, int(max_words_per_line))
    max_s = max(0.8, float(max_line_sec))

    grouped: list[list[dict]] = []
    current_line: list[dict] = []
    line_start = float(words_block[0]["start"])

    for idx, w in enumerate(words_block):
        w_text = str(w.get("word", "")).strip()
        w_end = float(w["end"])
        current_line.append(w)

        if idx + 1 >= len(words_block):
            break

        next_start = float(words_block[idx + 1]["start"])
        gap_after = max(0.0, next_start - w_end)

        ends_sentence = w_text.endswith((".", "?", "!"))
        ends_clause_punct = w_text.endswith((",", ";", ":"))
        has_long_pause = gap_after >= pause_gap_sec

        n_words = len(current_line)
        span_dur = w_end - line_start

        should_break = False
        if ends_sentence and n_words >= 2:
            should_break = True
        elif (ends_clause_punct or has_long_pause) and n_words >= 3:
            should_break = True
        elif n_words >= max_w or span_dur >= max_s:
            should_break = True

        if should_break:
            grouped.append(current_line)
            current_line = []
            line_start = next_start

    if current_line:
        grouped.append(current_line)
    return grouped


def _split_words_by_explicit_newlines(
    flat_words: list[dict],
    source_text: str,
) -> list[list[dict]]:
    """Split flattened aligned words into line groups following explicit '\\n' or real newlines in source_text."""
    normalized = source_text.replace("\\r\\n", "\n").replace("\\n", "\n")
    raw_lines = [ln.strip() for ln in normalized.splitlines() if ln.strip()]
    if len(raw_lines) <= 1:
        return [flat_words] if flat_words else []

    groups: list[list[dict]] = []
    cursor = 0
    total_w = len(flat_words)

    for ln in raw_lines:
        # Count whitespace-separated tokens that contain alignable characters
        tokens = [tok for tok in ln.split() if re.search(r"[A-Za-z0-9']", tok)]
        n_tok = len(tokens)
        if n_tok == 0:
            continue
        chunk = flat_words[cursor : cursor + n_tok]
        cursor += n_tok
        if chunk:
            groups.append(chunk)
        if cursor >= total_w:
            break

    if cursor < total_w:
        groups.append(flat_words[cursor:])

    return groups


def regroup_lines_smart(
    aligned_lines: list[list[dict]],
    max_words_per_line: int = 14,
    max_line_sec: float = 4.2,
    pause_gap_sec: float = 0.28,
    source_text: str | None = None,
) -> list[list[dict]]:
    flat_words = [w for line in aligned_lines for w in line if w]
    if not flat_words:
        return aligned_lines

    if source_text and ("\n" in source_text or "\\n" in source_text):
        explicit_blocks = _split_words_by_explicit_newlines(flat_words, source_text)
        if len(explicit_blocks) > 1:
            return explicit_blocks

    return _regroup_single_block(
        flat_words,
        max_words_per_line=max_words_per_line,
        max_line_sec=max_line_sec,
        pause_gap_sec=pause_gap_sec,
    )


_ONES = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four",
    5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
    10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen",
}
_TENS = {
    20: "twenty", 30: "thirty", 40: "forty", 50: "fifty",
    60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety",
}
_SCALES = [
    (1_000_000_000, "billion"),
    (1_000_000, "million"),
    (1_000, "thousand"),
]


def _int_to_english_words(n: int) -> str:
    if n < 0:
        return f"minus {_int_to_english_words(-n)}"
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens_val = (n // 10) * 10
        rem = n % 10
        return f"{_TENS[tens_val]}-{_ONES[rem]}" if rem else _TENS[tens_val]
    if n < 1000:
        hundreds_val = n // 100
        rem = n % 100
        base = f"{_ONES[hundreds_val]} hundred"
        return f"{base} {_int_to_english_words(rem)}" if rem else base

    for scale_val, scale_name in _SCALES:
        if n >= scale_val:
            major = n // scale_val
            rem = n % scale_val
            head = f"{_int_to_english_words(major)} {scale_name}"
            return f"{head} {_int_to_english_words(rem)}" if rem else head

    return str(n)


def _expand_token_for_alignment(token_str: str) -> str:
    m = re.fullmatch(r"([^\w]*)([\d,]+(?:\.\d+)?)([^\w]*)", token_str.strip())
    if not m:
        return token_str
    prefix, num_raw, suffix = m.groups()
    clean_num = num_raw.replace(",", "")
    if "." in clean_num:
        int_part, frac_part = clean_num.split(".", 1)
        spoken_int = _int_to_english_words(int(int_part)) if int_part else "zero"
        spoken_frac = " ".join(_ONES[int(ch)] for ch in frac_part if ch.isdigit())
        spoken = f"{spoken_int} point {spoken_frac}" if spoken_frac else spoken_int
    else:
        spoken = _int_to_english_words(int(clean_num))
    return f"{prefix}{spoken}{suffix}"


def prepare_alignment_plan_and_surface_map(plan: dict) -> tuple[dict, list[str]]:
    """
    Creates an alignment-safe copy of `plan` where numbers like '88' are expanded
    to spoken words ('eighty-eight'), while returning the original surface tokens
    in order so '88' stays displayed in the prosody curve.
    """
    import copy

    align_plan = copy.deepcopy(plan)
    surface_words: list[str] = []

    for line in align_plan.get("lines", []):
        for w_item in line.get("words", []):
            orig_word = str(w_item.get("word", ""))
            surface_words.append(orig_word)
            expanded = _expand_token_for_alignment(orig_word)
            if expanded != orig_word:
                w_item["word"] = expanded
                syls = w_item.get("syllables") or []
                if syls:
                    parts = expanded.split("-") if "-" in expanded else [expanded]
                    w_item["syllables"] = [
                        {
                            "text": p + (re.search(r"[^\w]+$", orig_word).group(0) if i == len(parts) - 1 and re.search(r"[^\w]+$", orig_word) else ""),
                            "stress": int(syls[min(i, len(syls) - 1)].get("stress", 1)),
                        }
                        for i, p in enumerate(parts)
                    ]

    return align_plan, surface_words


def restore_surface_words_on_aligned_lines(
    aligned_lines: list[list[dict]],
    surface_words: list[str],
) -> list[list[dict]]:
    flat_idx = 0
    for line in aligned_lines:
        for w_item in line:
            if flat_idx < len(surface_words):
                w_item["word"] = surface_words[flat_idx]
            flat_idx += 1
    return aligned_lines


def _resolve_word_ipa(word_item: dict, key_ipa_map: dict[str, str]) -> str:
    direct = str(word_item.get("ipa") or "").strip()
    if direct:
        return direct if direct.startswith("/") else f"/{direct}/"
    cleaned = re.sub(r"^[^\w']+|[^\w']+$", "", str(word_item.get("word") or "")).lower()
    if cleaned in key_ipa_map:
        val = key_ipa_map[cleaned]
        return val if val.startswith("/") else f"/{val}/"
    if cleaned in COMMON_WORD_IPA_FALLBACK:
        return COMMON_WORD_IPA_FALLBACK[cleaned]
    return f"/{cleaned}/" if cleaned else ""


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
    default_pitch_y_scale: float = 1.0,
    default_wave_y_scale: float = 1.5,
    font_px: int = 24,
    sonogram_nfft: int = 512,
    ninja_sequence: list[float] | None = None,
    standalone_page: bool = False,
) -> str:
    snapped_lines = refine_word_boundaries_by_energy(aligned_lines, prosody)
    valid_lines = [lw for lw in snapped_lines if lw]
    n_lines = max(1, len(valid_lines))
    seq = ninja_sequence if ninja_sequence else FIXED_NINJA_SEQUENCE

    key_ipa_map: dict[str, str] = {}
    if key_ipa:
        for item in key_ipa:
            w_key = re.sub(r"^[^\w']+|[^\w']+$", "", str(item.get("word") or "")).lower()
            ipa_val = str(item.get("ipa") or "").strip()
            if w_key and ipa_val:
                key_ipa_map[w_key] = ipa_val

    line_spans = []
    for lw in valid_lines:
        t0 = max(0.0, lw[0]["start"] - 0.05)
        t1 = lw[-1]["end"] + 0.06
        line_spans.append((t0, t1, max(0.2, t1 - t0)))
    max_dur = max((sp[2] for sp in line_spans), default=1.0)

    base_plot_w = 1140.0
    left_m = 74.0
    right_m = 56.0
    vb_w = int(round(left_m + base_plot_w + right_m))
    px_per_sec = base_plot_w / max(max_dur, 0.5)

    # Taller default row span so Sonogram, Pitch, Wave, and Formants breathe well
    y_span = 160.0
    base_wave_amp = 58.0
    ipa_sub_px = max(11.0, font_px * 0.56)
    stagger_dy = font_px * 1.1
    text_block_h = font_px * 1.35 + stagger_dy + ipa_sub_px * 2.2 + 18.0
    row_h = y_span + text_block_h + 38.0
    top_pad = 44.0 if (title_text or intent_note) else 14.0
    vb_h = int(round(top_pad + row_h * n_lines + 18.0))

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

    try:
        formants_data = extract_formants_bytes(wav_bytes, max_formant_hz=5000.0)
    except Exception:
        formants_data = None

    if title_text:
        svg_parts.append(
            f'<text x="{left_m}" y="16" font-size="12" font-weight="600" fill="#495057">{_svg_escape(title_text)}</text>'
        )
    if intent_note:
        svg_parts.append(
            f'<text class="text-layer" x="{left_m}" y="32" font-size="11.5" font-style="italic" fill="#1E8494">'
            f'Intent: {_svg_escape(intent_note)}</text>'
        )

    for l_idx, (line_words, (t_start, t_end, _)) in enumerate(zip(valid_lines, line_spans)):
        y_base = top_pad + l_idx * row_h
        y_floor = y_base + y_span + 14.0
        y_text_top_row = y_floor + font_px + 8.0
        y_text_bot_row = y_text_top_row + stagger_dy
        y_ipa_top_row = y_text_top_row + ipa_sub_px + 2.0
        y_ipa_bot_row = y_text_bot_row + ipa_sub_px + 2.0

        def t_to_x(t_val: float, _t0: float = t_start) -> float:
            return left_m + (t_val - _t0) * px_per_sec

        x0 = t_to_x(t_start)
        x1 = t_to_x(t_end)
        badge_y = y_floor - y_span * 0.45

        svg_parts.append(
            f'<circle cx="20" cy="{badge_y:.1f}" r="11" fill="#1E8494"/>'
            f'<text x="20" y="{badge_y + 0.5:.1f}" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle" dominant-baseline="middle">{l_idx + 1}</text>'
        )

        box_top = y_floor - y_span - 8.0
        box_bot = y_ipa_bot_row + 8.0
        focus_intervals: list[tuple[float, float]] = []

        for w_i, w_item in enumerate(line_words):
            wx0 = t_to_x(float(w_item["start"]))
            wx1 = t_to_x(float(w_item["end"]))
            box_w = max(4.0, wx1 - wx0)
            syls = w_item.get("syllables", [])
            has_nuc = any(s.get("stress") == 2 for s in syls)
            for s in syls:
                if s.get("stress") == 2:
                    focus_intervals.append((float(s["start"]) - 0.015, float(s["end"]) + 0.015))

            fill_c = "#F8F9FA" if w_i % 2 == 0 else "#FFFFFF"
            stroke_c = "#CED4DA"
            svg_parts.append(
                f'<rect class="word-box" data-t0="{float(w_item["start"]):.4f}" '
                f'x="{wx0:.1f}" y="{box_top:.1f}" width="{box_w:.1f}" height="{max(6.0, box_bot - box_top):.1f}" '
                f'fill="{fill_c}" stroke="{stroke_c}" stroke-width="0.9" fill-opacity="0.82" style="cursor:pointer;"/>'
            )

        y_top = y_floor - y_span
        y_mid = y_floor - y_span * norm_mid
        y_flat_zero = y_floor - y_span * 0.5

        for nfft_opt in (256, 512):
            sono_b64 = extract_sonogram_slice_png_b64(
                sample_times=s_times,
                norm_samples=s_amps,
                t_start=t_start,
                t_end=t_end,
                max_freq_hz=5000.0,
                nfft=nfft_opt,
            )
            if sono_b64:
                svg_parts.append(
                    f'<image class="sonogram-layer" data-nfft="{nfft_opt}" href="data:image/png;base64,{sono_b64}" '
                    f'x="{x0:.1f}" y="{y_top:.1f}" width="{max(4.0, x1 - x0):.1f}" height="{y_span:.1f}" '
                    f'preserveAspectRatio="none" opacity="0.68" style="display:none;pointer-events:none;"/>'
                )

        if formants_data is not None:
            ft_all = formants_data["times"]
            f_max_hz = formants_data["max_freq_hz"]
            f_mask = (ft_all >= t_start) & (ft_all <= t_end)
            if np.any(f_mask):
                ft_s = ft_all[f_mask]
                fx_s = left_m + (ft_s - t_start) * px_per_sec
                f_paths = ['<g class="formant-layer" style="display:none;">']
                formant_meta = (
                    ("f1", "#DC2626", "F1 (First Formant · vowel height)"),
                    ("f2", "#EA580C", "F2 (Second Formant · vowel backness)"),
                    ("f3", "#CA8A04", "F3 (Third Formant · r-coloring)"),
                )
                for f_key, f_col, f_label in formant_meta:
                    f_vals = formants_data[f_key][f_mask]
                    segs: list[str] = []
                    prev_valid = False
                    prev_t = 0.0
                    for ft_cur, fx, fv in zip(ft_s, fx_s, f_vals):
                        if not np.isnan(fv):
                            fy = y_floor - (fv / f_max_hz) * y_span
                            if y_top <= fy <= y_floor:
                                cmd = "L" if (prev_valid and (ft_cur - prev_t) <= 0.035) else "M"
                                segs.append(f"{cmd}{fx:.1f},{fy:.1f}")
                                prev_valid = True
                                prev_t = float(ft_cur)
                                continue
                        prev_valid = False
                    if segs:
                        d_attr = " ".join(segs)
                        f_paths.append(
                            f'<path d="{d_attr}" fill="none" stroke="{f_col}" stroke-width="1.8" '
                            f'stroke-linecap="round" stroke-linejoin="round" stroke-opacity="0.9">'
                            f'<title>{f_label}</title></path>'
                        )
                f_paths.append("</g>")
                svg_parts.append("".join(f_paths))

        svg_parts.append(
            f'<g id="pitch_scale_grp_{l_idx}" data-yfloor="{y_floor:.2f}">'
            f'<g class="pitch-ref-layer">'
            f'<line x1="{x0:.1f}" y1="{y_top:.1f}" x2="{x1:.1f}" y2="{y_top:.1f}" stroke="#CED4DA" stroke-width="1.0" stroke-dasharray="2,3"/>'
            f'<line x1="{x0:.1f}" y1="{y_mid:.1f}" x2="{x1:.1f}" y2="{y_mid:.1f}" stroke="#ADB5BD" stroke-width="1.1" stroke-dasharray="4,4"/>'
            f'<line x1="{x0:.1f}" y1="{y_floor:.1f}" x2="{x1:.1f}" y2="{y_floor:.1f}" stroke="#CED4DA" stroke-width="1.1"/>'
            f'<text x="{x0 - 6:.1f}" y="{y_top:.1f}" font-size="9.5" fill="#1E8494" text-anchor="end" dominant-baseline="middle">{hz_hi:.0f}Hz</text>'
            f'<text x="{x0 - 6:.1f}" y="{y_mid:.1f}" font-size="10" font-weight="700" fill="#1E8494" text-anchor="end" dominant-baseline="middle">{hz_mid:.0f}Hz</text>'
            f'<text x="{x0 - 6:.1f}" y="{y_floor:.1f}" font-size="9.5" fill="#1E8494" text-anchor="end" dominant-baseline="middle">{hz_lo:.0f}Hz</text>'
            f'</g>'
        )

        p_mask = (p_times >= t_start) & (p_times <= t_end)
        if np.sum(p_mask) > 2:
            pt_s = p_times[p_mask]
            px_s = left_m + (pt_s - t_start) * px_per_sec
            py_s = y_floor - y_span * p_norm[p_mask]
            pv_s = p_voiced[p_mask]

            pitch_segs = ['<g class="pitch-curve-layer">']
            for k in range(len(pt_s) - 1):
                col = "#1E8494"
                dash = "" if (pv_s[k] and pv_s[k + 1]) else ' stroke-dasharray="4,4" stroke-opacity="0.5"'
                pitch_segs.append(
                    f'<line x1="{px_s[k]:.1f}" y1="{py_s[k]:.1f}" x2="{px_s[k+1]:.1f}" y2="{py_s[k+1]:.1f}" '
                    f'stroke="{col}" stroke-width="2.2" stroke-linecap="round"{dash}/>'
                )
            pitch_segs.append("</g>")
            svg_parts.append("".join(pitch_segs))
        svg_parts.append("</g>")

        svg_parts.append(
            f'<g class="flat-ref-layer" style="display:none;">'
            f'<line x1="{x0:.1f}" y1="{y_flat_zero:.1f}" x2="{x1:.1f}" y2="{y_flat_zero:.1f}" stroke="#ADB5BD" stroke-width="1.1" stroke-dasharray="4,4"/>'
            f'<text x="{x0 - 6:.1f}" y="{y_flat_zero:.1f}" font-size="9.5" fill="#868E96" text-anchor="end" dominant-baseline="middle">0</text>'
            f'</g>'
        )

        # Right-side gray Y-axis labels for Sonogram & Formants (0–5000 Hz linear)
        sono_ref_parts = ['<g class="sono-ref-layer" style="display:none;">']
        for freq_khz in range(0, 6):
            fy_lbl = y_floor - (freq_khz / 5.0) * y_span
            lbl_txt = f"{freq_khz}kHz" if freq_khz > 0 else "0"
            sono_ref_parts.append(
                f'<text x="{x1 + 6:.1f}" y="{fy_lbl:.1f}" font-size="8.5" fill="#868E96" '
                f'text-anchor="start" dominant-baseline="middle">{lbl_txt}</text>'
            )
        sono_ref_parts.append("</g>")
        svg_parts.append("".join(sono_ref_parts))

        w_mask = (s_times >= t_start) & (s_times <= t_end)
        wave_js_payload = None
        if np.sum(w_mask) > 10:
            wt = s_times[w_mask]
            wa = s_amps[w_mask]
            step = max(1, len(wt) // 5000)
            wt_s = wt[::step]
            wa_s = wa[::step]
            p_at_w = np.interp(wt_s, p_times, p_norm)
            wx_s = left_m + (wt_s - t_start) * px_per_sec

            wy_pitch_mod = (y_floor - y_span * default_pitch_y_scale * p_at_w) - (base_wave_amp * default_wave_y_scale) * wa_s
            wy_flat = y_flat_zero - (base_wave_amp * default_wave_y_scale) * wa_s

            d_wave_mod = " ".join(
                f"{'M' if k == 0 else 'L'}{wx_s[k]:.1f},{wy_pitch_mod[k]:.1f}"
                for k in range(len(wx_s))
            )
            d_wave_flat = " ".join(
                f"{'M' if k == 0 else 'L'}{wx_s[k]:.1f},{wy_flat[k]:.1f}"
                for k in range(len(wx_s))
            )
            svg_parts.append(
                f'<path id="wave_mod_{l_idx}" class="wave-mod-layer" d="{d_wave_mod}" fill="none" stroke="#1E8494" stroke-width="0.75" stroke-opacity="0.52"/>'
                f'<path id="wave_flat_{l_idx}" class="wave-flat-layer" d="{d_wave_flat}" fill="none" stroke="#1E8494" stroke-width="0.85" stroke-opacity="0.78" style="display:none;"/>'
            )
            wave_js_payload = {
                "xs": [round(float(v), 1) for v in wx_s],
                "p": [round(float(v), 4) for v in p_at_w],
                "a": [round(float(v), 4) for v in wa_s],
            }

        tier_right_x = [-1e9, -1e9]
        for w_item in line_words:
            wx0 = t_to_x(float(w_item["start"]))
            wx1 = t_to_x(float(w_item["end"]))
            wx_mid = 0.5 * (wx0 + wx1)
            syls = w_item.get("syllables", [])
            has_nuc = any(s.get("stress") == 2 for s in syls)
            has_lex = any(s.get("stress") == 1 for s in syls)

            w_text = w_item["word"]
            w_ipa = _resolve_word_ipa(w_item, key_ipa_map)
            w_color = "#2B2D42" if (has_nuc or has_lex) else "#6C757D"
            w_weight = "700" if (has_nuc or has_lex) else "400"
            w_size = float(font_px) + (2.0 if has_nuc else 0.0)

            span_chars = max(len(w_text), int(round(len(w_ipa) * 0.85)))
            est_half_w = 0.5 * span_chars * (w_size * 0.58) + 6.0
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
            y_ipa = y_ipa_top_row if chosen_tier == 0 else y_ipa_bot_row

            svg_parts.append(
                f'<text class="word-label text-layer" data-t0="{float(w_item["start"]):.4f}" data-t1="{float(w_item["end"]):.4f}" '
                f'x="{wx_mid:.1f}" y="{y_word:.1f}" font-size="{w_size:.1f}" font-weight="{w_weight}" '
                f'fill="{w_color}" text-anchor="middle" dominant-baseline="auto" style="cursor:pointer;">'
                f'{_svg_escape(w_text)}</text>'
            )
            if w_ipa:
                svg_parts.append(
                    f'<text class="word-ipa ipa-layer" x="{wx_mid:.1f}" y="{y_ipa:.1f}" '
                    f'font-size="{ipa_sub_px:.1f}" font-weight="500" fill="#0F766E" '
                    f'text-anchor="middle" dominant-baseline="auto">{_svg_escape(w_ipa)}</text>'
                )

            js_words.append({
                "t0": float(w_item["start"]),
                "t1": float(w_item["end"]),
                "x0": float(wx0),
                "x1": float(wx1),
                "y0": float(box_top),
                "y1": float(box_bot),
            })

        p_mask = (p_times >= t_start) & (p_times <= t_end)
        if np.sum(p_mask) > 1:
            pt_s = p_times[p_mask]
            px_s = left_m + (pt_s - t_start) * px_per_sec
            py_s = y_floor - y_span * p_norm[p_mask]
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
                "x0": round(float(x0), 2),
                "x1": round(float(x1), 2),
                "box_top": round(float(box_top), 2),
                "box_bot": round(float(box_bot), 2),
                "y_floor": round(float(y_floor), 2),
                "y_span": round(float(y_span), 2),
                "base_wave_amp": round(float(base_wave_amp), 2),
                "y_flat": round(float(y_flat_zero), 2),
                "ts": [round(float(v), 4) for v in pt_s],
                "xs": [round(float(v), 2) for v in px_s],
                "ys": [round(float(v), 2) for v in py_s],
                "wave": wave_js_payload,
            })

    b64_wav = base64.b64encode(wav_bytes).decode("ascii")

    if key_ipa:
        cards = "".join(
            f"<div class='words-card'><b>{_svg_escape(it.get('word', ''))}</b> "
            f"<code>{_svg_escape(it.get('ipa', ''))}</code>"
            f"<div class='words-tip'>{_svg_escape(it.get('tip', ''))}</div></div>"
            for it in key_ipa
        )
    else:
        cards = "<div class='words-card'><span class='words-tip'>Key pronunciation points were not listed for this clip.</span></div>"

    words_panel_html = (
        f"<div id='pt_words_wrap' class='words-wrap' style='display:none;'>"
        f"<div class='words-title'>Pronunciation Focus Words</div><div class='words-grid'>{cards}</div></div>"
    )

    svg_markup = (
        f'<svg id="pt_svg" viewBox="0 0 {vb_w} {vb_h}" data-vbw="{vb_w}" '
        f'style="display:block;width:100%;min-width:100%;height:auto;background:#FFFFFF;border-radius:6px;">'
        + "".join(svg_parts)
        + "</svg>"
    )

    ninja_hover = "Ninja Sequence: " + " → ".join(f"{r:.1f}x" for r in seq) + f" ({len(seq)} steps · 1.0x+ hides text)"

    style_css = """
    <style>
      body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 6px; background: #0f172a; }
      .pt-card { position: relative; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 12px; box-sizing: border-box; }

      .pt-sticky-header {
        position: sticky;
        top: 0;
        z-index: 35;
        background: #ffffff;
        padding-top: 4px;
        padding-bottom: 6px;
        border-bottom: 1px solid #e2e8f0;
        margin-bottom: 8px;
      }

      .ninja-float-wrap {
        position: fixed;
        top: 124px;
        right: 24px;
        z-index: 999;
        display: none;
        flex-direction: column;
        align-items: flex-end;
      }
      .ninja-float-wrap.visible { display: flex; }
      .ninja-float-inner { position: relative; }
      .ninja-steps-btn {
        padding: 5px 12px;
        border-radius: 999px;
        border: 1px solid #0e7490;
        background: rgba(15, 23, 42, 0.94);
        color: #f8fafc;
        font-size: 12px;
        font-weight: 700;
        cursor: pointer;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.25);
      }
      .ninja-steps-btn:hover { background: #0e7490; }
      .ninja-steps-popover {
        display: none;
        position: absolute;
        top: 36px;
        right: 0;
        width: 220px;
        max-height: 280px;
        overflow-y: auto;
        background: rgba(15, 23, 42, 0.97);
        color: #f8fafc;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 6px;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.38);
      }
      .ninja-steps-popover.open { display: block; }
      .ninja-step-item { display: flex; align-items: center; justify-content: space-between; width: 100%; padding: 5px 8px; margin-bottom: 2px; border: none; border-radius: 5px; background: transparent; color: #e2e8f0; font-size: 12px; text-align: left; cursor: pointer; }
      .ninja-step-item:hover { background: rgba(56, 189, 248, 0.18); }
      .ninja-step-item.current { background: #0e7490; color: #ffffff; font-weight: 700; }
      .ninja-cc-tag { font-size: 10.5px; padding: 1px 5px; border-radius: 4px; background: rgba(255, 255, 255, 0.12); }

      .pt-bar-top { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 8px 10px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; margin-bottom: 8px; }
      .ctrl-btn { padding: 6px 12px; border-radius: 7px; border: 1px solid #cbd5e1; background: #ffffff; color: #0f172a; font-weight: 600; font-size: 13px; cursor: pointer; transition: all 0.15s ease; }
      .ctrl-btn:hover { background: #f1f5f9; }
      .primary-btn { background: #0f172a; border-color: #0f172a; color: #ffffff; min-width: 82px; }
      .primary-btn:hover { background: #1e293b; }
      .ninja-btn { background: #0e7490; border-color: #0e7490; color: #ffffff; }
      .ninja-btn:hover { background: #155e75; }
      .ninja-btn.active { background: #dc2626; border-color: #dc2626; }
      .loop-btn.active { background: #2563eb; border-color: #2563eb; color: #ffffff; }
      .seek-slider { flex: 1 1 140px; accent-color: #0e7490; cursor: pointer; }
      .time-readout { font-size: 12px; font-variant-numeric: tabular-nums; color: #334155; min-width: 78px; text-align: right; }
      .vol-box { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; font-weight: 600; color: #334155; }
      .vol-slider { width: 64px; accent-color: #475569; cursor: pointer; }

      .pt-bar-sub { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; padding: 7px 10px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 8px; }
      .pill-toggle { display: inline-flex; align-items: center; gap: 5px; padding: 4px 10px; border-radius: 999px; border: 1px solid #cbd5e1; background: #ffffff; color: #475569; font-size: 12px; font-weight: 600; cursor: pointer; user-select: none; transition: all 0.15s ease; }
      .pill-toggle input { display: none; }
      .pill-toggle.active { background: #e0f2fe; border-color: #0284c7; color: #0369a1; box-shadow: 0 1px 2px rgba(2,132,199,0.12); }

      .nfft-group { display: none; align-items: center; gap: 4px; padding: 2px 6px; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 999px; font-size: 11px; font-weight: 600; color: #475569; }
      .nfft-group.visible { display: inline-flex; }
      .nfft-btn { padding: 2px 7px; border-radius: 999px; border: none; background: transparent; color: #475569; font-size: 11px; font-weight: 600; cursor: pointer; }
      .nfft-btn.active { background: #0e7490; color: #ffffff; }

      .scale-group { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 3px 8px; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; }
      .mini-slider { display: inline-flex; align-items: center; gap: 5px; font-size: 11.5px; font-weight: 600; color: #334155; }
      .mini-slider input { width: 100px; accent-color: #0e7490; cursor: pointer; }
      .mini-val { min-width: 36px; text-align: right; font-variant-numeric: tabular-nums; color: #0e7490; font-size: 11px; }
      .mini-btn { padding: 3px 8px; border-radius: 5px; border: 1px solid #94a3b8; background: #f8fafc; color: #0f172a; font-size: 11px; font-weight: 600; cursor: pointer; }
      .mini-btn:hover { background: #e2e8f0; }

      .speed-box { margin-left: auto; display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 999px; font-size: 12px; font-weight: 600; color: #334155; }
      .speed-slider { width: 85px; accent-color: #0284c7; cursor: pointer; }
      .speed-val { min-width: 32px; text-align: right; font-variant-numeric: tabular-nums; color: #0369a1; }

      .pt-legend-bar { display: none; flex-wrap: wrap; align-items: center; gap: 12px; padding: 5px 10px; margin-top: 6px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 7px; font-size: 11.5px; color: #334155; }
      .pt-legend-bar.visible { display: flex; }
      .legend-item { display: inline-flex; align-items: center; gap: 5px; font-weight: 600; }
      .legend-swatch { display: inline-block; width: 12px; height: 3px; border-radius: 2px; }

      .pt-svg-stage {
        width: 100%;
        max-height: 620px;
        overflow-x: auto;
        overflow-y: auto;
      }
      .words-wrap { margin-top: 10px; padding-top: 8px; border-top: 1px solid #e2e8f0; }
      .words-title { font-size: 12px; font-weight: 700; color: #334155; margin-bottom: 6px; }
      .words-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 8px; }
      .words-card { padding: 7px 10px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 7px; font-size: 13px; }
      .words-tip { font-size: 12px; color: #475569; margin-top: 3px; }
    </style>
    """

    body_html = f"""
    <div class="pt-card">
      <div id="pt_ninja_float" class="ninja-float-wrap" aria-live="polite">
        <div class="ninja-float-inner">
          <button id="pt_steps_btn" type="button" class="ninja-steps-btn">Steps ▾</button>
          <div id="pt_steps_popover" class="ninja-steps-popover" role="menu"></div>
        </div>
      </div>
      <audio id="pt_audio" preload="metadata" src="data:audio/wav;base64,{b64_wav}"></audio>

      <div class="pt-sticky-header">
        <div class="pt-bar-top">
          <button id="pt_play_btn" type="button" class="ctrl-btn primary-btn">▶ Play</button>
          <input id="pt_seek" type="range" min="0" max="1000" value="0" class="seek-slider" aria-label="Seek"/>
          <span id="pt_time" class="time-readout">0.0s / 0.0s</span>
          <label class="vol-box" title="Volume">
            <span>Vol</span>
            <input id="pt_vol" type="range" min="0" max="1" step="0.02" value="1" class="vol-slider"/>
          </label>
          <button id="pt_ninja_btn" type="button" class="ctrl-btn ninja-btn" title="{_svg_escape(ninja_hover)}">🥷 Play Ninja</button>
          <button id="pt_loop_btn" type="button" class="ctrl-btn loop-btn" title="Infinite Loop / Stop">∞ Loop</button>
        </div>

        <div class="pt-bar-sub">
          <label class="pill-toggle active" id="lbl_pitch"><input type="checkbox" id="chk_pitch" checked> Pitch</label>
          <label class="pill-toggle active" id="lbl_wave"><input type="checkbox" id="chk_wave" checked> Soundwave</label>
          <label class="pill-toggle" id="lbl_sono"><input type="checkbox" id="chk_sono"> Sonogram</label>
          <span id="pt_nfft_group" class="nfft-group" title="Sonogram resolution: 256 (Formant bands) / 512 (Harmonics)">
            <span>NFFT</span>
            <button id="btn_nfft_256" type="button" class="nfft-btn">256</button>
            <button id="btn_nfft_512" type="button" class="nfft-btn active">512</button>
          </span>
          <label class="pill-toggle" id="lbl_formants"><input type="checkbox" id="chk_formants"> Formants</label>
          <label class="pill-toggle active" id="lbl_text"><input type="checkbox" id="chk_text" checked> Text</label>
          <label class="pill-toggle" id="lbl_ipa"><input type="checkbox" id="chk_ipa"> IPA</label>
          <label class="pill-toggle" id="lbl_words"><input type="checkbox" id="chk_words"> Words</label>

          <div class="scale-group">
            <label class="mini-slider" title="Horizontal Zoom">
              <span>X</span>
              <input id="pt_xscale" type="range" min="0.2" max="3.0" step="0.05" value="1.0"/>
              <span id="pt_xscale_val" class="mini-val">1.00x</span>
            </label>
            <button id="pt_autofit_btn" type="button" class="mini-btn" title="Fit width to current screen">Auto Fit</button>

            <label class="mini-slider" title="Pitch Vertical Scale">
              <span>Pitch Y</span>
              <input id="pt_pyscale" type="range" min="0.3" max="3.0" step="0.1" value="{default_pitch_y_scale:.1f}"/>
              <span id="pt_pyscale_val" class="mini-val">{default_pitch_y_scale:.1f}x</span>
            </label>

            <label class="mini-slider" title="Soundwave Vertical Scale">
              <span>Wave Y</span>
              <input id="pt_wyscale" type="range" min="0.2" max="3.0" step="0.1" value="{default_wave_y_scale:.1f}"/>
              <span id="pt_wyscale_val" class="mini-val">{default_wave_y_scale:.1f}x</span>
            </label>
          </div>

          <label class="speed-box" title="Playback Speed for Play & Loop">
            <span>Speed</span>
            <input id="pt_speed" type="range" min="0.5" max="2.0" step="0.1" value="1.0" class="speed-slider"/>
            <span id="pt_speed_val" class="speed-val">1.0x</span>
          </label>
        </div>

        <div id="pt_legend_bar" class="pt-legend-bar">
          <span class="legend-item"><span class="legend-swatch" style="background:#1E8494;"></span>Pitch (F0) &amp; Wave</span>
          <span class="legend-item"><span class="legend-swatch" style="background:#DC2626;"></span>F1 (Height)</span>
          <span class="legend-item"><span class="legend-swatch" style="background:#EA580C;"></span>F2 (Backness)</span>
          <span class="legend-item"><span class="legend-swatch" style="background:#CA8A04;"></span>F3 (R-color)</span>
        </div>
      </div>

      <div id="pt_svg_stage" class="pt-svg-stage">{svg_markup}</div>
      {words_panel_html}
    </div>
    <script>
    (() => {{
      const audio = document.getElementById("pt_audio");
      const stage = document.getElementById("pt_svg_stage");
      const svg = document.getElementById("pt_svg");
      const playBtn = document.getElementById("pt_play_btn");
      const seekEl = document.getElementById("pt_seek");
      const timeEl = document.getElementById("pt_time");
      const volEl = document.getElementById("pt_vol");
      const ninjaBtn = document.getElementById("pt_ninja_btn");
      const loopBtn = document.getElementById("pt_loop_btn");
      const ninjaFloat = document.getElementById("pt_ninja_float");
      const stepsBtn = document.getElementById("pt_steps_btn");
      const stepsPopover = document.getElementById("pt_steps_popover");

      const chkPitch = document.getElementById("chk_pitch");
      const chkWave = document.getElementById("chk_wave");
      const chkSono = document.getElementById("chk_sono");
      const nfftGroup = document.getElementById("pt_nfft_group");
      const btnNfft256 = document.getElementById("btn_nfft_256");
      const btnNfft512 = document.getElementById("btn_nfft_512");
      const chkFormants = document.getElementById("chk_formants");
      const chkText = document.getElementById("chk_text");
      const chkIpa = document.getElementById("chk_ipa");
      const chkWords = document.getElementById("chk_words");

      const xScaleEl = document.getElementById("pt_xscale");
      const xScaleValEl = document.getElementById("pt_xscale_val");
      const autoFitBtn = document.getElementById("pt_autofit_btn");
      const pyScaleEl = document.getElementById("pt_pyscale");
      const pyScaleValEl = document.getElementById("pt_pyscale_val");
      const wyScaleEl = document.getElementById("pt_wyscale");
      const wyScaleValEl = document.getElementById("pt_wyscale_val");

      const speedEl = document.getElementById("pt_speed");
      const speedValEl = document.getElementById("pt_speed_val");
      const wordsWrap = document.getElementById("pt_words_wrap");
      const legendBar = document.getElementById("pt_legend_bar");

      const LINES = {json.dumps(js_lines)};
      const WORDS = {json.dumps(js_words)};
      const NINJA_SEQ = {json.dumps(seq)};
      const BASE_VB_W = parseFloat(svg.getAttribute("data-vbw") || "1242");

      let ninjaActive = false;
      let ninjaStep = 0;
      let loopActive = false;
      let userTextPref = true;
      let autoFitLocked = true;
      let stepsMenuOpen = false;
      let currentNfft = "{512 if int(sonogram_nfft) >= 512 else 256}";

      let lastAutoScrolledLine = -1;

      function scrollStageToLine(ln) {{
        if (!stage || !svg || !ln) return;
        const vbRect = svg.viewBox.baseVal;
        const vbHeight = (vbRect && vbRect.height) ? vbRect.height : 1;
        const renderedH = svg.getBoundingClientRect().height || 0;
        if (renderedH <= 0) return;

        const scaleY = renderedH / vbHeight;
        const lineCenterPx = ((ln.box_top + ln.box_bot) * 0.5) * scaleY;
        const targetTop = Math.max(0, lineCenterPx - stage.clientHeight * 0.42);
        stage.scrollTo({{
          top: targetTop,
          behavior: "smooth",
        }});
      }}

      function applyXScale(val) {{
        const clamped = Math.max(0.2, Math.min(3.0, val));
        xScaleEl.value = clamped.toFixed(2);
        xScaleValEl.textContent = `${{clamped.toFixed(2)}}x`;
        const pct = `${{Math.round(clamped * 100)}}%`;
        svg.style.width = pct;
        svg.style.minWidth = pct;
      }}

      function runResponsiveAutoFit() {{
        const stageW = stage ? stage.clientWidth : window.innerWidth;
        if (!stageW || stageW <= 0) return;
        const rawRatio = stageW / BASE_VB_W;
        const fitScale = stageW < 680 ? Math.max(0.65, rawRatio) : Math.max(0.4, Math.min(2.0, rawRatio));
        applyXScale(fitScale);
      }}

      function applyVerticalScales() {{
        const py = parseFloat(pyScaleEl.value || "1.0") || 1.0;
        const wy = parseFloat(wyScaleEl.value || "1.5") || 1.5;
        pyScaleValEl.textContent = `${{py.toFixed(1)}}x`;
        wyScaleValEl.textContent = `${{wy.toFixed(1)}}x`;

        LINES.forEach(ln => {{
          const pGrp = document.getElementById("pitch_scale_grp_" + ln.idx);
          if (pGrp) {{
            const yf = ln.y_floor;
            pGrp.setAttribute("transform", `translate(0, ${{yf}}) scale(1, ${{py}}) translate(0, ${{-yf}})`);
          }}

          if (ln.wave) {{
            const xs = ln.wave.xs;
            const ps = ln.wave.p;
            const as = ln.wave.a;
            const yf = ln.y_floor;
            const yspan = ln.y_span * py;
            const wamp = ln.base_wave_amp * wy;
            const yflat = ln.y_flat;

            const partsMod = new Array(xs.length);
            const partsFlat = new Array(xs.length);
            for (let k = 0; k < xs.length; k++) {{
              const ym = (yf - yspan * ps[k]) - wamp * as[k];
              const yfl = yflat - wamp * as[k];
              partsMod[k] = `${{k === 0 ? "M" : "L"}}${{xs[k]}},${{ym.toFixed(1)}}`;
              partsFlat[k] = `${{k === 0 ? "M" : "L"}}${{xs[k]}},${{yfl.toFixed(1)}}`;
            }}
            const modPath = document.getElementById("wave_mod_" + ln.idx);
            const flatPath = document.getElementById("wave_flat_" + ln.idx);
            if (modPath) modPath.setAttribute("d", partsMod.join(" "));
            if (flatPath) flatPath.setAttribute("d", partsFlat.join(" "));
          }}
        }});
        syncVisuals();
      }}

      xScaleEl.addEventListener("input", () => {{
        autoFitLocked = false;
        applyXScale(parseFloat(xScaleEl.value || "1.0"));
      }});
      autoFitBtn.addEventListener("click", () => {{
        autoFitLocked = true;
        runResponsiveAutoFit();
      }});
      pyScaleEl.addEventListener("input", applyVerticalScales);
      wyScaleEl.addEventListener("input", applyVerticalScales);
      window.addEventListener("resize", () => {{
        if (autoFitLocked) runResponsiveAutoFit();
      }});

      function syncTogglePills() {{
        const pairs = [
          [chkPitch, document.getElementById("lbl_pitch")],
          [chkWave, document.getElementById("lbl_wave")],
          [chkSono, document.getElementById("lbl_sono")],
          [chkFormants, document.getElementById("lbl_formants")],
          [chkText, document.getElementById("lbl_text")],
          [chkIpa, document.getElementById("lbl_ipa")],
          [chkWords, document.getElementById("lbl_words")],
        ];
        pairs.forEach(([chk, lbl]) => {{
          if (!chk || !lbl) return;
          if (chk.checked) lbl.classList.add("active");
          else lbl.classList.remove("active");
        }});
      }}

      function applyLayerVisibility() {{
        syncTogglePills();
        const pOn = chkPitch.checked;
        const wOn = chkWave.checked;
        const sOn = chkSono ? chkSono.checked : false;
        const fOn = chkFormants ? chkFormants.checked : false;
        const tOn = chkText.checked;
        const iOn = chkIpa.checked;
        const woOn = chkWords.checked;

        svg.querySelectorAll(".sonogram-layer").forEach(el => {{
          const elNfft = el.getAttribute("data-nfft") || "512";
          el.style.display = (sOn && elNfft === currentNfft) ? "inline" : "none";
        }});
        if (nfftGroup) {{
          nfftGroup.classList.toggle("visible", sOn);
        }}
        if (btnNfft256 && btnNfft512) {{
          btnNfft256.classList.toggle("active", currentNfft === "256");
          btnNfft512.classList.toggle("active", currentNfft === "512");
        }}
        svg.querySelectorAll(".formant-layer").forEach(el => {{
          el.style.display = fOn ? "inline" : "none";
        }});
        svg.querySelectorAll(".sono-ref-layer").forEach(el => {{
          el.style.display = (sOn || fOn) ? "inline" : "none";
        }});
        if (legendBar) {{
          legendBar.classList.toggle("visible", fOn);
        }}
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
        svg.querySelectorAll(".ipa-layer").forEach(el => {{
          el.style.display = (tOn && iOn) ? "inline" : "none";
        }});
        if (wordsWrap) {{
          wordsWrap.style.display = woOn ? "block" : "none";
        }}
      }}

      [chkPitch, chkWave, chkSono, chkFormants, chkIpa, chkWords].forEach(el => {{
        if (el) el.addEventListener("change", applyLayerVisibility);
      }});
      if (btnNfft256) {{
        btnNfft256.addEventListener("click", () => {{
          currentNfft = "256";
          applyLayerVisibility();
        }});
      }}
      if (btnNfft512) {{
        btnNfft512.addEventListener("click", () => {{
          currentNfft = "512";
          applyLayerVisibility();
        }});
      }}
      if (chkText) {{
        chkText.addEventListener("change", () => {{
          userTextPref = chkText.checked;
          applyLayerVisibility();
        }});
      }}

      function getManualSpeed() {{
        return parseFloat(speedEl.value || "1.0") || 1.0;
      }}

      speedEl.addEventListener("input", () => {{
        const r = getManualSpeed();
        speedValEl.textContent = `${{r.toFixed(1)}}x`;
        if (!ninjaActive) {{
          audio.playbackRate = r;
        }}
      }});

      volEl.addEventListener("input", () => {{
        audio.volume = parseFloat(volEl.value || "1.0");
      }});

      function setStepsPopoverOpen(open) {{
        stepsMenuOpen = open;
        if (stepsPopover) {{
          stepsPopover.classList.toggle("open", stepsMenuOpen);
        }}
      }}

      function renderNinjaStepsMenu() {{
        if (!stepsPopover) return;
        stepsPopover.innerHTML = "";
        NINJA_SEQ.forEach((rate, sIdx) => {{
          const ccLabel = rate < 1.0 ? "CC on" : "CC off";
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "ninja-step-item" + (ninjaActive && sIdx === ninjaStep ? " current" : "");
          btn.innerHTML = `<span>#${{sIdx + 1}} · ${{rate.toFixed(1)}}x</span><span class="ninja-cc-tag">${{ccLabel}}</span>`;
          btn.addEventListener("click", (ev) => {{
            ev.stopPropagation();
            if (!ninjaActive) {{
              setLoopState(false);
              userTextPref = chkText.checked;
              ninjaActive = true;
              ninjaBtn.textContent = "⏹ Stop Ninja";
              ninjaBtn.classList.add("active");
              if (ninjaFloat) ninjaFloat.classList.add("visible");
            }}
            runNinjaStep(sIdx);
          }});
          stepsPopover.appendChild(btn);
        }});
      }}

      if (stepsBtn) {{
        stepsBtn.addEventListener("click", (ev) => {{
          ev.stopPropagation();
          setStepsPopoverOpen(!stepsMenuOpen);
        }});
      }}

      document.addEventListener("click", (ev) => {{
        if (stepsMenuOpen && stepsPopover && !stepsPopover.contains(ev.target) && ev.target !== stepsBtn) {{
          setStepsPopoverOpen(false);
        }}
      }});

      function stopNinja() {{
        ninjaActive = false;
        ninjaBtn.textContent = "🥷 Play Ninja";
        ninjaBtn.classList.remove("active");
        if (ninjaFloat) ninjaFloat.classList.remove("visible");
        setStepsPopoverOpen(false);
        audio.playbackRate = getManualSpeed();
        chkText.checked = userTextPref;
        applyLayerVisibility();
      }}

      function setLoopState(enabled) {{
        loopActive = enabled;
        if (loopActive) {{
          loopBtn.textContent = "⏹ Stop Loop";
          loopBtn.classList.add("active");
        }} else {{
          loopBtn.textContent = "∞ Loop";
          loopBtn.classList.remove("active");
        }}
      }}

      function runNinjaStep(sIdx) {{
        if (!ninjaActive) return;
        if (sIdx >= NINJA_SEQ.length) {{
          stopNinja();
          playBtn.textContent = "▶ Play";
          return;
        }}
        ninjaStep = sIdx;
        const rate = NINJA_SEQ[sIdx];
        chkText.checked = rate >= 1.0 ? false : userTextPref;
        applyLayerVisibility();
        if (stepsBtn) {{
          stepsBtn.textContent = `Steps (${{sIdx + 1}}/${{NINJA_SEQ.length}} · ${{rate.toFixed(1)}}x) ▾`;
        }}
        renderNinjaStepsMenu();
        audio.playbackRate = rate;
        audio.currentTime = 0;
        audio.play();
        playBtn.textContent = "⏸ Pause";
        requestAnimationFrame(syncVisuals);
      }}

      ninjaBtn.addEventListener("click", () => {{
        if (ninjaActive) {{
          audio.pause();
          stopNinja();
          playBtn.textContent = "▶ Play";
        }} else {{
          setLoopState(false);
          userTextPref = chkText.checked;
          ninjaActive = true;
          ninjaBtn.textContent = "⏹ Stop Ninja";
          ninjaBtn.classList.add("active");
          if (ninjaFloat) ninjaFloat.classList.add("visible");
          renderNinjaStepsMenu();
          runNinjaStep(0);
        }}
      }});

      loopBtn.addEventListener("click", () => {{
        if (loopActive) {{
          setLoopState(false);
          audio.pause();
          playBtn.textContent = "▶ Play";
        }} else {{
          if (ninjaActive) stopNinja();
          setLoopState(true);
          audio.playbackRate = getManualSpeed();
          audio.currentTime = 0;
          audio.play();
          playBtn.textContent = "⏸ Pause";
          requestAnimationFrame(syncVisuals);
        }}
      }});

      playBtn.addEventListener("click", () => {{
        if (audio.paused) {{
          if (!ninjaActive) {{
            audio.playbackRate = getManualSpeed();
          }}
          audio.play();
          playBtn.textContent = "⏸ Pause";
          requestAnimationFrame(syncVisuals);
        }} else {{
          audio.pause();
          if (ninjaActive) stopNinja();
          playBtn.textContent = "▶ Play";
        }}
      }});

      seekEl.addEventListener("input", () => {{
        const dur = audio.duration || 0;
        if (dur > 0) {{
          audio.currentTime = (parseFloat(seekEl.value) / 1000) * dur;
          syncVisuals();
        }}
      }});

      audio.addEventListener("ended", () => {{
        if (ninjaActive) {{
          setTimeout(() => runNinjaStep(ninjaStep + 1), 300);
          return;
        }}
        if (loopActive) {{
          audio.playbackRate = getManualSpeed();
          audio.currentTime = 0;
          audio.play();
          playBtn.textContent = "⏸ Pause";
          requestAnimationFrame(syncVisuals);
          return;
        }}
        playBtn.textContent = "▶ Play";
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
        const dur = audio.duration || 0;
        if (dur > 0) {{
          seekEl.value = String(Math.round((t / dur) * 1000));
        }}
        timeEl.textContent = `${{t.toFixed(1)}}s / ${{dur.toFixed(1)}}s`;

        const pOn = chkPitch.checked;
        const py = parseFloat(pyScaleEl.value || "1.0") || 1.0;

        let currentLineObj = null;
        LINES.forEach(ln => {{
          const lineEl = document.getElementById("ph_line_" + ln.idx);
          const dotEl = document.getElementById("ph_dot_" + ln.idx);
          if (!lineEl || !dotEl) return;
          if (t >= ln.t0 && t <= ln.t1) {{
            currentLineObj = ln;
            const pt = interpXY(ln, t);
            if (pt) {{
              const scaledY = ln.y_floor - (ln.y_floor - pt.y) * py;
              lineEl.setAttribute("x1", pt.x);
              lineEl.setAttribute("x2", pt.x);
              lineEl.setAttribute("visibility", "visible");
              dotEl.setAttribute("cx", pt.x);
              dotEl.setAttribute("cy", pOn ? scaledY : ln.y_flat);
              dotEl.setAttribute("visibility", "visible");
            }}
          }} else {{
            lineEl.setAttribute("visibility", "hidden");
            dotEl.setAttribute("visibility", "hidden");
          }}
        }});

        if (!audio.paused && currentLineObj && currentLineObj.idx !== lastAutoScrolledLine) {{
          lastAutoScrolledLine = currentLineObj.idx;
          scrollStageToLine(currentLineObj);
        }}
        if (audio.paused || audio.ended) {{
          lastAutoScrolledLine = -1;
        }}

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

        // 1. Upper/plot zone: exact time-coordinate replay
        for (const ln of LINES) {{
          if (loc.x >= ln.x0 && loc.x <= ln.x1 && loc.y >= ln.box_top && loc.y <= ln.y_floor) {{
            if (ninjaActive) stopNinja();
            const frac = (loc.x - ln.x0) / Math.max(ln.x1 - ln.x0, 1e-6);
            const exactT = ln.t0 + Math.max(0, Math.min(1, frac)) * (ln.t1 - ln.t0);
            audio.playbackRate = getManualSpeed();
            audio.currentTime = Math.max(0, exactT);
            audio.play();
            playBtn.textContent = "⏸ Pause";
            requestAnimationFrame(syncVisuals);
            return;
          }}
        }}

        // 2. Lower/text zone: word-based replay
        for (const w of WORDS) {{
          if (loc.x >= w.x0 && loc.x <= w.x1 && loc.y >= w.y0 && loc.y <= w.y1) {{
            if (ninjaActive) stopNinja();
            audio.playbackRate = getManualSpeed();
            audio.currentTime = Math.max(0, w.t0 - 0.02);
            audio.play();
            playBtn.textContent = "⏸ Pause";
            requestAnimationFrame(syncVisuals);
            return;
          }}
        }}
      }});

      ["play", "timeupdate", "seeked", "pause", "loadedmetadata"].forEach(evName => {{
        audio.addEventListener(evName, syncVisuals);
      }});
      runResponsiveAutoFit();
      applyVerticalScales();
      applyLayerVisibility();
      syncVisuals();
    }})();
    </script>
    """

    if standalone_page:
        safe_title = _svg_escape(title_text or "Prosody Tutor Handout")
        return (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{safe_title}</title>{style_css}</head><body>{body_html}</body></html>"
        )
    return f"{style_css}{body_html}"


def _build_single_track_svg_panel(
    wav_bytes: bytes,
    aligned_lines: list[list[dict]],
    prosody: dict,
    prefix: str,
    curve_color: str,
    label_text: str,
    font_px: int = 22,
    formants_data: dict | None = None,
    include_sonogram: bool = True,
) -> tuple[str, list[dict]]:
    """Build a compact stacked SVG track for Model or My Voice in comparison mode."""
    snapped_lines = refine_word_boundaries_by_energy(aligned_lines, prosody)
    valid_lines = [lw for lw in snapped_lines if lw]
    n_lines = max(1, len(valid_lines))
    p_times = np.asarray(prosody["times"], dtype=float)
    p_norm = np.asarray(prosody["norm_pitch"], dtype=float)
    p_voiced = np.asarray(prosody.get("voiced_mask", np.ones_like(p_times, dtype=bool)), dtype=bool)
    s_times = np.asarray(prosody["sample_times"], dtype=float)
    s_amps = np.asarray(prosody["norm_samples"], dtype=float)
    hz_lo, hz_mid, hz_hi = prosody.get("hz_bounds", (75.0, 150.0, 300.0))
    norm_mid = float(prosody.get("norm_mid", 0.5))

    line_spans = []
    for lw in valid_lines:
        t0 = max(0.0, float(lw[0]["start"]) - 0.05)
        t1 = float(lw[-1]["end"]) + 0.06
        line_spans.append((t0, t1, max(0.2, t1 - t0)))
    max_dur = max((sp[2] for sp in line_spans), default=1.0)

    base_plot_w = 1040.0
    left_m = 68.0
    right_m = 56.0
    vb_w = int(round(left_m + base_plot_w + right_m))
    px_per_sec = base_plot_w / max(max_dur, 0.5)

    y_span = 128.0
    base_wave_amp = 42.0
    row_h = y_span + font_px + 34.0
    top_pad = 22.0
    vb_h = int(round(top_pad + row_h * n_lines + 10.0))

    svg_parts: list[str] = [
        f'<text x="12" y="14" font-size="11.5" font-weight="700" fill="{curve_color}">{_svg_escape(label_text)}</text>'
    ]
    js_lines: list[dict] = []

    for l_idx, (line_words, (t_start, t_end, _)) in enumerate(zip(valid_lines, line_spans)):
        y_base = top_pad + l_idx * row_h
        y_floor = y_base + y_span + 6.0
        y_top = y_floor - y_span
        y_mid = y_floor - y_span * norm_mid
        y_flat_zero = y_floor - y_span * 0.5
        x0 = left_m
        x1 = left_m + (t_end - t_start) * px_per_sec

        svg_parts.append(
            f'<text x="16" y="{y_mid:.1f}" font-size="10.5" font-weight="700" fill="#475569" dominant-baseline="middle">{l_idx + 1}</text>'
        )

        # 1. Sonogram slices (NFFT 256 & 512)
        if include_sonogram:
            for nfft_opt in (256, 512):
                sono_b64 = extract_sonogram_slice_png_b64(
                    sample_times=s_times,
                    norm_samples=s_amps,
                    t_start=t_start,
                    t_end=t_end,
                    max_freq_hz=5000.0,
                    nfft=nfft_opt,
                )
                if sono_b64:
                    svg_parts.append(
                        f'<image class="cmp-sonogram-layer" data-nfft="{nfft_opt}" href="data:image/png;base64,{sono_b64}" '
                        f'x="{x0:.1f}" y="{y_top:.1f}" width="{max(4.0, x1 - x0):.1f}" height="{y_span:.1f}" '
                        f'preserveAspectRatio="none" opacity="0.68" style="display:none;pointer-events:none;"/>'
                    )

        # 2. Formants (F1 / F2 / F3)
        if formants_data is not None:
            ft_all = formants_data["times"]
            f_max_hz = formants_data["max_freq_hz"]
            f_mask = (ft_all >= t_start) & (ft_all <= t_end)
            if np.any(f_mask):
                ft_s = ft_all[f_mask]
                fx_s = left_m + (ft_s - t_start) * px_per_sec
                f_paths = ['<g class="cmp-formant-layer" style="display:none;">']
                for f_key, f_col, f_label in (
                    ("f1", "#DC2626", "F1"),
                    ("f2", "#EA580C", "F2"),
                    ("f3", "#CA8A04", "F3"),
                ):
                    f_vals = formants_data[f_key][f_mask]
                    segs: list[str] = []
                    prev_valid = False
                    prev_t = 0.0
                    for ft_cur, fx, fv in zip(ft_s, fx_s, f_vals):
                        if not np.isnan(fv):
                            fy = y_floor - (fv / f_max_hz) * y_span
                            if y_top <= fy <= y_floor:
                                cmd = "L" if (prev_valid and (ft_cur - prev_t) <= 0.035) else "M"
                                segs.append(f"{cmd}{fx:.1f},{fy:.1f}")
                                prev_valid = True
                                prev_t = float(ft_cur)
                                continue
                        prev_valid = False
                    if segs:
                        f_paths.append(
                            f'<path d="{" ".join(segs)}" fill="none" stroke="{f_col}" stroke-width="1.6" '
                            f'stroke-linecap="round" stroke-linejoin="round" stroke-opacity="0.9"><title>{f_label}</title></path>'
                        )
                f_paths.append("</g>")
                svg_parts.append("".join(f_paths))

        # 3. Right-side 0–5kHz reference axis for Sonogram & Formants
        sono_ref_parts = ['<g class="cmp-sono-ref-layer" style="display:none;">']
        for freq_khz in range(0, 6):
            fy_lbl = y_floor - (freq_khz / 5.0) * y_span
            lbl_txt = f"{freq_khz}kHz" if freq_khz > 0 else "0"
            sono_ref_parts.append(
                f'<text x="{x1 + 6:.1f}" y="{fy_lbl:.1f}" font-size="8.5" fill="#868E96" '
                f'text-anchor="start" dominant-baseline="middle">{lbl_txt}</text>'
            )
        sono_ref_parts.append("</g>")
        svg_parts.append("".join(sono_ref_parts))

        # 4. Pitch reference + curve inside scalable group
        grp_id = f"{prefix}_pgrp_{l_idx}"
        svg_parts.append(
            f'<g id="{grp_id}" class="cmp-pitch-scale-grp" data-yfloor="{y_floor:.2f}">'
            f'<g class="cmp-pitch-ref-layer">'
            f'<line x1="{x0:.1f}" y1="{y_top:.1f}" x2="{x1:.1f}" y2="{y_top:.1f}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="2,3"/>'
            f'<line x1="{x0:.1f}" y1="{y_mid:.1f}" x2="{x1:.1f}" y2="{y_mid:.1f}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4,4"/>'
            f'<line x1="{x0:.1f}" y1="{y_floor:.1f}" x2="{x1:.1f}" y2="{y_floor:.1f}" stroke="#CBD5E1" stroke-width="1"/>'
            f'<text x="{x0 - 6:.1f}" y="{y_top:.1f}" font-size="9" fill="{curve_color}" text-anchor="end" dominant-baseline="middle">{hz_hi:.0f}Hz</text>'
            f'<text x="{x0 - 6:.1f}" y="{y_mid:.1f}" font-size="9.5" font-weight="700" fill="{curve_color}" text-anchor="end" dominant-baseline="middle">{hz_mid:.0f}Hz</text>'
            f'<text x="{x0 - 6:.1f}" y="{y_floor:.1f}" font-size="9" fill="{curve_color}" text-anchor="end" dominant-baseline="middle">{hz_lo:.0f}Hz</text>'
            f'</g>'
        )

        p_mask = (p_times >= t_start) & (p_times <= t_end)
        if np.sum(p_mask) > 2:
            pt_s = p_times[p_mask]
            px_s = left_m + (pt_s - t_start) * px_per_sec
            py_s = y_floor - y_span * p_norm[p_mask]
            pv_s = p_voiced[p_mask]
            svg_parts.append('<g class="cmp-pitch-curve-layer">')
            for k in range(len(pt_s) - 1):
                dash = "" if (pv_s[k] and pv_s[k + 1]) else ' stroke-dasharray="3,3" stroke-opacity="0.45"'
                svg_parts.append(
                    f'<line x1="{px_s[k]:.1f}" y1="{py_s[k]:.1f}" x2="{px_s[k+1]:.1f}" y2="{py_s[k+1]:.1f}" '
                    f'stroke="{curve_color}" stroke-width="2.1" stroke-linecap="round"{dash}/>'
                )
            svg_parts.append("</g>")
        svg_parts.append("</g>")

        # 5. Soundwave (pitch-modulated and flat) with JS payload for live Y scaling
        wave_js_payload = None
        w_mask = (s_times >= t_start) & (s_times <= t_end)
        if np.sum(w_mask) > 10:
            wt = s_times[w_mask]
            wa = s_amps[w_mask]
            step = max(1, len(wt) // 2500)
            wt_s = wt[::step]
            wa_s = wa[::step]
            p_at_w = np.interp(wt_s, p_times, p_norm)
            wx_s = left_m + (wt_s - t_start) * px_per_sec
            wy_mod = (y_floor - y_span * p_at_w) - base_wave_amp * wa_s
            wy_flat = y_flat_zero - base_wave_amp * wa_s
            d_mod = " ".join(f"{'M' if k == 0 else 'L'}{wx_s[k]:.1f},{wy_mod[k]:.1f}" for k in range(len(wx_s)))
            d_flat = " ".join(f"{'M' if k == 0 else 'L'}{wx_s[k]:.1f},{wy_flat[k]:.1f}" for k in range(len(wx_s)))
            svg_parts.append(
                f'<path id="{prefix}_wmod_{l_idx}" class="cmp-wave-mod-layer" d="{d_mod}" fill="none" stroke="{curve_color}" stroke-width="0.7" stroke-opacity="0.42"/>'
                f'<path id="{prefix}_wflat_{l_idx}" class="cmp-wave-flat-layer" d="{d_flat}" fill="none" stroke="{curve_color}" stroke-width="0.8" stroke-opacity="0.72" style="display:none;"/>'
            )
            wave_js_payload = {
                "xs": [round(float(v), 1) for v in wx_s],
                "p": [round(float(v), 4) for v in p_at_w],
                "a": [round(float(v), 4) for v in wa_s],
            }

        if np.sum(p_mask) > 2:
            js_lines.append({
                "idx": l_idx,
                "grp_id": grp_id,
                "wmod_id": f"{prefix}_wmod_{l_idx}",
                "wflat_id": f"{prefix}_wflat_{l_idx}",
                "t0": float(t_start),
                "t1": float(t_end),
                "x0": round(float(x0), 2),
                "x1": round(float(x1), 2),
                "y_top": round(float(y_top), 2),
                "y_floor": round(float(y_floor), 2),
                "y_span": round(float(y_span), 2),
                "base_wave_amp": round(float(base_wave_amp), 2),
                "y_flat": round(float(y_flat_zero), 2),
                "wave": wave_js_payload,
            })

        for w_item in line_words:
            wx_mid = left_m + (0.5 * (float(w_item["start"]) + float(w_item["end"])) - t_start) * px_per_sec
            svg_parts.append(
                f'<text class="cmp-text-layer" x="{wx_mid:.1f}" y="{y_floor + font_px + 2:.1f}" font-size="{font_px * 0.72:.1f}" '
                f'font-weight="600" fill="#1E293B" text-anchor="middle">{_svg_escape(w_item.get("word", ""))}</text>'
            )

    svg_html = (
        f'<svg id="{prefix}_svg" class="cmp-svg" viewBox="0 0 {vb_w} {vb_h}" data-vbw="{vb_w}" '
        f'style="width:100%;height:auto;display:block;background:#FFFFFF;border-radius:6px;cursor:pointer;">'
        + "".join(svg_parts)
        + "</svg>"
    )
    return svg_html, js_lines


def _compute_line_pitch_correlation(
    model_line: list[dict],
    model_prosody: dict,
    my_line: list[dict],
    my_prosody: dict,
    n_points: int = 120,
) -> dict[str, float | None]:
    """Compute voiced-only pitch (F0) and energy-envelope Pearson correlations."""
    result: dict[str, float | None] = {"pitch": None, "energy": None}
    if not model_line or not my_line:
        return result

    def _sample_series(line: list[dict], pros: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        t0 = max(0.0, float(line[0]["start"]) - 0.02)
        t1 = float(line[-1]["end"]) + 0.02
        if t1 - t0 < 0.08:
            return None
        pt = np.asarray(pros["times"], dtype=float)
        pn = np.asarray(pros["norm_pitch"], dtype=float)
        pv = np.asarray(pros.get("voiced_mask", np.ones_like(pt, dtype=bool)), dtype=bool)
        pe = np.asarray(pros.get("norm_energy", np.zeros_like(pt, dtype=float)), dtype=float)
        mask = (pt >= t0) & (pt <= t1)
        if np.sum(mask) < 4:
            return None
        grid = np.linspace(float(pt[mask][0]), float(pt[mask][-1]), n_points)
        p_interp = np.interp(grid, pt[mask], pn[mask])
        e_interp = np.interp(grid, pt[mask], pe[mask])
        v_interp = np.interp(grid, pt[mask], pv[mask].astype(float)) >= 0.5
        return p_interp, e_interp, v_interp

    s_m = _sample_series(model_line, model_prosody)
    s_u = _sample_series(my_line, my_prosody)
    if s_m is None or s_u is None:
        return result

    p_m, e_m, v_m = s_m
    p_u, e_u, v_u = s_u

    # 1. Voiced-only pitch correlation (ignores unvoiced consonants / silence gaps)
    both_voiced = v_m & v_u
    if np.sum(both_voiced) >= 10:
        pm_v = p_m[both_voiced]
        pu_v = p_u[both_voiced]
        if float(np.std(pm_v)) >= 1e-6 and float(np.std(pu_v)) >= 1e-6:
            r_p = float(np.corrcoef(pm_v, pu_v)[0, 1])
            if np.isfinite(r_p):
                result["pitch"] = r_p

    # 2. Energy envelope correlation (rhythm / stress beats)
    if float(np.std(e_m)) >= 1e-6 and float(np.std(e_u)) >= 1e-6:
        r_e = float(np.corrcoef(e_m, e_u)[0, 1])
        if np.isfinite(r_e):
            result["energy"] = r_e

    return result


def build_comparison_html(
    model_wav: bytes,
    model_lines: list[list[dict]],
    model_prosody: dict,
    my_wav: bytes,
    my_lines: list[list[dict]],
    my_prosody: dict,
    title_text: str = "Model vs. My Voice",
    font_px: int = 22,
    layout_mode: str = "Block (A → B)",
    standalone_page: bool = False,
) -> str:
    m_b64 = base64.b64encode(model_wav).decode("ascii")
    u_b64 = base64.b64encode(my_wav).decode("ascii")
    m_js_all: list[dict] = []
    u_js_all: list[dict] = []

    is_overlay = layout_mode == "Overlay (Model + Mine)"
    model_formants = None
    my_formants = None
    if not is_overlay:
        try:
            model_formants = extract_formants_bytes(model_wav, max_formant_hz=5000.0)
        except Exception:
            model_formants = None
        try:
            my_formants = extract_formants_bytes(my_wav, max_formant_hz=5000.0)
        except Exception:
            my_formants = None

    if layout_mode == "Block (A → B)":
        m_svg, m_js = _build_single_track_svg_panel(
            model_wav,
            model_lines,
            model_prosody,
            "cmp_m",
            "#1E8494",
            "Model Voice",
            font_px,
            formants_data=model_formants,
            include_sonogram=True,
        )
        u_svg, u_js = _build_single_track_svg_panel(
            my_wav,
            my_lines,
            my_prosody,
            "cmp_u",
            "#EA580C",
            "My Voice",
            font_px,
            formants_data=my_formants,
            include_sonogram=True,
        )
        m_js_all.extend(m_js)
        u_js_all.extend(u_js)
        tracks_html = (
            f'<div class="cmp-track-box">{m_svg}</div>'
            f'<div class="cmp-track-box">{u_svg}</div>'
        )
    elif layout_mode == "Line by line (ABAB)":
        blocks: list[str] = []
        n_pairs = max(len(model_lines), len(my_lines))
        for i in range(n_pairs):
            r_badge = ""
            if i < len(model_lines) and i < len(my_lines):
                corrs = _compute_line_pitch_correlation(
                    model_lines[i], model_prosody, my_lines[i], my_prosody
                )
                badge_parts: list[str] = []
                for lbl, r_val in (("Pitch", corrs["pitch"]), ("Energy", corrs["energy"])):
                    if r_val is not None:
                        r_color = "#059669" if r_val >= 0.7 else ("#D97706" if r_val >= 0.4 else "#64748B")
                        badge_parts.append(
                            f'<span style="display:inline-block;margin-left:6px;padding:1px 8px;'
                            f'border-radius:999px;font-size:10.5px;font-weight:700;color:#fff;'
                            f'background:{r_color};">{lbl} r = {r_val:+.2f}</span>'
                        )
                r_badge = "".join(badge_parts)
            pair_parts: list[str] = [f'<div class="cmp-pair-hdr">Line {i + 1}{r_badge}</div>']
            if i < len(model_lines) and model_lines[i]:
                ms, mj = _build_single_track_svg_panel(
                    model_wav,
                    [model_lines[i]],
                    model_prosody,
                    f"cmp_m_{i}",
                    "#1E8494",
                    "Model Voice",
                    font_px,
                    formants_data=model_formants,
                    include_sonogram=True,
                )
                m_js_all.extend(mj)
                pair_parts.append(f'<div class="cmp-sub-track">{ms}</div>')
            if i < len(my_lines) and my_lines[i]:
                us, uj = _build_single_track_svg_panel(
                    my_wav,
                    [my_lines[i]],
                    my_prosody,
                    f"cmp_u_{i}",
                    "#EA580C",
                    "My Voice",
                    font_px,
                    formants_data=my_formants,
                    include_sonogram=True,
                )
                u_js_all.extend(uj)
                pair_parts.append(f'<div class="cmp-sub-track">{us}</div>')
            blocks.append(f'<div class="cmp-track-box">{"".join(pair_parts)}</div>')
        tracks_html = "".join(blocks)
    else:
        # Overlay (Model + Mine): Pitch + Soundwave overlaid in teal & violet (no sonogram/formants)
        def _line_series(lines_list: list[list[dict]], prosody: dict, idx: int):
            if idx >= len(lines_list) or not lines_list[idx]:
                return None
            lw = lines_list[idx]
            t0 = max(0.0, lw[0]["start"] - 0.05)
            t1 = lw[-1]["end"] + 0.06
            return lw, t0, t1, max(0.2, t1 - t0), prosody

        m_snapped = refine_word_boundaries_by_energy(model_lines, model_prosody)
        u_snapped = refine_word_boundaries_by_energy(my_lines, my_prosody)
        n_pairs = max(len(m_snapped), len(u_snapped))
        vb_w, left_m, base_plot_w, y_span, base_wave_amp = 1168, 68.0, 1080.0, 130.0, 44.0
        row_h = y_span + font_px + 36.0
        top_pad = 22.0
        vb_h = int(round(top_pad + max(1, n_pairs) * row_h + 16.0))
        parts: list[str] = []

        for i in range(n_pairs):
            ms_info = _line_series(m_snapped, model_prosody, i)
            us_info = _line_series(u_snapped, my_prosody, i)
            max_dur = max(ms_info[3] if ms_info else 0.2, us_info[3] if us_info else 0.2)
            px_per_sec = base_plot_w / max_dur
            y_base = top_pad + i * row_h
            y_floor = y_base + y_span
            y_top = y_floor - y_span
            y_mid = y_floor - y_span * 0.5
            x0, x1 = left_m, left_m + base_plot_w

            parts.append(
                f'<text x="14" y="{y_mid:.1f}" font-size="11" font-weight="700" fill="#334155" dominant-baseline="middle">{i + 1}</text>'
                f'<line x1="{x0:.1f}" y1="{y_top:.1f}" x2="{x1:.1f}" y2="{y_top:.1f}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="2,3"/>'
                f'<line x1="{x0:.1f}" y1="{y_mid:.1f}" x2="{x1:.1f}" y2="{y_mid:.1f}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4,4"/>'
                f'<line x1="{x0:.1f}" y1="{y_floor:.1f}" x2="{x1:.1f}" y2="{y_floor:.1f}" stroke="#CBD5E1" stroke-width="1"/>'
            )
            if ms_info and us_info:
                corrs = _compute_line_pitch_correlation(
                    ms_info[0], model_prosody, us_info[0], my_prosody
                )
                badge_x = x0 + 4.0
                for lbl, r_val in (("P", corrs["pitch"]), ("E", corrs["energy"])):
                    if r_val is not None:
                        r_color = "#059669" if r_val >= 0.7 else ("#D97706" if r_val >= 0.4 else "#64748B")
                        parts.append(
                            f'<text x="{badge_x:.1f}" y="{y_top - 4:.1f}" font-size="10.5" font-weight="700" '
                            f'fill="{r_color}">{lbl}: {r_val:+.2f}</text>'
                        )
                        badge_x += 62.0

            for info, color, is_model in ((ms_info, "#1E8494", True), (us_info, "#EA580C", False)):
                if not info:
                    continue
                lw, t_start, t_end, dur, pros = info
                p_times = np.asarray(pros["times"], dtype=float)
                p_norm = np.asarray(pros["norm_pitch"], dtype=float)
                p_voiced = np.asarray(pros.get("voiced_mask", np.ones_like(p_times, dtype=bool)), dtype=bool)
                s_times = np.asarray(pros["sample_times"], dtype=float)
                s_amps = np.asarray(pros["norm_samples"], dtype=float)

                w_mask = (s_times >= t_start) & (s_times <= t_end)
                if np.sum(w_mask) > 10:
                    wt, wa = s_times[w_mask], s_amps[w_mask]
                    step = max(1, len(wt) // 2500)
                    wt_s, wa_s = wt[::step], wa[::step]
                    p_at_w = np.interp(wt_s, p_times, p_norm)
                    wx_s = left_m + (wt_s - t_start) * px_per_sec
                    wy_s = (y_floor - y_span * p_at_w) - base_wave_amp * wa_s
                    d_w = " ".join(f"{'M' if k == 0 else 'L'}{wx_s[k]:.1f},{wy_s[k]:.1f}" for k in range(len(wx_s)))
                    parts.append(f'<path d="{d_w}" fill="none" stroke="{color}" stroke-width="0.7" stroke-opacity="0.28"/>')

                p_mask = (p_times >= t_start) & (p_times <= t_end)
                if np.sum(p_mask) > 2:
                    pt_s = p_times[p_mask]
                    px_s = left_m + (pt_s - t_start) * px_per_sec
                    py_s = y_floor - y_span * p_norm[p_mask]
                    pv_s = p_voiced[p_mask]
                    for k in range(len(pt_s) - 1):
                        dash = "" if (pv_s[k] and pv_s[k + 1]) else ' stroke-dasharray="3,3" stroke-opacity="0.45"'
                        parts.append(
                            f'<line x1="{px_s[k]:.1f}" y1="{py_s[k]:.1f}" x2="{px_s[k+1]:.1f}" y2="{py_s[k+1]:.1f}" '
                            f'stroke="{color}" stroke-width="2.3" stroke-linecap="round"{dash}/>'
                        )
                    js_entry = {
                        "idx": i, "t0": float(t_start), "t1": float(t_end),
                        "x0": round(float(x0), 2), "x1": round(float(x0 + dur * px_per_sec), 2),
                        "y_top": round(float(y_top), 2), "y_floor": round(float(y_floor), 2),
                    }
                    if is_model:
                        m_js_all.append(js_entry)
                    else:
                        u_js_all.append(js_entry)

                if is_model:
                    for w_item in lw:
                        wx_mid = left_m + (0.5 * (float(w_item["start"]) + float(w_item["end"])) - t_start) * px_per_sec
                        parts.append(
                            f'<text x="{wx_mid:.1f}" y="{y_floor + font_px + 4:.1f}" font-size="{font_px * 0.72:.1f}" '
                            f'font-weight="600" fill="#1E293B" text-anchor="middle">{_svg_escape(w_item.get("word", ""))}</text>'
                        )

        tracks_html = (
            '<div class="cmp-track-box">'
            '<div class="cmp-track-hdr" style="color:#334155;">'
            '<span style="color:#1E8494;">■ Model Voice</span> &nbsp; '
            '<span style="color:#EA580C;">■ My Voice</span> &nbsp; (Pitch + Soundwave Overlay)'
            '</div>'
            f'<svg id="cmp_ov_svg" class="cmp-svg" viewBox="0 0 {vb_w} {vb_h}" data-vbw="{vb_w}" style="width:100%;height:auto;display:block;background:#FFFFFF;border-radius:6px;cursor:pointer;">'
            + "".join(parts)
            + '</svg></div>'
        )

    sono_toggles_html = ""
    if not is_overlay:
        sono_toggles_html = """
        <label class="cmp-pill active" id="cmp_lbl_pitch"><input type="checkbox" id="cmp_chk_pitch" checked> Pitch</label>
        <label class="cmp-pill active" id="cmp_lbl_wave"><input type="checkbox" id="cmp_chk_wave" checked> Wave</label>
        <label class="cmp-pill" id="cmp_lbl_sono"><input type="checkbox" id="cmp_chk_sono"> Sonogram</label>
        <span id="cmp_nfft_group" class="cmp-nfft-group" title="Sonogram resolution">
          <span>NFFT</span>
          <button id="cmp_btn_nfft_256" type="button" class="cmp-nfft-btn">256</button>
          <button id="cmp_btn_nfft_512" type="button" class="cmp-nfft-btn active">512</button>
        </span>
        <label class="cmp-pill" id="cmp_lbl_formants"><input type="checkbox" id="cmp_chk_formants"> Formants</label>
        <label class="cmp-pill active" id="cmp_lbl_text"><input type="checkbox" id="cmp_chk_text" checked> Text</label>
        """

    css = """
    <style>
      body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 8px; background: #0f172a; }
      .cmp-card { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 12px; }
      .cmp-toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; padding: 8px 10px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; }
      .cmp-toolbar-sub { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; margin-bottom: 10px; padding: 6px 10px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 8px; }
      .cmp-btn { padding: 6px 14px; border-radius: 7px; border: none; color: #fff; font-weight: 700; font-size: 13px; cursor: pointer; }
      .btn-model { background: #1E8494; }
      .btn-mine { background: #EA580C; }
      .btn-stop { background: #475569; }
      .cmp-pill { display: inline-flex; align-items: center; gap: 4px; padding: 3px 9px; border-radius: 999px; border: 1px solid #cbd5e1; background: #ffffff; color: #475569; font-size: 11.5px; font-weight: 600; cursor: pointer; user-select: none; }
      .cmp-pill input { display: none; }
      .cmp-pill.active { background: #e0f2fe; border-color: #0284c7; color: #0369a1; }
      .cmp-nfft-group { display: none; align-items: center; gap: 3px; padding: 2px 6px; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 999px; font-size: 11px; font-weight: 600; color: #475569; }
      .cmp-nfft-group.visible { display: inline-flex; }
      .cmp-nfft-btn { padding: 2px 6px; border-radius: 999px; border: none; background: transparent; color: #475569; font-size: 11px; font-weight: 600; cursor: pointer; }
      .cmp-nfft-btn.active { background: #0e7490; color: #ffffff; }
      .cmp-scale-group { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-left: auto; padding: 3px 8px; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; }
      .cmp-mini-slider { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 600; color: #334155; }
      .cmp-mini-slider input { width: 82px; accent-color: #0e7490; cursor: pointer; }
      .cmp-mini-val { min-width: 34px; text-align: right; font-variant-numeric: tabular-nums; color: #0e7490; font-size: 10.5px; }
      .cmp-mini-btn { padding: 2px 7px; border-radius: 5px; border: 1px solid #94a3b8; background: #f8fafc; color: #0f172a; font-size: 11px; font-weight: 600; cursor: pointer; }
      .cmp-stage { width: 100%; overflow-x: auto; }
      .cmp-track-box { border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px; margin-bottom: 10px; background: #f8fafc; overflow-x: auto; }
      .cmp-track-hdr { font-size: 12px; font-weight: 700; margin-bottom: 4px; }
      .cmp-pair-hdr { font-size: 11px; font-weight: 700; color: #64748b; margin-bottom: 4px; }
      .cmp-sub-track { margin-bottom: 6px; }
    </style>
    """
    body = f"""
    <div class="cmp-card">
      <div class="cmp-toolbar">
        <button id="btn_play_model" class="cmp-btn btn-model">▶ Play Model</button>
        <button id="btn_play_mine" class="cmp-btn btn-mine">▶ Play My Voice</button>
        <button id="btn_stop_both" class="cmp-btn btn-stop">⏹ Stop</button>
        <span style="font-size:12px;color:#475569;margin-left:auto;">Click anywhere on a curve to jump &amp; play</span>
      </div>
      <div class="cmp-toolbar-sub">
        {sono_toggles_html}
        <div class="cmp-scale-group">
          <label class="cmp-mini-slider" title="Horizontal Zoom">
            <span>X</span>
            <input id="cmp_xscale" type="range" min="0.4" max="3.0" step="0.05" value="1.0"/>
            <span id="cmp_xscale_val" class="cmp-mini-val">1.00x</span>
          </label>
          <button id="cmp_autofit_btn" type="button" class="cmp-mini-btn">Auto Fit</button>
          <label class="cmp-mini-slider" title="Pitch Vertical Scale">
            <span>Pitch Y</span>
            <input id="cmp_pyscale" type="range" min="0.3" max="3.0" step="0.1" value="1.0"/>
            <span id="cmp_pyscale_val" class="cmp-mini-val">1.0x</span>
          </label>
          <label class="cmp-mini-slider" title="Wave Vertical Scale">
            <span>Wave Y</span>
            <input id="cmp_wyscale" type="range" min="0.2" max="3.0" step="0.1" value="1.0"/>
            <span id="cmp_wyscale_val" class="cmp-mini-val">1.0x</span>
          </label>
        </div>
      </div>
      <audio id="aud_model" preload="metadata" src="data:audio/wav;base64,{m_b64}"></audio>
      <audio id="aud_mine" preload="metadata" src="data:audio/wav;base64,{u_b64}"></audio>
      <div id="cmp_stage" class="cmp-stage">{tracks_html}</div>
    </div>
    <script>
    (() => {{
      const audM = document.getElementById("aud_model");
      const audU = document.getElementById("aud_mine");
      const linesM = {json.dumps(m_js_all)};
      const linesU = {json.dumps(u_js_all)};
      const allLines = linesM.concat(linesU);
      const svgs = Array.from(document.querySelectorAll("svg.cmp-svg"));

      const xScaleEl = document.getElementById("cmp_xscale");
      const xScaleValEl = document.getElementById("cmp_xscale_val");
      const autoFitBtn = document.getElementById("cmp_autofit_btn");
      const pyScaleEl = document.getElementById("cmp_pyscale");
      const pyScaleValEl = document.getElementById("cmp_pyscale_val");
      const wyScaleEl = document.getElementById("cmp_wyscale");
      const wyScaleValEl = document.getElementById("cmp_wyscale_val");

      const chkPitch = document.getElementById("cmp_chk_pitch");
      const chkWave = document.getElementById("cmp_chk_wave");
      const chkSono = document.getElementById("cmp_chk_sono");
      const chkFormants = document.getElementById("cmp_chk_formants");
      const chkText = document.getElementById("cmp_chk_text");
      const nfftGroup = document.getElementById("cmp_nfft_group");
      const btnNfft256 = document.getElementById("cmp_btn_nfft_256");
      const btnNfft512 = document.getElementById("cmp_btn_nfft_512");
      let currentNfft = "512";

      function stopAll() {{ audM.pause(); audU.pause(); }}
      document.getElementById("btn_play_model").onclick = () => {{ stopAll(); audM.currentTime = 0; audM.play(); }};
      document.getElementById("btn_play_mine").onclick = () => {{ stopAll(); audU.currentTime = 0; audU.play(); }};
      document.getElementById("btn_stop_both").onclick = stopAll;

      function applyXScale(val) {{
        const c = Math.max(0.4, Math.min(3.0, val));
        if (xScaleEl) xScaleEl.value = c.toFixed(2);
        if (xScaleValEl) xScaleValEl.textContent = `${{c.toFixed(2)}}x`;
        const pct = `${{Math.round(c * 100)}}%`;
        svgs.forEach(s => {{ s.style.width = pct; s.style.minWidth = pct; }});
      }}

      function applyVerticalScales() {{
        const py = parseFloat(pyScaleEl ? pyScaleEl.value : "1.0") || 1.0;
        const wy = parseFloat(wyScaleEl ? wyScaleEl.value : "1.0") || 1.0;
        if (pyScaleValEl) pyScaleValEl.textContent = `${{py.toFixed(1)}}x`;
        if (wyScaleValEl) wyScaleValEl.textContent = `${{wy.toFixed(1)}}x`;

        allLines.forEach(ln => {{
          if (!ln.grp_id) return;
          const pGrp = document.getElementById(ln.grp_id);
          if (pGrp) {{
            const yf = ln.y_floor;
            pGrp.setAttribute("transform", `translate(0, ${{yf}}) scale(1, ${{py}}) translate(0, ${{-yf}})`);
          }}
          if (ln.wave) {{
            const xs = ln.wave.xs, ps = ln.wave.p, as = ln.wave.a;
            const yf = ln.y_floor, yspan = ln.y_span * py, wamp = ln.base_wave_amp * wy, yflat = ln.y_flat;
            const partsMod = new Array(xs.length);
            const partsFlat = new Array(xs.length);
            for (let k = 0; k < xs.length; k++) {{
              const ym = (yf - yspan * ps[k]) - wamp * as[k];
              const yfl = yflat - wamp * as[k];
              partsMod[k] = `${{k === 0 ? "M" : "L"}}${{xs[k]}},${{ym.toFixed(1)}}`;
              partsFlat[k] = `${{k === 0 ? "M" : "L"}}${{xs[k]}},${{yfl.toFixed(1)}}`;
            }}
            const modPath = document.getElementById(ln.wmod_id);
            const flatPath = document.getElementById(ln.wflat_id);
            if (modPath) modPath.setAttribute("d", partsMod.join(" "));
            if (flatPath) flatPath.setAttribute("d", partsFlat.join(" "));
          }}
        }});
      }}

      function applyLayerVisibility() {{
        if (!chkPitch) return;
        const pairs = [
          [chkPitch, document.getElementById("cmp_lbl_pitch")],
          [chkWave, document.getElementById("cmp_lbl_wave")],
          [chkSono, document.getElementById("cmp_lbl_sono")],
          [chkFormants, document.getElementById("cmp_lbl_formants")],
          [chkText, document.getElementById("cmp_lbl_text")],
        ];
        pairs.forEach(([c, l]) => {{ if (c && l) l.classList.toggle("active", c.checked); }});

        const pOn = chkPitch.checked;
        const wOn = chkWave.checked;
        const sOn = chkSono.checked;
        const fOn = chkFormants.checked;
        const tOn = chkText.checked;

        document.querySelectorAll(".cmp-sonogram-layer").forEach(el => {{
          const n = el.getAttribute("data-nfft") || "512";
          el.style.display = (sOn && n === currentNfft) ? "inline" : "none";
        }});
        if (nfftGroup) nfftGroup.classList.toggle("visible", sOn);
        if (btnNfft256 && btnNfft512) {{
          btnNfft256.classList.toggle("active", currentNfft === "256");
          btnNfft512.classList.toggle("active", currentNfft === "512");
        }}
        document.querySelectorAll(".cmp-formant-layer").forEach(el => {{
          el.style.display = fOn ? "inline" : "none";
        }});
        document.querySelectorAll(".cmp-sono-ref-layer").forEach(el => {{
          el.style.display = (sOn || fOn) ? "inline" : "none";
        }});
        document.querySelectorAll(".cmp-pitch-curve-layer, .cmp-pitch-ref-layer").forEach(el => {{
          el.style.display = pOn ? "inline" : "none";
        }});
        document.querySelectorAll(".cmp-wave-mod-layer").forEach(el => {{
          el.style.display = (wOn && pOn) ? "inline" : "none";
        }});
        document.querySelectorAll(".cmp-wave-flat-layer").forEach(el => {{
          el.style.display = (wOn && !pOn) ? "inline" : "none";
        }});
        document.querySelectorAll(".cmp-text-layer").forEach(el => {{
          el.style.display = tOn ? "inline" : "none";
        }});
      }}

      if (xScaleEl) xScaleEl.addEventListener("input", () => applyXScale(parseFloat(xScaleEl.value || "1.0")));
      if (autoFitBtn) autoFitBtn.addEventListener("click", () => applyXScale(1.0));
      if (pyScaleEl) pyScaleEl.addEventListener("input", applyVerticalScales);
      if (wyScaleEl) wyScaleEl.addEventListener("input", applyVerticalScales);
      [chkPitch, chkWave, chkSono, chkFormants, chkText].forEach(el => {{
        if (el) el.addEventListener("change", applyLayerVisibility);
      }});
      if (btnNfft256) btnNfft256.addEventListener("click", () => {{ currentNfft = "256"; applyLayerVisibility(); }});
      if (btnNfft512) btnNfft512.addEventListener("click", () => {{ currentNfft = "512"; applyLayerVisibility(); }});

      svgs.forEach(svg => {{
        const isModelOnly = svg.id.startsWith("cmp_m");
        const isOverlay = svg.id === "cmp_ov_svg";
        const targetAud = isModelOnly || isOverlay ? audM : audU;
        const targetLines = isModelOnly || isOverlay ? linesM : linesU;
        svg.addEventListener("click", (ev) => {{
          const ctm = svg.getScreenCTM();
          if (!ctm) return;
          const pt = svg.createSVGPoint();
          pt.x = ev.clientX; pt.y = ev.clientY;
          const loc = pt.matrixTransform(ctm.inverse());
          for (const ln of targetLines) {{
            if (loc.x >= ln.x0 && loc.x <= ln.x1 && loc.y >= ln.y_top && loc.y <= ln.y_floor) {{
              stopAll();
              const frac = (loc.x - ln.x0) / Math.max(ln.x1 - ln.x0, 1e-6);
              targetAud.currentTime = Math.max(0, ln.t0 + Math.max(0, Math.min(1, frac)) * (ln.t1 - ln.t0));
              targetAud.play();
              return;
            }}
          }}
        }});
      }});

      applyXScale(1.0);
      applyVerticalScales();
      applyLayerVisibility();
    }})();
    </script>
    """
    if standalone_page:
        return f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{_svg_escape(title_text)}</title>{css}</head><body>{body}</body></html>"
    return f"{css}{body}"


def main() -> None:
    st.title("🎙️ Prosody Tutor (Local)")
    st.session_state.setdefault("tutor_cache", {})
    st.session_state.setdefault("tutor_analysis_cache", {})
    st.session_state.setdefault("tutor_active_key", "")
    st.session_state.setdefault("whisper_draft_text", "")
    st.session_state.setdefault("tutor_font_px", 24)
    st.session_state.setdefault("tutor_max_words_line", 14)
    st.session_state.setdefault("tutor_max_line_sec", 4.2)
    st.session_state.setdefault("last_gemini_usage", {
        "model": GEMINI_MODEL_ID,
        "input_tokens": 0,
        "output_tokens": 0,
        "usd": 0.0,
        "cached": False,
    })

    daily_gem = _load_daily_gemini_usage()
    last_gem = st.session_state["last_gemini_usage"]
    u_col1, u_col2, u_col3 = st.columns([1.4, 1.4, 1.2])
    u_col1.metric(
        "Gemini API（最後のタスク）",
        f"${last_gem['usd']:.5f}",
        delta="Cache Hit ($0)" if last_gem.get("cached") else f"In:{last_gem['input_tokens']} / Out:{last_gem['output_tokens']} tok",
        delta_color="off",
    )
    u_col2.metric(
        f"Gemini API（本日の通算 · {daily_gem['date']}）",
        f"${daily_gem['usd']:.5f}",
        delta=f"{daily_gem['calls']} calls · {daily_gem['input_tokens'] + daily_gem['output_tokens']} tok",
        delta_color="off",
    )
    u_col3.metric(
        "使用モデル",
        GEMINI_MODEL_ID,
        delta=f"TTS: {ELEVENLABS_MODEL_ID}",
        delta_color="off",
    )

    with st.expander("📂 保存済み解析データ（Snapshot）を Load（API消費ゼロ）", expanded=False):
        ld_c1, ld_c2 = st.columns(2)
        with ld_c1:
            saved_files = _list_saved_snapshots()
            if saved_files:
                selected_snap = st.selectbox(
                    "ローカル保存済みファイル（./saved_snapshots/）",
                    options=saved_files,
                    format_func=lambda p: p.name,
                    key="sel_local_snapshot",
                )
                if st.button("選択したローカルデータを Load", use_container_width=True, key="btn_load_local_snap"):
                    try:
                        restore_snapshot_into_session(selected_snap.read_bytes())
                        st.success(f"復元しました: {selected_snap.name}")
                        st.rerun()
                    except Exception as err:
                        st.error(f"Load エラー: {err}")
            else:
                st.caption("まだ `./saved_snapshots/` に保存データはありません。下の描画画面から保存できます。")

        with ld_c2:
            uploaded_snap = st.file_uploader(
                "スナップショット JSON をドロップして Load",
                type=["json"],
                key="up_snapshot_json",
            )
            if st.button("ドロップした JSON を Load", use_container_width=True, key="btn_load_uploaded_snap"):
                if not uploaded_snap:
                    st.warning("先にスナップショット `.json` ファイルをドロップまたは選択してください。")
                else:
                    try:
                        restore_snapshot_into_session(uploaded_snap.getvalue())
                        st.success(f"復元しました: {uploaded_snap.name}")
                        st.rerun()
                    except Exception as err:
                        st.error(f"Load エラー: {err}")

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
                "例文を入力（改行 \\n で強制改行可能）",
                value="I didn't order the spicy one.\nI asked for the mild version.",
                height=90,
                max_chars=3000,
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
                            plan, gem_meta = analyze_prosody_and_ipa(txt, accent_group, context_hint, byok_g)
                        _record_daily_gemini_usage(gem_meta["usd"], gem_meta["input_tokens"], gem_meta["output_tokens"])
                        with st.spinner(f"ElevenLabs ({ELEVENLABS_MODEL_ID}) で音声を生成中..."):
                            raw_wav = synthesize_with_voice_id(txt, vid, elevenlabs_api_key=byok_e)
                        st.session_state["tutor_cache"][key_hash] = {
                            "text": txt,
                            "accent": accent_group,
                            "voice_label": voice_label,
                            "plan": plan,
                            "raw_wav": raw_wav,
                        }
                        st.session_state["last_gemini_usage"] = {**gem_meta, "cached": False}
                    except Exception as err:
                        st.error(f"エラー: {err}")
                        st.stop()
                else:
                    st.session_state["last_gemini_usage"] = {
                        "model": GEMINI_MODEL_ID,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "usd": 0.0,
                        "cached": True,
                    }
                st.session_state["tutor_active_key"] = key_hash
                st.rerun()

    else:
        col_audio, col_sub = st.columns([2.0, 2.0])
        with col_audio:
            audio_source_mode = st.radio(
                "音声ソース",
                options=["アップロード", "マイク録音"],
                horizontal=True,
                key="tutor_audio_source_mode",
            )
            if audio_source_mode == "アップロード":
                uploaded_audio = st.file_uploader(
                    "音声ファイルをドロップ / 選択",
                    type=["wav", "mp3", "m4a", "ogg", "flac"],
                    key="tutor_audio_upload",
                )
            else:
                uploaded_audio = st.audio_input(
                    "マイクで録音（停止後にそのまま解析可能）",
                    key="tutor_audio_record",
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
                        st.warning("先に音声ファイルをアップロードするか、マイクで録音してください。")
                    else:
                        try:
                            with st.spinner("WAV 変換と Whisper 文字起こし中..."):
                                wav_tmp = uploaded_audio_to_wav_bytes(uploaded_audio)
                                st.session_state["whisper_draft_text"] = transcribe_wav_with_whisper(wav_tmp, whisper_size)
                        except Exception as err:
                            st.error(f"Whisper 文字起こしエラー: {err}")

                sample_text = st.text_area(
                    "文字起こし結果（改行 \\n で強制改行可能）",
                    value=st.session_state["whisper_draft_text"],
                    height=85,
                    max_chars=3000,
                    key="tutor_text_whisper",
                )
                st.session_state["whisper_draft_text"] = sample_text
            else:
                sample_text = st.text_area(
                    "テキスト入力（改行 \\n で強制改行可能）",
                    value=st.session_state["whisper_draft_text"] or "I didn't order the spicy one.\nI asked for the mild version.",
                    height=115,
                    max_chars=3000,
                    key="tutor_text_manual",
                )

        if st.button("音声とテキストで解析", type="primary", use_container_width=True, key="btn_analyze_upload"):
            txt = sample_text.strip()
            if not uploaded_audio:
                st.warning("先に音声ファイルをアップロードするか、マイクで録音してください。")
            elif not txt:
                st.warning("英文テキストを入力するか、Whisper で文字起こししてください。")
            else:
                up_bytes = uploaded_audio.getvalue()
                up_hash = hashlib.sha256(up_bytes).hexdigest()[:12]
                src_label = (
                    f"Uploaded ({uploaded_audio.name})"
                    if audio_source_mode == "アップロード"
                    else f"Recorded ({uploaded_audio.name or 'mic.wav'})"
                )
                key_hash = hashlib.sha256(f"up|{txt}|{ipa_accent}|{context_hint}|{up_hash}".encode()).hexdigest()[:16]
                if key_hash not in st.session_state["tutor_cache"]:
                    try:
                        with st.spinner(f"Gemini ({GEMINI_MODEL_ID}) で強勢・IPA を解析中..."):
                            plan, gem_meta = analyze_prosody_and_ipa(txt, ipa_accent, context_hint, byok_g)
                        _record_daily_gemini_usage(gem_meta["usd"], gem_meta["input_tokens"], gem_meta["output_tokens"])
                        with st.spinner("音声を WAV 変換中..."):
                            raw_wav = uploaded_audio_to_wav_bytes(uploaded_audio)
                        st.session_state["tutor_cache"][key_hash] = {
                            "text": txt,
                            "accent": ipa_accent,
                            "voice_label": src_label,
                            "plan": plan,
                            "raw_wav": raw_wav,
                        }
                        st.session_state["last_gemini_usage"] = {**gem_meta, "cached": False}
                    except Exception as err:
                        st.error(f"音声解析エラー: {err}")
                        st.stop()
                else:
                    st.session_state["last_gemini_usage"] = {
                        "model": GEMINI_MODEL_ID,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "usd": 0.0,
                        "cached": True,
                    }
                st.session_state["tutor_active_key"] = key_hash
                st.rerun()

    active = st.session_state["tutor_cache"].get(st.session_state["tutor_active_key"])
    if not active:
        return

    st.divider()

    raw_wav = active["raw_wav"]
    full_dur = get_wav_duration(raw_wav)

    st.markdown("**音声全体バー & 練習区間（start 〜 end / 最長60秒）**")
    st.audio(raw_wav, format="audio/wav")

    active_key = st.session_state["tutor_active_key"]
    if st.session_state.get("tutor_window_for_key") != active_key:
        st.session_state["tutor_window"] = (0.0, float(round(min(full_dur, MAX_WINDOW_SEC), 2)))
        st.session_state["tutor_window_for_key"] = active_key

    st.session_state.setdefault("tutor_window", (0.0, float(round(min(full_dur, MAX_WINDOW_SEC), 2))))
    cur_s, cur_e = st.session_state["tutor_window"]
    cur_s = round(max(0.0, min(float(cur_s), float(round(full_dur, 2)))), 2)
    cur_e = round(max(cur_s, min(float(cur_e), float(round(full_dur, 2)))), 2)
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

    window_wav = slice_wav_window(raw_wav, win_start, win_end)

    dl_col1, dl_col2 = st.columns(2)
    dl_col1.download_button(
        label="🔊 全体 WAV をダウンロード",
        data=raw_wav,
        file_name=f"prosody_full_{st.session_state['tutor_active_key']}.wav",
        mime="audio/wav",
        use_container_width=True,
        key="btn_dl_full_wav",
    )
    dl_col2.download_button(
        label="✂️ 選択区間 WAV をダウンロード",
        data=window_wav,
        file_name=f"prosody_clip_{st.session_state['tutor_active_key']}.wav",
        mime="audio/wav",
        use_container_width=True,
        key="btn_dl_clip_wav",
    )

    s1, s2, s3 = st.columns(3)
    font_px = s1.slider(
        "文字サイズ",
        min_value=14,
        max_value=40,
        step=1,
        key="tutor_font_px",
    )
    max_words_line = s2.slider(
        "1行の最大語数（ポーズ・句読点で自動改行）",
        min_value=6,
        max_value=20,
        step=1,
        key="tutor_max_words_line",
    )
    max_line_sec = s3.slider(
        "1行の最大秒数",
        min_value=1.0,
        max_value=8.0,
        step=0.2,
        key="tutor_max_line_sec",
    )

    plan = active["plan"]
    try:
        analysis_key = f"{st.session_state['tutor_active_key']}|{win_start:.2f}|{win_end:.2f}"
        cached_analysis = st.session_state["tutor_analysis_cache"].get(analysis_key)
        if cached_analysis is None:
            align_plan, surface_words = prepare_alignment_plan_and_surface_map(plan)
            aligned_lines = align_syllables_mms_fa(window_wav, align_plan)
            aligned_lines = restore_surface_words_on_aligned_lines(aligned_lines, surface_words)
            gated_prosody = extract_radical_prosody_gated_bytes(window_wav)
            cached_analysis = {
                "aligned_lines": aligned_lines,
                "gated_prosody": gated_prosody,
            }
            st.session_state["tutor_analysis_cache"][analysis_key] = cached_analysis

        regrouped_lines = regroup_lines_smart(
            cached_analysis["aligned_lines"],
            max_words_per_line=max_words_line,
            max_line_sec=max_line_sec,
            source_text=active.get("text", ""),
        )

        hdr_title = f"{active['accent']} / {active['voice_label']} ({win_start:.2f}–{win_end:.2f}s)"
        view_mode = st.radio(
            "表示モード",
            options=["Model only", "Compare (Model vs. My Voice)"],
            horizontal=True,
            key="tutor_view_mode",
        )

        if view_mode == "Compare (Model vs. My Voice)":
            st.session_state.setdefault("tutor_my_voice_cache", {})
            c_src, c_act = st.columns([2.2, 1.8])
            with c_src:
                my_src_mode = st.radio(
                    "自分の音声の入力方法",
                    options=["マイク録音", "アップロード"],
                    horizontal=True,
                    key="cmp_my_src_mode",
                )
                if my_src_mode == "マイク録音":
                    my_audio_obj = st.audio_input("モデルと同じ英文を録音", key="cmp_my_audio_rec")
                else:
                    my_audio_obj = st.file_uploader(
                        "自分の音声ファイルをドロップ",
                        type=["wav", "mp3", "m4a", "ogg", "flac"],
                        key="cmp_my_audio_up",
                    )
            with c_act:
                st.write("")
                st.write("")
                if st.button("🎙️ 自分の音声を解析して比較", type="primary", use_container_width=True, key="btn_analyze_my_voice"):
                    if not my_audio_obj:
                        st.warning("先に自分の音声を録音またはアップロードしてください。")
                    else:
                        try:
                            with st.spinner("自分の音声をアライメント・ピッチ解析中（Gemini API消費ゼロ）..."):
                                my_wav_bytes = uploaded_audio_to_wav_bytes(my_audio_obj)
                                align_plan_m, surface_words_m = prepare_alignment_plan_and_surface_map(plan)
                                my_aligned = align_syllables_mms_fa(my_wav_bytes, align_plan_m)
                                my_aligned = restore_surface_words_on_aligned_lines(my_aligned, surface_words_m)
                                my_prosody = extract_radical_prosody_gated_bytes(my_wav_bytes)
                                st.session_state["tutor_my_voice_cache"][active_key] = {
                                    "wav": my_wav_bytes,
                                    "aligned_lines": my_aligned,
                                    "prosody": my_prosody,
                                }
                                st.toast("自分の音声の比較データを生成しました！")
                        except Exception as cmp_err:
                            st.error(f"比較解析エラー: {cmp_err}")

            my_entry = st.session_state["tutor_my_voice_cache"].get(active_key)
            if my_entry:
                cmp_layout = st.radio(
                    "比較レイアウト",
                    options=["Block (A → B)", "Line by line (ABAB)", "Overlay (Model + Mine)"],
                    horizontal=True,
                    key="cmp_layout_mode",
                )
                my_regrouped = regroup_lines_smart(
                    my_entry["aligned_lines"],
                    max_words_per_line=max_words_line,
                    max_line_sec=max_line_sec,
                    source_text=active.get("text", ""),
                )
                cmp_html = build_comparison_html(
                    model_wav=window_wav,
                    model_lines=regrouped_lines,
                    model_prosody=cached_analysis["gated_prosody"],
                    my_wav=my_entry["wav"],
                    my_lines=my_regrouped,
                    my_prosody=my_entry["prosody"],
                    title_text=f"Compare: {hdr_title}",
                    font_px=font_px,
                    layout_mode=cmp_layout,
                    standalone_page=False,
                )
                st.iframe(cmp_html, height=min(int(max(620, 260 * max(1, len(regrouped_lines)) + 200)), 820))

                cmp_handout = build_comparison_html(
                    model_wav=window_wav,
                    model_lines=regrouped_lines,
                    model_prosody=cached_analysis["gated_prosody"],
                    my_wav=my_entry["wav"],
                    my_lines=my_regrouped,
                    my_prosody=my_entry["prosody"],
                    title_text=f"Compare: {hdr_title}",
                    font_px=font_px,
                    layout_mode=cmp_layout,
                    standalone_page=True,
                )
                st.download_button(
                    label=f"📄 比較用 HTML をダウンロード ({cmp_layout})",
                    data=cmp_handout.encode("utf-8"),
                    file_name=f"prosody_compare_{active_key}.html",
                    mime="text/html",
                    use_container_width=True,
                    key="btn_dl_compare_html",
                )
                return
            else:
                st.caption("↓ モデル音声のお手本を見ながら録音できます。録音後に上の「自分の音声を解析して比較」を押してください。")

        preview_html = build_svg_prosody_html(
            wav_bytes=window_wav,
            aligned_lines=regrouped_lines,
            prosody=cached_analysis["gated_prosody"],
            title_text=hdr_title,
            intent_note=plan.get("intent_note", ""),
            key_ipa=plan.get("key_ipa", []),
            font_px=font_px,
            ninja_sequence=FIXED_NINJA_SEQUENCE,
            standalone_page=False,
        )
        n_lines = max(1, len(regrouped_lines))
        est_h = min(int(max(680, 260 * n_lines + 240)), 780)
        st.iframe(preview_html, height=est_h)

        # Lightweight line-break editor (updates preview, Snapshot JSON, and Handout HTML with zero API calls)
        current_lines_text = "\n".join(
            " ".join(str(w.get("word", "")).strip() for w in lw if w.get("word"))
            for lw in regrouped_lines
            if lw
        )
        with st.expander("✂️ Edit Line Breaks (Enter to split / Backspace to join)", expanded=False):
            edited_lines_text = st.text_area(
                "One line per row in the preview",
                value=current_lines_text,
                height=max(120, min(360, 26 * n_lines + 40)),
                key=f"edit_lines_{active_key}",
                help="Press Enter to add a line break, or Backspace to join lines. Word timing and curves stay intact.",
            )
            if st.button("Apply Line Breaks", use_container_width=True, key=f"btn_apply_lines_{active_key}"):
                active["text"] = edited_lines_text.strip()
                st.toast("Line breaks updated!")
                st.rerun()

        snap_bytes = build_snapshot_json_bytes(
            active_entry=active,
            win_start=win_start,
            win_end=win_end,
            aligned_lines=cached_analysis["aligned_lines"],
            gated_prosody=cached_analysis["gated_prosody"],
            ui_settings={
                "font_px": font_px,
                "max_words_line": max_words_line,
                "max_line_sec": max_line_sec,
            },
        )
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", active["text"][:28]).strip("_").lower() or "clip"
        snap_filename = f"prosody_snapshot_{slug}_{st.session_state['tutor_active_key']}.json"

        save_c1, save_c2, save_c3 = st.columns([1.1, 1.1, 1.4])
        if save_c1.button("💾 ローカルに解析データを保存", use_container_width=True, key="btn_save_local_snap"):
            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
            out_path = SNAPSHOT_DIR / snap_filename
            out_path.write_bytes(snap_bytes)
            st.toast(f"保存しました: {out_path.name}")

        save_c2.download_button(
            label="📥 解析データ (.json) をダウンロード",
            data=snap_bytes,
            file_name=snap_filename,
            mime="application/json",
            use_container_width=True,
            key="btn_dl_snap_json",
        )

        handout_html = build_svg_prosody_html(
            wav_bytes=window_wav,
            aligned_lines=regrouped_lines,
            prosody=cached_analysis["gated_prosody"],
            title_text=hdr_title,
            intent_note=plan.get("intent_note", ""),
            key_ipa=plan.get("key_ipa", []),
            font_px=font_px,
            ninja_sequence=FIXED_NINJA_SEQUENCE,
            standalone_page=True,
        )
        save_c3.download_button(
            label="📄 生徒配布用 HTML をダウンロード",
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