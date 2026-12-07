from datetime import date
import base64
import hashlib
import io
import json
from pathlib import Path
import wave

from google import genai
from google.genai import types
import numpy as np
import requests
import streamlit as st
import torchaudio


GEMINI_MODEL_ID = "gemini-3.5-flash-lite"
ELEVENLABS_MODEL_ID = "eleven_turbo_v2_5"

# List rates (USD)
GEMINI_INPUT_USD_PER_M = 0.30
GEMINI_OUTPUT_USD_PER_M = 2.50
ELEVENLABS_USD_PER_1K_CHARS = 0.04

USAGE_LOG_PATH = Path(__file__).resolve().parent / ".api_usage_log.json"


def _load_daily_usage() -> dict:
    today_str = date.today().isoformat()
    default_entry = {
        "date": today_str,
        "gemini_usd": 0.0,
        "elevenlabs_usd": 0.0,
        "total_usd": 0.0,
        "gemini_calls": 0,
        "elevenlabs_calls": 0,
    }
    if USAGE_LOG_PATH.is_file():
        try:
            data = json.loads(USAGE_LOG_PATH.read_text(encoding="utf-8"))
            if data.get("date") == today_str:
                return {**default_entry, **data}
        except Exception:
            pass
    return default_entry


def _record_daily_usage(gemini_usd: float, elevenlabs_usd: float) -> dict:
    usage = _load_daily_usage()
    usage["gemini_usd"] = round(usage["gemini_usd"] + gemini_usd, 8)
    usage["elevenlabs_usd"] = round(usage["elevenlabs_usd"] + elevenlabs_usd, 8)
    usage["total_usd"] = round(usage["gemini_usd"] + usage["elevenlabs_usd"], 8)
    if gemini_usd > 0:
        usage["gemini_calls"] += 1
    if elevenlabs_usd > 0:
        usage["elevenlabs_calls"] += 1
    try:
        USAGE_LOG_PATH.write_text(json.dumps(usage, indent=2), encoding="utf-8")
    except Exception:
        pass
    return usage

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


def analyze_prosody_and_ipa(
    text: str,
    accent_label: str,
    user_context: str = "",
    gemini_api_key: str = "",
) -> tuple[dict, dict]:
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

    um = getattr(resp, "usage_metadata", None)
    in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
    think_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
    billable_out = out_tok + think_tok
    gem_usd = (in_tok / 1_000_000.0) * GEMINI_INPUT_USD_PER_M + (billable_out / 1_000_000.0) * GEMINI_OUTPUT_USD_PER_M

    cost_meta = {
        "model": GEMINI_MODEL_ID,
        "input_tokens": in_tok,
        "output_tokens": billable_out,
        "usd": gem_usd,
    }
    return json.loads(resp.text), cost_meta


def synthesize_with_voice_id(
    text: str,
    voice_id: str,
    model_id: str = ELEVENLABS_MODEL_ID,
    elevenlabs_api_key: str = "",
) -> tuple[bytes, dict]:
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

    n_chars = len(text)
    el_usd = (n_chars / 1000.0) * ELEVENLABS_USD_PER_1K_CHARS
    cost_meta = {
        "model": model_id,
        "chars": n_chars,
        "usd": el_usd,
    }
    return pcm16_to_wav_bytes(r.content, 24000), cost_meta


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
    wave_scale: float = 0.34,
    x_scale: float = 0.5,
    y_scale: float = 1.0,
    font_px: int = 16,
    show_curve: bool = True,
    show_text: bool = True,
    show_ipa: bool = False,
    standalone_page: bool = False,
) -> str:
    """
    Builds an interactive SVG + HTML/CSS prosody player.
    When standalone_page=True, wraps in a self-contained HTML document for student handouts.
    """
    snapped_lines = refine_word_boundaries_by_energy(aligned_lines, prosody)
    valid_lines = [lw for lw in snapped_lines if lw]
    n_lines = max(1, len(valid_lines))

    line_spans = []
    for lw in valid_lines:
        t0 = max(0.0, lw[0]["start"] - 0.05)
        t1 = lw[-1]["end"] + 0.06
        line_spans.append((t0, t1, max(0.2, t1 - t0)))
    max_dur = max((sp[2] for sp in line_spans), default=1.0)

    # Halved base plot width (~50% overall size reduction)
    base_plot_w = 480.0 * float(x_scale)
    left_m = 44.0
    right_m = 16.0
    vb_w = int(round(left_m + base_plot_w + right_m))
    px_per_sec = base_plot_w / max(max_dur, 0.5)

    y_span = 58.0 * float(y_scale)
    text_area_h = (font_px * 0.75 + 14.0) if show_text else 8.0
    row_h = (y_span + text_area_h + 24.0) if show_curve else (text_area_h + 24.0)
    top_pad = 26.0 if (title_text or (intent_note and show_text)) else 10.0
    vb_h = int(round(top_pad + row_h * n_lines + 12.0))

    p_times = np.asarray(prosody["times"], dtype=float)
    p_norm = np.asarray(prosody["norm_pitch"], dtype=float)
    # p_energy = np.asarray(prosody["norm_energy"], dtype=float)  # Kept for variable stroke width if re-enabled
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
            f'<text x="{left_m}" y="11" font-size="8.5" font-weight="600" fill="#495057">{_svg_escape(title_text)}</text>'
        )
    if intent_note and show_text:
        svg_parts.append(
            f'<text x="{left_m}" y="21" font-size="8.0" font-style="italic" fill="#1E8494">Intent: {_svg_escape(intent_note)}</text>'
        )

    scaled_font_px = max(8.0, font_px * 0.55)

    for l_idx, (line_words, (t_start, t_end, _)) in enumerate(zip(valid_lines, line_spans)):
        y_base = top_pad + l_idx * row_h
        y_text = y_base + row_h - 10.0
        y_floor = (y_text - scaled_font_px - 8.0) if (show_curve and show_text) else (
            (y_base + y_span + 10.0) if show_curve else (y_base + 24.0)
        )

        def t_to_x(t_val: float, _t0: float = t_start) -> float:
            return left_m + (t_val - _t0) * px_per_sec

        x0 = t_to_x(t_start)
        x1 = t_to_x(t_end)
        badge_y = y_floor - y_span * 0.45

        svg_parts.append(
            f'<circle cx="15" cy="{badge_y:.1f}" r="7.5" fill="#1E8494"/>'
            f'<text x="15" y="{badge_y + 0.4:.1f}" font-size="8" font-weight="700" fill="#FFFFFF" text-anchor="middle" dominant-baseline="middle">{l_idx + 1}</text>'
        )

        if show_curve:
            y_top = y_floor - y_span
            y_mid = y_floor - y_span * norm_mid
            svg_parts.append(
                f'<line x1="{x0:.1f}" y1="{y_top:.1f}" x2="{x1:.1f}" y2="{y_top:.1f}" stroke="#E9ECEF" stroke-width="0.7" stroke-dasharray="2,2"/>'
                f'<line x1="{x0:.1f}" y1="{y_mid:.1f}" x2="{x1:.1f}" y2="{y_mid:.1f}" stroke="#DEE2E6" stroke-width="0.8" stroke-dasharray="3,3"/>'
                f'<line x1="{x0:.1f}" y1="{y_floor:.1f}" x2="{x1:.1f}" y2="{y_floor:.1f}" stroke="#DEE2E6" stroke-width="0.9"/>'
                f'<text x="{x0 - 4:.1f}" y="{y_top:.1f}" font-size="6.5" fill="#ADB5BD" text-anchor="end" dominant-baseline="middle">{hz_hi:.0f}Hz</text>'
                f'<text x="{x0 - 4:.1f}" y="{y_mid:.1f}" font-size="7.0" font-weight="700" fill="#868E96" text-anchor="end" dominant-baseline="middle">{hz_mid:.0f}Hz</text>'
                f'<text x="{x0 - 4:.1f}" y="{y_floor:.1f}" font-size="6.5" fill="#ADB5BD" text-anchor="end" dominant-baseline="middle">{hz_lo:.0f}Hz</text>'
            )

        box_top = (y_floor - y_span - 5.0) if show_curve else (y_text - scaled_font_px - 6.0)
        box_bot = (y_text + 5.0) if show_text else (y_floor + 5.0)
        focus_intervals: list[tuple[float, float]] = []

        for w_i, w_item in enumerate(line_words):
            wx0 = t_to_x(float(w_item["start"]))
            wx1 = t_to_x(float(w_item["end"]))
            box_w = max(3.0, wx1 - wx0)
            wx_mid = 0.5 * (wx0 + wx1)

            syls = w_item.get("syllables", [])
            has_nuc = any(s.get("stress") == 2 for s in syls)
            has_lex = any(s.get("stress") == 1 for s in syls)
            for s in syls:
                if s.get("stress") == 2:
                    focus_intervals.append((float(s["start"]) - 0.015, float(s["end"]) + 0.015))

            fill_c = "#FFF4EC" if has_nuc else ("#F8F9FA" if w_i % 2 == 0 else "#FFFFFF")
            stroke_c = "#F4A261" if has_nuc else "#CED4DA"
            svg_parts.append(
                f'<rect class="word-box" data-t0="{float(w_item["start"]):.4f}" '
                f'x="{wx0:.1f}" y="{box_top:.1f}" width="{box_w:.1f}" height="{max(4.0, box_bot - box_top):.1f}" '
                f'fill="{fill_c}" stroke="{stroke_c}" stroke-width="0.7" fill-opacity="0.85" style="cursor:pointer;"/>'
            )

            if show_text:
                w_color = "#F26419" if has_nuc else ("#2B2D42" if has_lex else "#6C757D")
                w_weight = "700" if (has_nuc or has_lex) else "400"
                w_size = scaled_font_px + (1.2 if has_nuc else 0.0)
                svg_parts.append(
                    f'<text class="word-label" data-t0="{float(w_item["start"]):.4f}" data-t1="{float(w_item["end"]):.4f}" '
                    f'x="{wx_mid:.1f}" y="{y_text:.1f}" font-size="{w_size:.1f}" font-weight="{w_weight}" '
                    f'fill="{w_color}" text-anchor="middle" dominant-baseline="auto" style="cursor:pointer;">'
                    f'{_svg_escape(w_item["word"])}</text>'
                )

            js_words.append({
                "t0": float(w_item["start"]),
                "t1": float(w_item["end"]),
                "x0": float(wx0),
                "x1": float(wx1),
                "y0": float(box_top),
                "y1": float(box_bot),
            })

        if show_curve:
            w_mask = (s_times >= t_start) & (s_times <= t_end)
            if np.sum(w_mask) > 10:
                wt = s_times[w_mask]
                wa = s_amps[w_mask]
                step = max(1, len(wt) // 1000)
                wt_s = wt[::step]
                wa_s = wa[::step]
                p_at_w = np.interp(wt_s, p_times, p_norm)
                wx_s = left_m + (wt_s - t_start) * px_per_sec
                wy_s = (y_floor - y_span * p_at_w) - (y_span * wave_scale) * wa_s
                d_wave = " ".join(
                    f"{'M' if k == 0 else 'L'}{wx_s[k]:.1f},{wy_s[k]:.1f}"
                    for k in range(len(wx_s))
                )
                svg_parts.append(
                    f'<path d="{d_wave}" fill="none" stroke="#6C757D" stroke-width="0.55" stroke-opacity="0.38"/>'
                )

            p_mask = (p_times >= t_start) & (p_times <= t_end)
            if np.sum(p_mask) > 2:
                pt_s = p_times[p_mask]
                px_s = left_m + (pt_s - t_start) * px_per_sec
                py_s = y_floor - y_span * p_norm[p_mask]
                # pe_s = p_energy[p_mask]  # Variable RMS thickness disabled for uniform stroke
                pv_s = p_voiced[p_mask]

                for k in range(len(pt_s) - 1):
                    tm = 0.5 * (pt_s[k] + pt_s[k + 1])
                    is_nuc = any(f0 <= tm <= f1 for f0, f1 in focus_intervals)
                    col = "#F26419" if is_nuc else "#1E8494"
                    # sw = 1.2 + 6.8 * float(0.5 * (pe_s[k] + pe_s[k + 1]))
                    sw = 2.0
                    dash = "" if (pv_s[k] and pv_s[k + 1]) else ' stroke-dasharray="3,3" stroke-opacity="0.5"'
                    svg_parts.append(
                        f'<line x1="{px_s[k]:.1f}" y1="{py_s[k]:.1f}" x2="{px_s[k+1]:.1f}" y2="{py_s[k+1]:.1f}" '
                        f'stroke="{col}" stroke-width="{sw:.2f}" stroke-linecap="round"{dash}/>'
                    )

        p_mask = (p_times >= t_start) & (p_times <= t_end)
        if np.sum(p_mask) > 1:
            pt_s = p_times[p_mask]
            px_s = left_m + (pt_s - t_start) * px_per_sec
            py_s = y_floor - y_span * p_norm[p_mask]
            svg_parts.append(
                f'<line id="ph_line_{l_idx}" x1="{x0:.1f}" y1="{box_top:.1f}" x2="{x0:.1f}" y2="{box_bot:.1f}" '
                f'stroke="#D90429" stroke-width="1.0" stroke-opacity="0.55" visibility="hidden"/>'
                f'<circle id="ph_dot_{l_idx}" cx="{px_s[0]:.1f}" cy="{py_s[0]:.1f}" r="3.8" '
                f'fill="#D90429" stroke="#FFFFFF" stroke-width="1.2" visibility="hidden"/>'
            )
            js_lines.append({
                "idx": l_idx,
                "t0": float(t_start),
                "t1": float(t_end),
                "ts": [round(float(v), 4) for v in pt_s],
                "xs": [round(float(v), 2) for v in px_s],
                "ys": [round(float(v), 2) for v in py_s],
            })

    b64_wav = base64.b64encode(wav_bytes).decode("ascii")
    ipa_block = ""
    if show_ipa and key_ipa:
        cards = "".join(
            f"<div class='ipa-card'><b>{_svg_escape(it.get('word', ''))}</b> "
            f"<code>{_svg_escape(it.get('ipa', ''))}</code>"
            f"<div class='ipa-tip'>{_svg_escape(it.get('tip', ''))}</div></div>"
            for it in key_ipa
        )
        ipa_block = f"<div class='ipa-wrap'><div class='ipa-title'>Key Vocabulary IPA</div><div class='ipa-grid'>{cards}</div></div>"

    svg_markup = (
        f'<svg id="pt_svg" viewBox="0 0 {vb_w} {vb_h}" '
        f'style="display:block;width:50%;max-width:50%;height:auto;background:#FFFFFF;border-radius:6px;">'
        + "".join(svg_parts)
        + "</svg>"
    )

    body_html = f"""
    <div class="pt-card">
      <div class="pt-controls">
        <audio id="pt_audio" controls src="data:audio/wav;base64,{b64_wav}"></audio>
      </div>
      <div class="pt-svg-stage">{svg_markup}</div>
      {ipa_block}
    </div>
    <script>
    (() => {{
      const audio = document.getElementById("pt_audio");
      const svg = document.getElementById("pt_svg");
      const LINES = {json.dumps(js_lines)};
      const WORDS = {json.dumps(js_words)};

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
              dotEl.setAttribute("cy", pt.y);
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
      syncVisuals();
    }})();
    </script>
    """

    style_css = """
    <style>
      body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 6px; background: #f8f9fa; }
      .pt-card { background: #ffffff; border: 1px solid #dee2e6; border-radius: 8px; padding: 10px; }
      .pt-controls { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
      .pt-controls audio { width: 100%; height: 32px; }
      .pt-svg-stage { width: 100%; overflow-x: auto; }
      .ipa-wrap { margin-top: 8px; }
      .ipa-title { font-size: 11px; font-weight: 600; color: #495057; margin-bottom: 4px; }
      .ipa-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 6px; }
      .ipa-card { padding: 5px 8px; background: #f8f9fa; border: 1px solid #e9ecef; border-radius: 6px; font-size: 12px; }
      .ipa-tip { font-size: 11px; color: #495057; margin-top: 2px; }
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

    has_g = bool(resolve_api_key("GEMINI_API_KEY"))
    has_e = bool(resolve_api_key("ELEVENLABS_API_KEY"))
    byok_g = ""
    byok_e = ""
    if not (has_g and has_e):
        with st.expander("⚠️ .env に未設定の API Key を一時入力", expanded=True):
            c1, c2 = st.columns(2)
            byok_g = c1.text_input("GEMINI_API_KEY", type="password", key="tutor_byok_g")
            byok_e = c2.text_input("ELEVENLABS_API_KEY", type="password", key="tutor_byok_e")

    col_txt, col_cfg = st.columns([2.5, 1.5])
    with col_txt:
        sample_text = st.text_area(
            "例文を貼り付け（1〜2文・短め推奨）",
            value="I didn't order the spicy one. I asked for the mild version.",
            height=90,
            max_chars=320,
            key="tutor_text",
        )
        context_hint = st.text_input(
            "ニュアンス・状況メモ（任意）",
            value="Contrasting what was ordered vs. what was actually requested.",
            key="tutor_ctx",
        )

    with col_cfg:
        accent_group = st.radio(
            "アクセント（Conversational）",
            options=list(VOICE_CATALOG.keys()),
            horizontal=True,
            key="tutor_accent",
        )
        voices_in_accent = VOICE_CATALOG[accent_group]
        voice_label = st.selectbox(
            "話者（3種）",
            options=list(voices_in_accent.keys()),
            key="tutor_voice",
        )
        speed = st.select_slider(
            "再生速度",
            options=SPEED_OPTIONS,
            value=1.0,
            key="tutor_speed",
        )

    if st.button("生成して解析", type="primary", use_container_width=True):
        txt = sample_text.strip()
        if not txt:
            st.warning("例文を入力してください。")
        else:
            vid = voices_in_accent[voice_label]
            key_hash = hashlib.sha256(f"{txt}|{vid}|{context_hint}".encode()).hexdigest()[:16]
            if key_hash not in st.session_state["tutor_cache"]:
                try:
                    with st.spinner("Gemini で強勢・IPA を解析中..."):
                        plan = analyze_prosody_and_ipa(txt, accent_group, context_hint, byok_g)
                    with st.spinner("ElevenLabs で音声を生成中..."):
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

    active = st.session_state["tutor_cache"].get(st.session_state["tutor_active_key"])
    if not active:
        return

    st.divider()

    raw_wav = active["raw_wav"]
    full_dur = get_wav_duration(raw_wav)

    st.markdown("**音声全体バー & 練習区間（start 〜 end / 最長30秒）**")
    st.audio(raw_wav, format="audio/wav")

    win_start, win_end = st.slider(
        "区間 (秒)",
        min_value=0.0,
        max_value=float(round(full_dur, 2)),
        value=(0.0, float(round(min(full_dur, MAX_WINDOW_SEC), 2))),
        step=0.05,
        key="tutor_window",
    )
    if (win_end - win_start) > MAX_WINDOW_SEC:
        win_end = round(win_start + MAX_WINDOW_SEC, 2)
        st.caption(f"最長 {MAX_WINDOW_SEC:.0f} 秒に制限して切り出しています（終了: {win_end:.2f}s）。")

    window_wav = adjust_speed_and_slice_wav(raw_wav, win_start, win_end, speed)

    t1, t2, t3, t4, t5, t6 = st.columns([0.75, 0.75, 0.95, 1.15, 1.15, 0.95])
    show_curve = t1.toggle("Curve", value=True, key="tog_curve")
    show_text = t2.toggle("Text", value=True, key="tog_text")
    show_ipa = t3.toggle("IPA symbols", value=False, key="tog_ipa")
    x_scale = t4.slider(
        "横スケール",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.1,
        key="tutor_x_scale",
    )
    y_scale = t5.slider(
        "縦スケール",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1,
        key="tutor_y_scale",
    )
    font_px = t6.slider(
        "文字サイズ",
        min_value=12,
        max_value=28,
        value=16,
        step=1,
        key="tutor_font_px",
    )

    plan = active["plan"]
    if show_curve or show_text or show_ipa:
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

            hdr_title = f"{active['accent']} / {active['voice_label']} ({win_start:.2f}–{win_end:.2f}s, {speed:.1f}x)"
            preview_html = build_svg_prosody_html(
                wav_bytes=window_wav,
                aligned_lines=cached_analysis["aligned_lines"],
                prosody=cached_analysis["gated_prosody"],
                title_text=hdr_title,
                intent_note=plan.get("intent_note", ""),
                key_ipa=plan.get("key_ipa", []),
                wave_scale=0.34,
                x_scale=x_scale,
                y_scale=y_scale,
                font_px=font_px,
                show_curve=show_curve,
                show_text=show_text,
                show_ipa=show_ipa,
                standalone_page=False,
            )
            n_lines = max(1, len(cached_analysis["aligned_lines"]))
            est_h = int((145 * y_scale if show_curve else 75) * n_lines + (130 if show_ipa else 85))
            st.iframe(preview_html, height=est_h)

            handout_html = build_svg_prosody_html(
                wav_bytes=window_wav,
                aligned_lines=cached_analysis["aligned_lines"],
                prosody=cached_analysis["gated_prosody"],
                title_text=hdr_title,
                intent_note=plan.get("intent_note", ""),
                key_ipa=plan.get("key_ipa", []),
                wave_scale=0.34,
                x_scale=x_scale,
                y_scale=y_scale,
                font_px=font_px,
                show_curve=show_curve,
                show_text=show_text,
                show_ipa=show_ipa,
                standalone_page=True,
            )
            st.download_button(
                label="📄 生徒配布用 HTML をダウンロード",
                data=handout_html.encode("utf-8"),
                file_name=f"prosody_handout_{st.session_state['tutor_active_key']}.html",
                mime="text/html",
                use_container_width=True,
            )
        except Exception as err:
            st.error(f"描画エラー: {err}")

    st.session_state.setdefault("last_call_cost", {"gemini_usd": 0.0, "elevenlabs_usd": 0.0, "total_usd": 0.0, "cached": False})

    # Inside the "生成して解析" button handler:
    if st.button("生成して解析", type="primary", use_container_width=True):
        txt = sample_text.strip()
        if not txt:
            st.warning("例文を入力してください。")
        else:
            vid = voices_in_accent[voice_label]
            key_hash = hashlib.sha256(f"{txt}|{vid}|{context_hint}".encode()).hexdigest()[:16]
            if key_hash not in st.session_state["tutor_cache"]:
                try:
                    with st.spinner(f"Gemini ({GEMINI_MODEL_ID}) で強勢・IPA を解析中..."):
                        plan, gem_cost = analyze_prosody_and_ipa(txt, accent_group, context_hint, byok_g)
                    with st.spinner(f"ElevenLabs ({ELEVENLABS_MODEL_ID}) で音声を生成中..."):
                        raw_wav, el_cost = synthesize_with_voice_id(txt, vid, elevenlabs_api_key=byok_e)
                    _record_daily_usage(gem_cost["usd"], el_cost["usd"])
                    st.session_state["tutor_cache"][key_hash] = {
                        "text": txt,
                        "accent": accent_group,
                        "voice_label": voice_label,
                        "plan": plan,
                        "raw_wav": raw_wav,
                        "gem_cost": gem_cost,
                        "el_cost": el_cost,
                    }
                    st.session_state["last_call_cost"] = {
                        "gemini_usd": gem_cost["usd"],
                        "elevenlabs_usd": el_cost["usd"],
                        "total_usd": gem_cost["usd"] + el_cost["usd"],
                        "cached": False,
                    }
                except Exception as err:
                    st.error(f"エラー: {err}")
                    st.stop()
            else:
                st.session_state["last_call_cost"] = {
                    "gemini_usd": 0.0,
                    "elevenlabs_usd": 0.0,
                    "total_usd": 0.0,
                    "cached": True,
                }
            st.session_state["tutor_active_key"] = key_hash

    # Cost & model status bar (e.g., right below the button or at the top of the page)
    daily = _load_daily_usage()
    last_c = st.session_state["last_call_cost"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Models", f"{GEMINI_MODEL_ID}", delta=ELEVENLABS_MODEL_ID, delta_color="off")
    m2.metric(
        "This Run Cost",
        f"${last_c['total_usd']:.5f}",
        delta="Cached ($0)" if last_c["cached"] else f"G:${last_c['gemini_usd']:.5f} / E:${last_c['elevenlabs_usd']:.5f}",
        delta_color="off",
    )
    m3.metric(
        f"Today Total ({daily['date']})",
        f"${daily['total_usd']:.5f}",
        delta=f"G:${daily['gemini_usd']:.5f} / E:${daily['elevenlabs_usd']:.5f}",
        delta_color="off",
    )
    m4.metric(
        "Today API Calls",
        f"{daily['gemini_calls'] + daily['elevenlabs_calls']}",
        delta=f"Gem:{daily['gemini_calls']} / EL:{daily['elevenlabs_calls']}",
        delta_color="off",
    )


if __name__ == "__main__":
    main()