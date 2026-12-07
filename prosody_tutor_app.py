import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import wave

from google import genai
from google.genai import types
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import requests
import streamlit as st
import streamlit.components.v1 as components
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
# Accent & Voice Catalog (Conversational)
# =====================================================================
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
        model="gemini-2.5-flash",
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
    model_id: str = "eleven_turbo_v2_5",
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
    """
    Snaps MMS_FA word/syllable boundaries onto actual acoustic energy regions
    so leading silence gaps are not mislabeled as stressed syllables.
    """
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


def render_interactive_prosody_player(
    wav_bytes: bytes,
    aligned_lines: list[list[dict]],
    prosody: dict,
    intent_note: str = "",
    wave_scale: float = 0.42,
    x_scale: float = 1.0,
    show_curve: bool = True,
    show_text: bool = True,
    initial_rate: float = 1.0,
) -> None:
    """
    1. Draws vertical word-boundary boxes spanning BOTH the composite curve and word labels.
    2. Embeds an HTML5 interactive player where a glowing dot moves along the exact F0
       pitch curve in real time (60fps) during audio playback, and clicking any word jumps to it.
    """
    snapped_lines = refine_word_boundaries_by_energy(aligned_lines, prosody)
    valid_lines = [lw for lw in snapped_lines if lw]
    if not valid_lines:
        st.warning("アライメント可能な単語境界が見つかりませんでした。")
        return

    n_lines = len(valid_lines)
    row_height = 3.05
    x_left_margin = 0.95
    plot_width = 10.6 * float(x_scale)
    x_right_margin = 0.50
    fig_w = x_left_margin + plot_width + x_right_margin
    fig_h = row_height * n_lines + 0.9
    aspect_ratio = fig_h / max(fig_w, 1e-6)
    dpi = 150
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    COLOR_TEAL = "#1E8494"
    COLOR_ORANGE = "#F26419"
    COLOR_TEXT_DARK = "#2B2D42"

    line_spans = []
    for line_words in valid_lines:
        t0 = max(0.0, line_words[0]["start"] - 0.05)
        t1 = line_words[-1]["end"] + 0.06
        line_spans.append((t0, t1, t1 - t0))
    max_dur = max(span[2] for span in line_spans)

    px_per_sec = plot_width / max(max_dur, 0.5)

    x_lim_max = x_left_margin + plot_width + 0.5
    y_lim_min = -0.25
    y_lim_max = n_lines * row_height + 0.25

    p_times = np.asarray(prosody["times"], dtype=float)
    p_norm = np.asarray(prosody["norm_pitch"], dtype=float)
    s_times = np.asarray(prosody["sample_times"], dtype=float)
    s_amps = np.asarray(prosody["norm_samples"], dtype=float)
    hz_lo, hz_mid, hz_hi = prosody["hz_bounds"]
    norm_mid = float(prosody["norm_mid"])

    js_lines_meta = []
    js_word_boxes = []

    for line_idx, (line_words, (t_start, t_end, _)) in enumerate(zip(valid_lines, line_spans)):
        y_base = (n_lines - 1 - line_idx) * row_height
        y_text = y_base + 0.24
        y_pitch_floor = y_text + 0.72
        pitch_span_y = 1.35

        box_y_bot = y_base + 0.08
        box_y_top = y_pitch_floor + pitch_span_y + 0.18

        def t_to_x(t_val, _t0=t_start):
            return x_left_margin + (t_val - _t0) * px_per_sec

        # Line badge
        ax.scatter([0.24], [y_text + 0.18], s=230, color=COLOR_TEAL, zorder=5)
        ax.text(
            0.24, y_text + 0.18, str(line_idx + 1),
            color="white", fontsize=10, fontweight="bold",
            ha="center", va="center", zorder=6,
        )

        x_line_0 = t_to_x(t_start)
        x_line_1 = t_to_x(t_end)

        # Horizontal pitch reference lines (Max / Median / Min Hz)
        y_top = y_pitch_floor + pitch_span_y
        y_mid = y_pitch_floor + pitch_span_y * norm_mid
        y_bot = y_pitch_floor

        if show_curve:
            ax.plot([x_line_0, x_line_1], [y_top, y_top], color="#E9ECEF", lw=0.8, ls=":", zorder=1)
            ax.plot([x_line_0, x_line_1], [y_mid, y_mid], color="#DEE2E6", lw=0.9, ls="--", zorder=1)
            ax.plot([x_line_0, x_line_1], [y_bot, y_bot], color="#E9ECEF", lw=0.9, ls="-", zorder=1)

            ax.text(x_line_0 - 0.08, y_top, f"{hz_hi:.0f}Hz", fontsize=7.0, color="#ADB5BD", ha="right", va="center")
            ax.text(x_line_0 - 0.08, y_mid, f"{hz_mid:.0f}Hz", fontsize=7.5, color="#868E96", fontweight="bold", ha="right", va="center")
            ax.text(x_line_0 - 0.08, y_bot, f"{hz_lo:.0f}Hz", fontsize=7.0, color="#ADB5BD", ha="right", va="center")

        focus_t_intervals = []
        for w_i, w_item in enumerate(line_words):
            wx0 = t_to_x(w_item["start"])
            wx1 = t_to_x(w_item["end"])
            wx_mid = 0.5 * (wx0 + wx1)
            w_dur_ms = (w_item["end"] - w_item["start"]) * 1000.0

            syls = w_item["syllables"]
            has_nuclear = any(s["stress"] == 2 for s in syls)
            has_lexical = any(s["stress"] == 1 for s in syls)
            for syl in syls:
                if syl["stress"] == 2:
                    focus_t_intervals.append((syl["start"] - 0.015, syl["end"] + 0.015))

            fill_col = "#FFF4EC" if has_nuclear else ("#F8F9FA" if w_i % 2 == 0 else "#FFFFFF")
            edge_col = "#F4A261" if has_nuclear else "#CED4DA"
            rect = plt.Rectangle(
                (wx0, box_y_bot),
                wx1 - wx0,
                box_y_top - box_y_bot,
                facecolor=fill_col,
                edgecolor=edge_col,
                linewidth=0.9,
                alpha=0.85,
                zorder=1,
            )
            ax.add_patch(rect)

            if show_text:
                font_sz = 13.5 if w_dur_ms < 110 else (16 if w_dur_ms < 180 else 18.5)
                ax.text(
                    wx_mid, y_text,
                    w_item["word"],
                    fontsize=font_sz,
                    fontweight="bold" if (has_nuclear or has_lexical) else "normal",
                    color=COLOR_ORANGE if has_nuclear else (COLOR_TEXT_DARK if has_lexical else "#6C757D"),
                    ha="center", va="bottom", family="sans-serif",
                    zorder=5,
                )

            js_word_boxes.append({
                "x0_frac": float(wx0 / x_lim_max),
                "x1_frac": float(wx1 / x_lim_max),
                "y0_frac": float(1.0 - (box_y_top - y_lim_min) / (y_lim_max - y_lim_min)),
                "y1_frac": float(1.0 - (box_y_bot - y_lim_min) / (y_lim_max - y_lim_min)),
                "t_start": float(w_item["start"]),
                "t_end": float(w_item["end"]),
            })

        if show_curve:
            # Layer 1: Background Pitch-Modulated Sound Wave
            w_mask = (s_times >= t_start) & (s_times <= t_end)
            if np.sum(w_mask) > 10:
                wt = s_times[w_mask]
                wa = s_amps[w_mask]
                step = max(1, len(wt) // 5000)
                wt_sub = wt[::step]
                wa_sub = wa[::step]

                pitch_at_samples = np.interp(wt_sub, p_times, p_norm)
                y_base_wave = y_pitch_floor + pitch_span_y * pitch_at_samples
                y_wave = y_base_wave + wave_scale * wa_sub
                x_wave = t_to_x(wt_sub)

                pts_w = np.array([x_wave, y_wave]).T.reshape(-1, 1, 2)
                segs_w = np.concatenate([pts_w[:-1], pts_w[1:]], axis=1)
                t_mids_w = 0.5 * (wt_sub[:-1] + wt_sub[1:])
                cols_w = [
                    COLOR_ORANGE if any(ft0 <= tm <= ft1 for ft0, ft1 in focus_t_intervals) else COLOR_TEAL
                    for tm in t_mids_w
                ]
                lc_wave = LineCollection(segs_w, colors=cols_w, linewidths=0.65, alpha=0.40, zorder=3)
                ax.add_collection(lc_wave)

        # Layer 2: Foreground Core Pitch Curve (also used for JS dot trajectory)
        p_mask = (p_times >= t_start) & (p_times <= t_end)
        if np.sum(p_mask) > 2:
            pt_sub = p_times[p_mask]
            px_sub = t_to_x(pt_sub)
            py_sub = y_pitch_floor + pitch_span_y * p_norm[p_mask]

            if show_curve:
                pts_p = np.array([px_sub, py_sub]).T.reshape(-1, 1, 2)
                segs_p = np.concatenate([pts_p[:-1], pts_p[1:]], axis=1)
                t_mids_p = 0.5 * (pt_sub[:-1] + pt_sub[1:])
                cols_p = [
                    COLOR_ORANGE if any(ft0 <= tm <= ft1 for ft0, ft1 in focus_t_intervals) else COLOR_TEAL
                    for tm in t_mids_p
                ]
                lc_pitch = LineCollection(segs_p, colors=cols_p, linewidths=2.3, capstyle="round", alpha=0.98, zorder=4)
                ax.add_collection(lc_pitch)

            js_lines_meta.append({
                "t_start": float(t_start),
                "t_end": float(t_end),
                "t_arr": [round(float(t), 4) for t in pt_sub],
                "x_frac": [round(float(x / x_lim_max), 5) for x in px_sub],
                "y_frac": [round(float(1.0 - (y - y_lim_min) / (y_lim_max - y_lim_min)), 5) for y in py_sub],
                "y_top_frac": round(float(1.0 - (box_y_top - y_lim_min) / (y_lim_max - y_lim_min)), 5),
                "y_bot_frac": round(float(1.0 - (box_y_bot - y_lim_min) / (y_lim_max - y_lim_min)), 5),
            })

    ax.set_xlim(0, x_lim_max)
    ax.set_ylim(y_lim_min, y_lim_max)
    ax.axis("off")

    title_str = (
        f"Composite Prosody Scope: y(t) = Pitch F0(t) [solid core] + k·Waveform(t) [translucent]\n"
        f"Vertical Boxes = Word Boundaries  |  Click any word box to jump & play"
    )
    if intent_note and show_text:
        title_str += f"  |  Intent: {intent_note}"
    ax.set_title(title_str, fontsize=9.8, color="#495057", loc="left", pad=10)

    fig.subplots_adjust(left=0, right=1, top=0.90, bottom=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_wav_path = tmp.name
    try:
        with open(tmp_wav_path, "rb") as f:
            wav_b64 = base64.b64encode(f.read()).decode("ascii")
    finally:
        Path(tmp_wav_path).unlink(missing_ok=True)

    uid = f"np_scope_{np.random.randint(100000, 999999)}"
    rate_options_html = "".join(
        f'<option value="{r}"{" selected" if abs(r - initial_rate) < 1e-6 else ""}>{r:.1f}x</option>'
        for r in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    )

    img_width_pct = max(100, int(round(float(x_scale) * 100)))
    est_height = int(max(420, 1200 * aspect_ratio + 140))

    html = f"""
    <div id="{uid}_wrap" style="font-family: -apple-system, BlinkMacSystemFont, sans-serif; width: 100%; border: 1px solid #DEE2E6; border-radius: 10px; padding: 12px; background: #FFF; box-sizing: border-box;">
      <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 8px;">
        <audio id="{uid}_audio" controls style="height: 34px; flex: 1;">
          <source src="data:audio/wav;base64,{wav_b64}" type="audio/wav">
        </audio>
        <label style="font-size: 12px; color: #495057;">
          Speed:
          <select id="{uid}_rate" style="padding: 3px 6px; border-radius: 4px; border: 1px solid #CED4DA;">
            {rate_options_html}
          </select>
        </label>
      </div>
      <div style="width: 100%; overflow-x: auto;">
        <div style="position: relative; width: {img_width_pct}%; user-select: none;">
          <img id="{uid}_img" src="data:image/png;base64,{img_b64}" style="width: 100%; display: block; border-radius: 6px;" />
          <canvas id="{uid}_canvas" style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; cursor: pointer;"></canvas>
        </div>
      </div>
    </div>
    <script>
    (function() {{
      const audio = document.getElementById("{uid}_audio");
      const rateSel = document.getElementById("{uid}_rate");
      const img = document.getElementById("{uid}_img");
      const canvas = document.getElementById("{uid}_canvas");
      const ctx = canvas.getContext("2d");
      const lines = {json.dumps(js_lines_meta)};
      const words = {json.dumps(js_word_boxes)};

      audio.playbackRate = parseFloat(rateSel.value);
      rateSel.addEventListener("change", () => {{
        audio.playbackRate = parseFloat(rateSel.value);
      }});

      function syncFrameHeight() {{
        const wrap = document.getElementById("{uid}_wrap");
        if (wrap && window.frameElement) {{
          window.frameElement.style.height = (wrap.scrollHeight + 16) + "px";
        }}
      }}

      function resizeCanvas() {{
        if (!img.clientWidth || !img.clientHeight) return;
        canvas.width = img.clientWidth * window.devicePixelRatio;
        canvas.height = img.clientHeight * window.devicePixelRatio;
        syncFrameHeight();
      }}

      img.addEventListener("load", () => {{
        resizeCanvas();
        syncFrameHeight();
      }});
      window.addEventListener("resize", () => {{
        resizeCanvas();
        syncFrameHeight();
      }});
      resizeCanvas();
      syncFrameHeight();

      canvas.addEventListener("click", (e) => {{
        const rect = canvas.getBoundingClientRect();
        const xf = (e.clientX - rect.left) / rect.width;
        const yf = (e.clientY - rect.top) / rect.height;
        for (const w of words) {{
          if (xf >= w.x0_frac && xf <= w.x1_frac && yf >= w.y0_frac && yf <= w.y1_frac) {{
            audio.currentTime = Math.max(0, w.t_start - 0.02);
            audio.play();
            return;
          }}
        }}
      }});

      function interpPoint(line, t) {{
        const ts = line.t_arr;
        if (!ts || ts.length === 0) return null;
        if (t <= ts[0]) return {{ x: line.x_frac[0], y: line.y_frac[0] }};
        if (t >= ts[ts.length - 1]) return {{ x: line.x_frac[ts.length - 1], y: line.y_frac[ts.length - 1] }};
        let lo = 0, hi = ts.length - 1;
        while (hi - lo > 1) {{
          const mid = (lo + hi) >> 1;
          if (ts[mid] <= t) lo = mid; else hi = mid;
        }}
        const alpha = (t - ts[lo]) / Math.max(ts[hi] - ts[lo], 1e-6);
        return {{
          x: line.x_frac[lo] + alpha * (line.x_frac[hi] - line.x_frac[lo]),
          y: line.y_frac[lo] + alpha * (line.y_frac[hi] - line.y_frac[lo])
        }};
      }}

      function drawPlayhead() {{
        if (canvas.width === 0) resizeCanvas();
        const W = canvas.width;
        const H = canvas.height;
        ctx.clearRect(0, 0, W, H);

        const t = audio.currentTime;
        for (const line of lines) {{
          if (t >= line.t_start && t <= line.t_end) {{
            const pt = interpPoint(line, t);
            if (!pt) break;
            const px = pt.x * W;
            const py = pt.y * H;

            ctx.beginPath();
            ctx.moveTo(px, line.y_top_frac * H);
            ctx.lineTo(px, line.y_bot_frac * H);
            ctx.strokeStyle = "rgba(217, 4, 41, 0.55)";
            ctx.lineWidth = 2.0 * window.devicePixelRatio;
            ctx.stroke();

            ctx.beginPath();
            ctx.arc(px, py, 6.5 * window.devicePixelRatio, 0, Math.PI * 2);
            ctx.fillStyle = "#D90429";
            ctx.fill();
            ctx.lineWidth = 2.2 * window.devicePixelRatio;
            ctx.strokeStyle = "#FFFFFF";
            ctx.stroke();
            break;
          }}
        }}
        requestAnimationFrame(drawPlayhead);
      }}
      requestAnimationFrame(drawPlayhead);
    }})();
    </script>
    """
    components.html(html, height=est_height, scrolling=False)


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

    t1, t2, t3, t4 = st.columns([0.9, 0.9, 1.1, 2.1])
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

    plan = active["plan"]
    if show_ipa:
        st.markdown("**ピックアップ単語の IPA**")
        ipa_items = plan.get("key_ipa", [])
        if ipa_items:
            cols = st.columns(min(len(ipa_items), 3))
            for i, item in enumerate(ipa_items):
                with cols[i % len(cols)]:
                    st.markdown(f"- **{item.get('word', '')}** `{item.get('ipa', '')}` — {item.get('tip', '')}")
        else:
            st.caption("IPA 候補はありません。")

    if show_curve or show_text:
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

            render_interactive_prosody_player(
                wav_bytes=window_wav,
                aligned_lines=cached_analysis["aligned_lines"],
                prosody=cached_analysis["gated_prosody"],
                intent_note=plan.get("intent_note", ""),
                wave_scale=0.42,
                x_scale=x_scale,
                show_curve=show_curve,
                show_text=show_text,
                initial_rate=speed,
            )
        except Exception as err:
            st.error(f"描画エラー: {err}")


if __name__ == "__main__":
    main()