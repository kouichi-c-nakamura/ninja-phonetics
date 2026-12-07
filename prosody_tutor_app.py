"""
prosody_tutor_app.py: Local Streamlit App for Intonation / Prosody Coaching
Run with: streamlit run prosody_tutor_app.py
"""
import hashlib
import io
import wave
import json
import matplotlib.pyplot as plt
import numpy as np
import requests
from pathlib import Path
import streamlit as st
import torchaudio
from google import genai
from google.genai import types

from prosody_curve import (
    build_prosody_scope_figure,
    resolve_api_key,
    speech_to_curve,
    pcm16_to_wav_bytes,
    wav_bytes_to_tensor,
    tensor_to_wav_bytes,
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
# Accent & Voice Catalog (Replace IDs with your conversational voices)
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
        raise ValueError("GEMINI_API_KEY が見つかりません（環境変数・secrets・入力欄のいずれかに設定してください）。")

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
    # 生の 16-bit PCM (mono) で受け取る → MP3 デコード不要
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

    seg = waveform[:, int(s * sr):int(e * sr)]

    target_sr = max(1000, int(round(sr * speed)))
    stretched = torchaudio.functional.resample(seg, orig_freq=target_sr, new_freq=sr)

    return tensor_to_wav_bytes(stretched, sr)


def get_wav_duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.getnframes() / max(wf.getframerate(), 1)


def main() -> None:
    st.title("🎙️ Prosody Tutor (Local)")
    st.session_state.setdefault("tutor_cache", {})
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

    # 1. Paste 1-2 sentences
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

    # Display toggles: Curve / Text / IPA symbols
    t1, t2, t3, _ = st.columns([1.0, 1.0, 1.2, 2.8])
    show_curve = t1.toggle("Curve", value=True, key="tog_curve")
    show_text = t2.toggle("Text", value=True, key="tog_text")
    show_ipa = t3.toggle("IPA symbols", value=False, key="tog_ipa")

    raw_wav = active["raw_wav"]
    full_dur = get_wav_duration(raw_wav)

    # Full-length audio bar + start/end window selector (max ~30s)
    st.markdown("**音声全体バー & 練習区間（start 〜 end / 最長30秒）**")
    st.audio(raw_wav, format="audio/wav")

    max_end = min(full_dur, MAX_WINDOW_SEC) if full_dur > 0 else 1.0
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
    st.caption(f"選択区間再生（{win_start:.2f}s 〜 {win_end:.2f}s / {speed:.1f}x）")
    st.audio(window_wav, format="audio/wav")

    plan = active["plan"]
    if show_text:
        st.markdown("**テキスト・呼吸群・強勢核（2=核強勢, 1=強勢, 0=弱化）**")
        if plan.get("intent_note"):
            st.caption(f"Intent: {plan['intent_note']}")
        for idx, line in enumerate(plan.get("lines", []), start=1):
            tokens = []
            for w in line.get("words", []):
                syl_str = "".join(
                    f"**[{s['text']}]**" if s.get("stress") == 2 else s.get("text", "")
                    for s in w.get("syllables", [])
                )
                tokens.append(syl_str)
            st.markdown(f"**{idx}.** " + " ".join(tokens))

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

    if show_curve:
        st.markdown("**ピッチ（F0）・エネルギー太さ・波形カーブ**")
        try:
            aligned_lines, prosody_data = speech_to_curve(window_wav, plan)
            fig = build_prosody_scope_figure(
                ref_aligned_lines=aligned_lines,
                ref_prosody=prosody_data,
                intent_note=plan.get("intent_note", "") if show_text else "",
                show_waveform=True,
                title_prefix=f"{active['accent']} / {active['voice_label']} ({speed:.1f}x)",
            )
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        except Exception as err:
            st.warning(f"カーブ描画エラー: {err}")


if __name__ == "__main__":
    main()