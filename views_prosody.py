"""
views_prosody.py: P1 Prosody Curve Lab (text2speech & speech2curve) UI for NinjaPhonetics
"""
import hashlib
import matplotlib.pyplot as plt
import streamlit as st

from prosody_curve import (
    VOICE_PRESETS,
    analyze_prosody_structure,
    build_prosody_scope_figure,
    resolve_api_key,
    speech_to_curve,
    synthesize_elevenlabs_wav_bytes,
)

DEFAULT_PRACTICE_TEXT = "I didn't buy an orange, I bought an apple yesterday."
DEFAULT_CONTEXT_HINT = "Corrective contrast: emphasizing 'apple' rather than 'orange'."


def _make_cache_key(text: str, voice_name: str, context_hint: str) -> str:
    raw = f"{text.strip()}|{voice_name.strip()}|{context_hint.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def render_prosody_curve_lab() -> None:
    if "p1_curve_cache" not in st.session_state:
        st.session_state["p1_curve_cache"] = {}
    if "p1_active_key" not in st.session_state:
        st.session_state["p1_active_key"] = ""

    has_env_gemini = bool(resolve_api_key("GEMINI_API_KEY"))
    has_env_eleven = bool(resolve_api_key("ELEVENLABS_API_KEY"))

    with st.expander("🔑 API Keys (st.secrets / 環境変数未設定時のみ入力)", expanded=not (has_env_gemini and has_env_eleven)):
        k_col1, k_col2 = st.columns(2)
        with k_col1:
            user_gemini_key = st.text_input(
                "Gemini API Key" + (" (設定済)" if has_env_gemini else ""),
                type="password",
                placeholder="AIza...",
                key="p1_byok_gemini",
            )
        with k_col2:
            user_eleven_key = st.text_input(
                "ElevenLabs API Key" + (" (設定済)" if has_env_eleven else ""),
                type="password",
                placeholder="sk_...",
                key="p1_byok_eleven",
            )

    in_col1, in_col2 = st.columns([2.6, 1.4], vertical_alignment="top")
    with in_col1:
        target_text = st.text_area(
            "1. 練習したい英文を入力 (最大 220 文字)",
            value=DEFAULT_PRACTICE_TEXT,
            max_chars=220,
            height=84,
            key="p1_target_text",
        )
        context_hint = st.text_input(
            "文脈・強調の意図 (任意 / Nuclear Focus の推定に使用)",
            value=DEFAULT_CONTEXT_HINT,
            max_chars=160,
            key="p1_context_hint",
        )

    with in_col2:
        voice_name = st.selectbox(
            "2. モデル音声 (ElevenLabs)",
            options=list(VOICE_PRESETS.keys()),
            index=0,
            key="p1_voice_select",
        )
        show_waveform = st.checkbox(
            "上段に実波形 (Raw WAV) を表示",
            value=True,
            key="p1_show_waveform",
        )
        generate_clicked = st.button(
            "お手本音声 & カーブを生成",
            type="primary",
            use_container_width=True,
            key="p1_generate_btn",
        )

    if generate_clicked:
        cleaned_text = target_text.strip()
        if not cleaned_text:
            st.warning("英文を入力してください。")
        else:
            cache_key = _make_cache_key(cleaned_text, voice_name, context_hint)
            if cache_key in st.session_state["p1_curve_cache"]:
                st.session_state["p1_active_key"] = cache_key
            else:
                try:
                    with st.spinner("1/3 Gemini で呼吸群と強勢核を解析中..."):
                        prosody_plan = analyze_prosody_structure(
                            cleaned_text,
                            user_context=context_hint.strip(),
                            gemini_api_key=user_gemini_key,
                        )
                    with st.spinner(f"2/3 ElevenLabs ({voice_name}) で音声合成中..."):
                        wav_bytes = synthesize_elevenlabs_wav_bytes(
                            cleaned_text,
                            voice_name=voice_name,
                            elevenlabs_api_key=user_eleven_key,
                        )
                    with st.spinner("3/3 MMS_FA 音節アライメント & F0/RMS 抽出中..."):
                        aligned_lines, prosody_data = speech_to_curve(wav_bytes, prosody_plan)

                    st.session_state["p1_curve_cache"][cache_key] = {
                        "text": cleaned_text,
                        "voice_name": voice_name,
                        "prosody_plan": prosody_plan,
                        "wav_bytes": wav_bytes,
                        "aligned_lines": aligned_lines,
                        "prosody_data": prosody_data,
                    }
                    st.session_state["p1_active_key"] = cache_key
                except Exception as exc:
                    st.error(f"生成エラー: {exc}")

    active_key = st.session_state.get("p1_active_key", "")
    item = st.session_state["p1_curve_cache"].get(active_key)

    if item is not None:
        st.markdown("---")
        aud_col1, aud_col2 = st.columns([1.8, 2.2], vertical_alignment="center")
        with aud_col1:
            st.audio(item["wav_bytes"], format="audio/wav")
        with aud_col2:
            intent_note = item["prosody_plan"].get("intent_note", "")
            if intent_note:
                st.caption(f"🎯 **Intent:** {intent_note}")

        fig = build_prosody_scope_figure(
            ref_aligned_lines=item["aligned_lines"],
            ref_prosody=item["prosody_data"],
            intent_note=item["prosody_plan"].get("intent_note", ""),
            show_waveform=show_waveform,
            title_prefix=f"Reference: {item['voice_name']}",
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.info("上の英文を確認して **「お手本音声 & カーブを生成」** を押すと、音節アライメント済みのピッチ（F0）・エネルギー太さ曲線が表示されます。")