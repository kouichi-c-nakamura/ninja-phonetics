from dataclasses import dataclass
from pathlib import Path
import re
import ssl
import subprocess
import sys
import tempfile

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prosody_curve import (
    align_syllables_mms_fa,
    extract_radical_prosody_gated_bytes,
    resolve_api_key,
)
from prosody_tutor_app import (
    analyze_prosody_and_ipa,
    build_svg_prosody_html,
    get_wav_duration,
    regroup_lines_smart,
)

DEFAULT_OGAWA_MP3_DIR = Path(
    ""
)


@dataclass
class TrackSpec:
    audio_path: Path
    text: str | None = None
    accent: str = "UK (Conversational)"
    context: str = "British English pronunciation practice"
    output_stem: str | None = None
    font_px: int = 24


def resolve_track_mp3_path(
    item: int | str | Path,
    base_dir: Path = DEFAULT_OGAWA_MP3_DIR,
    prefix: str = "TRACK",
    digits: int = 3,
) -> Path:
    """156, "156", "TRACK156.mp3", "TRACK156", または Path を MP3 パスへ解決する。"""
    if isinstance(item, Path):
        return item
    if isinstance(item, int):
        return Path(base_dir) / f"{prefix}{item:0{digits}d}.mp3"

    s = str(item).strip()
    p = Path(s)
    if p.is_absolute() or "/" in s or "\\" in s:
        return p if p.suffix else p.with_suffix(".mp3")
    if re.fullmatch(r"\d+", s):
        return Path(base_dir) / f"{prefix}{int(s):0{digits}d}.mp3"
    return Path(base_dir) / (p if p.suffix else p.with_suffix(".mp3"))


def build_track_specs(
    items: list[int | str | Path],
    *,
    base_dir: Path = DEFAULT_OGAWA_MP3_DIR,
    texts_by_stem: dict[str, str] | None = None,
    accent: str = "UK (Conversational)",
    context: str = "British English pronunciation practice",
    prefix: str = "TRACK",
    digits: int = 3,
    font_px: int = 24,
) -> list[TrackSpec]:
    """番号やファイル名のリストから TrackSpec 一覧を生成する（text は省略可＝Whisper 併用）。"""
    overrides = {k.upper(): v for k, v in (texts_by_stem or {}).items()}
    specs: list[TrackSpec] = []
    for item in items:
        mp3_path = resolve_track_mp3_path(item, base_dir=base_dir, prefix=prefix, digits=digits)
        manual_text = overrides.get(mp3_path.stem.upper())
        specs.append(
            TrackSpec(
                audio_path=mp3_path,
                text=manual_text,
                accent=accent,
                context=context,
                font_px=font_px,
            )
        )
    return specs


def mp3_to_wav_bytes_ffmpeg(mp3_path: Path) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out_wav = Path(tmp.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3_path), "-ac", "1", "-ar", "24000", str(out_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_wav.read_bytes()
    finally:
        out_wav.unlink(missing_ok=True)


def transcribe_mp3_with_whisper(mp3_path: Path, model_size: str = "base") -> str:
    """MP3 を WAV 経由で Whisper に渡し、文字起こしテキストを返す。"""
    wav_bytes = mp3_to_wav_bytes_ffmpeg(mp3_path)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_path = tmp.name

    try:
        try:
            import whisper  # type: ignore

            try:
                model = whisper.load_model(model_size)
            except Exception as ssl_err:
                if "CERTIFICATE_VERIFY_FAILED" in str(ssl_err):
                    orig_ctx = ssl._create_default_https_context
                    try:
                        ssl._create_default_https_context = ssl._create_unverified_context
                        model = whisper.load_model(model_size)
                    finally:
                        ssl._create_default_https_context = orig_ctx
                else:
                    raise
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
        except ImportError:
            pass

        raise RuntimeError(
            "Whisper が利用できません。`pip install openai-whisper` を実行するか、"
            "TrackSpec.text / texts_by_stem にテキストを指定してください。"
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _build_fallback_plan(text: str) -> dict:
    words = [w for w in text.split() if w]
    return {
        "intent_note": "",
        "lines": [
            {
                "words": [
                    {
                        "word": w,
                        "ipa": "",
                        "syllables": [{"text": w, "stress": 1}],
                    }
                    for w in words
                ]
            }
        ],
        "key_ipa": [],
    }


def render_single_track_html(
    spec: TrackSpec,
    out_dir: Path,
    *,
    use_gemini: bool | None = None,
    whisper_model: str = "base",
    max_words_per_line: int = 14,
    max_line_sec: float = 4.2,
) -> Path:
    mp3_path = Path(spec.audio_path)
    if not mp3_path.is_file():
        raise FileNotFoundError(f"ファイルが見つかりません: {mp3_path}")

    text = (spec.text or "").strip()
    if not text:
        text = transcribe_mp3_with_whisper(mp3_path, model_size=whisper_model)
    if not text:
        raise ValueError(f"{mp3_path.name} のテキストを取得できませんでした。")

    if use_gemini is None:
        use_gemini = bool(resolve_api_key("GEMINI_API_KEY"))

    wav_bytes = mp3_to_wav_bytes_ffmpeg(mp3_path)
    dur = get_wav_duration(wav_bytes)

    if use_gemini:
        plan, _ = analyze_prosody_and_ipa(text, spec.accent, spec.context)
    else:
        plan = _build_fallback_plan(text)

    aligned_lines = align_syllables_mms_fa(wav_bytes, plan)
    regrouped_lines = regroup_lines_smart(
        aligned_lines,
        max_words_per_line=max_words_per_line,
        max_line_sec=max_line_sec,
        source_text=text,
    )
    gated_prosody = extract_radical_prosody_gated_bytes(wav_bytes)

    title = f"{spec.accent} / {mp3_path.name} (0.00–{dur:.2f}s)"
    html_str = build_svg_prosody_html(
        wav_bytes=wav_bytes,
        aligned_lines=regrouped_lines,
        prosody=gated_prosody,
        title_text=title,
        intent_note=plan.get("intent_note", ""),
        key_ipa=plan.get("key_ipa", []),
        font_px=spec.font_px,
        standalone_page=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem_base = (spec.output_stem or mp3_path.stem).lower()
    safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", text[:24]).strip("_").lower() or "audio"
    out_file = out_dir / f"{stem_base}_{safe_slug}.html"
    out_file.write_text(html_str, encoding="utf-8")
    return out_file


def generate_curve_htmls(
    tracks: list[TrackSpec],
    out_dir: Path,
    *,
    use_gemini: bool | None = None,
    whisper_model: str = "base",
    max_words_per_line: int = 14,
    max_line_sec: float = 4.2,
) -> list[Path]:
    generated: list[Path] = []
    for spec in tracks:
        try:
            out_file = render_single_track_html(
                spec,
                out_dir,
                use_gemini=use_gemini,
                whisper_model=whisper_model,
                max_words_per_line=max_words_per_line,
                max_line_sec=max_line_sec,
            )
            generated.append(out_file)
            print(f"[OK] {Path(spec.audio_path).name} -> {out_file}")
        except Exception as err:
            print(f"[ERR] {Path(spec.audio_path).name}: {err}")
    return generated