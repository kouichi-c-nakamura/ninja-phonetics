# NinjaPhonetics: Multimodal Prosody Coaching (`text2speech` & `speech2curve`) — Architecture & Roadmap

> **Status:** Deferred / Planned (Prototype verified in `text_to_speech_and_curve_prototype.ipynb`)

## 1. Educational Rationale (Multimodal Biofeedback)
Learners with strong auditory discrimination can often acquire native intonation and rhythm by ear alone. However, for learners who struggle to perceive subtle pitch movements, vowel reduction, or nuclear stress placement solely through listening, **visualizing continuous F0 pitch height alongside linear acoustic energy (curve thickness) and raw waveform bursts** provides an objective, real-time visual anchor.

By decoupling the pipeline into **`text2speech`** (reference generation) and **`speech2curve`** (acoustic-to-visual curve extraction), the same visual biofeedback engine can serve both AI-generated dialogues and authentic movie/drama clips.

---

## 2. Two-Stage Pipeline Architecture

### Stage A: Input Adapters (Producing `(audio_wav, verified_transcript)`)
1. **Use Case 1 — AI-Generated Conversational Practice (`text2speech`)**
   * **Dialogue & Prosody Tagging (`Gemini 2.5 Flash`):** Generates context-appropriate conversational lines, splits them into breath groups, decomposes words into orthographic syllables, and assigns stress tiers (`0`: reduced/unstressed, `1`: lexical stress, `2`: nuclear focus).
   * **Reference Synthesis (`ElevenLabs`):** Synthesizes natural US/UK reference audio (`eleven_turbo_v2_5`).
2. **Use Case 2 — Authentic Movie / Drama Clips (`YouTube / Local Audio`)**
   * **Clip Extraction:** User selects a target window (`Start` – `End`) from a local audio file (`.m4a`, `.mp3`, `.wav`) or media source.
   * **Transcription & Verification (`Whisper` + Human Edit):** Automatic STT generates a draft transcript, followed by a lightweight UI text box so the learner/instructor can fix minor recognition errors before forced alignment.

### Stage B: Shared Core Engine (`speech2curve`)
1. **Syllable-Level Forced Alignment (`torchaudio.pipelines.MMS_FA`):** Aligns verified orthographic syllables to exact physical timestamps (`start`, `end`) on the audio waveform.
2. **High-Resolution Acoustic Extraction (`Parselmouth`):**
   * **Pitch (`F0`):** Continuous semitone contour (`5 ms` step) interpolated across unvoiced gaps for smooth visual tracking.
   * **Energy Envelope (Curve Thickness):** Power-scaled linear RMS (`RMS ** 0.75`, `10 ms` window) without log-dB compression so plosive bursts and stressed vowels swell visibly while unstressed tails taper naturally.
   * **Ground-Truth Waveform Track:** Normalized raw waveform (`±1`) plotted directly above the pitch/energy curve on the identical time axis.
3. **Side-by-Side & Overlay Comparison (`Reference` vs. `Learner`):**
   * Learner records their own attempt via `st.audio_input`.
   * Both **Side-by-Side (Parallel)** and **Time-Warped Overlay** views allow direct visual comparison of pitch excursion, nuclear focus prominence, and function-word reduction.

---

## 3. Deployment & API Cost Strategy (`streamlit.app`)

| Component | Execution | Cost Profile | Production Safeguard |
| :--- | :--- | :--- | :--- |
| **Gemini 2.5 Flash** | Cloud API | Negligible (~$0.001 / utterance) | Content-hash caching (`SHA-256`) |
| **ElevenLabs TTS** | Cloud API | Primary variable cost (~$0.005–0.01 / utterance) | Hash cache + BYOK option + hard character cap (`≤200 chars`) + disable auto-topup |
| **Whisper STT** | Groq API / Local | Free tier / Local CPU | 16 kHz mono WAV normalization prior to inference |
| **`MMS_FA` & `Parselmouth`** | Local / Server CPU | $0 (Compute only) | `@st.cache_resource` singleton model loading to stay within 1 GB RAM |

### Recommended Public Rollout Model (Hybrid)
* **Zero-Cost Exploration:** Pre-generated `(WAV + Prosody JSON)` presets allow any visitor to listen, record their own voice, and compare curves with zero API calls.
* **Custom Generation:** Server-side `st.secrets` covers lightweight Gemini prosody analysis (rate-limited per session and cached by text hash), while custom ElevenLabs synthesis supports **BYOK (Bring Your Own Key)** alongside free/local audio upload options.

---

## 4. Technical Notes for Future Implementation
* **Concurrency:** Replace fixed temporary filenames (`tts_reference.wav`) with `io.BytesIO` or `tempfile.NamedTemporaryFile` before multi-user deployment.
* **Noisy / BGM Film Audio:** When running `speech2curve` on movie clips with background score, apply bandpass filtering (`80–400 Hz`) or raise `voicing_threshold` (`~0.45`) in `Parselmouth` to isolate vocal F0 from orchestral harmonics.
* **UI Layout:** Support both vertical stacked comparison (top = reference, bottom = learner) and syllable-warped overlay so BGM artifacts in movie clips do not obscure the learner's own curve.