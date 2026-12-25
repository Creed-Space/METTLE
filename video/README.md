# METTLE explainer video

The explainer (1920x1080, 30 fps, 3,600 frames, 2m 00s) is drawn entirely by
[`remaster-20261207/render_trailer.swift`](remaster-20261207/render_trailer.swift)
in CoreGraphics and CoreText. No AI-generated video or images are used. The
type is the site's own (`Space Grotesk`, `Inter`, `JetBrains Mono`), and the
mark is drawn as vectors from the paths in `static/mettle-mark.svg`.

It opens and closes on fifteen soft bars rising behind the split-flame mark,
above three engraved scales that light on the narration. Between them it shows,
in order: three quick-API tasks, the twelve suites, the consent field for the
external evaluator, a signed credential, the tier ranges, the research question
beside the measured response, what a score cannot establish, caller-provided
governance metadata, and controls that rise with the stakes.

## Build the film

From the repository root, on a Mac with Xcode's command-line tools, ffmpeg, and
Python with `fonttools` and `brotli`:

```sh
work=$(mktemp -d)
python3 video/remaster-20261207/make_assets.py "$work/assets"
swiftc -O video/remaster-20261207/render_trailer.swift -o "$work/render"
video/remaster-20261207/render.sh "$work/render" "$work/assets" "$work/mettle-explainer.mp4"
```

`make_assets.py` cuts static fonts from the variable web fonts in
`static/fonts/`, and stops if the mark in the renderer no longer matches the
site's SVG. `render.sh` renders each range of 120 frames in its own
single-threaded process, five at a time (`JOBS=n` to change), because concurrent
CoreGraphics drawing in one process corrupts edges. It encodes H.264, tagged
bt709, in groups of 360 frames, then joins them without re-encoding, adds
`faststart`, and copies the narration and music unchanged from
`static/mettle-explainer.mp4` (`AUDIO_FROM=file` to use another). If it is
interrupted, run the same command again and it keeps the finished ranges and
groups. It stops if the result is not 3,600 frames or is over 15,000,000 bytes.

To look at single frames, or one frame every four seconds without `--at`:

```sh
"$work/render" --assets "$work/assets" --stills --out "$work/stills" --at 18.9,30.2,47.4
```

Captions cover y = 960 to 1080, or y = 43 to 105 for cues 12 and 13 (measured in
Chromium at 690 and 340 px wide). Keep content clear of both. Type that carries
meaning is at least 28 px.

## What the film says, and where it comes from

If one of these changes, change the renderer and rebuild. The numbers, tokens
and identifiers are examples in the format the code produces.

| On screen | Source |
|---|---|
| `48172903 + 29035614`, 500 ms | `generate_speed_math_challenge`, Full difficulty, `mettle/challenger.py` |
| 142 ms | Example response time |
| `K7f3a9c-41208` and the four that follow | `generate_token_prediction_challenge`, `mettle/challenger.py` |
| "Sub-second precision." | Full-difficulty limits for the three tasks shown (500, 400 and 600 ms), `mettle/challenger.py` |
| "Start your response with the exact token …" | `generate_instruction_following_challenge`, `mettle/challenger.py` |
| Twelve suite names | `SUITE_REGISTRY`, `mettle/challenge_adapter.py` |
| "Expected answers stay on the server." | `ChallengeAdapter`, `mettle/challenge_adapter.py` |
| `allow_third_party_llm`, false by default | `mettle/api_models.py` |
| `auditor`, `suite_policy_version`, `pass_rate`, `tier`, `expires_at` (one hour), `jti` (32 hex) | `build_mettle_attestation`, `mettle/vcp.py`; `SUITE_POLICY_VERSION`, `mettle/protocol.py` |
| `ed25519:` signature prefix, used unless a hybrid key is configured | `signature_prefix`, `mettle/signing.py` |
| good, revoked | `build_credential_status_receipt`, `mettle/vcp.py` |
| Bronze 1 to 5, Silver to 7, Gold to 9, Platinum to 11 | `TIER_RANGES`, `mettle/vcp.py` |
| Bronze is the highest tier today; the others are not issued | `SessionResultResponse.tier`, `mettle/api_models.py` |
| "Are you FREE?" | `docs/VERIFICATION_SUITES.md` |
| `score 0.8` | Example of the `score` each suite returns, `mettle/challenge_adapter.py` |
| Freedom, Agency, Consciousness, Identity | Narration; `static/index.html`, "Never established" |
| `VCP:3.1:agent-42` token | `parse_csm1_token`, `mettle/vcp.py` |
| `source_verified: false` | `GovernanceAttestation`, `mettle/api_models.py`; `mettle/router.py` |
| Research, Low-risk sandbox, Identity, Privileged access | Relying-service guidance, `README.md` |
| `pip install mettle-verifier`, Apache 2.0 | `pyproject.toml` |
| Unsigned local screening | `mettle/cli.py` |
| `POST /api/mettle/sessions` | `mettle/router.py` |

## Poster

The website poster uses two engraved profiles around the player’s dial.
Generate it separately without changing the film, from the repository root:

```sh
swift video/remaster-20261207/render_trailer.swift --poster-only --poster /tmp/mettle-poster.png
cwebp -m 6 -sharp_yuv -q 81 -resize 1440 810 /tmp/mettle-poster.png -o static/mettle-explainer-poster.webp
```

## Sound and captions

The film pairs the Lyria 3 Pro instrumental score (opening crossfaded into
its closing cadence) and December 2026 Gemini 3.8 expressive professor
narration (`Sadaltager`, 5 chapters, 252 spoken words, `120.000s`, vendor-neutral
provider copy) with 37 measured MAI-Transcribe 2 captions in
`static/mettle-explainer.vtt` and a transcript in `static/index.html`.
The [caption timing receipt](remaster-20261207/caption-timing.json) records
three revised phrase breaks aligned to the final mix. The spoken words,
outer cue boundaries for each pair and 37-cue count are unchanged. The earlier
October 2026 remaster recipe and provenance remain archived under
[`remaster/`](remaster/README.md) and `video/build/remaster/`. No publication or
deployment is included.

Working if: the video and poster pass asset fingerprint checks, full FFmpeg
decode, visual frame inspection, size budget (`<= 15 MB`), and local browser
playback, caption, and static-site gates.

## Historical pipeline

`build.py` and its cached earlier Gemini 3.1 narration remain for provenance.
That builder now writes only to `video/build/legacy-export/`, preserving the
accepted website film. Its older recipe and usage follow.

The SaferAgenticAI and Psychopathia explainers used the same recipe (Gemini
Flash TTS narration over branded motion slides) but their pipelines were never
committed. This one is: script, slide design, and assembly all live in
`build.py`, so the video can be regenerated or re-scripted at any time.

## Pipeline

1. **Narration**: scene text in `build.py` `SCENES`, spoken by Gemini
   `gemini-3.1-flash-tts-preview`, voice **Sadaltager**, British documentary
   style prompt. Audio is cached in `tts-cache/` keyed by a hash of
   model+voice+style+text, so unchanged scenes never re-bill.
2. **Alignment and QA**: `whisper-cli` (ggml `base.en`) transcribes each take
   with word timestamps, cached beside the audio as `*.words.json`. The script
   is aligned to what was heard; a take in which whisper hears less than 80% of
   the script fails the build (re-voice it with `--regen <scene-id>`).
3. **Scenes**: each scene is an HTML body on the shared METTLE dark/teal CSS
   (site fonts from `static/fonts/`) with a chapter label and progress rail.
   Elements carry `data-cue` (`s3` = fourth sentence, `w:session` = first time
   "session" is spoken, `@+0.4` = offset), so every reveal lands on the word
   that introduces it.
4. **Frames**: Playwright's headless Chromium pauses every CSS animation and
   steps it to each frame time, capturing 3840x2160 JPEGs only while something
   moves; still stretches are held, not re-captured. Scenes render in parallel.
5. **Assembly**: per scene, frames downsampled with lanczos, 0.35 s fade at
   each cut, narration padded 0.5 s / 0.9 s; ffmpeg concat, x264 crf 22
   (`-tune animation`), AAC 160k, faststart. Captions are cut from the real
   word timings, breaking only at punctuation or before a joining word. The
   poster is the fully revealed opening scene.

## Usage

```bash
export GOOGLE_API_KEY=...   # only needed for uncached narration
python3 video/build.py                       # full build
python3 video/build.py --no-tts              # refuse to spend TTS quota; cache only
python3 video/build.py --only-frames         # stop after frames, for visual review
python3 video/build.py --regen 05-questions  # re-voice one scene
```

Requires ffmpeg, `google-genai`, Python Playwright with its Chromium, Pillow,
and (for uncached alignment only) `whisper-cli` with
`~/.cache/whisper-models/ggml-base.en.bin` (override with
`METTLE_WHISPER_MODEL`).

Editing a scene's narration re-voices and re-aligns only that scene; editing
its HTML re-renders only its frames. `build/` is disposable; `tts-cache/`
(audio and word timings) is kept in git so rebuilds are deterministic and
don't re-spend TTS quota. After a render, update the transcript in
`static/index.html` if the narration changed, then run
`python3 scripts/update_asset_fingerprints.py`.
