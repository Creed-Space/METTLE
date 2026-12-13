# METTLE explainer video

The current site explainer (`static/mettle-explainer.mp4` and
`static/mettle-explainer-poster.webp`) is a December 2026 visual remaster built
with the 100% project-authored procedural CoreGraphics/CoreText renderer in
[`remaster-20261207/render_trailer.swift`](remaster-20261207/render_trailer.swift).
Every visual frame (1920x1080, 30 fps, 3,600 frames, 2m 00s) is deterministically
rendered in Swift with zero AI-generated video or images, using METTLE's
self-hosted brand fonts (`Space Grotesk`, `Inter`, `JetBrains Mono`) and the
Witnessed Flame SVG mark over a continuous 3D silk-wave backdrop.

The website poster uses two engraved profiles around the player’s dial.
Generate it separately without changing the film, from the repository root:

```sh
swift video/remaster-20261207/render_trailer.swift --poster-only --poster /tmp/mettle-poster.png
cwebp -m 6 -sharp_yuv -q 81 -resize 1440 810 /tmp/mettle-poster.png -o static/mettle-explainer-poster.webp
```

The remaster pairs the Lyria 3 Pro instrumental score (opening crossfaded into
its closing cadence) and fresh December 2026 Gemini 3.8 expressive professor
narration (`Sadaltager`, 5 chapters, 252 spoken words, `120.000s`, vendor-neutral
provider copy) with 37 measured MAI-Transcribe 2 captions in
`static/mettle-explainer.vtt` and a transcript in `static/index.html`.
The [caption timing receipt](remaster-20261207/caption-timing.json) records
three revised phrase breaks aligned to the final mix. The spoken words,
outer cue boundaries for each pair and 37-cue count are unchanged.
Frames are rendered in
isolated single-threaded OS shards to avoid CoreGraphics rasterizer contention
and encoded with 2-pass Rec.709 VBR H.264 (`-movflags +faststart`). The earlier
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
