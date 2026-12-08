# Architecture

Keyscribe is a Python application with a web front end, shipped as a self-contained Windows program. Nothing has to be installed on the PC beforehand: the installer brings its own Python runtime, and the AI engine (PyTorch and the model files) is downloaded once on first launch.

## Processes

```mermaid
flowchart TB
    L[Keyscribe.exe<br/>native C launcher] --> G[GUI process<br/>pywebview · WebView2]
    G --> S[Local HTTP server<br/>127.0.0.1, random token]
    UI[Web UI<br/>index.html · app.js · app.css] <-->|JSON API, SVG pages, audio| S
    S --> J[Job queue]
    J -->|spawns| W[Worker process<br/>python -m keyscribe.worker]
    W -->|JSON lines: progress, warnings, result| J
    W --> P[(Project folders<br/>library in AppData)]
    S --> P
```

- **Launcher** (`build/launcher/launcher.c`). A tiny Win32 program that loads the bundled `python312.dll` in-process. This lets Windows show Keyscribe's own name and icon in the taskbar. It isolates the runtime from any Python installed on the PC, then runs `python -m keyscribe`.
- **GUI** (`keyscribe/gui.py`). Opens a native window with Microsoft Edge WebView2 through pywebview.
  - Handles the file dialogs.
  - Enforces a single instance: opening a file while Keyscribe runs hands it to the running window.
  - Starts the local server.
- **Server** (`keyscribe/server.py`). A `ThreadingHTTPServer` bound to `127.0.0.1`. Every request must carry a random per-session token, so other programs on the PC can't drive it. The server:
  - serves the UI, the engraved SVG pages and the audio (with HTTP range support for seeking);
  - exposes a small JSON API for state, settings, opening files, exports and engine setup.
- **Jobs** (`keyscribe/jobs.py`). Songs are processed one at a time, each in a separate worker process. This keeps the GPU memory, a crash or a cancel from affecting the window. The worker reports progress as JSON lines on stdout.
- **Worker** (`keyscribe/worker.py`, `keyscribe/pipeline.py`). Runs the AI pipeline. Models are loaded one stage at a time and freed afterwards, so peak memory stays at the largest single model. If the GPU runs out of memory, the stage is retried on the CPU, with a warning shown to the user.

## The pipeline

| Stage | Module | What happens |
|---|---|---|
| Prepare | `audio_io.py` | FFmpeg decodes anything (audio or video) to 44.1 kHz stereo. |
| Vocals | `ml/separation.py`, `ml/bs_roformer.py`, `ml/melband_roformer.py` | Splits vocals from accompaniment. At Maximum, a second model is averaged in. |
| Piano | `ml/separation.py` | HT-Demucs 6-stem decides whether the accompaniment is a piano. For a singer with a piano (Keyscribe's main case) the accompaniment is transcribed directly. When the piano has to be pulled out of a band, BS-RoFormer SW does it at High/Maximum; a sanity check (`check_stems`) falls back to Demucs if the SW stems don't add up. If no piano is found, the whole accompaniment is transcribed. |
| Transcribe | `ml/piano.py`, `ml/ensemble.py`, `ml/hft.py`, `ml/aria.py` | Transkun v2 gives notes, velocities and pedal. At High/Maximum several shifted views vote on each note (`ensemble.combine`), and hFT-Transformer gives note ends while the sustain pedal is up. For a singer with a piano, Transkun also transcribes the original mix (for the mix check below). Before any of this, `ml/tuning.py` measures how far the piano is from concert pitch; a recording more than 12 cents off is resampled to concert pitch for the transcribers, and the note times are scaled back. |
| Rhythm | `ml/beats.py`, `music/grid.py` | Beat This! tracks beats and downbeats (averaged over three models at High/Maximum). The beat grid gives tempo, meter and pickup. |
| Melody | `ml/melody.py` | CREPE pitch tracking of the vocals, segmented into notes at the sung syllables. |
| Mix check | `ml/fusion.py`, `ml/evidence.py` | Compares the transcription of the separated piano with the transcription of the original mix, using the sung pitch to tell the singer from the piano: piano notes the separation muffled are put back, singing that leaked into the piano track is dropped. |
| Lyrics | `ml/lyrics.py` | Whisper large-v2 transcribes the lyrics, or stable-ts aligns lyrics the user supplied. |
| Engrave | `engrave.py`, `music/*` | Quantization, key and chord detection, hand separation, then MusicXML, then Verovio SVG pages and a PDF. |

The analysis results are stored as JSON in the project folder. The automatic sheet is a pure function of those files plus the user's adjustments, so changing the key, the time signature or the layout re-engraves almost instantly, with no AI involved. Once the user edits the sheet by hand, the saved score document is the source of truth (see below).

## Engraving

- **`music/grid.py`**: maps seconds to beats and bars. It handles tempo drift, pickups and the half/double-time and bar-shift adjustments.
- **`music/quantize.py`**: snaps onsets and durations to the notation grid. The grid is chosen per beat from straight and triplet subdivisions, according to the selected detail level.
- **`music/consistency.py`**: makes repeated bars agree. Bars that are near copies of each other are grouped; a note most of the group has but one bar lacks is put back where the audio shows that key being struck (`ml/evidence.py`), a note only one bar has is dropped where the audio does not, timing slips move onto the group's rhythm, and every repeat gets the same split between the hands. Notes that come back in several bars are treated as a real variation and left alone.
- **`music/theory.py`**: key estimation (Krumhansl–Kessler and Albrecht–Shanahan profiles), pitch spelling in the key, and chord templates.
- **`music/arrange.py`**: turns notes into a two-staff piano part.
  - **Hand assignment.** A beam search over chords considers hand span, register, voice-leading and crossings. It also uses the left/right probabilities from the staff GNN (`ml/staff_gnn.py`). The GNN runs in NumPy, so engraving needs no PyTorch.
  - **Notation.** Voices, ties, rests, dynamics from velocities, and pedal marks.
  - **Chord symbols.** One per bar, or one per half bar when the harmony clearly changes.
- **`music/score.py`**: the score document ("doc"): every note and mark on the sheet as plain JSON, with positions as exact fractions of a quarter note. The automatic arrangement is converted into a doc; the editor changes it with a small set of operations (add, update, delete, transpose, key, time, tempo, clef, bars…), after which `normalize` keeps every voice a clean sequence of chords (edited notes win) and every mark inside the score.
- **`music/musicxml.py`**: MusicXML 4.0 writer for a doc, covering the vocal staff with lyrics and the piano grand staff with two voices per staff, ties, slurs, articulations, ornaments, fingerings, grace notes, dynamics, hairpins, ottavas, pedal, chord symbols, texts, repeats, endings and breaks. It records which doc element each written element came from (`Emitted`), so the rendered SVG can carry the doc ids.
- **`music/render.py`**: Verovio renders the SVG pages shown in the app, and the ids Verovio renames are mapped back to doc ids through its MEI. PyMuPDF assembles the PDF.
- **`music/synth.py`**: renders the sheet as audio for the Notes player.
  - Uses a sampled grand piano (Salamander, four of its sixteen velocity layers), pitch-shifted to fill the gaps, and handles sustain pedal and re-striking.
  - Follows the instrument's own definition: loudness rises with velocity over about 35 dB (the layers' natural levels, interpolated, plus the instrument's 73% velocity tracking), the top octave and a half has no dampers, and bass dampers act more slowly than treble ones.
  - Sets the output level from the sheet's typical passages and limits peaks, so the level does not jump when one loud chord is added or removed.
  - Notes are placed on the detected beat times, so the Notes track lines up with the original recording.

## Data on disk

```
%LOCALAPPDATA%\Keyscribe\
  settings.json
  logs\keyscribe.log
  library\<project id>\
    project.json          title, status, options, user adjustments, lyrics
    audio\                mix, vocals, accompaniment, piano (FLAC); notes.flac rendered on demand
    data\                 notes.json, notes_mix.json, beats.json, words.json, vocal_notes.json, pitch.npz
    score\                doc.json (the sheet), timing.json, score.musicxml, pages\page-N.svg
<install folder>\
  Keyscribe.exe, runtime\ (Python 3.12), app\ (this repository's app folder, pre-compiled)
  engine\site-packages\   PyTorch, downloaded on first launch for the detected GPU
  models\                 model checkpoints, downloaded on first launch or on demand
```

## Engine setup

`keyscribe/engine.py` works out what has to be downloaded:

1. **Pick a PyTorch build.** `nvidia-smi` is used to detect the GPU, driver and compute capability. Keyscribe then picks the CUDA 12.8 build, the CUDA 12.6 build (for GPUs older than compute capability 7.0) or the CPU build.
2. **Download.** The wheels are fetched from download.pytorch.org into `engine\`, and the models into `models\`.
3. **Verify.** Downloads can resume (`download.py`) and are checked against a SHA-256 hash, or against the expected size where the publisher gives no hash. Each model can list mirror URLs.

Models for the High and Maximum settings are downloaded only when one of those settings is chosen. `quality.plan()` adjusts gracefully when a model is missing.

Wherever the checkpoint format allows, Keyscribe loads it with `torch.load(weights_only=True)` or as safetensors, so the file can't run code.

## Front end

The UI is plain HTML, CSS and JavaScript (`app/web`), with no framework and no build step.

- **Updates.** The front end polls `/api/state` for job progress.
- **Sheet display.** The SVG pages are shown inline. Each `g.measure` is the click target for play-from-bar.
- **Playback sync.** The player maps the current time to a bar through `score/timing.json`, which holds bar start times and beat times.
- **Themes.** Light and dark themes are CSS custom properties.
- **Sheet editor** (`editor.js`). Works directly on the rendered SVG: every note, rest and mark carries its doc id, so a click selects the element and a drag moves it (pitch from the staff position, clef, key and ottava; position from the bar's note x-coordinates). Each change is sent as doc operations to `POST /api/project/<id>/edit`; the server applies them, re-engraves and returns the new doc. Undo and redo keep up to 100 earlier docs per sheet in the server's memory. Adjust-panel changes that rebuild the rhythm from the recording ask before replacing hand edits; transposing, the key, the time signature and the tempo are applied to an edited sheet as doc operations instead.

## Sheets written from scratch

**Blank sheet** creates a project with no recording: `score.blank_doc` makes a doc of empty bars, and the project is marked `blank` and `edited`, so engraving always starts from the saved doc and nothing is ever analysed. Such a sheet is timed from its tempo instead of a beat grid, plays through the Notes player only, is engraved with wider empty bars (`render.py`, `roomy`) so there is room to click notes in, and ignores the settings that need a recording. It can be opened while the AI engine is still being installed.

Bars are added, inserted and deleted with the `bars` operation, which moves everything after the change along with it. A sheet that follows a recording keeps its bars in step with the audio, so there the operation only adds bars after the music and removes empty bars past the end of the recording.

## Shared files

The app and the worker process read and write the same small JSON files (`project.json` above all). `keyscribe/store.py` writes through a temporary file that replaces the original in one step, retries briefly when Windows refuses a replace or a read because another process has the file open, and holds a lock file during read-modify-write updates. A project deleted while its job finishes is not brought back, and a file that cannot be read is never overwritten with a partial one.
