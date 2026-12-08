# Testing

Keyscribe's tests are plain Python scripts. Each one prints `PASS …` / `FAIL …` lines and ends with `ALL PASS`, or exits non-zero. Everything runs on Linux on the CPU, so no Windows machine or GPU is needed. Run them from the repository root:

```bash
python tests/test_engrave_fuzz.py
```

## Setup

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r build/requirements-bundle.txt
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install playwright music21 && playwright install chromium     # UI tests, test-data generation
pip install pyworld "setuptools<81"                               # the sung voice of the voice + piano benchmark
sudo apt install ffmpeg fluidsynth fluid-soundfont-gm             # rendering test audio
```

## Development data

Test audio, model files and benchmark corpora are **not** in the repository. They live in a folder next to the checkout (`../`), or wherever `KEYSCRIBE_DEV_ROOT` points ([`tests/devpaths.py`](../tests/devpaths.py)):

```
testdata/gt/            ground-truth pieces: MIDI, WAV, notes with hand labels   ← tests/make_testdata.py
testdata/clips/         12-second clips for the end-to-end tests                 ← tests/make_testdata.py
testdata/bench/         the pieces under five recording conditions               ← tests/make_bench.py
testdata/hands/         OpenScore Lieder piano parts with staff labels           ← tests/make_lieder_hands.py
testdata/vpbench/       voice + piano songs: mix, piano, voice, truth.json        ← tests/make_vpbench.py
dl/dcml/                DCML Romantic Piano Corpus (git clone of DCMLab/romantic_piano_corpus)
dl/svsep_src/           CPJKU/piano_svsep (pretrained staff GNN checkpoint)
dl/voice/               two LibriSpeech utterances (speech for vocal-removal tests and the sung benchmark voice)
models/, models_test/   real model files, named as in app/keyscribe/engine.py
models_extra/           hFT-Transformer and Mel-Band RoFormer checkpoints
```

Generate the test pieces first. There are seven: five excerpts of public-domain pieces from the music21 corpus (Joplin, Clara Schumann, Chopin) and two written for the tests, all rendered with FluidSynth:

```bash
python tests/make_testdata.py && python tests/make_bench.py
```

## Tests

| Script | What it checks | Needs |
|---|---|---|
| `test_engrave_fuzz.py` | Random performances in every meter go through quantization, hand assignment, the score doc and MusicXML. The MusicXML is checked: durations add up per staff and voice, ties match, ids are unique, and Verovio renders it. | nothing |
| `test_editor.py` | The sheet editor's backend: every edit operation, undo/redo, how Adjust-panel changes treat hand edits, that the Notes player and the MIDI/MusicXML exports follow the edited sheet, and 200 batches of random edits that must keep the score valid and renderable. | nothing |
| `test_repeats.py` | On rendered piano audio: the note evidence (a struck key against its neighbours, the octave below and a note still ringing), the repeated-bars step (missed and extra notes in different repeats are fixed, a timing slip moves onto the beat, a bar that really differs keeps its note, nothing changes without audio evidence), and the "Recover muffled notes" check (a lost note comes back, the singer and her overtones do not). | nothing |
| `test_blank.py` | Sheets written from scratch: creating one with its settings, writing notes, adding, inserting and deleting bars (and what a sheet that follows a recording refuses), playback length, exports, the settings that do not apply, and 25 random sheets with bar edits that must stay valid. | nothing |
| `test_tuning.py` | Measuring how far a piano is from concert pitch (within 2.5 cents on detuned renders), bringing the audio to concert pitch and mapping times back, leaving noise and short clips alone, and the note evidence on a flat piano. | nothing |
| `test_store.py` | The shared JSON files: four processes updating one file at once lose no change, readers never see half a file, a deleted project is not brought back, a damaged file is not overwritten. | nothing |
| `test_quality_models.py` | The accuracy-setting parts: safe hFT checkpoint loading (a malicious pickle must be rejected without running), hFT decoding, note voting, averaging beat trackers, and the plan for each setting. | nothing |
| `test_aria.py` | Aria-AMT tokenizer, window stitching, cached decoding and strict loading of the published checkpoint format. | `testdata/gt` |
| `test_sw_isolation.py` | BS-RoFormer SW six-stem plumbing, the stem sanity check, and the fallback to a mirror. | nothing |
| `test_synth.py` | The Notes player. The rendered sheet is transcribed back with Transkun (F1 > 0.99, correct timing). It also checks the cache and that pedal and re-strike work. | `testdata/gt` |
| `test_engine_setup.py` | The first-run engine installer, end to end, against a local fake download server. It covers cancel, resuming an interrupted download, checksum errors, PyTorch version fallback, the High and Maximum model packs, and archive extraction. | nothing |
| `test_server_api.py` | The HTTP API, including a real transcription through the worker process. | `testdata/clips`, `models_test` |
| `test_max_pipeline.py` | The full pipeline at Maximum on a 12-second clip with vocals. Real separation and transcription weights are used where available. Aria-AMT gets random weights, and the agreement guard must reject it. | `models_max` and the files it lists |
| `dllcheck.py build/stage/Keyscribe` | Static check of the built installer folder: every native module's DLL imports can be resolved. | `build/stage` |

## UI tests

The UI tests drive the real backend and web UI in headless Chromium. Start a harness in one terminal, then run the matching test:

| Harness | Tests |
|---|---|
| `tests/ui/harness.py` (demo library) | `ui_player.py` (click-to-play, timeline, bar keys, Notes source, speed); `ui_flow.py` (open a song, processing, sheet, adjust, export, delete, theme); `ui_blank.py` (a sheet from scratch: the dialog, writing with the mouse and the keyboard, adding, inserting and deleting bars, playback, what the Adjust panel offers); `ui_editor.py` (the sheet editor with the mouse and the keyboard: select, drag, add notes and rests, accidentals, ties, articulations, dynamics, lines, text, lyrics, bars, copy/paste, undo, and editing marks Verovio renames) |
| `tests/ui/quality_harness.py` (slow fake model downloads) | `ui_quality.py` (accuracy settings, model download progress, the Adjust panel's accuracy choice) |
| `tests/ui/setup_harness.py` (engine not installed) | `ui_setup.py` (first-run setup screen) |

```bash
python tests/ui/harness.py ready &       # prints READY <url> when started
python tests/ui/ui_player.py
```

Screenshots are saved to `$TMPDIR/ui/` for a visual check.

## Benchmarks

Benchmarks print tables rather than pass or fail. [ACCURACY.md](ACCURACY.md) has the results.

| Script | Measures |
|---|---|
| `bench_piano.py run …` then `bench_piano.py score` | Note F1 (onset only, and onset + offset) for every transcriber and ensemble, across the five recording conditions |
| `bench_separation.py` | Vocal SDR and the transcription F1 left after removing a voice, for each separation setting |
| `make_vpbench.py` then `bench_vp.py prepare` | The voice + piano benchmark: Lieder from OpenScore and written-for-the-test pop accompaniments, played with pedal on two sampled pianos, with a sung voice (LibriSpeech speech turned into singing with the WORLD vocoder, so the separation model recognises it as a voice). `--hard` adds mixes like released songs: the voice 6 dB over the piano with its own long reverb, bus compression and a 128 kbit/s MP3. `prepare` caches separation, transcriptions and the vocal pitch (about 13 minutes a piece on a CPU) |
| `bench_vp.py score [methods]` | Note F1 per way of combining the cached outputs (`clean` piano, `fast`, `mix_only`, `partial`, `fused`, `high`, …) |
| `bench_vp.py sheet [methods][+repeats]` | Sheet-level accuracy on the true beat grid: note F1 at exact notated positions, and how many truly identical bars come out identical |
| `bench_vp.py inject` | The repeated-bars step on its own: the true notes with random transcription mistakes, different in every repeat |
| `bench_vp.py analyze [method]` | Why notes are wrong: on the voice, overtones, neighbours, timing; missed on clean piano too, or lost to the separation |
| `bench_hands.py --limit 0 --lieder 1000` | Share of notes on the correct staff: held-out Lieder composers and the test pieces |
| `bench_tuning.py [cents …]` | The clean benchmark pieces detuned by some cents: note F1 as they are, and through the tuning correction. `bench_tuning.py pipeline` checks the pipeline's own function on a short clip (about a minute); `bench_tuning.py dull` filters the treble away instead |
| `bench_resynth.py loop` / `sections` | The render-and-compare experiment (see [ACCURACY.md](ACCURACY.md#render-and-compare)): the transcription is rendered with the app's piano and fitted to the audio; how often dropping a weakly supported note or adding a note where the audio is unexplained is right, and whether a low match in a section points at a mistake |
| `finetune_staff_gnn.py --dry` then `--all --epochs=N` | The held-out run (accuracy per epoch on composers never trained on), then the shipped `app/models/staff_gnn.safetensors`, trained the same way on every composer (about 5 minutes on a CPU) |
