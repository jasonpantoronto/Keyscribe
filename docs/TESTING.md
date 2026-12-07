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
sudo apt install ffmpeg fluidsynth fluid-soundfont-gm             # rendering test audio
```

## Development data

Test audio, model files and benchmark corpora are **not** in the repository. They live in a folder next to the checkout (`../`), or wherever `KEYSCRIBE_DEV_ROOT` points ([`tests/devpaths.py`](../tests/devpaths.py)):

```
testdata/gt/            ground-truth pieces: MIDI, WAV, notes with hand labels   ← tests/make_testdata.py
testdata/clips/         12-second clips for the end-to-end tests                 ← tests/make_testdata.py
testdata/bench/         the pieces under five recording conditions               ← tests/make_bench.py
testdata/hands/         OpenScore Lieder piano parts with staff labels           ← tests/make_lieder_hands.py
dl/dcml/                DCML Romantic Piano Corpus (git clone of DCMLab/romantic_piano_corpus)
dl/svsep_src/           CPJKU/piano_svsep (pretrained staff GNN checkpoint)
dl/voice/               two LibriSpeech utterances (speech for vocal-removal tests)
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
| `test_engrave_fuzz.py` | Random performances in every meter go through quantization, hand assignment and MusicXML. The MusicXML is checked: durations add up per voice, ties, and that Verovio renders it. | nothing |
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
| `tests/ui/harness.py` (demo library) | `ui_player.py` (click-to-play, timeline, bar keys, Notes source, speed); `ui_flow.py` (open a song, processing, sheet, adjust, export, delete, theme) |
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
| `bench_hands.py --limit 0 --lieder 1000` | Share of notes on the correct staff: held-out Lieder composers and the test pieces |
| `finetune_staff_gnn.py` | Re-creates `app/models/staff_gnn.safetensors` from the pretrained piano_svsep checkpoint (about 5 minutes on a CPU) |
