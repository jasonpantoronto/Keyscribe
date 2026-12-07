# Changelog

All notable changes to Keyscribe are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [1.2.0] - 2026-12-06

### Added
- **Click a bar to play from there.** Bars highlight on hover, and the player follows the music bar by bar.
- **A full player bar.**
  - Timeline to drag through the song, with a bar-and-time preview.
  - Previous and next bar buttons.
  - Playback at 1×, ¾ or ½ speed, with the pitch kept.
  - Keyboard control: <kbd>←</kbd>/<kbd>→</kbd> move by a bar, <kbd>Shift</kbd> moves by 5 s, <kbd>Home</kbd> goes to the start.
- **"Notes" playback.** Plays the transcribed sheet on a sampled grand piano (Salamander, 4 velocity layers), with sustain pedal. It follows the detected tempo, so you can switch between Song, Piano and Notes at the same spot.
- **BS-RoFormer SW piano isolation** (High and Maximum).
  - This six-stem model separates the piano far more cleanly than HT-Demucs: 7.8 vs 2.2 dB piano SDR on MVSep's benchmark.
  - Its output is checked against the mixture, and Keyscribe falls back to HT-Demucs if the check fails.

### Improved
- **Left- and right-hand separation.** A graph neural network now guides which hand plays which note:
  - The network is "Cluster and Separate" (ISMIR 2024), re-implemented in NumPy and fine-tuned on Romantic piano music and Lieder.
  - It feeds a beam search that keeps each hand playable.
  - On 136 pieces by composers never seen in training, notes on the correct staff rose from 90.1% to 92.3%, about 22% fewer wrong-hand notes.
- **High setting.**
  - Three Transkun passes on shifted views now have to agree on each note.
  - Note lengths come from hFT-Transformer.
  - Three Beat This! models are averaged.
- **Maximum setting.** Five Transkun passes. Aria-AMT and hFT-Transformer can confirm notes found by all but one pass.

## 1.1.0 - 2026-12-05

### Added
- **Accuracy settings: Fast, High and Maximum.** High and Maximum run larger models and ensembles: more vocal-separation passes, several transcription passes voting on each note, and extra beat trackers.
  - The extra models download on demand, with progress, the first time you pick a setting.
  - Missing models degrade gracefully, with a note saying so.
- **Re-analyse a single song with another setting** from the Adjust panel.
- **Automatic default.** High when an NVIDIA GPU is found, Fast otherwise.

## 1.0.0 - 2026-12-05

### Added
- **First release.**
  - Accepts any audio or video file.
  - Separates the vocals (BS-RoFormer) and isolates the piano (HT-Demucs).
  - Transcribes the piano (Transkun v2).
  - Tracks beats and meter (Beat This!), follows the vocal melody (CREPE) and recognises lyrics (Whisper large-v2 with stable-ts).
  - Engraves the result with Verovio.
- **A complete sheet.** Both hands, tempo, time signature, key, chord symbols, dynamics, pedal marks, and a vocal staff with lyrics.
- **Paste your own lyrics** and have them matched to the melody.
- **Adjust panel.** Title, key, transpose, time signature, tempo, half/double time, bar-line shift, layout, detail and paper size.
- **Export.** PDF, MusicXML, MIDI (sheet and performance) and audio stems.
- **Library** of saved sheets, light and dark themes, and Song/Piano playback.
- **Windows installer.** You choose the install folder, and the AI engine downloads once, with GPU detection (CUDA 12.8 / 12.6) and a CPU fallback.

[1.2.0]: https://github.com/jasonpantoronto/Keyscribe/releases/tag/v1.2.0
