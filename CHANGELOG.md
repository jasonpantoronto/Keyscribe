# Changelog

All notable changes to Keyscribe are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [1.4.0] - 2026-12-08

### Added
- **Write a sheet from scratch.** **Blank sheet** (<kbd>Ctrl</kbd>+<kbd>N</kbd>) starts an empty sheet: choose the title, composer, key, time signature, tempo, number of bars, a pickup and whether there is a voice staff. It opens in the editor, ready to write.
  - It needs no recording and no AI engine, so it also works while the engine is still installing.
  - The Notes player plays it at its tempo, and it exports to PDF, MusicXML and MIDI like any other sheet.
  - Empty bars are drawn wide enough to click notes into, and a click lands on the beat under the pointer.
- **Add, insert and delete bars** (editor, **Bars** menu). Everything after the change moves along. On a sheet made from a recording the bars stay in step with the audio, so there bars can only be added after the music ends.
- **Out-of-tune pianos and off-speed recordings.** Keyscribe now measures how far a recording is from concert pitch and, when it is more than 12 cents off, brings it to concert pitch for the transcription. On our benchmark a piano 30 cents flat lost 4.5% of its notes and one 45 cents off lost over 90%; corrected, both transcribe as well as a tuned piano (99.7%). The Adjust panel says when a recording was corrected.

### Improved
- **The piano that plays your sheet** now follows the sampled instrument's own definition:
  - Soft and loud notes are about 35 dB apart, as on a real piano (13 dB before, which made everything sound mezzo-forte).
  - Loudness rises smoothly with velocity instead of in steps.
  - The top octave and a half rings on after the key is released (those strings have no dampers), and bass strings are damped more slowly than treble ones.
  - The level is set from the sheet's typical passages, so it hardly changes when a single loud chord is added or removed.
- **Typing notes** (<kbd>A</kbd>–<kbd>G</kbd>) continues after the selected note instead of on top of it.

### Tested and not added
- **Render and compare.** We tested refining the transcription by playing it on the synthesizer, comparing that with the recording and changing the notes of poorly matching sections. It did not help, even when the synthesizer was the very piano in the recording. The match reflects the piano and the room far more than the notes; dropping poorly matching notes changed the score by between −0.3 and +0.2 points depending on the recording; and adding notes where the audio was unexplained added hundreds to thousands of wrong notes for every right one. The experiment and its numbers are in [ACCURACY.md](docs/ACCURACY.md#render-and-compare).

### Fixed
- **Benchmarks.** Where a score doubles a pitch at the same moment, the second copy counted as a missed note. Counting the key once raises every note score in [ACCURACY.md](docs/ACCURACY.md) by 0.4 to 0.8 points (Fast on clean piano: 99.7%, not 99.2%).

## [1.3.0] - 2026-12-07

### Added
- **Edit the sheet.** Press **Edit** (or <kbd>E</kbd>) above the sheet and correct anything the transcription got wrong, with the mouse or the keyboard:
  - **Notes and rests.** Drag notes up, down or sideways (across to the other staff to change hands). Click to add notes in a chosen length, add to a chord, enter rests, dots and triplets, and type pitches with <kbd>A</kbd>–<kbd>G</kbd>.
  - **Everything else on a piano sheet.** Accidentals, ties, slurs, articulations (staccato, accent, tenuto, marcato, fermata), ornaments, grace notes, arpeggios, fingerings, dynamics, crescendo and diminuendo hairpins, pedal marks, octave lines, chord symbols, lyrics, tempo and expression texts, rehearsal marks, key, time and clef changes, repeat bar lines, first and second endings, and line or page breaks.
  - **Whole bars.** Select bars, copy and paste them over other bars, clear them.
  - **Two voices per staff**, a second voice for inner lines.
  - **Undo and redo** (<kbd>Ctrl</kbd>+<kbd>Z</kbd> / <kbd>Ctrl</kbd>+<kbd>Y</kbd>), and **Revert to the transcription** in the Adjust panel.
  - The Notes player, the PDF, MusicXML and MIDI exports all follow your edits. Settings that only change the look (key, transpose, time signature, tempo, layout) keep them; settings that rebuild the rhythm from the recording ask first.
- **Even out repeated bars** (Adjust panel, on by default). Songs repeat; a transcriber hears every repeat separately and makes different small mistakes each time. Keyscribe now finds bars that are copies of each other and makes them agree: a note most of the repeats have is put back where the audio shows that key being struck, a stray note only one repeat has is dropped where the audio does not, timing slips move onto the beat, and every repeat gets the same split between the hands. A variation that comes back in several bars is left alone. On the voice + piano benchmark, truly identical bars came out identical 96% of the time (89% before); with the scattered mistakes users describe, bars exactly right rose from 17% to 61%.
- **Recover muffled notes** (Adjust panel, experimental, for songs with a singer and a piano). Compares the separated piano with a transcription of the original recording, using the sung melody to tell the singer from the piano, and puts back piano notes the vocal removal muffled. Off by default, because on our test songs the separation lost no notes for it to recover: see [ACCURACY.md](docs/ACCURACY.md#voice-and-piano).
- **A voice + piano benchmark** of Lieder and pop accompaniments with a sung voice, in plain mixes and mixes like released songs ([ACCURACY.md](docs/ACCURACY.md#voice-and-piano)).

### Improved
- **Tuned for a singer with a piano.**
  - The six-stem piano isolation only runs when the piano has to be pulled out of a band. With a singer and a piano, the accompaniment already is the piano.
  - The hand-separation network is now trained on every composer of the OpenScore Lieder corpus: on the test pieces, 95.5% of notes land on the right staff (94.8% before).
- **Note lengths under the sustain pedal (High and Maximum).** hFT-Transformer ends a note where the pedal is released, not where the key is let go, so pedalled accompaniments came out with notes far too long. Note ends now come from Transkun while the pedal is down: on the voice + piano benchmark, correct note lengths rose from 14% to 56%.

### Fixed
- Changes made in the app while a song was being analysed could be lost, and a moment of disk contention could reset a sheet's settings. The app and the analysis now share their files safely, and a sheet deleted while it was being analysed no longer comes back empty.
- Re-analysing a song while it was playing could fail on Windows, because the player kept the audio file open.
- **Open** after an export only opens the exported file or folder, never a program.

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

[1.4.0]: https://github.com/jasonpantoronto/Keyscribe/releases/tag/v1.4.0
[1.3.0]: https://github.com/jasonpantoronto/Keyscribe/releases/tag/v1.3.0
[1.2.0]: https://github.com/jasonpantoronto/Keyscribe/releases/tag/v1.2.0
