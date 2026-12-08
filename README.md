<div align="center">

<img src="docs/images/logo.png" width="96" alt="Keyscribe logo">

# Keyscribe

**Turn any song into piano sheet music, on your own PC.**

Drop in a song. Keyscribe removes the vocals, finds the piano and writes out every note for both hands, with tempo, time signature, key, chord symbols and lyrics. It is made above all for songs with a singer and a piano, and you can correct anything on the sheet afterwards, or write a sheet of your own from a blank page.

[![Download](https://img.shields.io/github/v/release/jasonpantoronto/Keyscribe?label=download&color=e8c372)](https://github.com/jasonpantoronto/Keyscribe/releases/latest)
![Windows 11](https://img.shields.io/badge/Windows-11-0078D4)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

<img src="docs/images/sheet.png" alt="Keyscribe showing the sheet music for Maple Leaf Rag, with a bar highlighted and the player at the bottom" width="900">

</div>

## Features

- **Any audio in.** MP3, WAV, FLAC, M4A, AAC, OGG, Opus, WMA, AIFF and more. Video files (MP4, MKV, MOV, WebM) work too; Keyscribe uses their soundtrack.
- **Vocals removed first.** A BS-RoFormer separation model splits the voice from the accompaniment. A second model then isolates the piano from drums, bass, guitar and the rest of the band.
- **Every note, both hands.** Transkun v2 transcribes the piano, including pedalling and dynamics. A graph neural network then decides which notes go to the left hand and which to the right.
- **A complete sheet.** You get tempo, time signature, key signature, bar lines, chord symbols, dynamics and pedal marks. Songs with a singer also get a vocal staff with the lyrics under the notes.
- **Repeats that match.** Music repeats, and Keyscribe uses that: bars that are copies of each other are written the same way, with notes put back or removed only where the audio agrees.
- **Out-of-tune pianos.** A piano that has gone flat, or a recording that was sped up or slowed down, is measured and brought to concert pitch before it is transcribed. Without that, a piano 30 cents flat loses about 4% of its notes, and one nearly a quarter tone off loses over 90% of them.
- **Write your own.** Start from a blank sheet: pick the key, time signature and tempo, then write in the editor, add or remove bars as you go, and hear it played on a sampled grand piano. This needs no recording and no AI engine.
- **Edit the sheet.** Transcription is never perfect, so every sheet is editable. Drag notes, add or delete notes and rests, and add anything a piano sheet can carry: accidentals, ties, slurs, articulations, ornaments, fingerings, dynamics and hairpins, pedal and octave lines, chord symbols, lyrics, texts, key, time and clef changes, repeats and endings. Undo and redo go back up to 100 steps.
- **Lyrics that fit.** Keyscribe detects the lyrics automatically. You can also paste your own, and Keyscribe matches every word to the melody.
- **Play from any bar.** Click a bar to start playback there. Drag the timeline to rewind or skip ahead, or play at ¾ or ½ speed. Choose what you hear:
  - **Song:** the original recording.
  - **Piano:** the isolated piano.
  - **Notes:** the transcribed notes played on a sampled grand piano, so you can check the transcription by ear.
- **Fix things in seconds.** The Adjust panel lets you change the title, key, transpose, time signature and tempo. You can also use half or double time, shift the bar lines, switch layout and detail level, and toggle chord, pedal or dynamics marks. All of these redraw the sheet instantly, without re-running the AI.
- **Export.**
  - PDF sheet music.
  - MusicXML, for MuseScore, Sibelius, Finale or Dorico.
  - MIDI: either the sheet as written, or the raw performance.
  - The separated audio stems.
- **Private and offline.** Everything runs on your computer. After the one-time engine download, Keyscribe needs no internet connection.
- **Uses your hardware.** NVIDIA GPUs are used automatically through CUDA. Without one, Keyscribe runs on the CPU.

## Download and install

1. Download **`Keyscribe-Setup-1.4.0.exe`** from the [latest release](https://github.com/jasonpantoronto/Keyscribe/releases/latest).
2. Run it and choose where to install. The AI engine is stored in the same folder, so a drive with free space (ideally an SSD) is best.
3. Start Keyscribe. On first launch it downloads its AI engine (about 7 GB) once, with a progress bar, and checks every file.

> **"Windows protected your PC"?** The installer is not code-signed yet, so SmartScreen may warn you. Click **More info → Run anyway**. The release page lists the installer's SHA-256 checksum, so you can check your download.

**Requirements**

| | |
|---|---|
| System | Windows 11, 64-bit |
| Disk | About 11 GB for the app, the AI engine and the models. Up to 14 GB with every accuracy setting downloaded. |
| GPU | Optional. An NVIDIA GPU with driver 528 or newer makes transcription much faster. Without one, Keyscribe runs on the CPU. |

## How to use it

<img src="docs/images/home.png" alt="Keyscribe start screen" width="49%"> <img src="docs/images/processing.png" alt="Keyscribe working on a song" width="49%">

1. **Choose a song.** Click **Choose a song**, press <kbd>Ctrl</kbd>+<kbd>O</kbd> or drag files anywhere onto the window. You can queue several files at once.
2. **Wait.** Progress is shown for each step: vocals, piano, notes, tempo, melody, lyrics and engraving. You can keep using the app while it works.
3. **Read, play and export.** The sheet opens when it's ready. Every sheet is kept in your library on the left.

To write a sheet of your own instead, click **Blank sheet** (<kbd>Ctrl</kbd>+<kbd>N</kbd>), choose the title, key, time signature, tempo and number of bars, and start writing: the new sheet opens in the editor.

<img src="docs/images/blank.png" alt="A sheet being written from scratch, with the Bars menu open" width="900">

<img src="docs/images/adjust.png" alt="The Adjust panel" width="49%"> <img src="docs/images/sheet-light.png" alt="Light theme" width="49%">

### Editing the sheet

<img src="docs/images/editor.png" alt="The sheet editor: a selected chord, the editing toolbar and the articulation menu" width="900">

Press **Edit** above the sheet (or <kbd>E</kbd>). The toolbar has everything for the mouse; the keys below are shortcuts.

- **Select** a note by clicking it, a bar by clicking an empty part of it, several of either with <kbd>Shift</kbd> or by dragging a box.
- **Move** notes by dragging them: up and down changes the pitch, sideways the position, and onto the other staff the hand.
- **Add notes** with the note tool (<kbd>N</kbd>): pick a length, then click on a staff. Clicking on an existing chord adds to it.
- **Add marks** from the menus: articulations and ornaments, dynamics and hairpins, lines (slurs, pedal, octave lines), text (chord symbols, lyrics, expressions), and bars (bar lines, repeats, endings, key, time and clef changes, breaks).
- **Add and remove bars** from the **Bars** menu: add bars at the end, insert a bar before the selected one, or delete the selected bars. On a sheet made from a recording the bars stay in step with the audio, so there bars can only be added after the music ends.

| Key | Action |
|---|---|
| <kbd>↑</kbd> / <kbd>↓</kbd> | Up / down a semitone (<kbd>Alt</kbd>: a step in the key, <kbd>Ctrl</kbd>: an octave) |
| <kbd>A</kbd>–<kbd>G</kbd> | Add that note after the selection (<kbd>Shift</kbd>: add it to the chord) |
| <kbd>2</kbd>–<kbd>7</kbd>, <kbd>.</kbd>, <kbd>T</kbd> | Note length from a 32nd (2) to a whole note (7), dotted, triplet |
| <kbd>0</kbd> | Rest |
| <kbd>+</kbd>, <kbd>S</kbd> | Tie, slur |
| <kbd>H</kbd>, <kbd>V</kbd> | Other hand, other voice |
| <kbd>Ctrl</kbd>+<kbd>K</kbd>, <kbd>Ctrl</kbd>+<kbd>L</kbd> | Chord symbol, lyric |
| <kbd>Ctrl</kbd>+<kbd>C</kbd> / <kbd>V</kbd> | Copy / paste notes or whole bars |
| <kbd>Ctrl</kbd>+<kbd>Z</kbd> / <kbd>Y</kbd> | Undo / redo |
| <kbd>Space</kbd> | Play from the selection |
| <kbd>Delete</kbd>, <kbd>Esc</kbd> | Delete, leave editing |

### Keyboard shortcuts

| Key | Action |
|---|---|
| <kbd>Space</kbd> | Play / pause |
| <kbd>←</kbd> / <kbd>→</kbd> | Previous / next bar |
| <kbd>Shift</kbd>+<kbd>←</kbd> / <kbd>→</kbd> | Back / forward 5 seconds |
| <kbd>Home</kbd> | Back to the start |
| <kbd>Ctrl</kbd>+<kbd>O</kbd> | Open songs |
| <kbd>Ctrl</kbd>+<kbd>P</kbd> | Save as PDF |
| <kbd>Ctrl</kbd>+<kbd>+</kbd> / <kbd>-</kbd> | Zoom |

## Accuracy settings

You can pick the setting in **Settings**, or for a single song in **Adjust → Re-analyse song**. Keyscribe picks **High** automatically when it finds an NVIDIA GPU, and **Fast** otherwise.

| Setting | What it does | Extra download |
|---|---|---|
| **Fast** | One model per step. | none |
| **High** | Runs three Transkun passes that must agree on every note, takes note lengths from hFT-Transformer (while the pedal is up) and averages three beat trackers. When the piano has to be pulled out of a band, isolates it with BS-RoFormer SW, checked against HT-Demucs. | about 0.9 GB |
| **Maximum** | Everything in High, plus: five Transkun passes, two vocal-separation models averaged, and the large Aria-AMT transcriber casting extra votes on doubtful notes. | about 1.4 GB more |

The extra models download in the background the first time you choose a setting. On a small benchmark, High and Maximum cut false notes in recordings with heavy band bleed by 40–50%. They also make note lengths much more accurate. See [docs/ACCURACY.md](docs/ACCURACY.md) for the numbers and how they were measured.

## How it works

```mermaid
flowchart LR
    A[Song] --> B[Vocal separation<br/>BS-RoFormer]
    B -->|accompaniment| C[Piano isolation<br/>BS-RoFormer SW / HT-Demucs]
    C --> D[Note transcription<br/>Transkun v2 ensemble]
    A --> E[Beats and meter<br/>Beat This!]
    B -->|vocals| F[Melody<br/>CREPE]
    B -->|vocals| G[Lyrics<br/>Whisper + stable-ts]
    D --> H[Quantize, repeated bars,<br/>key, chords, hand separation GNN]
    E --> H
    F --> H
    G --> H
    H --> I[Score you can edit → MusicXML<br/>→ Verovio SVG / PDF]
```

The app is a native window (Microsoft Edge WebView2) around a small local web UI. Heavy work runs in a separate worker process, so the interface stays responsive. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the details, and [docs/MODELS.md](docs/MODELS.md) lists every model and where it comes from.

## Privacy

Your songs never leave your computer. Keyscribe connects to the internet for one thing only: downloading PyTorch and the model files from their original publishers. Those are PyTorch, GitHub, Hugging Face, Meta, OpenAI and JKU Linz. Sheets are saved in `%LOCALAPPDATA%\Keyscribe`.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): how the app is put together.
- [Models](docs/MODELS.md): every AI model, its source, size and licence.
- [Accuracy](docs/ACCURACY.md): benchmarks and how they were measured.
- [Building](docs/BUILDING.md): building the installer from source.
- [Testing](docs/TESTING.md): the test suite and benchmarks.
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)

## License

Keyscribe's source code is released under the [MIT License](LICENSE).

Keyscribe also uses third-party software, models and sounds, which keep their own licences ([THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)):

- **Non-commercial model weights.** Some models are licensed for non-commercial use only (CC BY-NC-SA 4.0). This covers hFT-Transformer, Aria-AMT, BS-RoFormer SW and the fine-tuned hand-separation weights. Keyscribe as distributed is therefore meant for personal, non-commercial use.
- **GPL/AGPL software in the installer.** The installer bundles some packages under GPL or AGPL, such as PyMuPDF and mutagen. Their source is available from their projects.

## Acknowledgements

Keyscribe stands on the work of many researchers who published their models openly:

- BS-RoFormer and Mel-Band RoFormer by ByteDance. Implementations by lucidrains and ZFTurbo; checkpoints by the UVR community, viperx, Kimberley Jensen and jarredou.
- HT-Demucs by Meta AI.
- Transkun by Yujia Yan and Zhiyao Duan.
- hFT-Transformer by Sony.
- Aria-AMT by EleutherAI.
- Beat This! and the "Cluster and Separate" staff GNN by the Institute of Computational Perception, JKU Linz.
- Whisper by OpenAI, and stable-ts.
- CREPE.
- Verovio.
- The Salamander Grand Piano by Alexander Holm.
- The DCML Romantic Piano Corpus and the OpenScore Lieder Corpus, used for fine-tuning.
