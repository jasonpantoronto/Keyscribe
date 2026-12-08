# Accuracy

These benchmarks were used to choose Keyscribe's models and settings. The scripts are in `tests/`, and [TESTING.md](TESTING.md) explains how to re-run them.

The note benchmark is small and partly synthetic, so treat the numbers as a comparison between settings, not as a promise for every song. Real recordings, especially dense band mixes, score lower.

## Piano notes

**Test set.** Seven piano pieces, about 4¾ minutes and 2,800 notes in total, in 2/4, 3/4, 4/4 and 6/8:

- excerpts by Joplin, Clara Schumann and Chopin;
- two pieces written for the tests.

Each piece is rendered under five conditions. The ground truth is always the piano notes alone.

| Condition | What it simulates |
|---|---|
| clean | A good piano recording (FluidR3 grand) |
| other piano | A different, thinner piano sound (TimGM6mb) |
| room | Reverb, band-limiting, hiss and a 96 kbps MP3 round trip, like a phone or room recording |
| bleed | Strings, bass and drums left over after imperfect separation |
| heavy | Louder bleed plus room processing, like a live band recording with poor separation |

**Metric.** Note F1 from `mir_eval`:

- **Notes**: onset within 50 ms and the correct pitch. Where a score doubles a pitch at the same moment (two voices in unison), the key counts once, as it is played. (Until 1.4 the second copy counted as a missed note, which put every note score in this document 0.4 to 0.8 points too low.)
- **+ lengths**: in addition, the note ends within 20% of its length (at least 50 ms).

| Setting | clean | other piano | room | bleed | heavy |
|---|---|---|---|---|---|
| **Notes (F1 %)** | | | | | |
| Fast (one Transkun pass) | 99.7 | 99.4 | 99.8 | 98.2 | 94.0 |
| High | 99.6 | 99.8 | 99.7 | 98.8 | 96.2 |
| Maximum (without Aria-AMT) | 99.5 | 99.8 | 99.7 | 98.8 | 96.6 |
| **Notes + lengths (F1 %)** | | | | | |
| Fast | 62.8 | 61.1 | 48.0 | 57.2 | 42.9 |
| High | 83.3 | 89.8 | 73.3 | 78.9 | 65.5 |
| Maximum (without Aria-AMT) | 83.3 | 89.9 | 73.3 | 79.0 | 65.9 |

**What this shows**

- **Transkun is very reliable on clean piano.** The ensembles mostly help where the piano is polluted by other instruments. With heavy bleed, precision rises from 88.9% (Fast) to 93.2% (High) and 94.1% (Maximum), so 40–50% fewer false notes reach the sheet.
- **Note lengths improve the most.** High takes note ends from hFT-Transformer, which raises the "+ lengths" score by about 20 points in every condition. Correct note lengths matter on a sheet: they decide between a quarter note and an eighth note plus a rest.
- **Voting rules.** For each setting, several rules were compared:
  - High requires all three Transkun passes to agree. That rule was chosen over "2 of 3" and "any of 3" because it holds up best when other instruments bleed in.
  - Maximum requires all five passes to agree. A note found by four of them is kept when both hFT-Transformer and Aria-AMT confirm it.
- **Aria-AMT has not been benchmarked.** Its checkpoint could not be downloaded in the development environment ([MODELS.md](MODELS.md#implementation-notes)), so the Maximum row leaves it out.

**Models considered and not used**

- **Transkun_Aug**, a variant of Transkun trained with augmentation, scored lower on this benchmark.
- **Newer transcription models from 2025–2026** that report higher scores had no released weights at the time.

## Voice and piano

Keyscribe is made above all for songs with one singer and a piano, so 1.3 added a benchmark for exactly that (`tests/make_vpbench.py`, `tests/bench_vp.py`).

**Test set.** Eight songs of about a minute each, 3,300 piano notes in total:

- the openings of songs by Franz Schubert, Louise Reichardt and Emilie Mayer, from the OpenScore Lieder Corpus;
- three accompaniments written for the test (Alberti bass, broken chords, a pop ballad).

The piano parts are played with sustain pedal and a little human timing on two sampled pianos (Salamander Grand and FluidR3). The voice sings the song's melody: real speech from LibriSpeech, turned into singing with the WORLD vocoder, because the separation model ignores a synthetic voice (an additive "ah" voice was left in the piano track almost untouched). Each song is mixed two ways:

| Mix | What it simulates |
|---|---|
| plain | The voice 2 dB over the piano, light room reverb |
| released song | The voice 6 dB over the piano with a long reverb of its own, bus compression, a 128 kbit/s MP3 |

**Notes.** Note F1 as above, mean over the eight songs (six released-song mixes, two plain):

| Method | Notes (F1 %) | + lengths (F1 %) |
|---|---|---|
| The piano alone, without the voice (upper bound) | 99.6 | 40.2 |
| Fast: the separated accompaniment | 99.4 | 39.1 |
| High | 99.4 | 38.4 |
| High as in 1.2 (note ends from hFT-Transformer, even under the pedal) | 99.4 | 20.7 |
| The original mix, voice and all | 90.1 | 35.3 |
| Fast + "Recover muffled notes" | 99.3 | 39.1 |

**What this shows**

- **The vocal separation costs very little here.** Even in the released-song mixes, transcribing the separated accompaniment comes within 0.2 points of transcribing the piano alone. Transcribing the mix instead adds hundreds of false notes: the singer's notes and their overtones.
- **Note lengths under the pedal.** hFT-Transformer was trained to end a note where the pedal lifts. With pedalled accompaniments that made High's note lengths far worse than Fast's. Since 1.3 the note ends come from Transkun while the pedal is down, which brings correct lengths from 20.7% back to 38.4%. Lengths remain the weakest part of every transcription (the piano alone reaches only 40%), because a pianist's key releases under the pedal do not leave much trace in the sound.
- **"Recover muffled notes" found nothing to recover.** The option compares the separated piano with a transcription of the original mix and puts back notes the separation lost, using the sung pitch to tell the singer from the piano. On this benchmark the separated track never lost a note the mix transcription had, so every note it added was wrong; it is tuned so cautiously that it now adds almost none (F1 99.3 against 99.4). It stays an experimental option, off by default, for real recordings where the separation muffles the piano more than in these mixes.

## Repeated bars

Music repeats, and a transcriber makes slightly different mistakes in each repeat. Keyscribe groups bars that are near copies of each other and makes them agree, but only where the audio supports it: a note is put back only where the spectrum shows that key being struck, and a stray note is removed only where it does not.

**The audio test** (`ml/evidence.py`). For a candidate note it compares the spectrum just after and just before the moment, at the note's first six overtones: they must appear at that moment and stand out from the spectrum a quarter tone either side. How well this tells real notes from wrong ones (AUC, 1.0 = perfect, 0.5 = chance) on the separated accompaniment:

| Real notes against… | AUC |
|---|---|
| a neighbouring key at the same moment | 0.93 |
| the octave below a played note | 0.89 |
| the same key at another beat | 0.90 |
| the octave above a played note | 0.50 |

A frame-by-frame onset measure we tried first could not tell a note from its neighbour at all (AUC 0.4). The octave above a played note cannot be told apart from the spectrum: every overtone it has, the lower note has too. So a note that only some repeats have is put back only when few bars lack it, and never when the bars that lack it all play another note there instead (that is a real variation, such as a different bass note).

**Results**, on the true beat grid, so that the sheet is compared bar for bar:

| Transcription | Notes at the right place (F1 %) | Truly identical bars written identically | Bars exactly right |
|---|---|---|---|
| Fast | 99.4 | 89 % | 91 % |
| Fast + repeated bars | **99.6** | **96 %** | **94 %** |
| True notes with random mistakes in every repeat | 93.0 | 3 % | 17 % |
| …+ repeated bars | **96.8** | **64 %** | **62 %** |

The second pair is the case users describe: the true notes with a missed note, an extra note a step away, or an onset an eighth early or late, different in every repeat (5%, 3% and 3% of notes). Making the repeats agree removes more than half of those mistakes. On the real transcriptions there were fewer mistakes to fix, and the step changed little else; in the Alberti-bass song every repeated bar came out identical (69% before).

## Tuning

The transcription models were trained on well-tuned concert grands. A home piano that has drifted flat, a recording that was sped up or slowed down, or a song tuned to another reference pitch falls between the keys they know.

**Test** (`tests/bench_tuning.py`). The seven clean piano pieces, resampled so that every pitch moves by some cents (100 cents = a semitone), transcribed by Transkun as they are and again through Keyscribe's tuning correction (`ml/tuning.py`, since 1.4): the tuning is measured from the spectral peaks, and a recording more than 12 cents off is resampled to concert pitch for the transcribers.

| Piano is off by | Notes found, as it is | Note F1, as it is | Note F1, corrected | Tuning measured |
|---|---|---|---|---|
| 0 cents | 99.5 % | 99.7 | (left alone) | +0.4 |
| 15 cents sharp | 99.9 % | 99.9 | 99.7 | +15.6 |
| 20 cents flat | 99.6 % | 99.5 | 99.7 | −19.6 |
| 30 cents flat | 95.5 % | 97.5 | **99.7** | −29.6 |
| 30 cents sharp | 98.4 % | 99.2 | **99.7** | +30.6 |
| 45 cents flat | 8.3 % | 14.5 | **99.7** | −44.5 |
| 45 cents sharp | 4.0 % | 7.4 | **99.7** | +45.5 |
| 50 cents (a quarter tone) | 1.5 % | 2.8 | see below | ±50 |

**What this shows**

- **A piano 30 cents flat loses 4.5% of its notes; from 45 cents on, the transcriber finds almost nothing.** Flat is worse than sharp. Up to about 15 cents nothing is lost, which is why small deviations (under 12 cents) are left alone.
- **Bringing the recording to concert pitch first repairs it completely**: every corrected row is back at the tuned piano's 99.7. (Differences of 0.2 between rows are a handful of notes.) The measurement was within 1 cent of the true value on every piece, also with room sound and band bleed.
- **Exactly a quarter tone off is ambiguous.** Such a recording is as close to the key above as to the key below, so the sheet can come out a semitone higher or lower than you expect. Transpose (Adjust panel) moves it.
- The singer's melody already followed the recording's own tuning before 1.4 (`ml/melody.py`), and the audio check for repeated bars now does too.

**Dull recordings are not a problem.** The same pieces with the treble filtered away (`bench_tuning.py dull`) transcribe as well as the originals, so no "brightening" step was added:

| Recording | Note F1 |
|---|---|
| as rendered | 99.7 |
| nothing above 3 kHz | 99.7 |
| nothing above 1.5 kHz | 99.7 |
| nothing above 800 Hz | 99.5 |
| telephone band (300 to 3400 Hz) | 99.9 |

## Render and compare

**The idea** (a user's suggestion, tested for 1.4): play the finished transcription on a synthesizer, compare the result with the piano in the recording, and wherever a section matches poorly, change its notes until it matches.

**It is not in Keyscribe, because it did not make transcriptions better and often made them worse.** The experiment is `tests/bench_resynth.py`. The transcription is rendered with Keyscribe's sampled piano and fitted to the audio as closely as a fixed set of notes allows: every note gets its own loudness, and one equalisation curve for the whole piece absorbs the difference between the two pianos. The benchmark pianos are other pianos than the synthesizer's, except in four of the voice + piano songs, which were rendered with the very same samples: the best case any synthesizer could reach.

*Does a poorly matching section contain a mistake?* The recording is cut into 2-second sections; AUC 1.0 would mean the worst-matching sections are exactly the ones with mistakes, 0.5 is chance.

| Recording | Match of the transcription | AUC, the transcriber's own mistakes | AUC, with 5% mistakes added |
|---|---|---|---|
| clean piano | 54 % | 0.62 | 0.62 |
| another piano | 57 % | 0.49 | 0.66 |
| room recording | 42 % | 0.52 | 0.45 |
| band bleed (heavy) | 37 % | 0.34 | 0.20 |
| voice + piano, the synthesizer's own piano | 75 % | 0.74 | 0.69 |
| voice + piano, another piano | 48 % | 0.73 | 0.65 |

*Are the loop's two moves right?* On the Fast transcription: dropping the notes the fit gives almost no loudness, and adding notes where the audio is left unexplained (every key, at every moment a note starts).

| Recording | False notes | Dropping: AUC | F1 before → after | Missed notes within reach | Wrong notes added to get half of them back |
|---|---|---|---|---|---|
| clean piano | 6 | 0.54 | 99.77 → 99.78 | 7 | 19,786 |
| another piano | 25 | 0.93 | 99.46 → 99.64 | 5 | 4,618 |
| room recording | 10 | 0.47 | 99.69 → 99.39 | 7 | 19,648 |
| band bleed (heavy) | 343 | 0.52 | 94.00 → 93.81 | 10 | 34,664 |
| voice + piano, the synthesizer's own piano | 4 | 0.04 | 99.41 → 99.28 | 14 | 316 |
| voice + piano, another piano | 6 | 0.36 | 99.29 → 99.29 | 2 | 2 |

**Why it fails**

- **The match measures the piano and the room, not the notes.** A correct transcription matches the audio by 37 to 57% on another piano, and by only 75% when the synthesizer is the recorded piano itself (pedal resonance, the room, the vocal removal). One wrong or missing note moves that figure by a fraction of a percent. No threshold on "percentage matching" separates good sections from bad ones.
- **The transcriber's mistakes are the ones the spectrum cannot settle.** What a modern transcriber gets wrong is an octave or an overtone of a note that really was played, or a soft note under a loud one. Rendered and compared, those look as good as the right notes: among the notes of a transcription, the fit could not tell the false ones from the true ones (AUC around 0.5 or below in five of six cases; the exception is the thin-sounding piano, whose false notes are faint ghosts). Dropping the weakly supported notes changed the score by between −0.3 and +0.2 points.
- **Given the freedom to add notes, the loop explains the piano with them.** This is the overfitting the idea invites. The audio always contains something the synthesizer did not produce, and some note always explains a little of it: to win back half of the few missed notes, the loop would add hundreds to tens of thousands of wrong ones.
- **A better synthesizer would not change this.** The rows with the synthesizer's own piano are the limit of what a better synthesizer could reach, and the moves fail there too.

**What does carry information** is agreement between independent passes of the transcriber. In the same test, "how many of six passes found this note" separated true from false notes with an AUC of 0.95 to 1.00, against 0.73 to 0.94 for the fitted loudness. That is what the High and Maximum settings vote on. The audio itself is only asked narrow questions it can answer, such as "is this key struck here, as in the other repeats of this bar?" ([Repeated bars](#repeated-bars)).

## Piano isolation

Keyscribe needs the piano on its own before transcribing it. BS-RoFormer SW, used at High and Maximum, separates the piano far better than HT-Demucs, used at Fast: about 7.8 dB vs 2.2 dB piano SDR on the MVSep multi-song benchmark.

Because the SW model is new to Keyscribe, every run checks its output, and Keyscribe falls back to HT-Demucs when the check fails. The six stems must add back up to the input (at least 6 dB reconstruction SNR). When the SW model finds a substantial piano, it must resemble the Demucs piano (correlation at least 0.25).

## Left and right hand

**Test sets.** The share of notes put on the correct staff, measured on:

- **Held-out Lieder:** 136 song accompaniments by 12 composers from the OpenScore Lieder Corpus. None of these composers was used in fine-tuning. The composers are Brahms, Burleigh, Chaminade, Coleridge-Taylor, Fauré, Holmès, Jaëll, Joplin, Mahler, R. Schumann, White and Wolf.
- **Own pieces:** Keyscribe's seven test pieces.

| Method | Held-out Lieder | Own pieces |
|---|---|---|
| Split at middle C | 84.45 % | 73.78 % |
| Keyscribe 1.0–1.1 (beam search over hand span, register and voice-leading) | 90.07 % | 94.73 % |
| Staff GNN, published weights | 91.03 % | 93.77 % |
| Staff GNN, fine-tuned | 92.25 % | 93.77 % |
| Keyscribe 1.2: beam search guided by the fine-tuned GNN | 92.30 % | 94.81 % |
| **Keyscribe 1.3: the same, the GNN trained on every Lieder composer** | (in training) | **95.45 %** |

**What this shows**

- **About 22% fewer notes on the wrong staff.** The 1.2 method cuts wrong-staff notes on unseen composers by about 22% compared with 1.0–1.1, and stays at least as good on the test pieces.
- **The two methods catch different mistakes.**
  - The graph neural network ("Cluster and Separate", ISMIR 2024) sees the musical context: which notes form a melody, and which form an accompaniment pattern.
  - The beam search guarantees that each hand stays playable.

**Trained on every composer since 1.3.** The held-out run chooses the recipe: five epochs scored best on composers never trained on (92.30% Lieder, 94.20% own pieces for the GNN alone). The shipped network is then trained the same way on every composer of the Lieder corpus, since song accompaniments are what Keyscribe is for (`finetune_staff_gnn.py --all`). The held-out Lieder can no longer measure it; on the test pieces, which are in no training set, wrong-staff notes fell by another 12%.

**Where the remaining errors are.** They sit almost entirely in the middle of the keyboard, where either hand could play:

| Register | Notes on the wrong staff |
|---|---|
| below C3 | 0.2 % |
| C3–B3 | 13.0 % |
| C4–B4 | 9.6 % |
| C5 and above | 2.6 % |
