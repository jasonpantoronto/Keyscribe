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

- **Notes**: onset within 50 ms and the correct pitch.
- **+ lengths**: in addition, the note ends within 20% of its length (at least 50 ms).

| Setting | clean | other piano | room | bleed | heavy |
|---|---|---|---|---|---|
| **Notes (F1 %)** | | | | | |
| Fast (one Transkun pass) | 99.2 | 98.9 | 99.3 | 97.8 | 93.6 |
| High | 99.2 | 99.3 | 99.3 | 98.3 | 95.8 |
| Maximum (without Aria-AMT) | 99.1 | 99.4 | 99.3 | 98.4 | 96.1 |
| **Notes + lengths (F1 %)** | | | | | |
| Fast | 62.6 | 61.0 | 47.8 | 57.1 | 42.8 |
| High | 83.1 | 89.5 | 73.0 | 78.6 | 65.2 |
| Maximum (without Aria-AMT) | 83.0 | 89.6 | 73.0 | 78.6 | 65.7 |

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
| **Keyscribe 1.2: beam search guided by the fine-tuned GNN** | **92.30 %** | **94.81 %** |

**What this shows**

- **About 22% fewer notes on the wrong staff.** The 1.2 method cuts wrong-staff notes on unseen composers by about 22% compared with 1.0–1.1, and stays at least as good on the test pieces.
- **The two methods catch different mistakes.**
  - The graph neural network ("Cluster and Separate", ISMIR 2024) sees the musical context: which notes form a melody, and which form an accompaniment pattern.
  - The beam search guarantees that each hand stays playable.

**Where the remaining errors are.** They sit almost entirely in the middle of the keyboard, where either hand could play:

| Register | Notes on the wrong staff |
|---|---|
| below C3 | 0.2 % |
| C3–B3 | 13.0 % |
| C4–B4 | 9.6 % |
| C5 and above | 2.6 % |
