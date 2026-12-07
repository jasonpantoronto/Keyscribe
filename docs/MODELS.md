# Models

Keyscribe ships no large model files. On first launch it downloads PyTorch 2.8 and the models below straight from their publishers, and checks each file against the SHA-256 hash or size listed in [`app/keyscribe/engine.py`](../app/keyscribe/engine.py). Models are stored in the `models` folder inside the install folder.

## Always used

| Task | Model | Size | Source | Licence |
|---|---|---|---|---|
| Vocal separation | BS-RoFormer, viperx checkpoint `ep_317_sdr_12.9755` | 639 MB | [UVR model repository](https://github.com/TRvlvr/model_repo/releases/tag/all_public_uvr_models) | Code MIT |
| Piano isolation | HT-Demucs 6-stem (`5c90dfd2`) | 55 MB | [Meta AI](https://github.com/facebookresearch/demucs) | MIT |
| Piano transcription | Transkun v2 | in the installer | [Yan & Duan, ISMIR 2024](https://github.com/Yujia-Yan/Transkun) | MIT |
| Beats and downbeats | Beat This! `final0` | 85 MB | [JKU Linz](https://github.com/CPJKU/beat_this) | Code MIT, weights CC BY 4.0 |
| Vocal melody | CREPE (full) | in the installer | [torchcrepe](https://github.com/maxrmorrison/torchcrepe) | MIT |
| Lyrics | Whisper large-v2, with stable-ts alignment | 3.1 GB | [OpenAI](https://github.com/openai/whisper) | MIT |
| Hand separation | "Cluster and Separate" staff GNN, fine-tuned by Keyscribe | 11 MB, in this repository | [CPJKU/piano_svsep](https://github.com/CPJKU/piano_svsep) | Code MIT; fine-tuned weights CC BY-NC-SA 4.0 |

## High accuracy (about 0.9 GB more)

| Task | Model | Size | Source | Licence |
|---|---|---|---|---|
| Piano isolation | BS-RoFormer SW, six stems (`BS-Rofo-SW-Fixed`) | 699 MB | [Hugging Face](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed), with a mirror | None stated; listed elsewhere as CC BY-NC-SA 4.0 |
| Note lengths | hFT-Transformer (MAESTRO v3) | 21 MB | [Sony](https://github.com/sony/hFT-Transformer) | Code MIT, checkpoint CC BY-NC-SA 4.0 |
| Beats | Beat This! `final1`, `final2` | 2 × 85 MB | JKU Linz | CC BY 4.0 |

## Maximum accuracy (about 1.4 GB more)

| Task | Model | Size | Source | Licence |
|---|---|---|---|---|
| Vocal separation (2nd model) | Mel-Band RoFormer, Kim vocal checkpoint | 913 MB | [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) | MIT |
| Piano transcription (extra votes) | Aria-AMT `piano-medium-double-1.0` | 447 MB | [EleutherAI aria-midi](https://huggingface.co/datasets/loubb/aria-midi) | Code Apache-2.0, checkpoint CC BY-NC-SA 4.0 |

## Built-in sounds

The **Notes** player uses a reduced Salamander Grand Piano by Alexander Holm (CC BY 3.0): 30 notes × 4 velocity layers, as Ogg Vorbis, 19 MB, in `app/assets/piano`. [`build/tools/make_piano_samples.py`](../build/tools/make_piano_samples.py) rebuilds the set from the sfzinstruments FLAC edition.

## Implementation notes

- **RoFormer models.** BS-RoFormer, Mel-Band RoFormer, hFT-Transformer, Aria-AMT and the staff GNN have small inference-only implementations in `app/keyscribe/ml/`. Training code and its dependencies are not shipped.
- **Staff GNN.**
  - The staff GNN is re-implemented twice: once in PyTorch, for fine-tuning, and once in NumPy, for the app. The two agree to within 1e-5.
  - The original checkpoint was fine-tuned with [`tests/finetune_staff_gnn.py`](../tests/finetune_staff_gnn.py). The training data were the DCML Romantic Piano Corpus (CC BY-NC-SA 4.0) and the OpenScore Lieder Corpus (CC0). The number of epochs is chosen on a held-out run that leaves 12 Lieder composers out; the shipped weights (since 1.3) are then trained on every composer.
  - Held-out composers were kept apart for evaluation. See [ACCURACY.md](ACCURACY.md).
- **Checkpoints not run during development.** The BS-RoFormer SW and Aria-AMT checkpoints could not be downloaded in the development environment.
  - Their loaders were checked against the published model configurations and parameter counts, and run with random weights.
  - In the app, both models are guarded at run time:
    - BS-RoFormer SW stems must add back up to the input. If they don't, Keyscribe falls back to HT-Demucs.
    - Aria-AMT can only add votes to notes that Transkun's passes already found, and Keyscribe leaves it out of the vote entirely when it disagrees strongly with Transkun.
  - A broken download therefore can't make a sheet worse.
- **Missing models.** If an optional model is missing or fails to load, the run continues without it, and the app shows a note saying so.
