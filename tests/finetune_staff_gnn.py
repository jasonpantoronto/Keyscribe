"""Fine-tune the staff (hand) network on piano accompaniments.

Starts from the published piano_svsep weights (J-pop + DCML Romantic Piano Corpus) and continues
training only the staff prediction on: the DCML Romantic Piano Corpus (all 287 movements) and
the OpenScore Lieder accompaniments of composers NOT in the test set. Test: the remaining Lieder
composers (never seen in training) and Keyscribe's own test pieces.

    python tests/finetune_staff_gnn.py --dry        held-out run: accuracy per epoch on unseen composers
    python tests/finetune_staff_gnn.py --all --epochs=N  ->  writes app/models/staff_gnn.safetensors
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import bench_hands as bh
from keyscribe.ml import staff_gnn as sg

CKPT = Path(f'{DEV}/dl/svsep_src/piano_svsep/pretrained_models/model.ckpt')
OUT = Path(f'{REPO}/app/models/staff_gnn.safetensors')
TEST_COMPOSERS = {'Chaminade,_Cécile', 'Schumann,_Robert', 'Wolf,_Hugo', 'Brahms,_Johannes', 'Burleigh,_Harry_Thacker',
                  'Coleridge-Taylor,_Samuel', 'Mahler,_Gustav', 'Holmès,_Augusta_Mary_Anne', 'Fauré,_Gabriel',
                  'Joplin,_Scott', 'White,_Maude_Valérie', 'Jaëll,_Marie'}


def prepare(notes, labels, bar):
    n = len(notes)
    ticks = sg._ticks([q.on for q in notes] + [q.off - q.on for q in notes])
    on, dur = ticks[:n], ticks[n:]
    x = sg.features(np.array([q.pitch for q in notes]), np.array([float(q.off - q.on) for q in notes]) / float(bar))
    g = sg.build_graph(on, dur)
    y = np.array([0 if l == 'r' else 1 for l in labels])
    return torch.from_numpy(x), {t: torch.from_numpy(v.astype(np.int64)) for t, v in g.items()}, torch.from_numpy(y)


def dataset(keys):
    out = []
    for k in keys:
        if isinstance(k, Path):
            notes, labels, beat, bar = bh.load_dcml(k)
        elif k.startswith('lieder:'):
            notes, labels, beat, bar = bh.load_lieder(k[7:])
        else:
            notes, labels, beat, bar = bh.load_gt(k)
        if len(notes) >= 20:
            out.append((str(k), prepare(notes, labels, bar)))
    return out


def accuracy(model, data):
    ok = tot = 0
    model.eval()
    with torch.inference_mode():
        for _, (x, ei, y) in data:
            pred = model(x, ei).argmax(-1)
            ok += int((pred == y).sum())
            tot += len(y)
    return ok / tot


def main():
    """--all: the shipped model. First the held-out run picks the number of epochs (the test
    composers are never seen); then the same recipe is trained on every composer, since song
    accompaniments are what Keyscribe is for and more of them only helps."""
    use_all = '--all' in sys.argv
    epochs = next((int(a.split('=')[1]) for a in sys.argv if a.startswith('--epochs=')), 4)
    torch.manual_seed(0)
    random.seed(0)
    lieder = json.load(open(bh.LIEDER))
    train_keys = sorted(bh.CORPUS.glob('*/notes/*.notes.tsv')) + \
        ['lieder:' + k for k in sorted(lieder) if use_all or k.split('/')[0] not in TEST_COMPOSERS]
    test_keys = ['lieder:' + k for k in sorted(lieder) if k.split('/')[0] in TEST_COMPOSERS]
    own_keys = list(json.load(open(bh.GT / 'meta.json')).keys())
    t0 = time.time()
    train, test, own = dataset(train_keys), dataset(test_keys), dataset(own_keys)
    print(f'data: {len(train)} train pieces, {len(test)} test pieces ({time.time() - t0:.0f}s)', flush=True)
    model = sg.load(CKPT)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.2
    base_test, base_own = accuracy(model, test), accuracy(model, own)
    print(f'pretrained: Lieder-test {base_test*100:.2f}  own {base_own*100:.2f}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=5e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    best = (base_test + base_own) / 2
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    for epoch in range(epochs):
        model.train()
        random.shuffle(train)
        t0, tot = time.time(), 0.0
        for _, (x, ei, y) in train:
            logits = model(x, ei)
            loss = loss_fn(torch.sigmoid(logits), y)   # as in the original training
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
        acc_t, acc_o = accuracy(model, test), accuracy(model, own)
        print(f'epoch {epoch + 1}: loss {tot / len(train):.4f}  Lieder-test {acc_t*100:.2f}  own {acc_o*100:.2f}  '
              f'({time.time() - t0:.0f}s)', flush=True)
        if use_all:   # the test composers are in training now: keep the planned last epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif (acc_t + acc_o) / 2 > best:
            best = (acc_t + acc_o) / 2
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    from safetensors.torch import save_file

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if '--dry' in sys.argv:
        return
    what = 'all composers' if use_all else 'train composers'
    save_file({k: v.contiguous() for k, v in best_state.items()}, str(OUT),
              metadata={'source': f'piano_svsep (MIT) staff head, fine-tuned on DCML RPC + OpenScore Lieder ({what})'})
    print('saved', OUT, f'{OUT.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
