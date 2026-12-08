"""Shared by the benchmarks."""


def one_key_once(notes: list[dict], tol: float = 0.03) -> list[dict]:
    """Ground truth as a piano can play it: when a score doubles a pitch at the same moment (two
    voices in unison, both hands on one key), the key is struck once. Without this, the second
    copy can never be matched and counts as a missed note."""
    out: list[dict] = []
    for n in sorted(notes, key=lambda n: (n['pitch'], n['start'])):
        if out and out[-1]['pitch'] == n['pitch'] and n['start'] - out[-1]['start'] < tol:
            out[-1]['end'] = max(out[-1]['end'], n['end'])
            out[-1]['velocity'] = max(out[-1].get('velocity', 0), n.get('velocity', 0))
            continue
        out.append(dict(n))
    out.sort(key=lambda n: (n['start'], n['pitch']))
    return out
