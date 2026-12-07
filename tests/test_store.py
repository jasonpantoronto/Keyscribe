"""The shared JSON files: concurrent read-modify-write from several processes loses nothing.

    python tests/test_store.py
"""
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from keyscribe import store  # noqa: E402


def worker(path, key, n):
    for _ in range(n):
        store.update_json(path, lambda d: d.__setitem__(key, d.get(key, 0) + 1))


def main():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'project.json'
        store.write_json(p, {'title': 'x'})
        procs = [mp.Process(target=worker, args=(str(p), f'k{i}', 60)) for i in range(4)]
        for pr in procs:
            pr.start()
        # a reader at the same time must always see a whole file
        for _ in range(300):
            data = store.read_json(p)
            assert isinstance(data, dict) and data.get('title') == 'x', data
        for pr in procs:
            pr.join()
        data = store.read_json(p)
        assert all(data[f'k{i}'] == 60 for i in range(4)), data
        assert not list(Path(d).glob('*.tmp')), list(Path(d).iterdir())
        # a missing file (deleted project) is not brought back
        gone = Path(d) / 'gone' / 'project.json'
        assert store.update_json(gone, lambda x: x.update(a=1)) is None
        assert not gone.parent.exists()
        # a damaged file is not replaced by a partial one
        bad = Path(d) / 'bad.json'
        bad.write_text('{"title": ', encoding='utf-8')
        try:
            store.update_json(bad, lambda x: x.update(a=1))
            raise AssertionError('damaged file was overwritten')
        except store.StoreError:
            pass
        assert bad.read_text(encoding='utf-8') == '{"title": '
        assert store.read_json(bad, 'default') == 'default'
    print('test_store: ALL PASS')


if __name__ == '__main__':
    main()
