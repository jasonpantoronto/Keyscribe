"""Where the development data lives.

Test audio, model files, benchmark corpora and caches are not part of the repository. By default
they are expected next to the checkout (e.g. ../testdata, ../models); set KEYSCRIBE_DEV_ROOT to
use another folder. See docs/TESTING.md for what goes where.
"""
import os
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEV = Path(os.environ.get("KEYSCRIBE_DEV_ROOT", REPO.parent))
TMP = Path(os.environ.get("KEYSCRIBE_TMP", tempfile.gettempdir()))  # scratch files and UI test hand-off
