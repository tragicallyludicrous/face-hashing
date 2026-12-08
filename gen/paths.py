"""Locations shared by the gen/ scripts.

The scripts live in the repo; their bulky inputs and outputs do not. Run every script with the
current directory set to a data directory (default layout: ~/code/face-hash-gen) that holds
.venv/, models/, work/ and the Arc2Face/ and nullface/ checkouts; see gen/README.md.
"""

import os
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[1] / "local"  # face-hashing/local: persona.py, photos in local/in


def load_fal_key():
    """Make FAL_KEY available to fal_client: the FAL_KEY variable if set, else the file named by
    FAL_KEY_FILE (default ~/code/retouch-harness/.venv/FAL-key, where the Mac Studio keeps it)."""
    if os.environ.get("FAL_KEY"):
        return
    path = Path(os.environ.get("FAL_KEY_FILE", Path.home() / "code/retouch-harness/.venv/FAL-key")).expanduser()
    if not path.exists():
        raise SystemExit(f"no fal key: set FAL_KEY, or FAL_KEY_FILE to a file holding it (tried {path})")
    os.environ["FAL_KEY"] = path.read_text().strip().strip('"')
