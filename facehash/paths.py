import os
from pathlib import Path

# Model weights and the fitted basis (python -m facehash setup / basis). Relative to the current
# directory unless FACEHASH_MODELS is set.
MODELS = Path(os.environ.get("FACEHASH_MODELS", "models")).expanduser()
BASIS = MODELS / "basis.npz"
