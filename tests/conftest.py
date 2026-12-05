"""Make each example's script importable by name (``from bracket import build_study``).

Examples live in ``examples/<name>/<name>.py``; putting each folder on the
path lets tests reuse the examples' study and part definitions.
"""

import sys
from pathlib import Path

for _folder in sorted((Path(__file__).resolve().parents[1] / "examples").iterdir()):
    if (_folder / f"{_folder.name}.py").exists():
        sys.path.insert(0, str(_folder))
