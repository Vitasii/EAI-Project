"""SO-101 benchmarks. No hardware is commanded by this package."""
import os
import sys
from pathlib import Path

_dll_handles = []
if sys.platform == "win32":
    for _bin in [Path(sys.prefix)/"Library/bin", Path(sys.base_prefix)/"Library/bin"]:
        if _bin.exists():
            _dll_handles.append(os.add_dll_directory(str(_bin)))
