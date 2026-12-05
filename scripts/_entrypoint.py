"""Preserve direct script execution and imports for the relocated modules."""

from importlib import import_module
from pathlib import Path
import sys


def forward(caller, target, *, entry=None):
    """Run a legacy command or expose the original module name as an alias."""
    if caller == "__mp_main__":
        return
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    module = import_module(target)
    if caller == "__main__":
        if entry is not None:
            getattr(module, entry)()
    else:
        sys.modules[caller] = module
