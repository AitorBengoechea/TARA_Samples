"""Publish accepted compact datasets and roll back ordinary publication failures."""

import os
from pathlib import Path


def check_destination(destination: Path) -> list[Path]:
    """Return existing regular output file, rejecting links and directories."""
    if os.path.lexists(destination):
        if destination.is_symlink() or not destination.is_file():
            raise ValueError(f"Expected a regular dataset file: {destination}")
        return [destination]
    return []


def publish_all(runs, staging, refresh_manifest):
    """Replace all validated files, preserving old files if publication fails.

    Parameters
    ----------
    runs : iterable
        (material, settings, sources, destination) tuples for the current run.
    staging : pathlib.Path
        Private staging root on the same filesystem as materials.
    refresh_manifest : callable
        Atomic catalog refresh after all replacements.
    """
    backups = {}
    published = []
    backup_root = staging / ".previous"
    backup_root.mkdir()
    try:
        for material, _, _, destination in runs:
            for path in check_destination(destination):
                backup = backup_root / f"{material}.h5"
                os.link(path, backup)
                backups[path] = backup
        for material, _, _, destination in runs:
            os.replace(staging / f"{material}.h5", destination)
            published.append(destination)
        refresh_manifest()
    except BaseException:
        for path in reversed(published):
            if path in backups:
                os.replace(backups[path], path)
            else:
                path.unlink()
        raise
