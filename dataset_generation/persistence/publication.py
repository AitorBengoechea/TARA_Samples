"""Publish accepted compact datasets and roll back ordinary publication failures."""

import os
from pathlib import Path
import shutil
import tempfile


def check_output_paths(public_root: Path, directory: Path, *destinations: Path) -> None:
    """Reject generator output paths that resolve into the public collection.

    Parameters
    ----------
    public_root : pathlib.Path
        Repository-owned public collection, independent of generator overrides.
    directory : pathlib.Path
        Proposed writable directory. It may be a parent of the public root.
    destinations : pathlib.Path
        Final output paths, including any pre-existing aliases.

    Raises
    ------
    ValueError
        If the directory or a final destination resolves within the collection.
    """
    protected = public_root.resolve()
    for path in (directory, *destinations):
        if path.resolve().is_relative_to(protected):
            raise ValueError(f"Generator output reaches the public materials collection: {path}")


def check_destination(destination: Path) -> list[Path]:
    """Return existing regular output file, rejecting links and directories."""
    if os.path.lexists(destination):
        if destination.is_symlink() or not destination.is_file():
            raise ValueError(f"Expected a regular dataset file: {destination}")
        return [destination]
    return []


def _restore_datasets(published: list[Path], backups: dict[Path, Path]) -> list[str]:
    """Restore replaced files and remove files created by the failed run.

    Parameters
    ----------
    published : list of pathlib.Path
        Destinations already replaced during this run.
    backups : dict of pathlib.Path to pathlib.Path
        Hard links to the original files that existed before this run.

    Returns
    -------
    list of str
        Ordinary restoration failures after all affected files were attempted.
    """
    failures = []
    for path in reversed(published):
        try:
            if path in backups:
                os.replace(backups[path], path)
            else:
                path.unlink(missing_ok=True)
        except OSError as error:
            failures.append(f"{path}: {error}")
    return failures


def publish_all(runs, staging, refresh_manifest):
    """Replace all validated files, preserving old files if publication fails.

    Parameters
    ----------
    runs : iterable
        (material, settings, sources, destination) tuples for the current run.
    staging : pathlib.Path
        Private staging root on the same filesystem as materials.
    refresh_manifest : callable
        Atomic catalog refresh after all replacements. Raises only before
        committing the new catalog.

    Raises
    ------
    RuntimeError
        If ordinary rollback fails. The error identifies the remaining
        recovery directory, which survives staging cleanup.
    """
    backups = {}
    published = []
    # Keep recoverable links outside the automatically removed staging directory.
    backup_root = Path(tempfile.mkdtemp(prefix=".publication-recovery-", dir=staging.parent))
    preserve_backups = False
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
    except BaseException as error:
        preserve_backups = True
        failures = _restore_datasets(published, backups)
        if failures:
            raise RuntimeError(
                f"Publication rollback failed after {error}. "
                f"Recovery directory: {backup_root}. " + "; ".join(failures)
            ) from error
        preserve_backups = False
        raise
    finally:
        if not preserve_backups:
            shutil.rmtree(backup_root, ignore_errors=True)
