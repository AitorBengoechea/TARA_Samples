"""Identify native engines at execution boundaries, not from input formats.

This module is inert at import: parsing a source or reading a dataset does
not require either native engine. Only observed executable/module identities
are recorded; a managed build receipt may supply additional attribution.
"""

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]


def njoy_identity(executable):
    """Fingerprint an already resolved executable, without publishing paths.

    A managed receipt is evidence for its own binary only. An external NJOY
    installation (including a hosted image without a build receipt) has a
    verifiable binary identity but no inferred release or source revision.
    """
    path = Path(executable).resolve(strict=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"njoy_sha256": digest}
    managed = ROOT / ".tara-local"
    if path != (managed / "njoy-build/njoy").resolve():
        return result
    try:
        receipt = json.loads((managed / "installed.json").read_text(encoding="utf-8"))
        release = receipt["njoy_release"]
        commit = receipt["njoy_commit"]
        if (receipt["njoy_sha256"] == digest
                and isinstance(release, str) and release.strip()
                and isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)):
            result.update(njoy_release=release, njoy_commit=commit)
    except (OSError, ValueError, TypeError, KeyError):
        # A missing, old, or malformed receipt cannot identify a build.
        pass
    return result


def ncrystal_identity():
    """Read the version of the imported module that performs native work."""
    import NCrystal

    version = NCrystal.__version__
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Cannot identify the executing NCrystal version.")
    return {"ncrystal_version": version}
