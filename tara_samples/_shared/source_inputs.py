"""Acquire exact scientific input bytes without owning scientific processing.

Use only trusted source declarations. A remote source is a public HTTPS file,
not an archive, a private service or an arbitrary request supplied by a user of
an online service. No network access occurs during declaration validation.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener


ROLES = frozenset({"leapr", "ncmat", "neutron_endf"})
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_CHUNK = 1024 * 1024
DEFAULT_MAX_BYTES = 1024 ** 3
DEFAULT_TIMEOUT = 30


def _string(value, field):
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValueError(f"Invalid source {field}: expected nonempty text without control characters.")
    return value


def _public_url(value):
    value = _string(value, "URL")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid public HTTPS source URL.") from None
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.fragment or parsed.query
            or "\\" in value or any(char.isspace() for char in value)
            or port not in (None, 443)):
        raise ValueError("Source URL must be public HTTPS without credentials, query, fragment or nonstandard port.")
    return value


def _filename(value):
    value = _string(value, "filename")
    if value in (".", "..") or any(char in value for char in '/\\:'):
        raise ValueError("Source filename must be a single safe filename.")
    return value


@dataclass(frozen=True)
class SourceSpec:
    """Validated input declaration; local paths are never public provenance."""
    library: str
    filename: str
    sha256: str | None = None
    url: str | None = None
    path: Path | None = None

    def __post_init__(self):
        _string(self.library, "library")
        _filename(self.filename)
        if (self.url is None) == (self.path is None):
            raise ValueError("Specify exactly one source url or path.")
        if self.url is not None:
            _public_url(self.url)
            if self.sha256 is None:
                raise ValueError("Remote sources require an expected SHA-256.")
        elif not isinstance(self.path, Path) or not self.path.is_absolute():
            raise ValueError("Source path must be an absolute Path after configuration resolution.")
        if self.sha256 is not None:
            if not isinstance(self.sha256, str) or not _SHA256.fullmatch(self.sha256):
                raise ValueError("Source SHA-256 must contain exactly 64 hexadecimal digits.")
            object.__setattr__(self, "sha256", self.sha256.lower())


def parse_source(table, *, base_dir):
    """Resolve a TOML source table, without opening the file or URL."""
    if not isinstance(table, dict) or set(table) - {"library", "filename", "sha256", "url", "path"}:
        raise ValueError("Unknown source declaration key or invalid source table.")
    if ("url" in table) == ("path" in table):
        raise ValueError("Specify exactly one source url or path.")
    url, path = None, None
    if "url" in table:
        url = _public_url(table["url"])
        default_name = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    else:
        local = Path(_string(table["path"], "path")).expanduser()
        path = (Path(base_dir).absolute() / local).absolute()
        default_name = path.name
    return SourceSpec(library=table.get("library"), filename=table.get("filename", default_name),
                      sha256=table.get("sha256"), url=url, path=path)


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_remote(url, timeout):
    return build_opener(_HTTPSRedirect()).open(url, timeout=timeout)


def _copy_stream(source, target, max_bytes):
    digest = hashlib.sha256()
    count = 0
    with target.open("xb") as output:
        while chunk := source.read(_CHUNK):
            count += len(chunk)
            if count > max_bytes:
                raise ValueError("Scientific input exceeds configured acquisition byte limit.")
            digest.update(chunk)
            output.write(chunk)
    if not count:
        raise ValueError("Scientific input is empty.")
    return digest.hexdigest()


def _local_snapshot(path, target, max_bytes):
    # Never open devices, directories, symlinks or named pipes as input files.
    if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Expected a regular local scientific input file (not a symbolic link).")
    import os
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Expected a regular local scientific input file.")
        digest = _copy_stream(source, target, max_bytes)
        after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("Local scientific input changed during acquisition.")
    return digest


@dataclass(frozen=True)
class AcquiredSource:
    path: Path
    filename: str
    library: str
    sha256: str
    url: str | None

    def provenance(self):
        """Return the observed identity, never the temporary or local path."""
        result = {"filename": self.filename, "nuclear_data_library": self.library,
                  "sha256": self.sha256, "acquisition": "remote" if self.url else "local"}
        if self.url is not None:
            result["url"] = self.url
        return result


@contextmanager
def acquire_sources(sources, *, parent=None, timeout=DEFAULT_TIMEOUT, max_bytes=DEFAULT_MAX_BYTES):
    """Stage a set of verified source snapshots for the caller's context lifetime.

    This is synchronous standard-library I/O. The parent must already exist if
    supplied. Every role has its own directory; no existing input is overwritten.
    A failure before yielding removes all staged files. Local originals are never
    modified. A forced process/OS termination may leave temporary files behind.
    """
    if (not isinstance(sources, dict) or not sources or set(sources) - ROLES
            or not all(isinstance(spec, SourceSpec) for spec in sources.values())):
        raise ValueError("Expected a nonempty mapping of supported scientific source roles.")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer.")
    if (type(timeout) not in (int, float) or not 0 < timeout < float("inf")):
        raise ValueError("timeout must be finite and positive.")
    # Snapshot declaration mapping before performing any I/O.
    sources = dict(sources)
    with TemporaryDirectory(prefix="tara-inputs-", dir=parent) as directory:
        staged = {}
        for role, spec in sources.items():
            role_dir = Path(directory) / role
            role_dir.mkdir()
            target = role_dir / spec.filename
            if spec.url is not None:
                with _open_remote(spec.url, timeout) as response:
                    _public_url(response.geturl())
                    digest = _copy_stream(response, target, max_bytes)
            else:
                digest = _local_snapshot(spec.path, target, max_bytes)
            if spec.sha256 is not None and digest != spec.sha256:
                raise ValueError(f"SHA-256 mismatch for {role} ({spec.filename}).")
            staged[role] = AcquiredSource(target, spec.filename, spec.library, digest, spec.url)
        yield staged


EXTERNAL_SOURCES_VERSION = 1


def validate_external_sources(metadata):
    """Read and validate the optional schema-6 external source extension.

    Legacy datasets have no extension. This check is strictly offline and
    does not establish that a declared source is scientifically compatible.
    The old reconstruction sources remain authoritative for their roles.
    """
    if "external_sources" not in metadata:
        return None
    extension = metadata["external_sources"]
    if (not isinstance(extension, dict) or set(extension) != {"version", "sources"}
            or type(extension["version"]) is not int
            or extension["version"] != EXTERNAL_SOURCES_VERSION):
        raise ValueError("Invalid external source provenance version.")
    records = extension["sources"]
    legacy = metadata.get("sources")
    if (not isinstance(legacy, dict) or not isinstance(records, dict)
            or not set(legacy) <= {".leapr", ".ncmat"} or not legacy
            or set(records) != {key[1:] for key in legacy} | {"neutron_endf"}):
        raise ValueError("External source roles differ from the reconstruction sources.")
    for role, record in records.items():
        if not isinstance(record, dict):
            raise ValueError("Invalid external source record.")
        required = {"filename", "nuclear_data_library", "sha256", "acquisition"}
        mode = record.get("acquisition")
        if mode not in ("remote", "local") or set(record) != required | ({"url"} if mode == "remote" else set()):
            raise ValueError("Invalid external source record fields.")
        _filename(record["filename"])
        _string(record["nuclear_data_library"], "library")
        digest = record["sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid external source SHA-256.")
        if mode == "remote":
            _public_url(record["url"])
        if role != "neutron_endf":
            old = legacy["." + role]
            if (not isinstance(old, dict)
                    or any(record[key] != old.get(key) for key in ("filename", "nuclear_data_library", "sha256"))):
                raise ValueError("External source identity differs from reconstruction provenance.")
    return records
