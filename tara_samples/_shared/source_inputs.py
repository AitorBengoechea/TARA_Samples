"""Acquire exact scientific input bytes without owning scientific processing.

Use only trusted source declarations. A remote source is a public HTTPS file
or an exact member of a verified public archive, not a private service or an
arbitrary request supplied by an online user. Declaration validation is offline.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import stat
import tarfile
import zipfile
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from .remote_zip import RangeUnavailable, RemoteZip


ROLES = frozenset({"leapr", "ncmat", "neutron_endf"})
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_CHUNK = 1024 * 1024
DEFAULT_MAX_BYTES = 1024 ** 3
DEFAULT_TIMEOUT = 30
ARCHIVE_FIELDS = frozenset({"archive_member", "archive_sha256"})
DISTRIBUTION_FIELDS = frozenset({"distribution_url", "distribution_member", "distribution_sha256"})
ACQUISITION_FIELDS = ARCHIVE_FIELDS | {"zip_ranges"}
REGISTRY_FIELDS = frozenset({"registry_library", "registry_version"})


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


def _archive_member(value):
    """Use an exact safe POSIX member name, never an extraction path."""
    value = _string(value, "archive member")
    # Some tar producers include a literal ./ prefix. Preserve it for lookup.
    relative = value[2:] if value.startswith("./") else value
    if (any(char in relative for char in "\\:")
            or any(part in ("", ".", "..") for part in relative.split("/"))):
        raise ValueError("Archive member must be a safe relative POSIX file name.")
    return value


def _archive_identity(member, digest):
    if (member is None) != (digest is None):
        raise ValueError("Specify archive_member and archive_sha256 together.")
    if member is not None:
        _archive_member(member)
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError("Archive SHA-256 must contain exactly 64 hexadecimal digits.")


def registry_identity(source):
    """Optional explicit release identity, independent of acquisition mode."""
    if source.registry_library is None:
        return {}
    return {key: getattr(source, key) for key in REGISTRY_FIELDS}


def _validate_registry_identity(library, version):
    if (library is None) != (version is None):
        raise ValueError("Specify both registry library and version.")
    if library is not None:
        _string(library, "registry library")
        _string(version, "registry version")


def distribution_identity(source):
    """Authoritative distribution identity, not a network acquisition locator."""
    if source.distribution_url is None:
        return {}
    return {key: getattr(source, key) for key in DISTRIBUTION_FIELDS}


def _distribution_identity(url, member, digest):
    if all(value is None for value in (url, member, digest)):
        return
    # Descriptive publisher links may have the fixed public download flag.
    # This never relaxes the HTTPS acquisition/redirect URL policy.
    _public_url(_string(url, "distribution URL").removesuffix("?download=1"))
    if member is None or digest is None:
        raise ValueError("Specify all authoritative distribution fields together.")
    _archive_identity(member, digest)


def remote_location(source):
    """Public acquisition locator shared by declared and acquired sources."""
    if source.url is None:
        return {}
    result = {"url": source.url}
    if source.archive_member is not None:
        result.update(archive_member=source.archive_member, archive_sha256=source.archive_sha256)
    if source.zip_ranges:
        result["zip_ranges"] = True
    return result


@dataclass(frozen=True)
class SourceSpec:
    """Validated input declaration; local paths are never public provenance."""
    library: str
    filename: str
    sha256: str | None = None
    url: str | None = None
    path: Path | None = None
    archive_member: str | None = None
    archive_sha256: str | None = None
    registry_library: str | None = None
    registry_version: str | None = None
    zip_ranges: bool = False
    distribution_url: str | None = None
    distribution_member: str | None = None
    distribution_sha256: str | None = None

    def __post_init__(self):
        _string(self.library, "library")
        _filename(self.filename)
        _validate_registry_identity(self.registry_library, self.registry_version)
        if self.url is None and self.path is None:
            raise ValueError("Specify a source url or path.")
        if self.url is not None and self.path is not None and self.registry_library is None:
            raise ValueError("Specify exactly one source url or path unless using a registered local copy.")
        if self.registry_library is not None and self.sha256 is None:
            raise ValueError("Registered sources require an expected SHA-256.")
        _distribution_identity(self.distribution_url, self.distribution_member, self.distribution_sha256)
        if self.distribution_sha256 is not None:
            object.__setattr__(self, "distribution_sha256", self.distribution_sha256.lower())
            if self.sha256 is None:
                raise ValueError("Authoritative distribution identity requires a verified member SHA-256.")
        if type(self.zip_ranges) is not bool or (self.zip_ranges and self.archive_member is None):
            raise ValueError("ZIP ranges require an archive member declaration.")
        _archive_identity(self.archive_member, self.archive_sha256)
        if self.archive_member is not None:
            if self.url is None:
                raise ValueError("Archive acquisition requires a remote URL; use the extracted local file offline.")
            object.__setattr__(self, "archive_sha256", self.archive_sha256.lower())
        if self.url is not None:
            _public_url(self.url)
            if self.sha256 is None:
                raise ValueError("Remote sources require an expected SHA-256.")
        if self.path is not None and (not isinstance(self.path, Path) or not self.path.is_absolute()):
            raise ValueError("Source path must be an absolute Path after configuration resolution.")
        if self.sha256 is not None:
            if not isinstance(self.sha256, str) or not _SHA256.fullmatch(self.sha256):
                raise ValueError("Source SHA-256 must contain exactly 64 hexadecimal digits.")
            object.__setattr__(self, "sha256", self.sha256.lower())


def parse_source(table, *, base_dir):
    """Resolve a TOML source table, without opening the file or URL."""
    if not isinstance(table, dict) or set(table) - ({"library", "filename", "sha256", "url", "path"} | ACQUISITION_FIELDS | DISTRIBUTION_FIELDS):
        raise ValueError("Unknown source declaration key or invalid source table.")
    if ("url" in table) == ("path" in table):
        raise ValueError("Specify exactly one source url or path.")
    member, archive_digest = table.get("archive_member"), table.get("archive_sha256")
    _archive_identity(member, archive_digest)
    url, path = None, None
    if "url" in table:
        url = _public_url(table["url"])
        default_name = (member.rsplit("/", 1)[-1] if member is not None else
                        unquote(urlsplit(url).path.rsplit("/", 1)[-1]))
    else:
        local = Path(_string(table["path"], "path")).expanduser()
        path = (Path(base_dir).absolute() / local).absolute()
        default_name = path.name
    return SourceSpec(library=table.get("library"), filename=table.get("filename", default_name),
                      sha256=table.get("sha256"), url=url, path=path,
                      archive_member=member, archive_sha256=archive_digest,
                      zip_ranges=table.get("zip_ranges", False),
                      **{key: table[key] for key in DISTRIBUTION_FIELDS if key in table})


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


def _download(url, target, timeout, max_bytes):
    with _open_remote(url, timeout) as response:
        _public_url(response.geturl())
        return _copy_stream(response, target, max_bytes)


def _extract_zip(archive, member, target, max_bytes):
    with zipfile.ZipFile(archive) as source:
        matches = [item for item in source.infolist() if item.filename == member]
        if len(matches) != 1:
            raise ValueError("Archive member must occur exactly once.")
        item, = matches
        # ZIP Unix modes can encode symlinks or special files; some producers
        # omit a file type entirely. Also reject the DOS directory attribute.
        kind = stat.S_IFMT(item.external_attr >> 16)
        if (item.orig_filename != member or item.is_dir() or item.external_attr & 0x10
                or kind not in (0, stat.S_IFREG)):
            raise ValueError("Archive member must be a regular file.")
        if item.file_size > max_bytes:
            raise ValueError("Archive member exceeds configured acquisition byte limit.")
        with source.open(item) as stream:
            return _copy_stream(stream, target, max_bytes)


def _extract_tar(archive, member, target, max_bytes):
    # Stream across the tar once, including after the matching member, to
    # reject duplicate names. Limit the declared expanded payload traversed
    # as well as the bytes actually copied. No archive paths are written.
    found = None
    traversed = 0
    with tarfile.open(archive, mode="r|*") as source:
        for item in source:
            if item.size < 0:
                raise ValueError("Invalid negative TAR member size.")
            traversed += item.size
            if traversed > 8 * max_bytes:
                raise ValueError("TAR expanded payload exceeds acquisition scan limit.")
            if item.name != member:
                continue
            if found is not None:
                raise ValueError("Archive member must occur exactly once.")
            if item.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or item.issparse():
                raise ValueError("Archive member must be a regular file.")
            if item.size > max_bytes:
                raise ValueError("Archive member exceeds configured acquisition byte limit.")
            with source.extractfile(item) as stream:
                found = _copy_stream(stream, target, max_bytes)
    if found is None:
        raise ValueError("Archive member must occur exactly once.")
    return found


def _acquire_archive(spec, target, timeout, max_bytes):
    if spec.zip_ranges:
        try:
            with RemoteZip(spec.url, opener=_open_remote, validate_url=_public_url,
                           timeout=timeout, max_bytes=max_bytes) as archive:
                return _extract_zip(archive, spec.archive_member, target, max_bytes)
        except RangeUnavailable:
            # Only an unavailable initial probe permits full archive fallback.
            # Bad metadata, member identity or changed responses fail closed.
            pass
        except (zipfile.BadZipFile, EOFError, NotImplementedError, RuntimeError) as error:
            raise ValueError("Cannot read the declared remote ZIP member.") from error
    # Keep the distribution archive separate from the caller-visible snapshot.
    # Only the selected, independently verified member survives acquisition.
    with TemporaryDirectory(prefix="archive-", dir=target.parent) as directory:
        archive = Path(directory) / "download"
        actual = _download(spec.url, archive, timeout, max_bytes)
        if actual != spec.archive_sha256:
            raise ValueError("Archive SHA-256 mismatch.")
        try:
            if zipfile.is_zipfile(archive):
                return _extract_zip(archive, spec.archive_member, target, max_bytes)
            return _extract_tar(archive, spec.archive_member, target, max_bytes)
        except (tarfile.TarError, zipfile.BadZipFile, EOFError, NotImplementedError,
                RuntimeError) as error:
            raise ValueError("Cannot read the declared ZIP or TAR archive member.") from error


@dataclass(frozen=True)
class AcquiredSource:
    path: Path
    filename: str
    library: str
    sha256: str
    url: str | None
    archive_member: str | None = None
    archive_sha256: str | None = None
    registry_library: str | None = None
    registry_version: str | None = None
    acquired_locally: bool = False
    zip_ranges: bool = False
    distribution_url: str | None = None
    distribution_member: str | None = None
    distribution_sha256: str | None = None

    def provenance(self):
        """Return the observed identity, never the temporary or local path."""
        result = {"filename": self.filename, "nuclear_data_library": self.library,
                  "sha256": self.sha256, "acquisition": "local" if self.acquired_locally or self.url is None else "remote"}
        result.update(remote_location(self))
        result.update(registry_identity(self))
        result.update(distribution_identity(self))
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
            if spec.path is not None:
                digest = _local_snapshot(spec.path, target, max_bytes)
            else:
                if spec.archive_member is not None:
                    digest = _acquire_archive(spec, target, timeout, max_bytes)
                else:
                    digest = _download(spec.url, target, timeout, max_bytes)
            if spec.sha256 is not None and digest != spec.sha256:
                raise ValueError(f"SHA-256 mismatch for {role} ({spec.filename}).")
            staged[role] = AcquiredSource(target, spec.filename, spec.library, digest, spec.url,
                                          spec.archive_member, spec.archive_sha256,
                                          spec.registry_library, spec.registry_version, spec.path is not None,
                                          zip_ranges=spec.zip_ranges,
                                          **distribution_identity(spec))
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
        archive_fields = set(record) & ARCHIVE_FIELDS
        registry_fields = set(record) & REGISTRY_FIELDS
        distribution_fields = set(record) & DISTRIBUTION_FIELDS
        range_fields = {"zip_ranges"} if "zip_ranges" in record else set()
        if distribution_fields not in (set(), DISTRIBUTION_FIELDS):
            raise ValueError("Invalid authoritative distribution fields.")
        if distribution_fields:
            _distribution_identity(record["distribution_url"], record["distribution_member"],
                                   record["distribution_sha256"])
            if (not isinstance(record["distribution_sha256"], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", record["distribution_sha256"])):
                raise ValueError("Invalid authoritative distribution SHA-256.")
        if range_fields and (record["zip_ranges"] is not True or not archive_fields):
            raise ValueError("Invalid ZIP range provenance.")
        locator = {"url"} if "url" in record else set()
        if (mode not in ("remote", "local") or archive_fields not in (set(), ARCHIVE_FIELDS)
                or registry_fields not in (set(), REGISTRY_FIELDS)
                or ((mode == "remote" or registry_fields) and not locator)
                or (mode == "local" and locator and not registry_fields)
                or (archive_fields and not locator)
                or set(record) != required | registry_fields | locator | archive_fields | range_fields | distribution_fields):
            raise ValueError("Invalid external source record fields.")
        if registry_fields:
            _validate_registry_identity(record["registry_library"], record["registry_version"])
            if record["registry_library"] is None:
                raise ValueError("Invalid registered release identity.")
        if archive_fields:
            _archive_identity(record["archive_member"], record["archive_sha256"])
            if (not isinstance(record["archive_sha256"], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", record["archive_sha256"])):
                raise ValueError("Invalid external archive SHA-256.")
        _filename(record["filename"])
        _string(record["nuclear_data_library"], "library")
        digest = record["sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid external source SHA-256.")
        if locator:
            _public_url(record["url"])
        if role != "neutron_endf":
            old = legacy["." + role]
            if (not isinstance(old, dict)
                    or any(record[key] != old.get(key) for key in ("filename", "nuclear_data_library", "sha256"))):
                raise ValueError("External source identity differs from reconstruction provenance.")
    return records
