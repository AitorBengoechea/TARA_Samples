"""Bounded, seekable HTTPS ZIP reader; only the selected member is consumed.

The caller verifies the exact member SHA-256 independently. A ranged transfer
cannot establish the digest of the complete distribution archive.
"""
import io
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request


class RangeUnavailable(Exception):
    """The initial probe cannot establish usable byte-range access."""


class RemoteZip(io.BufferedIOBase):
    """Single-block cached range reader for the standard-library ZIP parser."""
    def __init__(self, url, *, opener, validate_url, timeout, max_bytes):
        super().__init__()
        self.url = url
        self.opener = opener
        self.validate_url = validate_url
        self.timeout = timeout
        self.limit = max_bytes
        self.transferred = 0
        self.position = 0
        self.block_start = -1
        self.block = b""
        self.size = None
        self.final_url = None
        self.etag = None
        self.block_size = min(65536, max_bytes)
        self._fetch(0, 0, probe=True)

    def _fetch(self, first, last, *, probe=False):
        count = last - first + 1
        if self.transferred + count > self.limit:
            raise ValueError("ZIP range transfer exceeds configured acquisition byte limit.")
        headers = {"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Range"] = self.etag
        try:
            response = self.opener(Request(self.url, headers=headers), self.timeout)
        except (HTTPError, URLError) as error:
            if isinstance(error, HTTPError):
                error.close()
            if probe:
                raise RangeUnavailable("ZIP range probe failed.") from error
            raise
        with response:
            final = self.validate_url(response.geturl())
            if response.status != 206:
                if probe:
                    raise RangeUnavailable("Server does not support ZIP ranges.")
                raise ValueError("Server stopped honoring ZIP range requests.")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            encoding = response.headers.get("Content-Encoding", "identity").lower()
            if not match or encoding != "identity":
                raise ValueError("Invalid ZIP range response.")
            start, end, size = map(int, match.groups())
            if (start, end) != (first, last) or size <= last or size > self.limit:
                raise ValueError("Invalid ZIP range or archive exceeds configured acquisition byte limit.")
            etag = response.headers.get("ETag")
            if probe:
                self.size = size
                self.final_url = final
                self.etag = etag if etag and not etag.startswith("W/") else None
            elif size != self.size or final != self.final_url or (self.etag and etag != self.etag):
                raise ValueError("Remote ZIP identity changed during range retrieval.")
            body = response.read(count + 1)
            if len(body) != count:
                raise ValueError("ZIP range response length mismatch.")
            self.transferred += count
            return body

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.size
        elif whence != io.SEEK_SET:
            raise ValueError("Invalid seek origin.")
        if offset < 0:
            raise OSError("Negative seek position.")
        self.position = offset
        return offset

    def read(self, size=-1):
        available = max(0, self.size - self.position)
        count = available if size is None or size < 0 else min(size, available)
        output = bytearray()
        while count:
            start = self.position // self.block_size * self.block_size
            if start != self.block_start:
                self.block = self._fetch(start, min(start + self.block_size, self.size) - 1)
                self.block_start = start
            offset = self.position - start
            take = min(count, len(self.block) - offset)
            output.extend(self.block[offset:offset + take])
            self.position += take
            count -= take
        return bytes(output)
