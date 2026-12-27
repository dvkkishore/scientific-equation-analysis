"""Fail closed on the small archive and input subset used by local."""

import io
import re
import stat
import zipfile
from pathlib import PurePosixPath

MAX_MEMBER = 1_000_000
MAX_ARCHIVE = 2_000_000


def safe_relative(name):
    """Reject absolute, traversal, reserved Windows and alternate-stream paths."""
    parts = name.split("/")
    if ("\\" in name or not name or any(part in ("", ".", "..") or
        re.search(r'[<>:"|?*\x00-\x1f]', part) or part.endswith((" ", ".")) or
        re.match(r"(?i)(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)", part) for part in parts)):
        raise ValueError("Unsafe member path")
    return PurePosixPath(name).as_posix()


def inspect_zip(data):
    """Validate metadata and bytes without extracting any member to disk."""
    if len(data) > MAX_ARCHIVE:
        raise ValueError("Archive exceeds compressed bound")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        if len(infos) > 30 or sum(info.file_size for info in infos) > MAX_ARCHIVE:
            raise ValueError("Archive exceeds expansion bound")
        result = {}
        names = set()
        for info in infos:
            name = safe_relative(info.filename)
            if name.casefold() in names:
                raise ValueError("Duplicate archive path")
            names.add(name.casefold())
            mode = (info.external_attr >> 16) & 0xFFFF
            if info.is_dir() or stat.S_IFMT(mode) not in (0, stat.S_IFREG) or info.flag_bits & 1:
                raise ValueError("Non-regular or encrypted archive member")
            if info.file_size > MAX_MEMBER or info.file_size > 100 * max(info.compress_size, 1):
                raise ValueError("Archive member exceeds size/ratio bounds")
            with archive.open(info) as member:
                result[name] = member.read(MAX_MEMBER + 1)
            if len(result[name]) != info.file_size:
                raise ValueError("Archive member size mismatch")
        return result
