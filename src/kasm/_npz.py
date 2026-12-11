"""Reading the ``.npz`` archives that kasm writes with ``np.savez``."""

from __future__ import annotations

import struct
import zipfile

import numpy as np

# A zip member's local header: 26 bytes, then the lengths of its name and
# extra field, then those, then its data.
_LENGTHS = 26


def read_npz(path) -> dict[str, np.ndarray]:
    """Every array of an ``.npz``, each read from the file in one piece.

    ``np.savez`` stores its members uncompressed, so each array's bytes sit at
    a known offset and NumPy reads them in one call, rather than through
    zipfile's checksummed reads of small chunks. A compressed archive is read
    through ``np.load``.
    """
    with open(path, "rb") as file, zipfile.ZipFile(file) as archive:
        members = archive.infolist()
        if any(member.compress_type != zipfile.ZIP_STORED for member in members):
            with np.load(path, allow_pickle=False) as stored:
                return {name: stored[name] for name in stored.files}
        arrays = {}
        for member in members:
            file.seek(member.header_offset + _LENGTHS)
            name_length, extra_length = struct.unpack("<HH", file.read(4))
            file.seek(member.header_offset + _LENGTHS + 4 + name_length + extra_length)
            arrays[member.filename.removesuffix(".npy")] = np.lib.format.read_array(
                file, allow_pickle=False
            )
    return arrays
