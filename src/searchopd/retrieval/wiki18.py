"""O(1) random-access Wiki-18 document store backed by mmap byte offsets and os.pread."""

from __future__ import annotations

import json
import mmap
import os
import struct
from pathlib import Path

OFFSET_STRUCT = struct.Struct("<Q")


class Wiki18Corpus:
    """Read any of the 21M Wiki-18 passages in O(1) without loading the 14 GB JSONL into RAM.

    Expects a prepared directory containing `wiki-18.jsonl`, `offsets.u64le` (8-byte end
    offsets per document ID), and `manifest.json` (`{"documents": N}`).
    """

    def __init__(self, path: str | Path) -> None:
        corpus_dir = Path(path)
        self.manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
        self.count = int(self.manifest["documents"])

        data_path = corpus_dir / "wiki-18.jsonl"
        offset_path = corpus_dir / "offsets.u64le"
        if offset_path.stat().st_size != self.count * OFFSET_STRUCT.size:
            raise ValueError("Wiki-18 offset table size does not match document count.")

        self._data = data_path.open("rb")
        with offset_path.open("rb") as offset_file:
            self._offsets = mmap.mmap(offset_file.fileno(), 0, access=mmap.ACCESS_READ)

    def get(self, document_id: str) -> dict[str, str]:
        idx = int(document_id)
        if not 0 <= idx < self.count:
            raise ValueError(f"Document ID out of range: {document_id}")
        end = OFFSET_STRUCT.unpack_from(self._offsets, idx * OFFSET_STRUCT.size)[0]
        start = OFFSET_STRUCT.unpack_from(self._offsets, (idx - 1) * OFFSET_STRUCT.size)[0] if idx else 0
        row = json.loads(os.pread(self._data.fileno(), end - start, start))
        title, _, text = row["contents"].partition("\n")
        return {"id": str(document_id), "title": title.strip('"'), "text": text, "contents": row["contents"]}

    def close(self) -> None:
        self._offsets.close()
        self._data.close()

    def __enter__(self) -> Wiki18Corpus:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
