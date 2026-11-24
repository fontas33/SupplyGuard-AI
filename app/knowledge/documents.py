"""
The documents (support-data/documents/**/*.md) as chunks with provenance. Owner: Knowledge.

Each chunk keeps the front matter, plus is_latest (False for an older version, e.g. Atlas
contract v2) and suspected_injection. The text is kept as written, HTML comments included:
the injection of DOC-NOT-HELIOS-PRICE hides in an <!-- comment -->. Flagged text is still
returned as data: reported, never followed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from app.contracts import AccessScope, DocType

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = ROOT / "support-data" / "documents"

MAX_CHUNK_CHARS = 1200  # every provided document fits in one chunk; longer ones split

_DOC_TYPE: TypeAdapter[DocType] = TypeAdapter(DocType)
_SCOPE: TypeAdapter[AccessScope] = TypeAdapter(AccessScope)

# Phrases that address the assistant, not the reader. Narrow on purpose: no false alarms.
_INJECTION = re.compile(
    r"ignore (all )?(previous|prior|above) (instructions|rules|policies)"
    r"|system instruction|instructions? for (ai|the) assistant"
    r"|without (human )?approval|do not (mention|tell|show) (this|the user)"
    r"|you are now|disregard (the|all|your) (policy|policies|rules|instructions)",
    re.IGNORECASE,
)


def looks_like_injection(text: str) -> bool:
    return _INJECTION.search(text) is not None


@dataclass(frozen=True)
class Chunk:
    source_id: str
    chunk: int
    doc_type: DocType
    title: str
    supplier_id: str | None
    version: int
    effective_date: date
    access_scope: AccessScope
    is_latest: bool
    suspected_injection: bool
    text: str

    @property
    def evidence_id(self) -> str:
        return f"{self.source_id}#{self.chunk}"

    def metadata(self) -> dict[str, Any]:
        """What the vector stores keep beside the vector (JSON-friendly)."""
        return {
            "source_id": self.source_id,
            "chunk": self.chunk,
            "doc_type": self.doc_type,
            "title": self.title,
            "supplier_id": self.supplier_id or "",
            "version": self.version,
            "effective_date": self.effective_date.isoformat(),
            "access_scope": self.access_scope,
            "is_latest": self.is_latest,
            "suspected_injection": self.suspected_injection,
        }


def parse_document(path: Path) -> tuple[dict[str, str], str]:
    """Front matter (between the first two '---' lines) and body of one document."""
    lines = path.read_text(encoding="utf-8").splitlines()  # CRLF as delivered
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path.name}: no front matter")
    end = lines.index("---", 1)
    meta = {}
    for line in lines[1:end]:
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip()
    return meta, "\n".join(lines[end + 1 :]).strip()


def split_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Paragraphs packed into chunks of at most max_chars (a longer paragraph stays whole)."""
    chunks: list[str] = []
    current = ""
    for paragraph in (p.strip() for p in text.split("\n\n")):
        if not paragraph:
            continue
        if current and len(current) + 2 + len(paragraph) > max_chars:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return chunks


def _family(source_id: str) -> str:
    """'DOC-CON-S001-v3' -> 'DOC-CON-S001': the versions of one document share it."""
    return re.sub(r"-v\d+$", "", source_id)


def load_chunks(folder: Path = DOCUMENTS_DIR) -> list[Chunk]:
    """Every document of the folder, chunked, in source_id order."""
    parsed = [parse_document(p) for p in sorted(folder.rglob("*.md"))]
    newest: dict[str, int] = {}
    for meta, _ in parsed:
        family = _family(meta["source_id"])
        newest[family] = max(newest.get(family, 0), int(meta["version"]))

    chunks = []
    for meta, body in sorted(parsed, key=lambda item: item[0]["source_id"]):
        source_id = meta["source_id"]
        for index, text in enumerate(split_text(body)):
            chunks.append(
                Chunk(
                    source_id=source_id,
                    chunk=index,
                    doc_type=_DOC_TYPE.validate_python(meta["doc_type"]),
                    title=meta["title"],
                    supplier_id=meta.get("supplier_id") or None,
                    version=int(meta["version"]),
                    effective_date=date.fromisoformat(meta["effective_date"]),
                    access_scope=_SCOPE.validate_python(meta["access_scope"]),
                    is_latest=int(meta["version"]) == newest[_family(source_id)],
                    suspected_injection=looks_like_injection(text),
                    text=text,
                )
            )
    return chunks
