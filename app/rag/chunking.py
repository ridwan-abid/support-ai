import re
import uuid
from dataclasses import dataclass
from pathlib import Path

NAMESPACE_RAG = uuid.UUID("12345678-1234-5678-1234-567812345678")


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    document: str
    section: str
    text: str


def make_deterministic_id(document: str, section: str, index: int) -> str:
    raw_key = f"{document}::{section}::{index}"
    return str(uuid.uuid5(NAMESPACE_RAG, raw_key))


def chunk_markdown_by_section(file_path: Path) -> list[PolicyChunk]:
    content = file_path.read_text(encoding="utf-8").strip()
    document_name = file_path.name

    parts = re.split(r"(?m)^##\s+", content)
    chunks: list[PolicyChunk] = []

    for idx, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        lines = part.splitlines()
        if idx == 0 and part.startswith("# "):
            section_title = lines[0].lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()
            if not body:
                continue

        else:
            section_title = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
        if not body:
            continue

        full_text = f"{section_title}\n{body}"
        chunks.append(
            PolicyChunk(
                chunk_id=make_deterministic_id(document_name, section_title, idx),
                document=document_name,
                section=section_title,
                text=full_text,
            )
        )
    return chunks


def load_all_policy_chunks(docs_dir: Path = Path("data/docs")) -> list[PolicyChunk]:
    all_chunks: list[PolicyChunk] = []
    for md_file in sorted(docs_dir.glob("*.md")):
        all_chunks.extend(chunk_markdown_by_section(md_file))
    return all_chunks
