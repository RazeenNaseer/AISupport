"""Compact presentation model for retrieved knowledge citations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CitationGroup:
    department: str
    document_id: str
    source: str
    chunk_ids: tuple[str, ...]
    excerpts: tuple[str, ...]


def group_citations(citations: list[dict]) -> list[CitationGroup]:
    """Group passage-level citations into unique knowledge-base documents."""

    grouped: dict[tuple[str, str, str], dict[str, list[str]]] = {}
    for citation in citations:
        department = str(citation.get("department") or "Support")
        document_id = str(citation["document_id"])
        source = str(citation["source"])
        key = (department, document_id, source)
        values = grouped.setdefault(key, {"chunk_ids": [], "excerpts": []})
        chunk_id = str(
            citation.get("chunk_id") or str(citation.get("citation", "")).rsplit("#", 1)[-1]
        )
        excerpt = " ".join(str(citation.get("excerpt") or "").split())
        if chunk_id and chunk_id not in values["chunk_ids"]:
            values["chunk_ids"].append(chunk_id)
        if excerpt and excerpt not in values["excerpts"]:
            values["excerpts"].append(excerpt)

    return [
        CitationGroup(
            department=department,
            document_id=document_id,
            source=source,
            chunk_ids=tuple(values["chunk_ids"]),
            excerpts=tuple(values["excerpts"]),
        )
        for (department, document_id, source), values in grouped.items()
    ]
