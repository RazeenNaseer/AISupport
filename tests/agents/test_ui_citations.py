"""Citation grouping for the compact Streamlit source panel."""

from ai_support.ui.citations import group_citations


def test_citations_are_grouped_by_knowledge_base_with_unique_passages() -> None:
    citations = [
        {
            "document_id": "student-it-001",
            "department": "IT",
            "source": "synthetic://student/it",
            "chunk_id": "chunk-1",
            "citation": "synthetic://student/it#chunk-1",
            "excerpt": "Contact IT in room 3.55.",
        },
        {
            "document_id": "student-it-001",
            "department": "IT",
            "source": "synthetic://student/it",
            "chunk_id": "chunk-2",
            "citation": "synthetic://student/it#chunk-2",
            "excerpt": "Support is available Monday to Friday.",
        },
        {
            "document_id": "student-it-001",
            "department": "IT",
            "source": "synthetic://student/it",
            "chunk_id": "chunk-2",
            "citation": "synthetic://student/it#chunk-2",
            "excerpt": "Support is available Monday to Friday.",
        },
    ]

    groups = group_citations(citations)

    assert len(groups) == 1
    assert groups[0].department == "IT"
    assert groups[0].document_id == "student-it-001"
    assert groups[0].chunk_ids == ("chunk-1", "chunk-2")
    assert groups[0].excerpts == (
        "Contact IT in room 3.55.",
        "Support is available Monday to Friday.",
    )


def test_old_citation_payloads_still_expose_the_chunk_reference() -> None:
    groups = group_citations(
        [
            {
                "document_id": "student-registry-001",
                "source": "synthetic://student/registry",
                "citation": "synthetic://student/registry#legacy-chunk",
            }
        ]
    )

    assert groups[0].department == "Support"
    assert groups[0].chunk_ids == ("legacy-chunk",)
