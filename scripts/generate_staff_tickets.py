"""Generate the expanded synthetic staff ticket dataset.

The default generator in ``ai_support.router.synthetic`` gives each staff department
four phrasings. Questions worded like the staff knowledge base (for example "How are
grades corrected after the deadline?") were routed with confidence below the 0.55
handoff threshold. This script adds knowledge-base-aligned phrasings while keeping the
original four per department, the original ticket schema, the 8% initial misassignment
rate and the fixed seed from ``configs/router/staff.toml``.

Usage (from the repository root):

    uv run python scripts/generate_staff_tickets.py
    uv run python scripts/generate_staff_tickets.py --rows 600 --output data/router/staff/tickets.csv
"""

# ruff: noqa: E501 - Ticket phrasings stay readable as complete source sentences.

import argparse
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ai_support.router.schema import DEPARTMENTS, TicketRecord, write_ticket_csv
from ai_support.router.synthetic import infer_intent

SEED = 4686065  # Same seed as configs/router/staff.toml

STAFF_TOPICS: dict[str, tuple[tuple[str, str], ...]] = {
    "Registry": (
        ("Grade submission", "I cannot submit final grades for my assigned class"),
        ("Class list", "The current student class list is missing enrolled students"),
        ("Timetable change", "I need a teaching timetable room change reviewed"),
        ("Student record", "An authorised student record needs a registry correction"),
        ("Grade correction", "How are grades corrected after the deadline"),
        ("Late grade change", "I need to correct a final grade after the submission deadline"),
        ("Grade change form", "Where do I get the authorised change form for a grade correction"),
        (
            "Grade submission workspace",
            "How do I use the grade submission workspace for final grades",
        ),
    ),
    "Finance": (
        ("Expense claim", "My approved staff expense claim has not been reimbursed"),
        ("Supplier invoice", "I need help processing a supplier invoice for payment"),
        ("Budget code", "Please confirm the finance budget code for this purchase"),
        ("Purchase approval", "A department purchase request needs finance review"),
        ("Expense claim requirements", "What is required for a staff expense claim"),
        ("Reimbursement timeline", "How long does Finance take to review a complete expense claim"),
        ("Claim documents", "Which cost centre receipt and approval do I need for reimbursement"),
        (
            "Expense approval",
            "My expense claim needs line manager authorization before Finance review",
        ),
    ),
    "IT": (
        ("Software install", "I need approved teaching software installed on my staff laptop"),
        ("Account locked", "My staff account is locked and I cannot sign in"),
        ("Network problem", "The office network connection drops during online meetings"),
        ("Device support", "My university laptop docking station is not detected"),
        ("Software not in catalogue", "How can staff request software not in the catalogue"),
        ("Software catalogue", "Where is the managed software catalogue for staff installations"),
        ("Licence review", "I need an IT security and licence review for a new application"),
        (
            "New application request",
            "I want to install an application that is absent from the software catalogue",
        ),
    ),
    "Facilities": (
        ("Office maintenance", "The air conditioning in the staff office needs maintenance"),
        ("Access card", "My staff card does not open the assigned teaching room"),
        ("Room setup", "I need the event room furniture setup changed"),
        ("Cleaning request", "A shared staff area requires an additional cleaning visit"),
        ("Teaching room maintenance", "What details belong in a teaching room maintenance request"),
        ("Room fault report", "The projector in my teaching room is faulty and needs repair"),
        ("Safety hazard", "How do I report an urgent safety hazard in a teaching room"),
        (
            "Room repair details",
            "Which building room number and fault category should a repair request include",
        ),
    ),
    "HR": (
        ("Leave balance", "My annual leave balance appears incorrect in the staff system"),
        ("Contract query", "I need clarification about a term in my employment contract"),
        ("Benefits question", "Please explain eligibility for the listed staff benefit"),
        ("Training record", "My completed mandatory training is missing from my HR record"),
        ("Leave discrepancy", "What should staff provide for an incorrect leave balance"),
        (
            "Leave records",
            "How do I compare my leave balance with approved requests in the HR portal",
        ),
        ("Leave correction", "My approved leave request is not reflected in my HR leave balance"),
        (
            "Leave request dates",
            "Which request dates should I send to HR about a leave discrepancy",
        ),
    ),
}


def generate_staff_tickets(rows: int, seed: int = SEED) -> list[TicketRecord]:
    """Generate reproducible staff tickets spanning 2025, balanced across departments."""

    departments = DEPARTMENTS["staff"]
    if rows < len(departments) * 10:
        raise ValueError("rows must provide at least 10 tickets per department")
    rng = random.Random(seed)
    start = datetime(2025, 1, 1, tzinfo=UTC)
    records: list[TicketRecord] = []
    for index in range(rows):
        resolving = departments[index % len(departments)]
        subject, description = rng.choice(STAFF_TOPICS[resolving])
        detailed_description = f"{description}. Reference {rng.randint(1000, 9999)}."
        assigned = resolving
        if rng.random() < 0.08:
            assigned = rng.choice([item for item in departments if item != resolving])
        created = start + timedelta(days=rng.randrange(365), seconds=rng.randrange(24 * 60 * 60))
        records.append(
            TicketRecord(
                ticket_id=f"STF-{index + 1:06d}",
                audience="staff",
                created_date=created,
                ticket_subject=subject,
                ticket_description=detailed_description,
                department=assigned,
                intent=infer_intent(f"{subject} {detailed_description}"),
                final_resolving_department=resolving,
                status=rng.choice(("resolved", "closed")),
            )
        )
    return sorted(records, key=lambda record: (record.created_date, record.ticket_id))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=Path("data/router/staff/tickets.csv"))
    args = parser.parse_args()
    records = generate_staff_tickets(args.rows, args.seed)
    write_ticket_csv(args.output, records)
    print(f"generated {len(records)} staff tickets at {args.output}")


if __name__ == "__main__":
    main()
