"""Pydantic v2 output schemas for the Legal App Pack ("The Crypt Keeper").

Gate 2 requirement: clauses task only.
Remaining tasks (missing_clauses, ask) are added in Phase 3.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class RiskLevel(StrEnum):
    """Legal risk level for a clause.

    UI display: low → "Safe 🕯️", medium → "Haunted 👻", high → "Deadly 💀".
    API/JSON always uses these string values.
    """

    low = "low"
    medium = "medium"
    high = "high"


class Clause(BaseModel):
    """A single legal clause extracted from a contract.

    Attributes:
        clause_type: Category of the clause (e.g. 'liability', 'termination').
        text: Verbatim or summarised text of the clause.
        source_page: Page number where the clause was found.
        risk_level: Risk assessment for this clause.
        explanation: Brief explanation of why this risk level was assigned.
    """

    clause_type: str = Field(description="Type/category of the clause")
    text: str = Field(description="Clause text from the document")
    source_page: int = Field(ge=1, description="Page where the clause appears")
    risk_level: RiskLevel = Field(description="Risk level: low, medium, or high")
    explanation: str = Field(description="Why this risk level was assigned")


class ClauseList(BaseModel):
    """Container for all clauses extracted from a contract.

    Attributes:
        clauses: List of extracted Clause objects.
    """

    clauses: list[Clause] = Field(default_factory=list, description="Extracted clauses")


def check_clause_list(model: ClauseList) -> None:
    """python_check: verify every clause has non-empty text and explanation.

    Args:
        model: Validated ClauseList instance.

    Raises:
        ValueError: If any clause has empty text or explanation.
    """
    for i, clause in enumerate(model.clauses):
        if not clause.text.strip():
            raise ValueError(f"Clause {i} has empty text.")
        if not clause.explanation.strip():
            raise ValueError(f"Clause {i} has empty explanation.")
