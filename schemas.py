"""
schemas.py
The output format every system must produce (baseline AND multi-agent),
so evaluate.py can score them the same way.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

RiskType = Literal["variant", "carrier", "affected", "affected_or_carrier"]


class RelativeAssessment(BaseModel):
    name: str = Field(description="First name exactly as written in the family history")
    relationship: str = Field(description="How this person is related to the PATIENT, e.g. 'maternal aunt'")
    alive: bool
    age: Optional[int] = Field(description="Age in years if known or estimable, else null")
    adopted: bool
    at_risk: bool = Field(description="Could this person carry the family's variant?")
    risk_type: Optional[RiskType] = Field(
        description="variant = may carry a dominant variant; carrier = may be a healthy carrier; "
                    "affected = may have the condition; affected_or_carrier = either. null if not at risk")
    probability: float = Field(description="Chance (0 to 1) of the risk_type above. 0 if not at risk")
    recommend_test_now: bool = Field(description="Should this person be offered testing now?")
    reasoning: str = Field(description="One short sentence explaining the assessment")


class Letter(BaseModel):
    to: str = Field(description="First name of the relative the letter is for")
    text: str = Field(description="Plain-language letter, 80 to 200 words")


class SystemOutput(BaseModel):
    relatives: list[RelativeAssessment] = Field(
        description="Every relative of the patient mentioned in the history (NOT the patient)")
    letters: list[Letter] = Field(description="One letter for each relative recommended for testing now")