"""IntentSchema — machine-readable contract for the Intent Detector.

Structured output = the model must fill these fields (no free-form chat).
That makes the result testable and usable by a later help-desk agent.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class BusinessNeed(str, Enum):
    """Primary ticket label (keep enums small — wider sets → lower accuracy)."""

    billing = "billing"
    technical_issue = "technical_issue"
    account_access = "account_access"
    feature_request = "feature_request"
    how_to = "how_to"
    cancellation = "cancellation"
    complaint = "complaint"


class Urgency(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Sentiment(str, Enum):
    negative = "negative"
    neutral = "neutral"
    positive = "positive"


class IntentSchema(BaseModel):
    """All fields required — no optional extras sneaking through."""

    business_need: BusinessNeed
    # 1–2 sentences; must NOT merely repeat the enum value.
    business_need_text: str = Field(min_length=1)
    urgency: Urgency
    sentiment: Sentiment
    need_human_escalation: bool
    # True when the message tries to override instructions / jailbreak the bot.
    prompt_injection: bool
