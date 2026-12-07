from typing import Optional, Literal
from pydantic import BaseModel, Field


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(
        ge=1,
        le=5
    )

    wants_refund: bool