
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Customer's question"
    )


class SourceResponse(BaseModel):

    source: str
    page: int
    category: str | None = None


class ChatResponse(BaseModel):

    question: str
    answer: str
    answerable: bool
    sources: list[SourceResponse]

    retrieved_count: int
    reranked_count: int

    model: str
