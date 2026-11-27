from typing import Literal

from pydantic import BaseModel, Field, field_validator


class DocEvalScore(BaseModel):
  """Strict retrieval evaluator for RAG.

  Evaluate whether a retrieved chunk is sufficient to answer the question. Be
  conservative with high scores.
  """

  score: float = Field(
      ...,
      ge=0.0,
      le=1.0,
      description=(
          "Relevance score: 1.0 = chunk alone is sufficient to answer"
          " fully/mostly; 0.0 = irrelevant. Be conservative with high scores."
      ),
  )
  reason: str = Field(
      ..., description="Short, concise reason justifying the assigned score."
  )


class KeepOrDrop(BaseModel):
  """Strict relevance filter.

  Evaluates whether a single sentence directly helps answer the question using
  ONLY the sentence itself.
  """

  keep: bool = Field(
      ...,
      description=(
          "True ONLY if the sentence directly helps answer the question using"
          " no external knowledge; False otherwise."
      ),
  )


class RouteDecision(BaseModel):
    route: Literal["independent", "needs_retrieval", "context_sufficient"] = Field(
        description="Relationship of the current question to the conversation history."
    )


class FinancialFilingMetadata(BaseModel):
    company: str = Field(..., min_length=1, max_length=120)
    filing_date: int = Field(..., ge=1900, le=2100)
    sector: str = Field(..., min_length=1, max_length=80)
    doc_id: str | None = Field(default=None, max_length=120)

    @field_validator("company", "sector", mode="before")
    @classmethod
    def normalize_text(cls, v: str) -> str:
        return v.strip()


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        description=(
          "The input message from the user."
        ),
    ),
    thread_id: str | None = None


class ChatResponse(BaseModel):
    response: str = Field(
      ...,
      description=(
          "The response to the user query."
      ),
  ),
    thread_id: str