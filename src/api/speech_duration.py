"""Request of the ``speech-duration`` operation: how long texts would take to say."""

from pydantic import BaseModel, Field

MAX_LINES = 500
MAX_LINE_CHARS = 2000


class SpokenLine(BaseModel):
    model_config = {"extra": "forbid"}

    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=MAX_LINE_CHARS)


class SpeechDurationRequest(BaseModel):
    model_config = {"extra": "forbid"}

    texts: list[SpokenLine] = Field(min_length=1, max_length=MAX_LINES)
    language: str = Field(min_length=2, max_length=20, description="The texts' locale, e.g. es-MX")
