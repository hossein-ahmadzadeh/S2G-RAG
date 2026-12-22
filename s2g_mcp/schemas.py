"""Input and output types of the tools. They must match docs/mcp_tools.md."""

from pydantic import BaseModel, Field


class Page(BaseModel):
    id: str
    title: str
    text: str


class Pages(BaseModel):
    pages: list[Page] = Field(description="Best page first. Empty if nothing was found.")


class Gap(BaseModel):
    """One missing fact. A missing field is an empty string."""

    category: str = ""
    target: str = ""
    slot: str = ""
    description: str = ""

    @classmethod
    def from_judge(cls, item):
        """Clean one raw item of the judge. An item that is not a dict becomes an empty gap: the repo skips
        it when it builds the query, but still counts it for the limit of 3 gaps."""
        if not isinstance(item, dict):
            return cls()
        return cls(**{name: str(item.get(name) or "") for name in cls.model_fields})


class Evidence(BaseModel):
    evidence: str = Field(description="The picked sentences as one text. Empty if none was picked.")


class Verdict(BaseModel):
    sufficient: bool
    gap_items: list[Gap] = Field(description="What is missing. Empty if the evidence is sufficient.")
    raw_output: str = Field(description="The judge's own text.")


class Answer(BaseModel):
    answer: str = Field(description="The short answer, not normalized.")
    raw_output: str = Field(description="The model's full text.")
