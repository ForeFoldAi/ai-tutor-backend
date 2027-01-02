from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from app.modules.student_learning.schemas import TutorChatMessageIn


class ConversationTurn(BaseModel):
    role: str
    content: str


class StudentAssistantChatRequest(BaseModel):
    query: str = Field(default="", max_length=4000)
    conversation_history: list[ConversationTurn] | None = None
    agent_mode: str = "free"
    image_ids: list[str] | None = None
    # Set by the RTC voice server: long lists become a spoken one-question-at-a-time quiz.
    voice_mode: bool = False
    # Student turned on "Web search": always look the question up on the web.
    web_search: bool = False
    # The client shows a "Web search" toggle the tutor can point the student to.
    web_search_available: bool = False

    @model_validator(mode="after")
    def _require_query_or_image(self) -> StudentAssistantChatRequest:
        if not (self.query or "").strip() and not (self.image_ids or []):
            raise ValueError("Please type a question or attach an image.")
        return self


class AssistantHistory(BaseModel):
    messages: list[TutorChatMessageIn] = Field(default_factory=list, max_length=400)


class StudentAssistantChatResponse(BaseModel):
    answer: str
    suggested_prompts: list[str] = Field(default_factory=list)


class StudentAssistantSuggestionsResponse(BaseModel):
    greeting: str
    suggested_prompts: list[str]
