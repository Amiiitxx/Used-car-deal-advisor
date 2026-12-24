"""Conversational interface connecting Gemini with the LangGraph advisor."""

from typing import Any, Optional

from src.agent.workflow import chat_advisor_graph


def chat_with_advisor(
    user_message: str,
    history: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Run the LangGraph Gemini advisor and return response, intent, and tool calls."""
    result = chat_advisor_graph.invoke(
        {
            "user_message": user_message,
            "history": history or [],
            "intent": "general_question",
            "tool_calls_made": [],
            "response_text": "",
        }
    )
    return {
        "response": result["response_text"],
        "intent": result["intent"],
        "tool_calls": result.get("tool_calls_made", []),
    }


def chat_with_gemini(
    user_message: str,
    history: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Backward-compatible wrapper returning only the advisor text response."""
    return chat_with_advisor(user_message, history=history)["response"]
