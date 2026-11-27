from langchain_core.messages import HumanMessage

async def get_last_human_message(messages: list) -> HumanMessage | None:
    return next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage)),
        None,
    )

def _msg_text(m) -> str:
    """Safely extract text from a message object."""
    if m is None:
        return ""
    if isinstance(m, str):
        return m
    return getattr(m, "content", "") or ""