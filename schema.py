from typing import List, TypedDict, Annotated
from llama_index.core import Document
from langgraph.graph import add_messages
from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field

class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages] 
    docs: List[Document] 

    good_docs: List[Document] 
    verdict: str 
    reason: str 

    strips: List[str]        # Output of decomposition (sentence strips)
    kept_strips: List[str]          # after filtering (kept sentences)
    refined_context: str         # recomposed internal knowledge (joined kept_strips)
    refined_query: str 

    web_docs: List[Document] 

    cache_hit: bool
    # answer: str