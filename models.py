import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"


from llama_index.core import Settings
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.types import PydanticProgramMode

from pydantic_models import DocEvalScore, KeepOrDrop, RouteDecision
from dotenv import load_dotenv


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
llm = OpenAILike(
    model="gpt-6-luna",
    api_base="https://api.openai.com/v1",
    api_key=OPENAI_API_KEY,
    is_chat_model=True,  # Required for chat completions and agent/tool workflows
    is_function_calling_model=True,         # OpenAI models support tool/function calling
    temperature=1,
    additional_kwargs={"reasoning_effort": "none"}
)
# print(repr(llm.api_base))
Settings.llm = llm


embed_model = OpenAIEmbedding(model="text-embedding-3-small")
Settings.embed_model = embed_model  # Sets it globally for LlamaIndex


_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder   # deferred to first call
        _reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu",
        )
    return _reranker

Settings.reranker = _reranker


structured_llm_doc_eval = llm.as_structured_llm(
    DocEvalScore, 
    pydantic_program_mode=PydanticProgramMode.DEFAULT
)

structured_llm_relevance_check = llm.as_structured_llm(
    KeepOrDrop, 
    pydantic_program_mode=PydanticProgramMode.DEFAULT
)

structured_llm_response_v_doc = llm.as_structured_llm(
    KeepOrDrop, 
    pydantic_program_mode=PydanticProgramMode.DEFAULT
)

structured_llm_response_v_q = llm.as_structured_llm(
    KeepOrDrop, 
    pydantic_program_mode=PydanticProgramMode.DEFAULT
)

structured_llm_route = llm.as_structured_llm(RouteDecision)