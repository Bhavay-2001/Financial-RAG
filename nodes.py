import os
import re
from typing import List, Literal
from dotenv import load_dotenv
import asyncio
import logging

from llama_index.core import Document, Settings
from llama_index.tools.tavily_research import TavilyToolSpec

from langgraph.types import Command
from langgraph.graph import END
from langchain_core.messages import AIMessage
import numpy as np

from helper import get_last_human_message, _msg_text
from pydantic_models import DocEvalScore, KeepOrDrop, RouteDecision
from schema import State
from models import get_reranker, llm, structured_llm_doc_eval, structured_llm_response_v_doc, structured_llm_response_v_q, structured_llm_route
from prompts import route_prompt, doc_eval_prompt, re_write_prompt, response_v_doc_check_prompt, response_v_question_check_prompt, final_response_prompt
from retriever import dense_retriever, index
from cache import lookup_cache, store_cache


load_dotenv()
UPPER_TH = float(os.getenv("UPPER_TH"))
LOWER_TH = float(os.getenv("LOWER_TH"))
# print(type(LOWER_TH), repr(LOWER_TH))


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("llama_index").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)


async def route_followup(state: State):
    last_human = await get_last_human_message(state["messages"])

    messages = route_prompt.format_messages(question=last_human.content)
    response = await structured_llm_route.achat(messages)
    out: RouteDecision = response.raw

    decision = out.route  # already one of the three exact literals

    if decision == "context_sufficient":
        return "generate_directly"
    if decision == "needs_retrieval":
        return "rewrite_then_retrieve"
    return "normal"



async def retrieve_node(state: State) -> dict:
    logging.info("Inside retrieve node")

    refined = state.get("refined_query") or ""
    if refined.strip():
        q = refined
    else:
        last = await get_last_human_message(state["messages"])
        q = _msg_text(last)
    
    try:
        # Production guardrail: Wrap network-bound vector search in a timeout 
        # to prevent a hanging vector DB from locking up a worker thread.
        docs = await asyncio.wait_for(
            asyncio.to_thread(lambda: index.as_retriever(similarity_top_k=15).retrieve(q)),
            timeout=25.0,
        )
        
        logger.info(f"Successfully retrieved {len(docs)} documents for query: {q[:50]}...")
        print(len(docs))
        return {"docs": docs}
        
    except asyncio.TimeoutError:
        logger.error(f"Vector search timed out for query: {q}")
        # In production, decide whether to fail fast or gracefully degrade to web search
        return {"docs": [], "verdict": "INCORRECT", "reason": "Retrieval timeout exceeded."}
        
    except Exception as e:
        logger.error(f"Critical retrieval failure: {str(e)}", exc_info=True)
        raise


async def evaluate_single_doc(d, q, doc_eval_prompt, structured_llm_doc_eval, LOWER_TH):
    logging.info("Inside evaluate_single_doc node")

    messages = doc_eval_prompt.format_messages(question=q, chunk=d.text)
    # Use await and .achat() for non-blocking execution
    response = await structured_llm_doc_eval.achat(messages)
    out: DocEvalScore = response.raw

    # Return the score, reason, and whether it qualifies as a good doc
    is_good = out.score > LOWER_TH
    return out.score, out.reason, d if is_good else None


async def eval_each_doc_node(state: State) -> dict:
    logging.info("Inside eval_each_doc node")

    msg = await get_last_human_message(state["messages"])
    q = _msg_text(msg)

    # Create tasks for all documents to evaluate them concurrently
    tasks = [
        evaluate_single_doc(
            d, q, doc_eval_prompt, structured_llm_doc_eval, LOWER_TH
        )
        for d in state["docs"]
    ]

    # Run all LLM calls in parallel
    results = await asyncio.gather(*tasks)

    # Unpack results
    scores = [r[0] for r in results]
    # reasons = [r[1] for r in results]
    good = [r[2] for r in results if r[2] is not None]

    # 2) CORRECT if at least one doc > UPPER_TH
    if any(s > UPPER_TH for s in scores):
        return {
            "good_docs": good,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UPPER_TH}.",
        }

    # 3) INCORRECT if all docs < LOWER_TH
    if len(scores) > 0 and all(s < LOWER_TH for s in scores):
        why = "No chunk was sufficient."
        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunks scored < {LOWER_TH}. {why}",
        }

    # 4) Anything in between => AMBIGUOUS
    why = "Mixed relevance signals."
    return {
        "good_docs": good,
        "verdict": "AMBIGUOUS",
        "reason": (
            f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}. {why}"
        ),
    }


async def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


reranker = get_reranker()
async def refine_node(state: State) -> dict:
    logging.info("Inside refine node")

    msg = await get_last_human_message(state["messages"])
    q = _msg_text(msg)

    # if the retrieved chunks are CORRECT
    if state.get("verdict") == "CORRECT":
        docs_to_use = state["good_docs"]
    ## If the chunks are INCORRECT
    elif state.get("verdict") == "INCORRECT":
        docs_to_use = state["web_docs"]
    else: ## AMBIGUOUS
        docs_to_use = state["good_docs"] + state["web_docs"]

    context = "\n\n".join(d.text for d in docs_to_use).strip()

    # 1. DECOMPOSITION: context -> sentence strips
    strips = await decompose_to_sentences(context)

    # 2. FILTER: keep only relevant strips
    kept: List[str] = []

    pairs = [[q, strip] for strip in strips]
    
    # 2. Score all strips simultaneously in one batch call
    # scores = reranker.predict(pairs)
    scores = np.asarray(await asyncio.to_thread(reranker.predict, pairs))
    
    # 3. Filter strips based on a threshold (ms-marco-MiniLM scores > 0 are generally relevant)
    order = scores.argsort()[::-1]                  # best first
    order = [i for i in order if scores[i] >= 0.0]  # threshold
    order = order[:5]                               # cap at 5

    kept = [strips[i] for i in order]

    # 3. RECOMPOSE: combine the kept strips back together (internal knowledge)
    refined_context = "\n".join(kept).strip()

    logging.info("Refined Context: %s", refined_context)

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }


TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
tavily_tool = TavilyToolSpec(api_key=TAVILY_API_KEY)

async def web_search_node(state: State) -> dict:
    logging.info("Inside web_search node")

    msg = await get_last_human_message(state["messages"])  # no query rewrite
    q = _msg_text(msg)
    # results = tavily_tool.search(query=q)  # no knowledge selection

    results = await asyncio.to_thread(tavily_tool.search, query=q)

    web_docs = []
    for r in results or []:
        url = r.metadata["url"]
        content = r.text
        web_docs.append(Document(text=content, metadata={"url": url}))

    return {"web_docs": web_docs}


async def transform_query_node(state: State) -> dict:
    logging.info("Inside transform_query node")

    q_msg = await get_last_human_message(state["messages"])
    if q_msg is None:
        return {"refined_query": ""}

    messages = re_write_prompt.format_messages(question=q_msg.content)
    response = await llm.achat(messages)
    better_question = response.message.content.strip()

    return {"refined_query": better_question}


async def route_after_eval(state: State) -> Command[Literal["refine", "web_search"]]:
    logging.info("Inside route_after_eval node")

    verdict = state.get("verdict")
    print(verdict)
    
    if verdict == "CORRECT":
        goto = "refine"
    else:
        goto = "web_search"

    print(goto)
    # Command handles the navigation directly
    return Command(goto=goto)


async def check_response_v_doc_node(state: State) -> Command[Literal["final_check", "generate"]]:
    logging.info("Inside check_response_v_doc node")

    # print("Inside mid check")
    llm_response = state["messages"][-1].content
    context = state["refined_context"]

    messages = response_v_doc_check_prompt.format_messages(response=llm_response, context=context)
    response = await structured_llm_response_v_doc.achat(messages)
    out: KeepOrDrop = response.raw

    logger.info("Response v doc: %s", out)

    if out.keep:
        goto="final_check"
    else:
        goto="generate"

    return Command(goto=goto)


async def check_response_v_q_node(state: State) -> Command[Literal["transform_query", "write_cache"]]: 
    logging.info("Inside check_response_v_q node")

    # print("Inside final check")
    msg = await get_last_human_message(state["messages"])
    q = _msg_text(msg)
    llm_response = state["messages"][-1].content

    messages = response_v_question_check_prompt.format_messages(response=llm_response, question=q)
    response = await structured_llm_response_v_q.achat(messages)
    out: KeepOrDrop = response.raw

    logger.info("Response v q: %s", out)

    if out.keep:
        goto="write_cache"
    else:
        goto="transform_query"

    return Command(goto=goto)


async def check_semantic_cache_node(state: State) -> Command[Literal["retrieve", END]]: # type: ignore
    logging.info("Inside check_semantic_cache node")
    msg = await get_last_human_message(state["messages"])
    q = _msg_text(msg)

    cached_answer, hit = await lookup_cache(q)
    logging.info("CACHE DEBUG:", {"q": q, "hit": hit, "answer_preview": (cached_answer or "")[:60]})

    if hit:
        logger.info(f"Cache HIT for: {q[:50]}")
        return Command(
            update={
                "cache_hit": True,
                "messages": [AIMessage(content=cached_answer)],  # serves as the answer
                "docs": [], "good_docs": [], "web_docs": [],
                "refined_context": "", "verdict": "", "reason": "",
                "strips": [], "kept_strips": [], "refined_query": "",
            },
            goto=END
        )

    logger.info(f"Cache MISS for: {q[:50]}")
    return Command(
        update={
            "cache_hit": False,
        },
        goto="retrieve"
    )


async def write_cache_node(state: State):
    logging.info("Inside write_cache node")

    # Skip web-search-derived answers
    # if state.get("web_docs"):
    #     logger.info("Skipping cache write: answer relied on web search.")
    #     return {}

    # Use original_question, avoid storing rewritten question from transform_query
    msg = await get_last_human_message(state["messages"])
    q = _msg_text(msg)
    answer = state["messages"][-1].content

    if not answer.strip():
        logger.warning("Empty answer, skipping cache write.")
        return {}

    logging.info("WRITE DEBUG: %s", {"q": q, "web_docs": bool(state.get("web_docs")), "answer_len": len(answer)})
    await store_cache(q, answer)
    logger.info(f"Cached answer for: {q[:50]}")
    return {}


async def generate_node(state: State) -> dict:
    logging.info("Inside generate node")
    msg = await get_last_human_message(state["messages"])
    q = _msg_text(msg)
    refined_context = state.get("refined_context", "")

    messages = final_response_prompt.format_messages(question=q, refined_context=refined_context)
    response = await llm.achat(messages)
    out = response.message.content or ""

    return {"messages": [AIMessage(content=out)]}


