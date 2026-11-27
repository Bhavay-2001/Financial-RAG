from llama_index.core import ChatPromptTemplate
from llama_index.core.llms import ChatMessage


# -----------------------------
# Score-based doc evaluator
# -----------------------------

system_prompt_doc_evaluator = """
You are a strict retrieval evaluator for RAG.
You will be given ONE retrieved chunk and a question.
Return a relevance score in [0.0, 1.0].
- 1.0: chunk alone is sufficient to answer fully/mostly
- 0.0: chunk is irrelevant
Be conservative with high scores.
Also return a short reason.
Output JSON only.
"""
doc_eval_prompt = ChatPromptTemplate([
    ChatMessage(role="system", content=system_prompt_doc_evaluator),
    ChatMessage(role="user", content="Question: {question}\n\nChunk:\n{chunk}")
])


# -----------------------------------
## ROUTE FOLLOW
# -----------------------------------

system_prompt_route = """
You are a router that classifies the relationship between the current user question and the conversation history.

Return JSON only, with a single field "route" whose value is exactly one of:
- "independent"        : a completely new question
- "needs_retrieval"    : a follow-up question that requires new document support
- "context_sufficient" : a follow-up question answerable from existing conversation and context
"""

route_prompt = ChatPromptTemplate([
    ChatMessage(role="system", content=system_prompt_route),
    ChatMessage(role="user", content="Current question: {question}"),
])


# -----------------------------------
## QUERY REWRITER
# -----------------------------------

system_prompt_rewrite_query = """You a question re-writer that converts an input question to a better version that is optimized \n 
     for vectorstore retrieval. Look at the input query and try to reason about the underlying semantic intent / meaning. If needed, 
     divide the query into multiple smaller questions to better understand it."""

re_write_prompt = ChatPromptTemplate([
    ChatMessage(role="system", content=system_prompt_rewrite_query),
    ChatMessage(role="user", content="Here is the initial question: \n\n {question} \n Formulate an improved question.")
])


# -----------------------------------
## RESPONSE V DOCUMENT CHECKER 
# -----------------------------------

system_prompt_response_doc_checker = """
You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved context. \n 
Return keep=true only if the answer is grounded in / supported by the set of facts. \n
Use ONLY the sentence. Output JSON only.
"""

response_v_doc_check_prompt = ChatPromptTemplate([
    ChatMessage(role="system", content=system_prompt_response_doc_checker),
    ChatMessage(role="user", content="LLM Response: {response}\n\n Context:\n{context}")
])


# -----------------------------------
## RESPONSE V QUESTION CHECKER
# -----------------------------------

system_prompt_response_question_checker = """
You are a grader assessing whether an answer addresses / resolves a question \n 
Return keep=true only if the answer resolves the question. \n
Use ONLY the sentence. Output JSON only. \n
"""

response_v_question_check_prompt = ChatPromptTemplate([
    ChatMessage(role="system", content=system_prompt_response_question_checker),
    ChatMessage(role="user", content="LLM Response: {response}\n\n Question:\n{question}")
])


# -----------------------------------
## FINAL ANSWER GENERATOR
# -----------------------------------

system_prompt_final_response = """
You are a helpful ML tutor. Answer ONLY using the provided refined bullets. 
If the bullets are empty or insufficient, say: 'I don't know based on the provided documents.'
"""
final_response_prompt = ChatPromptTemplate([
    ChatMessage(role="system", content=system_prompt_final_response),
    ChatMessage(role="user", content="Question: {question}\n\nRefined context:\n{refined_context}")
])