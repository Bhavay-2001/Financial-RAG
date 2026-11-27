from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver  

from nodes import check_response_v_doc_node, check_response_v_q_node, check_semantic_cache_node, eval_each_doc_node, generate_node, refine_node, retrieve_node, route_after_eval, route_followup, transform_query_node, web_search_node, write_cache_node
from schema import State


g = StateGraph(State)
g.add_node("check_cache", check_semantic_cache_node)
g.add_node("write_cache", write_cache_node)
g.add_node("retrieve", retrieve_node)
g.add_node("eval_each_doc", eval_each_doc_node)
g.add_node("route_after_eval", route_after_eval)
g.add_node("refine", refine_node)
g.add_node("generate", generate_node)
g.add_node("web_search", web_search_node)
g.add_node("transform_query", transform_query_node)
g.add_node("mid_check", check_response_v_doc_node)
g.add_node("final_check", check_response_v_q_node)



g.add_conditional_edges(
    START,
    route_followup,
    {
        "generate_directly": "generate",
        "rewrite_then_retrieve":"transform_query",
        "normal": "check_cache"
    }
)
g.add_edge("retrieve", "eval_each_doc")
g.add_edge("eval_each_doc", "route_after_eval")
g.add_edge("web_search", "refine")
g.add_edge("refine", "generate")
g.add_edge("generate", "mid_check")
g.add_edge("transform_query", "retrieve")
g.add_edge("write_cache", END)

checkpointer = MemorySaver()   

app = g.compile(checkpointer=checkpointer)