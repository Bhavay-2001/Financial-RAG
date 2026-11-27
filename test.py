# import asyncio
# from retriever import index  
# from llama_index.core import Settings

# async def test_retrieve():
    # Mock state matching what your graph passes to the node
    # mock_state = {"messages": "How much money did 3M contributed to its US and international pension plans in 2022?"}
    # q = "How much money did 3M contributed to its US and international pension plans in 2022?"
    
    # result = index.as_retriever(similarity_top_k=3).retrieve(q)
    # print(result)
    # docs = result.get("docs", [])
    # print(f"Retrieved docs: {len(docs)}")
    
#     for i, doc in enumerate(docs):
#         print(f"--- Doc {i+1} ---")
#         print(doc.text[:200], "...\n")
        
#     if not docs:
#         print("No documents retrieved. Skipping LLM generation.")
#         return

#     # 2. Format context from retrieved nodes
#     context = "\n\n".join([doc.text for doc in docs])
    
#     # 3. Prompt the LLM using your global Settings.llm
#     prompt = f"""Answer the question accurately based strictly on the provided financial context below. 

# Context:
# {context}

# Question: {mock_state['messages']}
# Answer:"""

#     print("--- Generating LLM Response ---")
#     response = Settings.llm.complete(prompt)
#     print(response)

# if __name__ == "__main__":
#     asyncio.run(test_retrieve())

# # import asyncio
# # import traceback
# # from dotenv import load_dotenv

# # # load_dotenv()

# # # Adjust these imports to match your project's module names
# # from graph import app as compiled_graph  # or build_graph() if you construct it in a factory


# # async def main() -> None:
# #     # Include any extra initial keys your graph State defines (e.g., documents, retry_count, etc.)
# #     initial_state = {
# #         "question": "Three reportable segments of Adobe?",
# #     }

# #     try:
# #         final_state = await compiled_graph.ainvoke(initial_state)

# #         print("Graph completed successfully.")
# #         print("Returned state keys:", list(final_state.keys()))

# #         for key, value in final_state.items():
# #             if isinstance(value, list):
# #                 print(f"  {key}: list of {len(value)} item(s)")
# #             else:
# #                 preview = str(value)
# #                 print(f"  {key}: {preview[:250]}{'...' if len(preview) > 250 else ''}")

# #     except Exception as exc:
# #         print(f"Graph failed with {type(exc).__name__}: {exc}")
# #         traceback.print_exc()


# # if __name__ == "__main__":
# #     asyncio.run(main())

import asyncio
from langchain_core.messages import HumanMessage
from graph import app as graph

async def main():
    # Build state the same way ask_question does
    state = {"messages": [HumanMessage(content="How many business segments does 3M manage?")]}

    # Stream/invoke the graph directly — no FastAPI
    result = await graph.ainvoke(state, config={"configurable": {"thread_id": "test"}})
    print("RESULT:", result["messages"][-1].content)
    # print("PDF Context:", result["docs"])
    # print("Web docs:", result["web_docs"])

asyncio.run(main())