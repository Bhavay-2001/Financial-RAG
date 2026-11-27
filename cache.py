import asyncio
import os
from upstash_semantic_cache import SemanticCache
from dotenv import load_dotenv

load_dotenv()


upstash_url = os.getenv("UPSTASH_VECTOR_REST_URL").strip()
upstash_token = os.getenv("UPSTASH_VECTOR_REST_TOKEN")
# print(repr(upstash_url))
# print(os.getenv("UPSTASH_REDIS_REST_URL").encode())


cache = SemanticCache(
    url=upstash_url,
    token=upstash_token,
    min_proximity=0.9  
)

async def lookup_cache(question: str):
    result = await asyncio.to_thread(cache.get, question)
    if result:
        return result, True
    return None, False

async def store_cache(question: str, answer: str):
    await asyncio.to_thread(cache.set, question, answer)