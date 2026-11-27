import os

from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader
from llama_index.core.vector_stores.types import MetadataInfo, VectorStoreInfo
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core.retrievers import VectorIndexAutoRetriever
from llama_index.llms.openai import OpenAI

from pydantic_models import FinancialFilingMetadata
from dotenv import load_dotenv
from models import llm

load_dotenv()


sync_connection_string = os.getenv("SYNC_URL")
async_connection_string = os.getenv("ASYNC_URL")

pdf_reader = PDFReader()

parser = SentenceSplitter(chunk_size=1024, chunk_overlap=200)

engine_kwargs = {
    "pool_pre_ping": True,
    "pool_recycle": 300,
}

vector_store = PGVectorStore.from_params(
    connection_string=sync_connection_string,
    async_connection_string=async_connection_string,
    table_name="crag_vectors",
    embed_dim=1536,
    hybrid_search=True,
    use_jsonb=True,
    create_engine_kwargs=engine_kwargs,
)

# Attach to existing persisted vectors in Neon rather than passing raw nodes
index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

financial_store_info = VectorStoreInfo(
    content_info="Corporate financial filings, earnings reports, and annual/quarterly statements",
    metadata_info=[
        MetadataInfo(name="company", type="str", description="The company name (e.g., 3M, AMD)"),
        MetadataInfo(name="filing_date", type="int", description="The filing year as a 4-digit integer"),
        MetadataInfo(name="sector", type="str", description="The industry sector of the company"),
    ],
)

dense_retriever = VectorIndexAutoRetriever(
    index,
    vector_store_info=financial_store_info,
    llm=llm,
)


def build_financial_nodes(
    pdf_path: str,
    meta: FinancialFilingMetadata,
    source_filename: str,
    file_sha256: str,
):
    resolved_doc_id = meta.doc_id or f"{meta.company.lower().replace(' ', '_')}_{meta.filing_date}_{file_sha256[:8]}"
    shared_meta = {
    "company": meta.company.strip().lower(),
    "filing_date": int(meta.filing_date),
    "sector": meta.sector.strip().lower(),
    "doc_id": resolved_doc_id,
    "source_filename": source_filename,
    "sha256": file_sha256,
    }

    pdf_docs = pdf_reader.load_data(file=pdf_path)

    cleaned_docs = [
        Document(
            text=(doc.text or "").replace("\x00", ""),
            metadata={**doc.metadata, **shared_meta},
        )
        for doc in pdf_docs
    ]
    return resolved_doc_id, parser.get_nodes_from_documents(cleaned_docs)