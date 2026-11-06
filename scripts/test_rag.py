"""End-to-end smoke test for DocuChat Phase 4 RAG pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import settings
from backend.ingest import SUPPORTED_EXTENSIONS
from backend.llm import get_llm_client
from backend.rag_pipeline import get_pipeline
from backend.retriever import get_retriever
from backend.vectorstore import get_vectorstore, ingest_and_store

SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


def _configure_stdout() -> None:
    """Ensure standard output handles unicode emojis across all platforms."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _find_sample() -> Path | None:
    """Return the first supported file in data/samples, if any."""
    if not SAMPLES_DIR.is_dir():
        return None
    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return path
    return None


def main() -> int:
    """Run Phase 4 end-to-end smoke tests and return an exit code."""
    _configure_stdout()
    print("=" * 60)
    print("DocuChat Phase 4 - Retrieval & RAG Core Smoke Test")
    print("=" * 60)

    # 1. Check API key configuration early with clear message
    if not settings.use_ollama and not settings.groq_key_configured:
        print("❌ Error: GROQ_API_KEY is not set in .env.")
        print("   Please either add GROQ_API_KEY to your .env file or set USE_OLLAMA=true.")
        return 1

    try:
        llm = get_llm_client()
        retriever = get_retriever()
        pipeline = get_pipeline()
    except Exception as exc:
        print(f"❌ Initialization error: {exc}")
        return 1

    # Print retriever + LLM configuration
    print(f"LLM Provider    : {llm.provider}")
    print(f"LLM Model       : {llm.model_name}")
    print(f"Reranker Model  : {retriever.reranker_model}")
    print(f"Embedding Model : {settings.embedding_model}")
    print(f"Top-K Retrieve  : {retriever.top_k_retrieve}")
    print(f"Top-K Rerank    : {retriever.top_k_rerank}")
    print("=" * 60)

    # 2. Check vectorstore status and auto-ingest if empty
    store = get_vectorstore()
    stats = store.stats()
    print(f"Current Vector Store Chunks: {stats['total_chunks']}")

    if stats["total_chunks"] == 0:
        sample = _find_sample()
        if sample is None:
            print(
                "❌ Vector store is empty and no sample files were found in data/samples/.\n"
                "   Please drop a PDF, DOCX, or TXT file into data/samples/ and re-run."
            )
            return 1

        print(f"Vector store is empty. Ingesting sample: {sample.name}...")
        try:
            result = ingest_and_store(sample)
            print(f"Ingested {result['chunks_added']} chunks from '{result['filename']}'.")
        except Exception as exc:
            print(f"❌ Failed to ingest sample file: {exc}")
            return 1

    # 3. Warm up retriever models
    print("\nWarming up embedder and reranker...")
    try:
        retriever.warmup()
        print("Models warmed up successfully.")
    except Exception as exc:
        print(f"❌ Warmup failed: {exc}")
        return 1

    # 4. Test 3 typical questions
    questions = [
        "What is the main topic of the document?",
        "What are the key technical concepts or details discussed?",
        "What are the conclusions or summary points provided?",
    ]

    print("\n--- Running 3 Test Questions ---")
    for idx, q in enumerate(questions, 1):
        print(f"\n[Test Question {idx}] {q}")
        hits = retriever.retrieve(q)
        print(f"Retrieved {len(hits)} candidates after re-ranking:")
        for h_idx, hit in enumerate(hits, 1):
            score = hit.get("rerank_score", 0.0)
            preview = " ".join(hit["text"].split())[:120]
            print(f"  ({h_idx}) {hit['filename']} (p.{hit['page']}) [rerank_score: {score:.4f}]")
            print(f"      Snippet: \"{preview}...\"")

        try:
            resp = pipeline.answer(q)
            print(f"Answer:\n{resp['answer']}")
            print(f"Sources: {resp['sources']}")
        except Exception as exc:
            print(f"❌ Query failed: {exc}")
            return 1

    # 5. I-don't-know fallback test
    print("\n--- Running I-Don't-Know Fallback Test ---")
    idk_q = "What is the price of tea in China?"
    print(f"Question: {idk_q}")
    try:
        idk_resp = pipeline.answer(idk_q)
        print(f"Answer:\n{idk_resp['answer']}")
        if "i don't know" not in idk_resp["answer"].lower():
            print("❌ Expected 'I don't know' in response for out-of-domain question.")
            return 1
        print("✅ I-don't-know test passed!")
    except Exception as exc:
        print(f"❌ Fallback test failed: {exc}")
        return 1

    # 6. Streaming test
    print("\n--- Running Streaming Test ---")
    stream_q = "What is the main subject covered in this document?"
    print(f"Question: {stream_q}")
    print("Streaming output: ", end="", flush=True)
    sources_received = False
    done_received = False
    try:
        for event in pipeline.stream_answer(stream_q):
            if event["type"] == "sources":
                sources_received = True
            elif event["type"] == "token":
                print(event["token"], end="", flush=True)
            elif event["type"] == "done":
                done_received = True
        print("\n")

        if not sources_received or not done_received:
            print("❌ Streaming failed to emit both 'sources' and 'done' events.")
            return 1
        print("✅ Streaming test passed!")
    except Exception as exc:
        print(f"\n❌ Streaming failed: {exc}")
        return 1

    print("\n" + "=" * 60)
    print("✅ All Phase 4 RAG smoke tests passed successfully!")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
