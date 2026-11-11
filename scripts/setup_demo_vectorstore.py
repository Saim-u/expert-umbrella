import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from backend.vectorstore import get_vectorstore, ingest_and_store
from backend.config import settings

def setup_vectorstore():
    vs = get_vectorstore()
    
    # Reset existing data
    vs.reset()
    print("Vectorstore reset.")
    
    # Ingest demo document
    doc_path = Path("data/samples/demo_document.txt")
    if not doc_path.exists():
        print(f"Error: {doc_path} not found.")
        return
    
    print(f"Ingesting {doc_path}...")
    result = ingest_and_store(doc_path)
    print(f"Ingestion complete: {result['chunks_added']} chunks added.")

if __name__ == "__main__":
    setup_vectorstore()
