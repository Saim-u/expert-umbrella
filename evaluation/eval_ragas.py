import json
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from backend.rag_pipeline import get_pipeline
from backend.vectorstore import get_vectorstore

def run_evaluation():
    # 1. Check if vectorstore has data
    vs = get_vectorstore()
    stats = vs.stats()
    if stats["total_chunks"] == 0:
        print("Error: Vectorstore is empty. Please upload documents first.")
        return

    # 2. Load QA pairs
    qa_path = Path("evaluation/sample_qa.json")
    with open(qa_path, 'r') as f:
        data = json.load(f)

    pipeline = get_pipeline()
    results = []

    print(f"--- Starting Real Evaluation (Pipeline: {type(pipeline).__name__}) ---")

    for item in data:
        print(f"\nQuestion: {item['question']}")
        
        # 3. Call actual pipeline
        try:
            result = pipeline.answer(item["question"])
            answer = result["answer"]
            sources = result["sources"]
            
            print(f"Answer: {answer}")
            print(f"Sources: {sources}")
            
            results.append({
                "question": item["question"],
                "answer": answer,
                "sources": sources
            })
        except Exception as e:
            print(f"Error: {e}")
            results.append({"question": item["question"], "error": str(e)})

    # 4. Save results
    with open("evaluation/report.json", 'w') as f:
        json.dump(results, f, indent=4)
        
    print("\n--- Evaluation Finished. Results saved to evaluation/report.json ---")
    print("Manual review required for quality metrics.")

if __name__ == "__main__":
    run_evaluation()
