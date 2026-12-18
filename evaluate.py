"""Basic retrieval evaluation using a small labelled test set.

Usage:
  python evaluate.py
Place PDFs in ./evaluation_docs and edit TEST_CASES with expected keywords.
This measures retrieval hit-rate, not the truthfulness of an LLM answer.
"""
from pathlib import Path
from rag_engine import DocuMindRAG

TEST_CASES = [
    # Example: {"question": "What is the project duration?", "expected_keyword": "six months"}
    {"question": "What is the main topic of this document?", "expected_keyword": ""},
]

def main():
    pdfs = list(Path("evaluation_docs").glob("*.pdf"))
    if not pdfs:
        print("Add one or more PDFs to the evaluation_docs folder, then run again.")
        return
    rag = DocuMindRAG()
    rag.ingest(pdfs)
    tested, hits = 0, 0
    print(f"Indexed {rag.chunk_count} chunks from {len(pdfs)} PDF(s)")
    for case in TEST_CASES:
        if not case["expected_keyword"]:
            continue
        tested += 1
        results = rag.retrieve(case["question"], top_k=4)
        found = any(case["expected_keyword"].lower() in r["text"].lower() for r in results)
        hits += int(found)
        print(("PASS" if found else "MISS"), "-", case["question"])
    if tested:
        print(f"Retrieval hit-rate: {hits}/{tested} = {hits/tested:.1%}")
    else:
        print("Add expected keywords to TEST_CASES to calculate retrieval hit-rate.")

if __name__ == "__main__":
    main()
