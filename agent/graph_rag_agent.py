"""
Does NOT ingest or prune anything: the graph must already exist
(built by the ingestion script, with the same .env / config).
"""
import asyncio

import cognee
from cognee import SearchType

QUESTIONS = [
    "Qu'est-ce que l'ITCU et dans quoi est-il intégré ?",
    "Quelles sociétés composent Aidco ?",
]

def extract_answer(result) -> str:
    """Flatten Cognee's search output into a single answer string."""
    answers = []
    for item in result:
        content = item.get("search_result", item) if isinstance(item, dict) else item
        if isinstance(content, (list, tuple)):
            answers.extend(str(c) for c in content)
        else:
            answers.append(str(content))
    return "\n".join(answers).strip() or "(no answer)"

async def main():
    for q in QUESTIONS:
        result = await cognee.search(query_text=q,
                                     query_type=SearchType.GRAPH_COMPLETION,
                                     datasets=["engipedia2_test"]  # same name as DATASET in build_kg_from_schema.py
                                     )
        print(f"Q: {q}")
        print(f"A: {extract_answer(result)}\n")


asyncio.run(main())