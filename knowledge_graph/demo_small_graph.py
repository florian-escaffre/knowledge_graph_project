"""
Small end-to-end demo: build a graph on 9 linked evaluation articles, then ask it
evaluation questions and save each answer next to the expected one.

Uses its own Cognee storage (data/demo/), so no existing graph is erased.

Run (from the project root):
    COGNEE_ENV_FILE=$PWD/data/demo/demo.env python knowledge_graph/demo_small_graph.py build
    COGNEE_ENV_FILE=$PWD/data/demo/demo.env python knowledge_graph/demo_small_graph.py ask
Results: data/demo/graph.html, graph.json, answers.md
"""
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "demo"
if "data/demo" not in os.environ.get("COGNEE_ENV_FILE", ""):
    sys.exit("Set COGNEE_ENV_FILE to data/demo/demo.env (keeps this demo away from your other graphs)")

import cognee  # noqa: E402
from cognee import SearchType, visualize_graph  # noqa: E402
from compare_llms import STRICT_PROMPT  # noqa: E402
from schema_fr import GrapheEngipedia  # noqa: E402

DATASET = "engipedia_demo"
ARTICLES = ["Aidco", "Renault Pars", "Iran Khodro", "SAIPA", "GMF", "PIMOF", "DRG", "IRIS", "ITCU"]
QUESTIONS = ["Q01", "Q02", "Q03", "Q04", "Q05", "Q06", "Q07", "Q08", "Q09", "Q12", "Q13", "Q14", "Q41", "Q43"]


async def build():
    data = json.load(open(ROOT / "data" / "engipedia_fr_store.json", encoding="utf-8"))
    by_term = {a["_term"]: a for a in data["entities"].values()}
    t0 = time.time()
    for term in ARTICLES:
        await cognee.add(f"{term}\n\n{by_term[term]['_text']}", dataset_name=DATASET)
    # One article at a time: a small GPU serves requests one by one, parallel calls would time out
    await cognee.cognify(datasets=[DATASET], graph_model=GrapheEngipedia, custom_prompt=STRICT_PROMPT,
                         summary_method="from_extraction", data_per_batch=1)
    print(f"built in {time.time() - t0:.0f}s", flush=True)

    from cognee.infrastructure.databases.graph import get_graph_engine
    nodes, edges = await (await get_graph_engine()).get_graph_data()
    names = {str(i): (p.get("type"), p.get("name")) for i, p in nodes}
    (OUT / "graph.json").write_text(json.dumps(
        {"nodes": sorted(map(list, names.values()), key=str),
         "edges": [[names.get(str(e[0])), e[2], names.get(str(e[1]))] for e in edges]},
        ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("Node types:", dict(Counter(t for t, _ in names.values())), "| edges:", len(edges), flush=True)
    await visualize_graph(str(OUT / "graph.html"), dataset=DATASET)


async def ask():
    qs = {q["id"]: q for q in json.load(open(ROOT / "data/eval/eval_questions.json", encoding="utf-8"))["questions"]}
    out = ["# Réponses du graphe de démonstration", ""]
    for qid in QUESTIONS:
        q, t0 = qs[qid], time.time()
        try:
            res = await cognee.search(q["question"], query_type=SearchType.GRAPH_COMPLETION, datasets=[DATASET])
            parts = [getattr(r, "search_result", None) or (r.get("search_result") if isinstance(r, dict) else r) for r in res]
            answer = "\n".join(str(x) for p in parts for x in (p if isinstance(p, (list, tuple)) else [p]))
        except Exception as exc:
            answer = f"ERREUR {type(exc).__name__}: {str(exc)[:300]}"
        print(f"{qid} ({time.time() - t0:.0f}s): {answer[:150]}", flush=True)
        out += [f"## {qid} – {q['question']}", f"**Réponse :** {answer}", "",
                f"**Attendu :** {q['expected_answer']}", ""]
        (OUT / "answers.md").write_text("\n".join(out), encoding="utf-8")


asyncio.run({"build": build, "ask": ask}[sys.argv[1]]())
