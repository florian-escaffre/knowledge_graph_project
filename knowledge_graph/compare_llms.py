"""
Compare Ollama LLMs on the entity/relation extraction step (schema_fr + strict prompt).

For each model, the same Engipedia articles are sent to Cognee's extract_content_graph
(no database is touched, nothing is pruned). Each model runs in its own subprocess
with its own generated .env (COGNEE_ENV_FILE), because Cognee reads its LLM config
once at import and the .env file wins over shell variables.

Measured per article: ok / empty (unparsable reply) / error / timeout, latency, number of nodes and
relations, and the share of node names that literally appear in the text
(a rough hallucination indicator).

Run (from the project root, Ollama running, models pulled):
    python knowledge_graph/compare_llms.py
    python knowledge_graph/compare_llms.py --models ministral-3:8b gemma3:4b --runs 2
Results: data/eval/llm_comparison/<model>.json and summary.md
"""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "eval" / "llm_comparison"
DATA = ROOT / "data" / "engipedia_fr_store.json"

# Google and Mistral models (the providers used at Renault), llama3.1:8b as reference
DEFAULT_MODELS = ["ministral-3:3b", "ministral-3:8b", "gemma3:4b", "gemma3:12b",
                  "gemma4:e4b", "gemma4:12b", "llama3.1:8b"]
# Short and long articles, from the 4 clusters of the evaluation dataset
ARTICLES = ["Aidco", "Iran Khodro", "ITCU", "PIMOF", "CMF-B", "TGA"]
TIMEOUT_S = 300

# Same prompt as knowledge_graph/build_kg_from_schema.py
STRICT_PROMPT = """Extrais un graphe de connaissances à partir du texte fourni.

Règles :
- Utilise uniquement ce qui est écrit explicitement dans le texte, sans connaissance externe.
- Copie les noms tels qu'ils apparaissent dans le texte.
- Une même entité a un seul type.
- La présence de deux entités dans le texte ne suffit pas à les relier.
- Une mention "Voir aussi" n'est pas une relation.
- Si aucune relation du schéma ne correspond exactement, n'en crée aucune.

Précisions :
- "A fabrique B" : B est un produit matériel ou logiciel, jamais une société.
- "A fait_partie_de_organisation B" : la société A est membre du groupe B.
  Exemple : "Aidco est constituée d'Iran Khodro et SAIPA"
  → Iran Khodro fait_partie_de_organisation Aidco
  → SAIPA fait_partie_de_organisation Aidco

Une liste vide est une réponse correcte."""


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def make_env_file(model: str, ollama_url: str) -> str:
    """.env.example with the LLM swapped for `model` and Ollama served at `ollama_url`."""
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    text = re.sub(r'^(BAML_LLM_MODEL|LLM_MODEL)=.*$', rf'\1="{model}"', text, flags=re.M)
    text = text.replace("http://localhost:11434", ollama_url.rstrip("/"))
    text += "\nCOGNEE_SKIP_CONNECTION_TEST=true\n"
    fd, path = tempfile.mkstemp(suffix=".env")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def walk_graph(root):
    """Collect (type, name) nodes and (source, relation, target) edges of an extracted graph."""
    from cognee.low_level import DataPoint, Edge
    nodes, edges, seen, stack = set(), set(), set(), [root]
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if item is not root:
            nodes.add((type(item).__name__, item.name))
        for field in type(item).model_fields:
            value = getattr(item, field, None)
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, Edge):
                    edges.add((child.source.name, child.relationship_type, child.target.name))
                    stack.extend([child.source, child.target])
                elif isinstance(child, DataPoint):
                    if item is not root:
                        edges.add((item.name, field, child.name))
                    stack.append(child)
    return nodes, edges


async def worker(model: str, runs: int):
    sys.path.insert(0, str(Path(__file__).parent))
    from cognee.infrastructure.llm.extraction.knowledge_graph.extract_content_graph import (
        extract_content_graph,
    )
    from schema_fr import GrapheEngipedia

    data = json.load(open(DATA, encoding="utf-8"))
    by_term = {a["_term"]: a for a in data["entities"].values()}
    results = []
    for term in ARTICLES:
        text = f"{term}\n\n{by_term[term]['_text']}"
        for run in range(runs):
            rec = {"model": model, "article": term, "run": run + 1, "chars": len(text)}
            t0 = time.time()
            try:
                graph = await asyncio.wait_for(
                    extract_content_graph(text, GrapheEngipedia, custom_prompt=STRICT_PROMPT),
                    TIMEOUT_S)
                nodes, edges = walk_graph(graph)
                grounded = [n for _, n in nodes if norm(n) and norm(n) in norm(text)]
                # BAML turns an unparsable reply (e.g. the model chatting instead of
                # answering in JSON) into an empty graph without raising: every test
                # article names at least one entity, so an empty graph counts as a failure.
                rec.update(status="ok" if nodes else "empty", nodes=sorted(nodes), edges=sorted(edges),
                           n_nodes=len(nodes), n_edges=len(edges),
                           grounded_ratio=round(len(grounded) / len(nodes), 2) if nodes else None,
                           types=dict(Counter(t for t, _ in nodes)))
            except asyncio.TimeoutError:
                rec.update(status="timeout")
            except Exception as exc:
                rec.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:300]}")
            rec["seconds"] = round(time.time() - t0, 1)
            print(f"[{model}] {term} run {run + 1}: {rec['status']} "
                  f"({rec['seconds']}s, {rec.get('n_nodes', '-')} nodes, {rec.get('n_edges', '-')} edges)",
                  flush=True)
            results.append(rec)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{model.replace(':', '_').replace('/', '_')}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


def summarize(models):
    rows = ["| Modèle | Réussite | Temps moyen (s) | Nœuds moy. | Relations moy. | Noms ancrés dans le texte | Erreurs |",
            "|---|---|---|---|---|---|---|"]
    for m in models:
        f = OUT_DIR / f"{m.replace(':', '_').replace('/', '_')}.json"
        if not f.exists():
            rows.append(f"| {m} | pas de résultat | | | | | |")
            continue
        res = json.loads(f.read_text(encoding="utf-8"))
        ok = [r for r in res if r["status"] == "ok"]
        avg = lambda k: round(sum(r[k] for r in ok) / len(ok), 1) if ok else "-"
        gr = [r["grounded_ratio"] for r in ok if r["grounded_ratio"] is not None]
        errs = Counter(r["status"] for r in res if r["status"] != "ok")
        rows.append(f"| {m} | {len(ok)}/{len(res)} | {avg('seconds')} | {avg('n_nodes')} | {avg('n_edges')} "
                    f"| {round(100 * sum(gr) / len(gr)) if gr else '-'} % | {dict(errs) or ''} |")
    table = "\n".join(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--ollama-url", default="http://localhost:11434",
                   help="Ollama server; its context window must hold the ~5,300-token prompt "
                        "(OLLAMA_CONTEXT_LENGTH>=8192), otherwise every model returns an empty graph")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.worker:
        asyncio.run(worker(args.worker, args.runs))
        return

    host_env = {**os.environ, "OLLAMA_HOST": args.ollama_url}
    installed = subprocess.run(["ollama", "list"], capture_output=True, text=True, env=host_env).stdout
    for m in args.models:
        if m not in installed:
            print(f"[{m}] not installed (ollama pull {m}), skipped")
            continue
        env_file = make_env_file(m, args.ollama_url)
        try:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", m, "--runs", str(args.runs)],
                env={**os.environ, "COGNEE_ENV_FILE": env_file}, cwd=ROOT)
            if proc.returncode != 0:
                print(f"[{m}] worker crashed (exit {proc.returncode})")
        finally:
            os.remove(env_file)
            subprocess.run(["ollama", "stop", m], capture_output=True, env=host_env)  # free GPU memory
    summarize(args.models)


if __name__ == "__main__":
    main()
