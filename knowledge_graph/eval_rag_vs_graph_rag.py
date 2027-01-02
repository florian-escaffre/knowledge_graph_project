"""
Does the knowledge graph improve the answers? Cognee search modes only, on the evaluation questions.

Every mode uses the same Cognee graph and chunks, the same LLM and the same answer prompt.
Default modes:
    cognee_rag      RAG_COMPLETION      text chunks only (the traditional RAG baseline)
    cognee_graph    GRAPH_COMPLETION    GraphRAG
Optional, with --modes:
    cognee_hybrid   HYBRID_COMPLETION   chunks, entities and facts together
    cognee_cot      GRAPH_COMPLETION_COT                  (iterative)
    cognee_extend   GRAPH_COMPLETION_CONTEXT_EXTENSION    (iterative)
    cognee_lucky    FEELING_LUCKY       an LLM picks the search type for each question
An LLM judge then compares each answer with the expected one.

Steps (from the project root; Ollama with a 16k context must be serving on OLLAMA_URL, see README):
    python agent/eval_rag_vs_graphrag.py build    # Cognee graph on the corpus articles
    python agent/eval_rag_vs_graphrag.py ask      # every question x every default mode
    python agent/eval_rag_vs_graphrag.py judge    # scores + summary_cognee.md
Other steps: dump (redo graph.json for make_graph_explorer.py), summary (redo the report only).
EVAL_RUN=<folder> reuses a graph already built in data/<folder>/.
Results go to answers_cognee.json, so older answers (other prompts) are never reused.
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "data" / os.environ.get("EVAL_RUN", "eval_run")  # one folder per graph version
QUESTIONS_FILE = ROOT / "data" / "eval" / "eval_questions.json"
DATA = ROOT / "data" / "engipedia_fr_store.json"
DATASET = "engipedia_eval"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11435")
LLM = os.environ.get("EVAL_LLM", "ministral-3:8b")
JUDGE = os.environ.get("EVAL_JUDGE", "gemma4:e4b")  # different model from the one answering
EMBED = "bge-m3:latest"
ANSWERS = RUN / "answers_cognee.json"
SUMMARY = RUN / "summary_cognee.md"


# mode -> (Cognee search type, top_k). top_k does not count the same objects in every mode
# (chunks for RAG, triplets for graph, items per lane for hybrid): compare context sizes too.
SEARCH_MODES = {
    "cognee_rag": ("RAG_COMPLETION", 5),
    "cognee_graph": ("GRAPH_COMPLETION", 15),
    "cognee_hybrid": ("HYBRID_COMPLETION", 5),
    "cognee_cot": ("GRAPH_COMPLETION_COT", 15),
    "cognee_extend": ("GRAPH_COMPLETION_CONTEXT_EXTENSION", 15),
    "cognee_lucky": ("FEELING_LUCKY", 15),
}
DEFAULT_MODES = ["cognee_rag", "cognee_graph"]
BASELINE = "cognee_rag"


# Cognee's own bookkeeping nodes: not knowledge, left out of graph.json
TECHNICAL_TYPES = {"DocumentChunk", "TextDocument", "TextSummary", "EntityType", "Entity",
                   "GrapheEngipedia", "NodeSet", "", None}

ANSWER_PROMPT = """Tu es un assistant de l'ingénierie Renault. Réponds en français, brièvement, à la question.
Utilise uniquement le contexte fourni. Si le contexte ne contient pas la réponse, réponds exactement :
"Information non disponible." N'invente aucun chiffre ni aucun nom."""

JUDGE_PROMPT = """Tu évalues la réponse d'un assistant à une question, en la comparant à la réponse attendue.

Question : {question}
Réponse attendue : {expected}
Réponse de l'assistant : {answer}

Donne une note :
- "correct" : contient l'information essentielle de la réponse attendue, sans erreur.
- "partiel" : une partie seulement de l'information attendue, sans erreur.
- "faux" : information attendue absente ou erronée (y compris "Information non disponible" alors qu'une réponse existait).
Si la réponse attendue dit que l'information n'est pas dans le corpus, "correct" = l'assistant dit ne pas savoir.
"invente" = true si l'assistant affirme un fait (chiffre, nom, lien) qui n'est pas dans la réponse attendue et qui semble inventé.

Réponds uniquement en JSON : {{"note": "correct|partiel|faux", "invente": true|false, "raison": "une phrase"}}"""


##-----------------------------------------------------------------------------------------------------------------------------------------------------
# Lowercase a string and strip accents and punctuation, so that names can be compared
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


# Load the evaluation set (corpus titles and questions) from the JSON file
def load_questions():
    return json.load(open(QUESTIONS_FILE, encoding="utf-8"))


# Return {title: text} for the requested articles of the Engipedia dataset
def load_articles(terms):
    data = json.load(open(DATA, encoding="utf-8"))
    by_term = {a["_term"]: a for a in data["entities"].values()}
    return {t: by_term[t]["_text"] for t in terms}


# Send one system + user message to an Ollama model (temperature 0) and return its answer
def chat(model, system, user, fmt=None, timeout=600):
    body = {"model": model, "stream": False, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if fmt:
        body["format"] = fmt
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"].strip()

##------------------------------------------------------------------------------------------------------------------------------------------------------
## Build the Knowledge graph
# Write the Cognee config file of this run (models, endpoints, isolated storage)
def write_env():
    """Cognee config for this run: own storage folders, Ollama at OLLAMA_URL."""
    RUN.mkdir(parents=True, exist_ok=True)
    env = RUN / "eval.env"
    env.write_text(f"""STRUCTURED_OUTPUT_FRAMEWORK="BAML"
                    LLM_PROVIDER="ollama"
                    LLM_MODEL="{LLM}"
                    LLM_ENDPOINT="{OLLAMA_URL}"
                    LLM_API_KEY="ollama"
                    EMBEDDING_PROVIDER="ollama"
                    EMBEDDING_MODEL="{EMBED}"
                    EMBEDDING_ENDPOINT="{OLLAMA_URL}/api/embed"
                    EMBEDDING_DIMENSIONS="1024"
                    HUGGINGFACE_TOKENIZER="BAAI/bge-m3"
                    BAML_LLM_PROVIDER="ollama"
                    BAML_LLM_MODEL="{LLM}"
                    BAML_LLM_ENDPOINT="{OLLAMA_URL}/v1"
                    BAML_LLM_API_KEY="ollama"
                    CACHING=false
                    LOG_LEVEL=ERROR
                    BAML_LOG=off
                    COGNEE_SKIP_CONNECTION_TEST=true
                    ENABLE_BACKEND_ACCESS_CONTROL=false
                    DATA_ROOT_DIRECTORY="{RUN / 'cognee_data'}"
                    SYSTEM_ROOT_DIRECTORY="{RUN / 'cognee_system'}"
                    """, encoding="utf-8")
    return env


# Check whether a short name can be the acronym of a longer expression
def is_acronym(short, long_):
    """True if `short` (one word, mostly capitals) can be read in order inside `long_`, e.g. FUB / Front Underbody."""
    letters = re.sub(r"[^A-Z0-9]", "", short.upper())
    if " " in short.strip() or not 1 < len(letters) <= 8 or sum(c.isupper() for c in short) < len(letters) / 2:
        return False
    words = norm(long_).split()
    if len(words) < 2 or norm(long_)[0] != letters[0].lower():
        return False
    it = iter(norm(long_).replace(" ", ""))
    return all(c.lower() in it for c in letters)


# Merge duplicate entities and drop technical nodes from the raw Cognee graph
def clean_graph(nodes, edges, preferred=()):
    """Entity resolution after extraction.
    - "FUB (Front Underbody)", "Front Underbody (FUB)", "FUB" and "Front Underbody" become one entity.
      The kept name is an article title of the corpus if one matches, else the shortest name.
    - A name extracted under several types keeps its most frequent type.
    Returns (entities {name: type}, triplets [(src, rel, dst)], groups {name: [merged names]})."""
    raw = [(p.get("type"), (p.get("name") or "").strip()) for _, p in nodes]
    raw = [(t, n) for t, n in raw if t not in TECHNICAL_TYPES and n]
    by_id = {str(i): (p.get("type"), (p.get("name") or "").strip()) for i, p in nodes}

    parent = {}
    # Union-find: return the representative of the group a name belongs to
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    # Union-find: merge the groups of two names
    def union(a, b):
        parent[find(a)] = find(b)

    spelling = {}  # normalized -> first spelling seen
    expansions = defaultdict(set)  # acronym -> long forms seen with it
    pairs = []
    for _, name in raw:
        spelling.setdefault(norm(name), name)
        find(norm(name))
        m = re.fullmatch(r"(.+?)\s*\((.+)\)", name)
        if not m:
            continue
        x, y = m.group(1).strip(), m.group(2).strip()
        alias = re.match(r"(?:sous le nom de|appel[ée]e?s? |alias )\s*(.+)", y, re.I)
        if alias:  # "Logan (sous le nom de Tondar 90)": same object, two names
            for part in (x, alias.group(1).strip()):
                spelling.setdefault(norm(part), part)
                union(norm(part), norm(name))
            continue
        short, long_ = (x, y) if is_acronym(x, y) else (y, x) if is_acronym(y, x) else (None, None)
        if short and long_:  # a qualifier like "AVES (réalisé sur VC)" is not merged
            expansions[norm(short)].add(norm(long_))
            pairs.append((short, long_, name))
    for short, long_, name in pairs:
        for part in (short, long_):
            spelling.setdefault(norm(part), part)
        union(norm(long_), norm(name))
        longs = expansions[norm(short)]
        # one acronym, two meanings (EB = Engine Bay / Electrical Box): keep the acronym apart
        if all(l in norm(long_) or norm(long_) in l for l in longs):
            union(norm(short), norm(name))

    pref = {norm(p) for p in preferred}
    members = defaultdict(list)
    for k in list(parent):
        members[find(k)].append(k)
    canon = {}
    for root, ks in members.items():
        best = min(ks, key=lambda k: (k not in pref, "(" in spelling[k], len(k)))
        for k in ks:
            canon[k] = spelling[best]

    types = defaultdict(Counter)
    for t, n in raw:
        types[canon[norm(n)]][t] += 1
    entities = {n: cnt.most_common(1)[0][0] for n, cnt in types.items()}
    descriptions = {}
    for _, p in nodes:  # keep the longest description of each merged entity
        n, desc = (p.get("name") or "").strip(), (p.get("description") or "").strip()
        if desc and norm(n) in canon and len(desc) > len(descriptions.get(canon[norm(n)], "")):
            descriptions[canon[norm(n)]] = desc

    triplets = set()
    for e in edges:
        s, d, rel = by_id.get(str(e[0])), by_id.get(str(e[1])), e[2]
        if not s or not d or s[0] in TECHNICAL_TYPES or d[0] in TECHNICAL_TYPES:
            continue
        a, b = canon.get(norm(s[1])), canon.get(norm(d[1]))
        if a and b and a != b:
            triplets.add((a, rel, b))
    groups = {spelling_root: sorted({spelling[k] for k in ks})
              for spelling_root, ks in ((canon[ks[0]], ks) for ks in members.values()) if len(ks) > 1}
    return entities, sorted(triplets), groups, descriptions


# Read the Cognee graph, clean it and save it to graph.json
async def dump(build_s=None):
    """Read the Cognee graph, clean it and save data/eval_run/graph.json (no LLM call)."""
    from cognee.infrastructure.databases.graph import get_graph_engine
    nodes, edges = await (await get_graph_engine()).get_graph_data()
    entities, triplets, groups, descriptions = clean_graph(nodes, edges, preferred=load_questions()["corpus"])
    old = RUN / "graph.json"
    if build_s is None and old.exists():
        build_s = json.load(open(old, encoding="utf-8")).get("build_seconds")
    out = {"llm": LLM, "build_seconds": round(build_s) if build_s else None,
           "raw_nodes": len(nodes), "raw_edges": len(edges),
           "entities": entities, "triplets": triplets, "merged": groups, "descriptions": descriptions}
    old.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(entities)} entities ({len(descriptions)} with a description), {len(triplets)} triplets, "
          f"{len(groups)} merged groups, "
          f"types: {dict(Counter(entities.values()))}")


# Point Cognee to the config of this run and make schema_fr importable
def init_cognee():
    os.environ["COGNEE_ENV_FILE"] = str(write_env())
    sys.path.insert(0, str(ROOT / "knowledge_graph"))


# Erase the storage of this run, then build the knowledge graph from the corpus articles
async def build(args):
    init_cognee()
    import cognee
    from cognee import visualize_graph

    from schema_fr import EXTRACTION_PROMPT, GrapheEngipedia

    corpus = args.terms or load_questions()["corpus"]
    articles = load_articles(corpus)
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    t0 = time.time()
    for term, text in articles.items():
        await cognee.add(f"{term}\n\n{text}", dataset_name=DATASET)
    # One article at a time: a 4 GB GPU serves requests one by one, parallel calls time out
    await cognee.cognify(datasets=[DATASET], graph_model=GrapheEngipedia, custom_prompt=EXTRACTION_PROMPT, # pyright: ignore[reportArgumentType]
                         summary_method="from_extraction", data_per_batch=1)
    build_s = time.time() - t0
    print(f"graph built in {build_s:.0f}s", flush=True)

    await dump(build_s)
    await visualize_graph(str(RUN / "graph.html"), dataset=DATASET)


##-----------------------------------------------------------------------------------------------------------------------------------------------------
## Search the graph and score the answers

class CogneeSearch:
    """cognee.search on the graph built by `build`, on one event loop kept for all questions."""
    def __init__(self):
        init_cognee()
        import cognee
        from cognee import SearchType
        self.cognee, self.types, self.loop = cognee, SearchType, asyncio.new_event_loop()

    def __call__(self, question, mode, only_context=False):
        search_type, top_k = SEARCH_MODES[mode]
        res = self.loop.run_until_complete(self.cognee.search(
            query_text=question, query_type=getattr(self.types, search_type), datasets=[DATASET],
            system_prompt=ANSWER_PROMPT, top_k=top_k, only_context=only_context))
        parts = [getattr(r, "search_result", None) or (r.get("search_result") if isinstance(r, dict) else r)
                 for r in res]
        return "\n".join(str(x) for p in parts for x in (p if isinstance(p, (list, tuple)) else [p])).strip()


def ask(args):
    qs = load_questions()
    done = json.load(open(ANSWERS, encoding="utf-8")) if ANSWERS.exists() else {}
    search = CogneeSearch()
    for q in qs["questions"]:
        if args.only and q["id"] not in args.only:
            continue
        rec = done.setdefault(q["id"], {"question": q["question"], "expected": q["expected_answer"],
                                        "type": q["type"], "sources": q["source_articles"], "modes": {}})
        for mode in args.modes or DEFAULT_MODES:
            old = rec["modes"].get(mode)
            if old and not old.get("error") and not args.redo:  # failed calls are retried
                continue
            info = {}
            try:
                # what the LLM receives, kept to explain wins and losses
                info["context"] = search(q["question"], mode, only_context=True)
                t0 = time.time()
                info["answer"] = search(q["question"], mode) or "(no answer)"
                info["seconds"] = round(time.time() - t0, 1)
                info["context_chars"] = len(info["context"])
            except Exception as exc:  # keep going, the error is recorded and not scored
                info["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            rec["modes"][mode] = info
            print(f"{q['id']} {mode:13s} {info.get('error') or info['answer'][:90]!r}", flush=True)
            ANSWERS.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")


##-----------------------------------------------------------------------------------------------------------------------------------------------------
## Grade the answers and write the report
def judge(args):
    done = json.load(open(ANSWERS, encoding="utf-8"))
    for qid, rec in done.items():
        for mode, info in rec["modes"].items():
            if info.get("error") or ("note" in info and not args.redo):
                continue
            prompt = JUDGE_PROMPT.format(question=rec["question"], expected=rec["expected"], answer=info["answer"])
            try:
                v = json.loads(chat(JUDGE, "Tu es un évaluateur strict et impartial.", prompt, fmt="json"))
                if v.get("note") not in ("correct", "partiel", "faux"):
                    raise ValueError(f"unexpected grade: {v.get('note')!r}")
                info.update(note=v["note"], invente=bool(v.get("invente")), raison=v.get("raison", ""))
            except Exception as exc:  # left ungraded, run `judge` again
                print(f"{qid} {mode:13s} judge error: {exc}", flush=True)
                continue
            print(f"{qid} {mode:13s} {info['note']:8s} invented={info['invente']}", flush=True)
            ANSWERS.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    summarize(done)


def summarize(done):
    score = {"correct": 1.0, "partiel": 0.5, "faux": 0.0}
    recs = list(done.values())
    modes = [m for m in SEARCH_MODES if any(m in r["modes"] for r in recs)]
    # same questions for every mode: a question missing one grade is left out for all
    graded = {qid: r for qid, r in done.items() if all("note" in r["modes"].get(m, {}) for m in modes)}
    if not graded:
        print("No question is graded in every mode yet.")
        return

    def stats(rs, mode):
        xs = [r["modes"][mode] for r in rs]
        n = len(xs)
        return (100 * sum(score[x["note"]] for x in xs) / n, sum(x["note"] == "correct" for x in xs),
                sum(x["invente"] for x in xs), sum(x["seconds"] for x in xs) / n,
                sum(x["context_chars"] for x in xs) / n, n)

    lines = ["# Cognee search modes – evaluation results", "",
             f"Answer LLM: `{LLM}` · judge: `{JUDGE}` · embeddings: `{EMBED}` · "
             f"{len(graded)} questions scored, {len(done) - len(graded)} left out (error or not graded)", "",
             "Score: correct = 1, partial = 0.5, wrong = 0 (mean, in %). "
             "Correct: fully correct answers only.", "",
             "| Mode | top_k | Score | Correct | Invented facts | Mean time (s) | Mean context (chars) |",
             "|---|---|---|---|---|---|---|"]
    for m in modes:
        s, correct, invented, seconds, chars, n = stats(graded.values(), m)
        lines.append(f"| {m} | {SEARCH_MODES[m][1]} | {s:.0f} % | {correct}/{n} ({100 * correct / n:.0f} %) | "
                     f"{invented} | {seconds:.1f} | {chars:.0f} |")

    lines += ["", "## Score by question type", "", "| Type | n | " + " | ".join(modes) + " |",
              "|---|---|" + "---|" * len(modes)]
    for t in sorted({r["type"] for r in graded.values()}):
        rs = [r for r in graded.values() if r["type"] == t]
        lines.append(f"| {t} | {len(rs)} | " + " | ".join(f"{stats(rs, m)[0]:.0f} %" for m in modes) + " |")

    if BASELINE in modes:
        lines += ["", f"## Question by question, against {BASELINE}", "",
                  "| Mode | Better | Worse | Same |", "|---|---|---|---|"]
        for m in modes:
            if m == BASELINE:
                continue
            diffs = {qid: score[r["modes"][m]["note"]] - score[r["modes"][BASELINE]["note"]]
                     for qid, r in graded.items()}
            better = [q for q, d in diffs.items() if d > 0]
            worse = [q for q, d in diffs.items() if d < 0]
            lines.append(f"| {m} | {len(better)} ({', '.join(better) or '-'}) | "
                         f"{len(worse)} ({', '.join(worse) or '-'}) | {len(diffs) - len(better) - len(worse)} |")
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["build", "dump", "ask", "judge", "summary"])
    p.add_argument("--modes", nargs="*", choices=list(SEARCH_MODES))
    p.add_argument("--only", nargs="*", help="question ids, e.g. Q01 Q07")
    p.add_argument("--redo", action="store_true", help="recompute existing answers / scores")
    p.add_argument("--terms", nargs="*", help="build: only these articles (quick test)")
    a = p.parse_args()
    if a.step == "build":
        asyncio.run(build(a))
    elif a.step == "dump":  # redo the cleaning of an existing graph
        init_cognee()
        asyncio.run(dump())
    elif a.step == "ask":
        ask(a)
    elif a.step == "judge":
        judge(a)
    else:
        summarize(json.load(open(ANSWERS, encoding="utf-8")))