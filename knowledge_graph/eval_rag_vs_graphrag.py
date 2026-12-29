"""
Does the knowledge graph improve the answers? Plain RAG vs GraphRAG on the 45 evaluation questions.

The same LLM and the same answer prompt are used in every mode; only the context changes:
    llm_only   no context (what the model knows by itself)
    rag        the k articles closest to the question (embedding search) = traditional RAG
    graph      only triplets from the knowledge graph (no article text)
    graph_rag  the RAG articles + the graph triplets
    cognee_rag / cognee_graph   cognee.search with RAG_COMPLETION / GRAPH_COMPLETION, as in agent/app.py
                                (Cognee's own prompts and retrieval: GRAPH_COMPLETION also passes chunk text)
The first four share one prompt, so only the context differs; the Cognee modes show the tool as it is used.
An LLM judge then compares each answer with the expected one.

Steps (from the project root; Ollama with a 16k context must be serving on OLLAMA_URL, see README):
    python knowledge_graph/eval_rag_vs_graphrag.py build    # Cognee graph on the 38 corpus articles (~40 min)
    python knowledge_graph/eval_rag_vs_graphrag.py ask      # 45 questions x 6 modes
    python knowledge_graph/eval_rag_vs_graphrag.py judge    # scores + summary.md
Uses its own Cognee storage (data/eval_run/), so no other graph is erased.
"""
import argparse
import asyncio
import json
import math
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
MODES = ["llm_only", "rag", "graph", "graph_rag", "cognee_rag", "cognee_graph"]
COGNEE_SEARCH = {"cognee_rag": "RAG_COMPLETION", "cognee_graph": "GRAPH_COMPLETION"}
RAG_K = 3
MAX_TRIPLETS = 60
MAX_DESCRIPTIONS = 25

# Cognee's own bookkeeping nodes: not knowledge, left out of the graph context
TECHNICAL_TYPES = {"DocumentChunk", "TextDocument", "TextSummary", "EntityType", "Entity",
                   "GrapheEngipedia", "NodeSet", "", None}

ANSWER_PROMPT = """Tu es un assistant de l'ingénierie Renault. Réponds en français, brièvement, à la question.
Utilise uniquement le contexte fourni. Si le contexte ne contient pas la réponse, réponds exactement :
"Information non disponible." N'invente aucun chiffre ni aucun nom."""

NO_CONTEXT_PROMPT = """Tu es un assistant de l'ingénierie Renault. Réponds en français, brièvement, à la question.
Si tu ne connais pas la réponse, réponds exactement : "Information non disponible." N'invente aucun chiffre ni aucun nom."""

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


# ---------------------------------------------------------------- helpers

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def load_questions():
    return json.load(open(QUESTIONS_FILE, encoding="utf-8"))


def load_articles(terms):
    data = json.load(open(DATA, encoding="utf-8"))
    by_term = {a["_term"]: a for a in data["entities"].values()}
    return {t: by_term[t]["_text"] for t in terms}


def chat(model, system, user, fmt=None, timeout=600):
    body = {"model": model, "stream": False, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if fmt:
        body["format"] = fmt
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def embed(texts):
    r = requests.post(f"{OLLAMA_URL}/api/embed", json={"model": EMBED, "input": texts}, timeout=600)
    r.raise_for_status()
    return r.json()["embeddings"]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1)


# ---------------------------------------------------------------- build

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
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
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
        if short:  # a qualifier like "AVES (réalisé sur VC)" is not merged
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


def init_cognee():
    os.environ["COGNEE_ENV_FILE"] = str(write_env())
    sys.path.insert(0, str(ROOT / "knowledge_graph"))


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
    await cognee.cognify(datasets=[DATASET], graph_model=GrapheEngipedia, custom_prompt=EXTRACTION_PROMPT,
                         summary_method="from_extraction", data_per_batch=1)
    build_s = time.time() - t0
    print(f"graph built in {build_s:.0f}s", flush=True)

    await dump(build_s)
    await visualize_graph(str(RUN / "graph.html"), dataset=DATASET)


# ---------------------------------------------------------------- retrieval

class Retriever:
    def __init__(self, corpus):
        self.articles = load_articles(corpus)
        self.terms = list(self.articles)
        self.doc_vecs = embed([f"{t}\n{x}" for t, x in self.articles.items()])
        g = json.load(open(RUN / "graph.json", encoding="utf-8"))
        self.entities = g["entities"]
        self.descriptions = g.get("descriptions", {})
        self.names = list(self.entities)
        self.ent_vecs = embed(self.names) if self.names else []
        self.adj = defaultdict(list)
        for s, r, d in g["triplets"]:
            self.adj[s].append((s, r, d))
            self.adj[d].append((s, r, d))

    def rag(self, q_vec):
        ranked = sorted(zip(self.terms, self.doc_vecs), key=lambda x: -cosine(q_vec, x[1]))[:RAG_K]
        terms = [t for t, _ in ranked]
        return terms, "\n\n".join(f"### {t}\n{self.articles[t]}" for t in terms)

    def graph(self, question, q_vec):
        nq = f" {norm(question)} "
        seeds = [n for n in self.names if len(norm(n)) > 1 and f" {norm(n)} " in nq]
        by_sim = sorted(zip(self.names, self.ent_vecs), key=lambda x: -cosine(q_vec, x[1]))
        seeds += [n for n, v in by_sim[:5] if cosine(q_vec, v) > 0.45 and n not in seeds]
        lines, seen = [], set()
        frontier = list(seeds)
        for _hop in range(2):
            nxt = []
            for n in frontier:
                for t in self.adj.get(n, []):
                    if t not in seen:
                        seen.add(t)
                        lines.append(t)
                        nxt += [x for x in (t[0], t[2]) if x != n]
            frontier = nxt
        lines = lines[:MAX_TRIPLETS]
        out = [f"{s} [{self.entities.get(s, '?')}] --{r}--> {d} [{self.entities.get(d, '?')}]" for s, r, d in lines]
        linked = {x for s, _, d in lines for x in (s, d)}
        out += [f"{n} [{self.entities[n]}]" for n in seeds if n not in linked]
        # descriptions: seeds first, then their neighbours
        described = [n for n in dict.fromkeys(seeds + [x for s, _, d in lines for x in (s, d)])
                     if self.descriptions.get(n)][:MAX_DESCRIPTIONS]
        if described:
            out += ["", "Descriptions :"] + [f"- {n} : {self.descriptions[n][:250]}" for n in described]
        return seeds, "\n".join(out)


class CogneeSearch:
    """cognee.search on the graph built by `build`, on one event loop kept for all questions."""
    def __init__(self):
        os.environ["COGNEE_ENV_FILE"] = str(RUN / "eval.env")
        import cognee
        from cognee import SearchType
        self.cognee, self.types, self.loop = cognee, SearchType, asyncio.new_event_loop()

    def __call__(self, question, mode):
        res = self.loop.run_until_complete(self.cognee.search(
            query_text=question, query_type=getattr(self.types, COGNEE_SEARCH[mode]), datasets=[DATASET]))
        parts = [getattr(r, "search_result", None) or (r.get("search_result") if isinstance(r, dict) else r)
                 for r in res]
        return "\n".join(str(x) for p in parts for x in (p if isinstance(p, (list, tuple)) else [p])).strip()


def ask(args):
    qs = load_questions()
    retr = Retriever(qs["corpus"])
    path = RUN / "answers.json"
    done = json.load(open(path, encoding="utf-8")) if path.exists() else {}
    modes = args.modes or MODES
    cognee_search = CogneeSearch() if any(m in COGNEE_SEARCH for m in modes) else None
    for q in qs["questions"]:
        if args.only and q["id"] not in args.only:
            continue
        rec = done.setdefault(q["id"], {"question": q["question"], "expected": q["expected_answer"],
                                        "type": q["type"], "sources": q["source_articles"], "modes": {}})
        q_vec = embed([q["question"]])[0]
        for mode in modes:
            if mode in rec["modes"] and not args.redo:
                continue
            info = {}
            if mode in COGNEE_SEARCH:
                t0 = time.time()
                try:
                    answer = cognee_search(q["question"], mode) or "(no answer)"
                except Exception as exc:
                    answer = f"ERREUR {type(exc).__name__}: {str(exc)[:200]}"
                info.update(answer=answer, seconds=round(time.time() - t0, 1))
                rec["modes"][mode] = info
                print(f"{q['id']} {mode:12s} {info['seconds']:5.1f}s  {answer[:90]!r}", flush=True)
                path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
                continue
            if mode == "llm_only":
                system, ctx = NO_CONTEXT_PROMPT, ""
            else:
                system, parts = ANSWER_PROMPT, []
                if mode in ("rag", "graph_rag"):
                    terms, text = retr.rag(q_vec)
                    info["retrieved_articles"] = terms
                    info["source_found"] = all(s in terms for s in q["source_articles"])
                    parts.append(f"Articles :\n{text}")
                if mode in ("graph", "graph_rag"):
                    seeds, text = retr.graph(q["question"], q_vec)
                    info["seed_entities"] = seeds
                    info["triplets"] = text.count("\n") + 1 if text else 0
                    parts.append(f"Graphe de connaissances (entité [type] --relation--> entité [type]) :\n{text or '(vide)'}")
                ctx = "\n\n".join(parts)
            user = f"{ctx}\n\nQuestion : {q['question']}" if ctx else q["question"]
            t0 = time.time()
            try:
                answer = chat(LLM, system, user)
            except Exception as exc:  # keep going, the error is recorded
                answer = f"ERREUR {type(exc).__name__}: {str(exc)[:200]}"
            info.update(answer=answer, seconds=round(time.time() - t0, 1), context_chars=len(ctx))
            rec["modes"][mode] = info
            print(f"{q['id']} {mode:9s} {info['seconds']:5.1f}s  {answer[:90]!r}", flush=True)
            path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- judge

def judge(args):
    path = RUN / "answers.json"
    done = json.load(open(path, encoding="utf-8"))
    for qid, rec in done.items():
        for mode, info in rec["modes"].items():
            if "note" in info and not args.redo:
                continue
            prompt = JUDGE_PROMPT.format(question=rec["question"], expected=rec["expected"], answer=info["answer"])
            try:
                v = json.loads(chat(JUDGE, "Tu es un évaluateur strict et impartial.", prompt, fmt="json"))
                info["note"] = v.get("note", "faux") if v.get("note") in ("correct", "partiel", "faux") else "faux"
                info["invente"] = bool(v.get("invente"))
                info["raison"] = v.get("raison", "")
            except Exception as exc:
                info["note"], info["invente"], info["raison"] = "faux", False, f"judge error: {exc}"
            print(f"{qid} {mode:9s} {info['note']:8s} invente={info['invente']}", flush=True)
            path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    summarize(done)


def summarize(done):
    score = {"correct": 1.0, "partiel": 0.5, "faux": 0.0}
    modes = [m for m in MODES if any(m in r["modes"] for r in done.values())]
    types = sorted({r["type"] for r in done.values()})

    def stats(recs, mode):
        xs = [r["modes"][mode] for r in recs if mode in r["modes"] and "note" in r["modes"][mode]]
        if not xs:
            return None
        return (sum(score[x["note"]] for x in xs) / len(xs), sum(x["note"] == "correct" for x in xs),
                sum(x["invente"] for x in xs), sum(x["seconds"] for x in xs) / len(xs), len(xs))

    recs = list(done.values())
    lines = ["# Plain RAG vs GraphRAG – evaluation results", "",
             f"Answer LLM: `{LLM}` · judge: `{JUDGE}` · embeddings: `{EMBED}` · RAG k={RAG_K} · "
             f"{len(recs)} questions", "",
             "Score: correct = 1, partial = 0.5, wrong = 0 (mean, in %).", "",
             "| Mode | Score | Correct | Invented facts | Mean time (s) |", "|---|---|---|---|---|"]
    for m in modes:
        s = stats(recs, m)
        if s:
            lines.append(f"| {m} | {100 * s[0]:.0f} % | {s[1]}/{s[4]} | {s[2]} | {s[3]:.1f} |")
    lines += ["", "## Score by question type", "", "| Type | n | " + " | ".join(modes) + " |",
              "|---|---|" + "---|" * len(modes)]
    for t in types:
        rs = [r for r in recs if r["type"] == t]
        cells = []
        for m in modes:
            s = stats(rs, m)
            cells.append(f"{100 * s[0]:.0f} %" if s else "–")
        lines.append(f"| {t} | {len(rs)} | " + " | ".join(cells) + " |")
    rag_hits = [r["modes"]["rag"]["source_found"] for r in recs if "rag" in r["modes"] and r["sources"]]
    if rag_hits:
        lines += ["", f"RAG retrieval: all source articles in the top {RAG_K} for "
                      f"{sum(rag_hits)}/{len(rag_hits)} questions."]
    lines += ["", "## Questions where the modes disagree", "",
              "| Q | Type | " + " | ".join(modes) + " |", "|---|---|" + "---|" * len(modes)]
    for qid, r in done.items():
        notes = [r["modes"].get(m, {}).get("note", "–") for m in modes]
        if len(set(notes)) > 1:
            lines.append(f"| {qid} | {r['type']} | " + " | ".join(notes) + " |")
    (RUN / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["build", "dump", "ask", "judge", "summary"])
    p.add_argument("--modes", nargs="*", choices=MODES)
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
        summarize(json.load(open(RUN / "answers.json", encoding="utf-8")))
