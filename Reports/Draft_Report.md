# Project Tracking: Knowledge Graph & GraphRAG – Engipedia (Renault Group)

## 1. Goal

Build a **knowledge graph** (KG) from Renault's internal technical articles, then exploit it with a **GraphRAG** approach (Retrieval-Augmented Generation built on top of the graph) to query this knowledge.

Concretely: create a KG for a RAG agent from a dataset of about 3,400 Engipedia articles.

## 2. Steps

1. **Define a graph schema.**
2. **Extract entities and relations** with NLP and LLM techniques (a priori using Cognee).
3. **Integrate agentic AI** for RAG purposes.
4. **Compare traditional RAG and GraphRAG** (performance, latency, etc.; criteria to be defined).

## 3. Data

- The dataset is a collection of **Engipedia** articles (Renault's internal wiki), provided as a JSON file (`engipedia.json`).

### Exploration

Exploration of the dataset with a Python script (`data_processing_scripts/explore_data.py`): categories, links, text length, etc.

#### Engipedia dataset: key figures

- **3,533 articles**, 80 categories, 4,072 links
- **Categories:** 525 articles have none, 631 have several. Sizes vary widely (median 21 articles, 9 categories above 100, 8 with 5 or fewer).
- **Text:** median 235 characters.
- **Links:** 98 % point to an existing article (73 links to 15 targets without an article). 1,182 articles are isolated, with no incoming or outgoing link.

**Observations so far:**
- The dataset already contains many categories, entities and links between entities.
- This is not enough to make a knowledge graph : need to reorganize the categories, name the links (relationships), complete the relationships... So as to build a proper Knowledge Graph Schema


The script explore_data_v2.py generates a HTML report with four tabs: categories → articles (multi-category and isolated articles flagged), multi-category articles, isolated articles, and link counts between categories.

**Categories**
- 81 entries: the 80 categories + "(none)".
- Names mix French and English, and some overlap or duplicate each other

**Multi-category articles (631)**
- 586 articles have 2 categories, 45 have 3.
  
These suggest categories to merge or to arrange hierarchically.

**Isolated articles**
- No incoming or outgoing link to another article of the corpus.

**Links between categories**
- 916 category pairs have at least 1 link; 221 have ≥ 5 and 30 have ≥ 20.

## 4. Cognee

Cognee is an open framework for building KGs and GraphRAG.

- Used for both KG creation and RAG queries (the AI agent part).
- Can run with a local LLM using Ollama: LLM and embeddings are both served by Ollama, no external API is used (so it's free and local).
- **Main functions:** `.add()`, `.cognify()`, `.visualize_graph()`, `.remember()`, `.improve()`, `.recall()`, `.forget()`, `.search()`.
- **Limitation:** entities and relations are detected automatically by the LLM, but the result is not precise or relevant enough. (Using an LLM to extract the entities and relationships means that the choice of the model and the computing power will directly impact the quality of the result)
- **Improvement:** use a graph model and/or an ontology.

- Cognee build at the same time the vectors, graph and relational databases.

An alternative of Cognee for building the Knowledge graph can be Neo4j : so Why cognee ?
--> seems to be the most used for GraphRAG applications, automatisation of the KG building (implies spending more time on the graphmodel and ontology and refining of the KG), LLM integrations for RAG and Graph queries

### Graph Model vs Ontology

|        | Graph Model                  | Ontology                                                                         |
| ------ | ---------------------------- | -------------------------------------------------------------------------------- |
| Format | Pydantic class               | RDF/OWL file                                                                     |
| When   | During extraction            | After extraction                                                                 |
| Role   | Limits what the LLM produces | Normalises and enriches the KG (hierarchy between entities, normalisation, etc.) |

**Graph model:** defines the structure of the graph, i.e. which types of entities and relationships are allowed. It constrains what the LLM can extract.

**Ontology:** a reference vocabulary of the domain: official entity names and the hierarchy between concepts (e.g. a Clio is a Vehicle). It is used to normalise and enrich the extracted entities.

### Use of Cognee to build knowledge graphs

**Structured-output failures and timeouts**. Without an explicit BAML configuration, the local LLM (Llama 3.1 8B via Ollama) often returned output that did not match the expected schema. Cognee logged warnings and retried the call, and the accumulated retries eventually ended in a timeout. Explicitly configuring BAML to use the local Ollama endpoint (BAML_LLM_PROVIDER, BAML_LLM_MODEL, BAML_LLM_ENDPOINT, BAML_LLM_API_KEY in .env) resolved this.

**Missing node descriptions**. Once extraction completed, some graph nodes still had null descriptions. Cognee’s default summary mode appears to run a separate summarization step (a second LLM call), which likely dropped them : the graph ended up with 0 entities. Setting summary_method="from_extraction" reuses the description generated during graph extraction, in a single LLM call per document, and fixed the issue.

### Choice of the LLM for extraction (`knowledge_graph/compare_llms.py`)

**Ollama context window.** The extraction prompt built by Cognee/BAML from `schema_fr.py` is about 5,300 tokens. On a small GPU (4 GB), Ollama loads models with a 4,096-token context by default and silently truncates the prompt: the schema and instructions are dropped, the model "chats" about the text, and BAML parses this into an empty graph *without raising an error*. Every model then looks like it "works" but extracts nothing. Fix: set `OLLAMA_CONTEXT_LENGTH=16384` for the Ollama server (`sudo systemctl edit ollama` → `Environment="OLLAMA_CONTEXT_LENGTH=16384"`). Larger GPUs get a larger default context, which can hide the problem.

**Comparison** (6 articles: Aidco, Iran Khodro, ITCU, PIMOF, CMF-B, TGA; strict prompt; 1 run each; 16k context; RTX 500 4 GB):

| Model | Valid graphs | Mean time (s) | Nodes | Relations | Remarks |
|---|---|---|---|---|---|
| ministral-3:3b | 6/6 | 36 | 2.0 | 0.0 | Never extracts relations |
| ministral-3:8b | 6/6 | 72 | 5.0 | 1.3 | Clean types, `composee_de` reversed |
| gemma3:4b | 6/6 | 28 | 6.7 | 2.7 | Fastest, but same entity under several types, wrong relations (Iran Khodro *fabrique* Aidco) |
| gemma3:12b | 6/6 | 56 | 5.0 | 1.5 | Only model with `Aidco composee_de Iran Khodro / SAIPA` in the right direction; still adds "Voir aussi" entities |
| llama3.1:8b | 6/6 | 41 | 3.5 | 1.8 | `composee_de` reversed, odd types (ITCU as Organisation) |
| qwen3:8b | 3/6 | 213 | 3.0 | 2.3 | Too slow (reasoning model): 2 timeouts, 1 empty, crash |

**Observations:**
- Node names are almost always copied from the text (85-100 %), so outright hallucination is rare; the errors are wrong **types**, duplicated entities and wrong **relation direction**.
- 3 of 4 models with relations reverse `composee_de`: the source/target meaning of this edge should be made explicit in the schema/prompt.
- Candidates: **gemma3:12b** (best quality, slower, does not fit in 4 GB VRAM) and **ministral-3:8b**. Small models (3b/4b) are not reliable enough. qwen3 is excluded.
- Sample is small (6 articles, 1 run): to be confirmed by building a graph on the evaluation corpus and scoring the answers to `data/eval/eval_questions.json` (45 questions, 38 articles).

### Second comparison, after the link fix (21 December)

**Changes.** `composee_de` (group → member) was the only composition edge pointing from the whole to its parts, and most models reversed it. It is replaced by `fait_partie_de_organisation` (member → group), and the prompt now contains a worked example. qwen3 is dropped, Gemma 4 is added, llama3.1:8b is kept as the reference.

Same 6 articles, 1 run each, 16k context, RTX 500 4 GB, 300 s limit per article. Means are over valid graphs only:

| Model | Valid graphs | Mean time (s) | Nodes | Relations | Aidco links | Remarks |
|---|---|---|---|---|---|---|
| ministral-3:3b | 6/6 | 40 | 2.7 | 1.3 | correct | Now extracts relations, but few |
| ministral-3:8b | 5/6 | 45 | 3.0 | 1.0 | correct | Clean, 1 timeout (TGA) |
| gemma3:4b | 6/6 | 50 | 6.5 | 4.2 | wrong | Many wrong relations and duplicated entities |
| gemma3:12b | 6/6 | 109 | 6.2 | 0.7 | correct | Slow, few relations |
| gemma4:e4b | 6/6 | 179 | 8.2 | 1.8 | correct | Most useful relations, still some duplicates, slow |
| gemma4:12b | 1/6 | 256 | 2.0 | 1.0 | no result | 5 timeouts on this GPU |
| llama3.1:8b | 6/6 | 56 | 3.8 | 1.3 | wrong | "Aidco fabrique SAIPA" |

**Limits.** Aidco is also the example given in the prompt, so it does not show that the fix generalises. Relations were judged by reading them. Part of the run was done on battery and during a download, so times are approximate.

### First end-to-end test (`knowledge_graph/demo_small_graph.py`)

Graph built with ministral-3:8b on 9 linked articles of the evaluation corpus (505 s), then 14 of the 45 evaluation questions asked with `GRAPH_COMPLETION`.

- **Answers** (compared by hand with the expected ones): 12 correct, 1 incomplete (Q13), 1 with an invented detail (Q07: "50 % chacune").
- **Graph errors:** duplicated entity (Logan / Tondar 90 / Logan (Tondar 90)), missing relation (Iran Khodro *fabrique* Logan), misleading relation (Renault Pars *fait_partie_de_organisation* Aidco, which only owns 49 %: the schema has no ownership edge).
- **Limit:** the retrieved context also contains the article text. The 51 % / 49 % shares are not in the graph, yet Q02 is answered correctly. The test therefore shows that the pipeline works, not that the graph improves the answers. Next: compare with a search that does not use the graph.
