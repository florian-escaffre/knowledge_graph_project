# Knowledge Graph & GraphRAG – Engipedia (Renault Group)

Final-year project of the Master Smart Data Science at ENSAI, carried out in partnership with Renault Group (academic year 2026-2027).

**Authors:** Florian Escaffre, Yasira Zafar

## Goal

Build a **knowledge graph** from Renault's internal technical articles, then exploit it with a **GraphRAG** approach (Retrieval-Augmented Generation built on top of the graph) to query this knowledge.

## Data

The dataset is a collection of **Engipedia** articles (Renault's internal wiki), provided as a JSON file.

> **The data is not included in this repo for confidentiality reasons.** The `data/` folder is ignored by git.

## Repository structure

```
.
├── data/                       # Dataset (not versioned), to be added locally
│   ├── engipedia_fr_store.json     # Original dataset
│   ├── exploration/                # Results of the EDA
    ├── eval/                       # Our set of questions to query the GraphRAG
    ├── eval_run/                   # Results of the evaluations
│   └── kg/                         # HTML visualizations of the graphs built from the dataset
|
├── data_processing_scripts/    # Exploratory data analysis (explore_data_v2.py)
|
├── knowledge_graph/            # Graph schema and scripts building a graph with cognee
│   ├── build_kg_cognee.py          # Cognee test build 
│   ├── build_kg_from_schema.py     # Test build following schema.py (few articles)
|   ├── compare_llms.py             # Compares Ollama LLMs on the extraction step (to complete)
|   ├── demo_small_graph.py
│   ├── eval_rag_vs_graph_rag.py    # build a graph, answer questions with RAG and graphRAG approach, and evaluates the results
│   ├── make_graph_explorer.py      # Visualization of the Graph
│   ├── schema.py                   # Pydantic graph model (node and relation types)
│   ├── schema_fr.py                # French graph model (that one is used because the data is in french)
│   ├── test_extraction.py          # Shows what is extracted from the article (before making the graph)
|   
├── agent/
    ├── app.py                      # Streamlit app : chatbot interface to query the graphRAG
│   └── graph_rag_agent.py          # Asks questions to an existing graph (GraphRAG)
|
├── Reports/
│   └── Draft_Report.md             # Draft of the report, with steps of work and reflexions
|
├── .env.example                # Configuration template
├── requirements.txt            # Python dependencies
└── README.md
```

## Installation and usage

The project runs fully locally: LLM and embeddings are served by [Ollama](https://ollama.com), no external API is used.

| Role       | Model            |
|------------|------------------|
| LLM        | `ministral-3:8b` |
| Embeddings | `bge-m3`         |

Two setups are described below:

- **[A. Onyxia](#a-onyxia-ssp-cloud)** — the setup actually used for the project (GPU service, no systemd).
- **[B. Local machine](#b-local-machine)** — standard Linux install.

Prerequisite in both cases: Python 3.12.5.

### A. Onyxia (SSP Cloud)

Everything is run from the Onyxia VS Code / terminal service. Persistent storage is `/home/onyxia/work`: anything outside it is lost when the service is deleted.

#### 1. Clone and Python environment

```bash
git clone -b bran <repo-url>
cd knowledge_graph_project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### 2. Install Ollama (once per new service)

```bash
sudo apt-get update && sudo apt-get install -y zstd pciutils
curl -fsSL https://ollama.com/install.sh | sh
```

`zstd` is required by the Ollama installer, `pciutils` lets it detect the GPU.

#### 3. Start the Ollama server

There is no systemd in the container, so the server is started by hand in the background. Models are stored in the persistent folder so they survive a service restart, and the context window is set to 8192 tokens:

```bash
OLLAMA_MODELS=/home/onyxia/work/ollama-models \
OLLAMA_CONTEXT_LENGTH=8192 \
nohup ollama serve > ~/work/ollama.log 2>&1 &
```

Wait a few seconds, then check it answers:

```bash
curl http://localhost:11434      # should answer "Ollama is running"
```

> After a service restart, only this step (and the warm-up below) has to be redone: Ollama is already installed in persistent storage only if you reinstall it, so if `ollama` is missing, redo step 2.

#### 4. Pull the models

```bash
ollama pull ministral-3:8b
ollama pull bge-m3
```

#### 5. Warm up the models

The first call loads the model in memory and can be slow. `keep_alive` keeps it loaded for 2 hours:

```bash
curl -s --max-time 300 http://localhost:11434/api/generate \
  -d '{"model": "ministral-3:8b", "prompt": "test", "stream": false, "keep_alive": "2h"}' | head -c 300

curl -s --max-time 300 http://localhost:11434/api/embed \
  -d '{"model": "bge-m3:latest", "input": "test", "keep_alive": "2h"}' | head -c 100

ollama ps    # both models should be listed
```

#### 6. Configuration

```bash
cp .env.example .env
```

Check that `.env` uses the two models above (see [Configuration reference](#configuration-reference)).

#### 7. Data

Upload the JSON dataset to `data/engipedia_fr_store.json`.

### B. Local machine

#### 1. Python environment

```bash
git clone -b bran <repo-url>
cd knowledge_graph_project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### 2. Ollama

Install Ollama (Linux):

```bash
sudo apt-get update && sudo apt-get install -y zstd
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable --now ollama
```

On macOS and Windows, use the installer from [ollama.com](https://ollama.com).

Check that it is running:

```bash
ollama --version
systemctl status ollama          # should be "active (running)"
curl http://localhost:11434      # should answer "Ollama is running"
```

Pull the models and warm them up (same commands as steps 4 and 5 of the Onyxia setup):

```bash
ollama pull ministral-3:8b
ollama pull bge-m3
```

#### 3. Configuration and data

```bash
cp .env.example .env
```

Place the JSON dataset in `data/engipedia_fr_store.json`.

### Configuration reference

`.env` points cognee to the local Ollama server. Variables that depend on the chosen models:

```dotenv
# LLM — Ollama
LLM_PROVIDER="ollama"
LLM_MODEL="ministral-3:8b"
LLM_ENDPOINT="http://localhost:11434"
LLM_API_KEY="ollama"

# Embeddings — Ollama
EMBEDDING_PROVIDER="ollama"
EMBEDDING_MODEL="bge-m3:latest"
EMBEDDING_ENDPOINT="http://localhost:11434/api/embed"
EMBEDDING_DIMENSIONS="1024"

# BAML (structured outputs)
STRUCTURED_OUTPUT_FRAMEWORK="BAML"
BAML_LLM_PROVIDER="ollama"
BAML_LLM_MODEL="ministral-3:8b"
BAML_LLM_ENDPOINT="http://localhost:11434/v1"
BAML_LLM_API_KEY="ollama"
```

`LLM_API_KEY="ollama"` is a dummy value required by cognee: Ollama does not need a real key.

> `EMBEDDING_DIMENSIONS` must match the embedding model (1024 for `bge-m3`). If you change the embedding model, rebuild the graph: vectors of different dimensions cannot be mixed.

### Troubleshooting

- `curl http://localhost:11434` fails: the server is not running, redo the "Start the Ollama server" step (check `~/work/ollama.log`).
- First request times out: the model was not loaded yet, redo the warm-up.
- `ollama ps` shows nothing: the models were unloaded after `keep_alive` expired, redo the warm-up.

## Evaluation: Cognee RAG vs GraphRAG

`knowledge_graph/eval_rag_vs_graph_rag.py` compares Cognee search modes on the questions in `data/eval/eval_questions.json`. It builds a graph from their corpus in `data/eval_run/`, asks each question, then has a second LLM grade the answers. All modes share the same graph, chunks, answer model and prompt.

| Mode | Cognee search type |
|---|---|
| `cognee_rag` (default, baseline) | `RAG_COMPLETION`: text chunks only |
| `cognee_graph` (default) | `GRAPH_COMPLETION`: GraphRAG |
| `cognee_hybrid` | `HYBRID_COMPLETION` |
| `cognee_cot` | `GRAPH_COMPLETION_COT` |
| `cognee_extend` | `GRAPH_COMPLETION_CONTEXT_EXTENSION` |
| `cognee_lucky` | `FEELING_LUCKY` |

Ollama must run with a 16k context (`OLLAMA_CONTEXT_LENGTH=16384`). `OLLAMA_URL` defaults to `http://localhost:11435`.

```bash
python knowledge_graph/eval_rag_vs_graph_rag.py build   # erases and rebuilds this run's graph
python knowledge_graph/eval_rag_vs_graph_rag.py ask     # add --modes <names> for other modes
python knowledge_graph/eval_rag_vs_graph_rag.py judge   # writes answers_cognee.json and summary_cognee.md
```

Set `EVAL_RUN=<folder>` to keep graph versions apart. `dump` re-exports `graph.json` from an existing graph without calling the LLM, and `make_graph_explorer.py` turns it into an offline `explorer.html`.