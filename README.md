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
    ├── engipedia_fr_store.json     # Original dataset
    ├── exploration/                # Results of the EDA
    └── kg/                         # HTML visualizations of the graphs built from the dataset
├── data_processing_scripts/    # Exploratory data analysis (explore_data_v2.py)
├── knowledge_graph/            # Graph schema and scripts building a graph with cognee
    ├── schema.py                   # Pydantic graph model (node and relation types)
    ├── build_kg_cognee.py          # Cognee test build
    ├── build_kg_from_schema.py     # Test build following schema.py (few articles)
    └── compare_llms.py             # Compares Ollama LLMs on the extraction step (results in data/eval/llm_comparison/)
├── agent/
    └── graph_rag_agent.py          # Asks questions to an existing graph (GraphRAG)
├── Reports/                    
    └── Draft_Report.md             # Draft of the report, with steps of work and reflexions
├── .env.example                # Configuration template
├── requirements.txt            # Python dependencies
└── README.md
```

## Installation and usage

### Prerequisites

- Python 3.12.5
- [Ollama](https://ollama.com), running locally (LLM and embeddings are served by Ollama, no external API is used)

### 1. Python environment

```bash
git clone <repo-url>
cd knowledge_graph_project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Ollama

Install Ollama (Linux):

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

On macOS and Windows, use the installer from [ollama.com](https://ollama.com).

Check that it is running:

```bash
ollama --version
systemctl status ollama          # should be "active (running)"
curl http://localhost:11434      # should answer "Ollama is running"
```

If the service is not running:

```bash
sudo systemctl enable --now ollama
```

Pull the two models used by the project:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text:latest
```

### 3. Configuration

```bash
cp .env.example .env
```

The default `.env` points cognee to the local Ollama server:

```dotenv
# Use BAML for structured outputs  
STRUCTURED_OUTPUT_FRAMEWORK="BAML"  

# LLM — Ollama
LLM_PROVIDER="ollama"
LLM_MODEL="llama3.1:8b"
LLM_ENDPOINT="http://localhost:11434"
LLM_API_KEY="ollama"

# Embeddings — Ollama
EMBEDDING_PROVIDER="ollama"
EMBEDDING_MODEL="nomic-embed-text:latest"
EMBEDDING_ENDPOINT="http://localhost:11434/api/embed"
EMBEDDING_DIMENSIONS="768"
HUGGINGFACE_TOKENIZER="nomic-ai/nomic-embed-text-v1.5"

# BAML Configuration
BAML_LLM_PROVIDER="ollama"  
BAML_LLM_MODEL="llama3.1:8b"  
BAML_LLM_ENDPOINT="http://localhost:11434/v1"  
BAML_LLM_API_KEY="ollama"

COGNEE_SKIP_CONNECTION_TEST=true

CACHING=false
LOG_LEVEL=ERROR
BAML_LOG=off
```

`LLM_API_KEY="ollama"` is a dummy value required by cognee: Ollama does not need a real key.

### 4. Data

Place the JSON dataset file in `data/engipedia_fr_store.json`.

### 5. Run the scripts

Run all commands from the root of the repository.

To understand better the data, build a test graph with cognee, and query it:

```bash
python data_processing_scripts/explore_data_v2.py
python knowledge_graph/build_kg_from_schema.py   # test graph on a few articles
python agent/graph_rag_agent.py                  # questions on the existing graph
```

> **Warning:** `build_kg_from_schema.py` starts with `cognee.prune`, which **wipes all existing cognee data**. `graph_rag_agent.py` does not ingest anything: the graph must already exist, built with the same `.env`.
