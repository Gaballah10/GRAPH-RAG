# GraphRAG: Knowledge Graph-Enhanced Retrieval-Augmented Generation

A Jupyter Notebook implementation of **GraphRAG**, a retrieval technique that goes beyond plain vector search by connecting document chunks in a **knowledge graph** and traversing it to collect richer, more complete context before answering a question.

![GraphRAG Screenshot](Screenshot%202026-12-07%20221504.png)

> Tip: renaming the image to something without spaces (for example `graphrag_overview.png`) makes the link simpler and more reliable. If you rename it, update the path above.

---

## Table of Contents

- [Overview](#overview)
- [When to Use It](#when-to-use-it)
- [Benefits](#benefits)
- [How It Works](#how-it-works)
- [Core Components](#core-components)
- [Key Parameters You Can Tune](#key-parameters-you-can-tune)
- [Getting Started](#getting-started)
- [Limitations](#limitations)
- [Project Structure](#project-structure)

---

## Overview

A standard RAG pipeline retrieves the top-k chunks most similar to the question. This works well when the answer sits in one place, but it struggles when the answer is **spread across several chunks** that don't individually look similar to the question.

GraphRAG solves this by:

1. Turning each document chunk into a **node**.
2. Linking related nodes with **weighted edges** (based on semantic similarity and shared concepts).
3. Starting from the most relevant chunks and **walking the graph** to pull in connected information, stopping as soon as the LLM judges the context sufficient.

---

## When to Use It

GraphRAG is a good fit when:

- Questions need **multi-hop reasoning** (connecting facts from different parts of a document).
- Documents are **long and interconnected** (research papers, legal texts, reports, technical manuals).
- Answers depend on **relationships between concepts**, not just keyword or semantic similarity.
- Plain vector search returns relevant chunks but **misses supporting context**.

It is probably **not** worth it when:

- Questions are simple and answered by a single chunk.
- Low latency or low cost matters more than answer completeness.
- Your dataset is small enough that a basic RAG already performs well.

---

## Benefits

| Benefit | Description |
|---|---|
| **Better multi-hop answers** | Follows connections between chunks to gather evidence from multiple places |
| **Richer context** | Pulls in related chunks that vector search alone would miss |
| **Smart stopping** | An LLM check after each step ends traversal once the answer is complete, avoiding unnecessary context |
| **Explainable retrieval** | The traversal path shows exactly which nodes were visited and in what order |
| **Tunable** | Graph density, edge weighting, and traversal behavior can all be adjusted |
| **Cleaner context** | Contextual compression keeps only the parts of each chunk relevant to the question |

---

## How It Works

```
Documents (PDF)
      |
      v
Split into chunks
      |
      v
Build Knowledge Graph
  - nodes      = chunks
  - embeddings = semantic vectors
  - concepts   = named entities (spaCy) + key concepts (LLM)
  - edges      = similarity above threshold, weighted by shared concepts
      |
      v
User question
      |
      v
Retrieve + compress top-k chunks (starting points)
      |
      v
Traverse the graph (Dijkstra-like, strongest connections first)
      |
      v
After each node: "Is the context enough to answer?"
      |
      +-- Yes --> return answer
      +-- No  --> keep exploring, then answer from collected context
```

---

## Core Components

### 1. `KnowledgeGraph`: builds the graph

| Method | Purpose |
|---|---|
| `build_graph` | Orchestrates the full pipeline: nodes, embeddings, concepts, edges |
| `_add_nodes` | Creates one node per document chunk |
| `_create_embeddings` | Converts chunk text into vectors |
| `_compute_similarities` | Builds the cosine-similarity matrix between all chunks |
| `_extract_concepts_and_entities` | Extracts named entities with spaCy and general concepts with an LLM, with caching |
| `_extract_concepts` | Runs concept extraction for all chunks in parallel with `ThreadPoolExecutor` |
| `_add_edges` | Connects nodes whose similarity exceeds the threshold |
| `_calculate_edge_weight` | Computes `weight = alpha * similarity + beta * normalized_shared_concepts` |
| `_lemmatize_concept` | Normalizes concepts (for example "networks" becomes "network") so they compare consistently |

### 2. `QueryEngine`: answers questions

| Method | Purpose |
|---|---|
| `query` | Public entry point: retrieve, traverse, answer, and report token usage and cost |
| `_retrieve_relevant_documents` | Fetches the top-k chunks and compresses them with an LLM extractor |
| `_expand_context` | Traverses the graph with a Dijkstra-like algorithm, prioritizing strong connections |
| `_create_answer_check_chain` / `_check_answer` | Asks the LLM whether the current context fully answers the question |

### 3. Structured output models

- `Concepts`: structured list of concepts returned by the LLM.
- `AnswerCheck`: structured `is_complete` flag and `answer` returned by the LLM.

---

## Key Parameters You Can Tune

| Parameter | Default | Effect |
|---|---|---|
| `chunk_size` / `chunk_overlap` | (set in the notebook) | Granularity of nodes; the most impactful setting |
| `edges_threshold` | `0.8` | Higher gives fewer, stronger edges; lower gives a denser graph with more noise |
| `alpha` | `0.7` | Weight of semantic similarity in edge weight |
| `beta` | `0.3` | Weight of shared concepts in edge weight |
| spaCy entity labels | `PERSON, ORG, GPE, WORK_OF_ART` | Which named entities become concepts |
| `k` (retriever) | `5` | Number of starting nodes for traversal |
| `max_context_length` | `4000` | Intended cap on context size (see Limitations) |
| LLM `temperature` | (set in the notebook) | Keep it near 0 for consistent answers |

Change one parameter at a time and compare results on a fixed set of test questions.

---

## Getting Started

### Prerequisites

- Python 3.9+
- An OpenAI API key (or another LLM and embedding provider supported by LangChain)

### Installation

```bash
git clone https://github.com/Gaballah10/GRAPH-RAG.git
cd GRAPH-RAG
pip install langchain langchain-openai langchain-community networkx spacy nltk scikit-learn tqdm faiss-cpu pypdf
python -m spacy download en_core_web_sm
```

Set your API key:

```bash
# Linux / macOS
export OPENAI_API_KEY="your-key"

# Windows (PowerShell)
$env:OPENAI_API_KEY="your-key"
```

### Run

1. Open `GraphRAG.ipynb` in Jupyter.
2. Run the cells in order: load the document, split it, build the graph, then create the `QueryEngine`.
3. Ask a question:

```python
answer, traversal_path, filtered_content = query_engine.query("Your question here")
```

> **Windows users:** replace `wget` in the data-download cell with Python's `urllib.request.urlretrieve(...)` or `curl`, since `wget` is not available by default.

---

## Limitations

- **Build cost:** concept extraction needs one LLM call per chunk.
- **Query cost and latency:** the answer check runs after every visited node.
- **Memory:** the similarity matrix grows quadratically (N x N) with the number of chunks.
- **`max_context_length`** is defined but not enforced in the current code.
- **Traversal order:** neighbors are added to the context as soon as they are discovered, rather than strictly in priority-queue order.
- **Not always better:** for simple questions, standard RAG is cheaper and often just as accurate.

---

## Project Structure

```
GRAPH-RAG/
├── GraphRAG.ipynb                          # Main notebook (graph building + querying)
├── Screenshot 2026-12-07 221504.png        # Overview image
└── README.md                               # This file
```

---

## Acknowledgements

This implementation follows the approach used in the open-source [RAG_TECHNIQUES](https://github.com/NirDiamant/RAG_TECHNIQUES) collection by Nir Diamant.
