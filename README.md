# Multimodal Semantic RAG — Beginner's Guide

> A beginner-friendly walkthrough of what this project is, which SDKs it uses, and how each piece fits together.

---

## Table of Contents
1. [What is this project?](#1-what-is-this-project)
2. [Key concepts (for newcomers)](#2-key-concepts-for-newcomers)
3. [Which SDKs / libraries does it use?](#3-which-sdks--libraries-does-it-use)
4. [How the system works (end-to-end)](#4-how-the-system-works-end-to-end)
5. [Project structure](#5-project-structure)
6. [Code walkthrough](#6-code-walkthrough)
7. [Installation](#7-installation)
8. [Usage](#8-usage)
9. [Running with Docker](#9-running-with-docker)
10. [Glossary](#10-glossary)
11. [Future improvements](#11-future-improvements)

---

## 1. What is this project?

This project is a **Multimodal Semantic RAG** system.

Break that name down:

- **RAG = Retrieval-Augmented Generation.** Instead of asking an LLM (like Gemini or GPT) a question from its own memory, RAG first *retrieves* relevant chunks of your own documents, then *feeds them* to the LLM as context so the answer is grounded in your data.
- **Semantic** means chunks are split based on *meaning* (using embeddings), not just by fixed character counts.
- **Multimodal** means the system understands more than just text — it also reads **images** and **tables** inside your PDFs.

So in plain English:

> You give it PDF documents → it reads the text, looks at the pictures, and understands the tables → you ask questions → it gives answers grounded in all three kinds of content.

This is not a fully autonomous "agent" (no tool-calling loop or planning). It is a **multimodal RAG pipeline**: a fixed sequence of steps. Many people call this an "agent" loosely because it can interpret images and tables, but technically it's a retrieval pipeline, not an agentic system.

---

## 2. Key concepts (for newcomers)

If you are new to this space, here are the ideas you need:

| Concept | Plain-English explanation |
|---|---|
| **LLM** | Large Language Model — the brain (Gemini 1.5 Flash here). Generates text. |
| **Embedding** | A list of numbers representing the *meaning* of a chunk of text. Similar meanings → similar numbers. |
| **Vector database / Vector Store** | A database that stores embeddings so you can quickly find "the most similar chunks to my question." |
| **Chunk / Node** | A small piece of a document (a paragraph, a table summary, an image summary). |
| **Retrieval** | Finding the top-K most relevant chunks for a user question. |
| **Reranking** | Taking those K chunks and using an LLM to reorder them by true relevance (catches cases where embedding similarity was misleading). |
| **Synthesis** | The LLM writes a final answer using the top-ranked chunks as context. |
| **Multimodal** | The model can understand non-text inputs (images, tables). |

---

## 3. Which SDKs / libraries does it use?

This is the answer to your main question. The project does **not** use Anthropic or OpenAI SDKs. It uses:

### Core framework
- **[LlamaIndex](https://docs.llamaindex.ai/)** (`llama_index==0.12.3`) — the main RAG framework. It provides the splitter, vector index, retriever, reranker, and query engine.

### Document parsing
- **[LlamaParse](https://github.com/run-llama/llama_parse)** (`llama_parse==0.5.17`) — a cloud service from LlamaIndex that converts PDFs to clean Markdown. Requires `LLAMA_CLOUD_API_KEY`.

### LLM + Embeddings (Google)
- **`google.generativeai`** — Google's official Gemini Python SDK. Used directly to summarize images.
- **`llama_index.llms.gemini.Gemini`** — LlamaIndex's wrapper around Gemini, used for text completion + reranking.
- **`llama_index.embeddings.gemini.GeminiEmbedding`** — Gemini's `text-embedding-004` model for vector embeddings.

The two Gemini models used:
- **`models/gemini-1.5-flash`** — LLM (text generation, image understanding, reranking)
- **`models/text-embedding-004`** — embedding model

### PDF processing
- **PyMuPDF (`fitz`)** — extracts **images** from PDFs.
- **Camelot** (`camelot_py`) — extracts **tables** from PDFs into pandas DataFrames.
- **Ghostscript** — required by Camelot for PDF rendering.
- **Pillow (PIL)** — image loading and saving.

### Misc
- **python-dotenv** — loads API keys from `.env`.
- **argparse, logging, glob, pathlib** — Python standard library.

---

## 4. How the system works (end-to-end)

Here is the full pipeline, step by step:

```
                  ┌─────────────────────────────────┐
                  │   1. Input PDF document(s)      │
                  └────────────────┬────────────────┘
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        │                          │                          │
        ▼                          ▼                          ▼
 ┌──────────────┐         ┌─────────────────┐        ┌────────────────┐
 │  TEXT        │         │  IMAGES         │        │  TABLES        │
 │  LlamaParse  │         │  PyMuPDF        │        │  Camelot       │
 │  → Markdown  │         │  → PNG files    │        │  → DataFrames  │
 └──────┬───────┘         └────────┬────────┘        └───────┬────────┘
        │                          │                         │
        ▼                          ▼                         ▼
 ┌──────────────┐         ┌────────────────┐        ┌────────────────┐
 │ Semantic     │         │ Gemini Vision  │        │ Gemini LLM     │
 │ Splitter     │         │ summarizes     │        │ summarizes     │
 │ (LlamaIndex) │         │ each image     │        │ each table     │
 └──────┬───────┘         └────────┬───────┘        └───────┬────────┘
        │                          │                         │
        └──────────────────────────┴─────────────────────────┘
                                   │
                                   ▼
                  ┌──────────────────────────────┐
                  │ All chunks → text-embedding-004 │
                  │ → stored in VectorStoreIndex  │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
              ┌────────────────────────────────────┐
              │  User asks a question              │
              │  ↓                                  │
              │  Retrieve top-10 similar chunks    │
              │  ↓                                  │
              │  LLMRerank → keep top 3            │
              │  ↓                                  │
              │  Gemini synthesizes the answer     │
              └────────────────────────────────────┘
```

**Key insight:** images and tables are **converted to text summaries** before being embedded. So the vector store only contains text — but that text describes visual and tabular content too. This is what makes the retrieval "multimodal" even though the underlying index is text-based.

---

## 5. Project structure

```
multimodal-semantic-RAG/
├── src/
│   ├── main.py         # Entry point: argparse + interactive query loop
│   └── tools.py        # All logic: DocProcessor, QueryEngine, Logger
├── data/
│   ├── input/          # Put your PDFs here
│   └── output/         # Demo outputs
├── assets/
│   └── Workflow.png    # Architecture diagram
├── requirements.txt
├── Dockerfile
├── sample.env          # Template for .env
└── .env                # Your real API keys (gitignored)
```

---

## 6. Code walkthrough

The whole project is just **two files**.

### `src/main.py`
The CLI entry point:
1. Parses `--InputPath` and optional `--Query` args.
2. Builds a `QueryEngine`.
3. Lists supported PDFs in the input path.
4. Builds the recursive retriever (this is where all the heavy work happens — parsing, summarizing, embedding).
5. Enters an **interactive loop**: keeps prompting the user for queries and prints answers.

### `src/tools.py`
Contains three classes:

**`DocProcessor`** — handles document ingestion:
- `retrieve_or_prompt_api_key()` — loads keys from `.env` or asks interactively.
- `get_semantic_nodes()` — LlamaParse → SemanticSplitter → text nodes.
- `extract_tables_from_files()` / `get_table_summaries()` / `get_table_nodes()` — Camelot extracts tables → Gemini summarizes each as text → wrapped in `TextNode`.
- `extract_images_from_files()` / `get_image_summaries()` / `get_image_nodes()` — PyMuPDF extracts images → Gemini Vision describes each → wrapped in `TextNode`.
- Has rate-limit handling: pauses 60 seconds every 15 calls (Gemini free tier limit).

**`QueryEngine`** — builds the final query system:
- `build_recursive_retriever()` — combines all node types into a single `VectorStoreIndex`, attaches a retriever (top-10), an `LLMRerank` postprocessor (top-3), and a response synthesizer.

**`Logger`** — file-based logging utility.

---

## 7. Installation

### Prerequisites
- Python 3.10+
- **Ghostscript** installed on your system (Camelot needs it for PDF rendering).
  - macOS: `brew install ghostscript`
  - Ubuntu: `sudo apt install ghostscript`
- A **Google API key** with Gemini access — get one at https://aistudio.google.com/apikey
- A **LlamaCloud API key** — sign up at https://cloud.llamaindex.ai/

### Steps
```bash
git clone <this-repo>
cd multimodal-semantic-RAG

# Create a virtualenv (recommended)
python -m venv venv
source venv/bin/activate          # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Then create a `.env` file in the project root:
```env
LLAMA_CLOUD_API_KEY=your_llamacloud_key_here
GOOGLE_API_KEY=your_google_key_here
```

(If you skip this, the script will prompt you for the keys at runtime.)

---

## 8. Usage

Place your PDFs in `data/input/` (or anywhere). Then run:

```bash
cd src/
python main.py --InputPath "../data/input/*.pdf"
```

You will be dropped into an interactive prompt:
```
Enter your query: What are the main types of solar cells described in the report?

Here is the response:
<the model's answer here>
```

Type questions, press Enter, get answers. `Ctrl+C` to exit.

To run a single query non-interactively:
```bash
python main.py --InputPath "../data/input/*.pdf" --Query "Summarize Table 2"
```

---

## 9. Running with Docker

```bash
docker build -t multimodal-rag .
docker run -it --env-file .env -v $(pwd)/data:/data multimodal-rag /data/input/
```

---

## 10. Glossary

- **RAG** — Retrieval-Augmented Generation.
- **Embedding** — numeric vector representing meaning.
- **Node** — LlamaIndex's term for a chunk of content + metadata.
- **Vector Index** — collection of nodes searchable by embedding similarity.
- **Top-K** — the K most similar chunks returned by the retriever.
- **Reranker** — second-stage filter that re-scores retrieved chunks using an LLM.
- **Synthesizer** — component that turns retrieved chunks + the question into a final answer.

---

## 11. Future improvements

Listed by the original author:
- Support file types beyond PDF
- Retrieval performance evaluation
- Support open-source LLMs (e.g., Llama 3)
- Support other vector DBs (Pinecone, Weaviate, Qdrant, …)
- Support other rerankers (Cohere, Jina, …)
- Explore **GraphRAG** and **AgenticRAG**
- Cloud deployment

---

## Quick TL;DR

> **Stack:** LlamaIndex (RAG framework) + Google Gemini (LLM + embeddings + vision) + LlamaParse (PDF→Markdown) + PyMuPDF (images) + Camelot (tables).
>
> **What it does:** Reads PDFs including their images and tables, turns everything into searchable text chunks, lets you ask questions in natural language, and answers using the most relevant chunks.
