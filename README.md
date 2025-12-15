# Multimodal Semantic RAG — Beginner's Guide

> A beginner-friendly walkthrough of what this project is, which SDKs it uses, and how each piece fits together.

---

## Table of Contents
1. [What is this project?](#1-what-is-this-project)
2. [Key concepts (for newcomers)](#2-key-concepts-for-newcomers)
3. [Which SDKs / libraries does it use?](#3-which-sdks--libraries-does-it-use)
4. [How the system works (end-to-end)](#4-how-the-system-works-end-to-end)
5. [Project structure](#5-project-structure)
6. [Installation](#6-installation)
7. [Usage](#7-usage)
8. [Running with Docker](#8-running-with-docker)
9. [Glossary](#9-glossary)
10. [Future improvements](#10-future-improvements)

---

## 1. What is this project?

This project is a **Multimodal Semantic RAG** system built on **LangChain** and **OpenAI GPT**.

Break that name down:

- **RAG = Retrieval-Augmented Generation.** Instead of asking an LLM a question from its own memory, RAG first *retrieves* relevant chunks of your own documents, then *feeds them* to the LLM as context so the answer is grounded in your data.
- **Semantic** means chunks are split based on *meaning* (using embeddings), not by fixed character counts.
- **Multimodal** means the system understands more than just text — it also reads **images** and **tables** inside your PDFs.

So in plain English:

> You give it PDF documents → it reads the text, looks at the pictures, and understands the tables → you ask questions → it gives answers grounded in all three kinds of content.

This is not an autonomous agent (no tool-calling loop or planning). It is a **multimodal RAG pipeline** wired as a LangChain LCEL chain: a fixed sequence of steps from retrieval → rerank → synthesis.

---

## 2. Key concepts (for newcomers)

If you are new to this space, here are the ideas you need:

| Concept | Plain-English explanation |
|---|---|
| **LLM** | Large Language Model — the brain (OpenAI **GPT-4o-mini** here). Generates text and reads images. |
| **Embedding** | A list of numbers representing the *meaning* of a chunk of text. Similar meanings → similar numbers. |
| **Vector Store** | A store of embeddings so you can quickly find "the most similar chunks to my question." Here it's LangChain's in-memory vector store. |
| **Document / Chunk** | A small piece of content (a paragraph, a table summary, an image summary) wrapped as a LangChain `Document`. |
| **Retrieval** | Finding the top-K most relevant chunks for a user question. |
| **Reranking** | Taking those K chunks and using an LLM to reorder them by true relevance — catches cases where embedding similarity was misleading. |
| **Synthesis** | The LLM writes a final answer using the top-ranked chunks as context. |
| **Multimodal** | The model can understand non-text inputs (images, tables). |
| **LCEL** | LangChain Expression Language — the `retriever | prompt | llm | parser` pipe syntax used to build the chain. |

---

## 3. Which SDKs / libraries does it use?

The project is built on the **LangChain** ecosystem with **OpenAI** as the LLM/embeddings provider.

### Core framework — LangChain
- **`langchain`** — main package (retrievers, compressors).
- **`langchain-core`** — `Document`, `InMemoryVectorStore`, `ChatPromptTemplate`, `StrOutputParser`, `RunnablePassthrough`, `HumanMessage`.
- **`langchain-community`** — `PyMuPDFLoader` for loading PDF text.
- **`langchain-openai`** — `ChatOpenAI` (chat + vision) and `OpenAIEmbeddings`.
- **`langchain-experimental`** — `SemanticChunker` (meaning-based splitter).

### LLM + Embeddings — OpenAI
- **`gpt-4o-mini`** — used for three jobs:
  - Text generation (final answer synthesis)
  - Vision (summarizing images extracted from PDFs)
  - Reranking (scoring retrieved chunks)
- **`text-embedding-3-small`** — embedding model used both for semantic chunking and for vector search.

### PDF processing
- **`PyMuPDFLoader`** (via `langchain-community`) — loads PDF **text** page-by-page.
- **PyMuPDF (`fitz`)** — extracts **raw images** from PDFs.
- **Camelot** (`camelot_py`) — extracts **tables** from PDFs into pandas DataFrames.
- **Ghostscript** — required by Camelot for PDF rendering.
- **Pillow (PIL)** — image loading and saving.

### Retrieval stack
- **`InMemoryVectorStore`** — simple in-process vector index (no external DB needed).
- **`LLMListwiseRerank`** + **`ContextualCompressionRetriever`** — LLM-based reranker that re-scores the top-K retrievals and keeps only the top 3.

### Misc
- **python-dotenv** — loads `OPENAI_API_KEY` from `.env`.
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
 │ PyMuPDFLoader│         │  PyMuPDF        │        │  Camelot       │
 │  → pages     │         │  → PNG files    │        │  → DataFrames  │
 └──────┬───────┘         └────────┬────────┘        └───────┬────────┘
        │                          │                         │
        ▼                          ▼                         ▼
 ┌──────────────┐         ┌────────────────┐        ┌────────────────┐
 │ Semantic     │         │ GPT-4o-mini    │        │ GPT-4o-mini    │
 │ Chunker      │         │ vision         │        │ summarizes     │
 │ (LangChain)  │         │ summarizes     │        │ each table     │
 │              │         │ each image     │        │ (HTML → text)  │
 └──────┬───────┘         └────────┬───────┘        └───────┬────────┘
        │                          │                         │
        └──────────────────────────┴─────────────────────────┘
                                   │
                                   ▼
                  ┌─────────────────────────────────────┐
                  │ All Documents → text-embedding-3-small│
                  │ → InMemoryVectorStore (LangChain)   │
                  └──────────────┬──────────────────────┘
                                 │
                                 ▼
              ┌──────────────────────────────────────┐
              │  User asks a question                │
              │  ↓                                   │
              │  Retrieve top-10 similar Documents   │
              │  ↓                                   │
              │  LLMListwiseRerank → keep top 3      │
              │  ↓                                   │
              │  LCEL chain: prompt | GPT-4o-mini    │
              │           | StrOutputParser           │
              │  ↓                                   │
              │  Final grounded answer               │
              └──────────────────────────────────────┘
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
├── data_images/        # Auto-created: extracted PDF images (gitignored)
├── assets/
│   └── Workflow.png    # Architecture diagram
├── requirements.txt
├── Dockerfile
├── sample.env          # Template for .env
└── .env                # Your real API key (gitignored)
```

---

## 6. Installation

### Prerequisites
- Python 3.10+
- **Ghostscript** installed on your system (Camelot needs it for PDF rendering).
  - macOS: `brew install ghostscript`
  - Ubuntu: `sudo apt install ghostscript`
- An **OpenAI API key** — get one at https://platform.openai.com/api-keys

### Steps
```bash
git clone https://github.com/Rajgupta36/mux-rag.git
cd mux-rag

# Create a virtualenv (recommended)
python -m venv venv
source venv/bin/activate          # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Then create a `.env` file in the project root:
```env
OPENAI_API_KEY=sk-...your-key-here...
```

(If you skip this, the script will prompt you for the key at runtime via `getpass`.)

---

## 7. Usage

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

## 8. Running with Docker

```bash
docker build -t multimodal-rag .
docker run -it --env-file .env -v $(pwd)/data:/data multimodal-rag /data/input/
```

---

## 9. Glossary

- **RAG** — Retrieval-Augmented Generation.
- **Embedding** — numeric vector representing meaning.
- **Document** — LangChain's wrapper for a chunk of content + metadata.
- **Vector Store** — collection of documents searchable by embedding similarity.
- **Top-K** — the K most similar chunks returned by the retriever.
- **Reranker** — second-stage filter that re-scores retrieved chunks using an LLM (here: `LLMListwiseRerank`).
- **LCEL** — LangChain Expression Language; the `|`-pipe syntax for composing chains.
- **Synthesizer** — the LLM step at the end of the chain that turns retrieved chunks + the question into a final answer.

---

## 10. Future improvements

- Support file types beyond PDF (DOCX, HTML, Markdown).
- Retrieval performance evaluation (RAGAS, custom test sets).
- Swap `InMemoryVectorStore` for a persistent backend (Pinecone, Weaviate, Qdrant, PGVector).
- Try alternative rerankers (Cohere Rerank, Jina, BGE).
- Migrate the LCEL chain to **LangGraph** for stateful, multi-step agentic behavior (conversation memory, tool use, query planning).
- Explore **GraphRAG** and **AgenticRAG** patterns.
- Cloud deployment (FastAPI + serverless or container).

---

## Quick TL;DR

> **Stack:** LangChain (LCEL chain) + OpenAI GPT-4o-mini (LLM + vision + reranking) + OpenAI `text-embedding-3-small` (embeddings) + `PyMuPDFLoader` (PDF text) + PyMuPDF (images) + Camelot (tables) + LangChain `InMemoryVectorStore` (retrieval).
>
> **What it does:** Reads PDFs including their images and tables, turns everything into searchable text chunks, lets you ask questions in natural language, and answers using the most relevant chunks via an LCEL retrieval chain.
