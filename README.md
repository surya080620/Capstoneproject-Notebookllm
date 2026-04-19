# NotebookLM Replica

A Streamlit + Python + Ollama + LangChain + LangGraph capstone project.

## Install

```bash
pip install -r requirements.txt
```

## Ollama models

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

## Environment

Create `.env` from `.env.example`:

```bash
TAVILY_API_KEY=tvly-your-key-here
OLLAMA_BASE_URL=http://localhost:11434
```

## Run

```bash
streamlit run app.py
```

## What it does

- Upload PDFs
- Chunk and embed them into local ChromaDB
- Chat with selected documents
- Optionally search the web with Tavily
- Save assistant answers as markdown notes
- Download all notes as one markdown file
