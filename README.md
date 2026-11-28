# HYBRID RAG — PDF Intelligence

A local-first Streamlit application for PDF ingestion, hybrid retrieval and grounded RAG answers.

## Local setup

Requirements: Python 3.12, Ollama with `llama3.2:3b` and `nomic-embed-text:latest`, and (optionally) MongoDB. ChromaDB stores vectors locally.

## Start

```powershell
cd <project-directory>
python -m pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

Open the local Streamlit URL printed in the terminal.

## MongoDB

The application uses MongoDB when `MONGODB_URI` is reachable. Otherwise it persists application state in `data/mongo_fallback.json` and clearly reports the fallback state. Start MongoDB locally or provide a reachable MongoDB connection string.

## Model configuration

The discovered Ollama models are used by default. Do not add or replace models through this app. Reconfigure `.env` or the Settings page to use another already-installed model.

## Evaluation

The evaluation page accepts a JSON array:

```json
[
  {
    "question": "What is the leave policy?",
    "relevant_documents": ["document-id"],
    "relevant_pages": [12],
    "relevant_chunk_ids": []
  }
]
```

Precision, recall and MRR are calculated from the returned retrieval results. Answer-quality metrics are not fabricated.

## Scanned PDFs

Text extraction is supported. Scanned PDFs with no extractable text are retained with an explicit OCR-required status. OCR can be enabled through a future OCR adapter.
