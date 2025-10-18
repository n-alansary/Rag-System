# Mini-RAG System

A Retrieval-Augmented Generation (RAG) system built with FastAPI that processes documents, stores embeddings, and generates responses using Google's Gemini model.

## Features

- Document upload support for PDF and TXT files
- Text chunking and embedding generation using SentenceTransformers
- Vector storage using ChromaDB
- RAG-based query processing
- Integration with Google's Gemini LLM

## Tech Stack

- FastAPI
- LangChain
- SentenceTransformers
- ChromaDB
- Google Generative AI (Gemini)
- PyMuPDF

## Prerequisites

- Python 3.9
- Google API Key for Gemini access

## Installation

1. Clone the repository
2. Create a virtual environment:
3. Install dependencies:
```sh
pip install -r requirements.txt
```

4. Create `.env` file from template:
```sh
cp .env.example .env
```

5. Configure your environment variables in `.env`:
```
APP_NAME="mini-rag"
APP_VERSION="0.1"
FILE_ALLoWED_TYPES=['application/pdf','text/plain']
FILE_UPLOAD_CHUNK_SIZE=512000
GOOGLE_API_KEY="your-api-key-here"
```

## Usage

1. Start the server:
```sh
uvicorn main:app --reload
```

2. API Endpoints:

- `GET /`: Check application status
- `POST /upload/document/{project_id}`: Upload and process documents
- `POST /rag-query`: Query the RAG system


## Document Processing Pipeline

1. Document Upload
2. Text Extraction
3. Chunking
4. Embedding Generation
5. Vector Storage
6. RAG-based Query Processing

## Project Structure

```
├── main.py              # FastAPI application
├── models/
│   └── models.py        # Pydantic models
├── files/               # Document storage
├── chroma_db/          # Vector database
└── requirements.txt    # Dependencies
```

## Configuration

Supported file types:
- PDF (application/pdf)
- TXT (text/plain)

Default parameters:
- Chunk size: 500
- Chunk overlap: 100
- Upload chunk size: 512000 bytes

## Error Handling

The application includes error handling for:
- Unsupported file types
- Document parsing failures
- LLM API errors

