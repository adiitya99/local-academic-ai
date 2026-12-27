# Local Academic AI

An on-device AI assistant for answering questions from a university curriculum PDF using local open-source models.

## Features
- Local Q&A using Qwen 2.5 3B through Ollama.
- Local embeddings using Nomic Embed Text.
- PDF extraction and chunking with PyMuPDF.
- Hybrid retrieval using semantic search and BM25.
- Source-page references.
- Abstention for questions not answered by the document.
- FastAPI backend and Streamlit frontend.

## Tech Stack
Python, Ollama, ChromaDB, BM25, FastAPI, Streamlit, PyMuPDF.

## Requirements
- Python 3.10+
- Ollama
- University curriculum PDF

## Installation

1. Clone this repository.
2. Create a virtual environment:

   python -m venv venv
   .\venv\Scripts\Activate.ps1

3. Install dependencies:

   pip install -r requirements.txt

4. Install Ollama models:

   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text

5. Place the PDF at:

   data/raw/SRM_CSE_Data_Science_AI_Curriculum.pdf

6. Start the API:

   uvicorn backend.api:app --reload

7. In another terminal, start the UI:

   streamlit run frontend/app.py

## Evaluation

Run:

   python -m backend.evaluate

Results are saved in reports/evaluation_results.json.

The evaluation contains 25 questions: 10 easy, 10 hard and 5 unanswerable. Memory figures use Python tracemalloc and exclude Ollama's external process memory. Answerability accuracy is not the same as factual accuracy.

## Privacy
The model inference, embeddings and retrieval run locally. No paid cloud AI API is required.

## Limitations
- Answers are limited to the indexed curriculum.
- PDF tables and formatting can affect extraction.
- Model answers may omit details or contain errors.

## Project Structure

- backend/: API, ingestion, retrieval and generation
- frontend/: Streamlit interface
- evaluation/: Evaluation questions
- reports/: Evaluation output
- data/: Local source PDF and vector database

## Index the PDF
Run: `python -m backend.retrieval` before starting the API.
