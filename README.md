
# RAG Document Assistant

A Retrieval-Augmented Generation (RAG) application that answers questions using information extracted from PDF documents.

## Features

- PDF text extraction using PyPDF
- Text chunking with overlap
- Local text embeddings using Sentence Transformers
- Semantic similarity search using FAISS
- Answer generation using Groq API
- Source citations with filename and page number
- Abstains when information is not found in retrieved documents

## Tech Stack

- Python
- Streamlit
- Sentence Transformers
- FAISS
- Groq API
- PyPDF

## Installation

1. Clone the repository:

   git clone YOUR_GITHUB_REPOSITORY_URL

2. Enter the project directory:

   cd rag-document-assistant

3. Create a virtual environment:

   python -m venv venv

4. Activate it:

   Windows:
   venv\Scripts\activate

5. Install dependencies:

   pip install -r requirements.txt

6. Create a `.env` file:

   GROQ_API_KEY=your_groq_api_key

7. Add PDF documents to the `data/` folder.

8. Build the vector database:

   python ingest.py

9. Run the application:

   streamlit run app.py

## Project Structure

rag-document-assistant/
- data/          PDF documents
- vectorstore/   FAISS index and metadata
- src/          Source modules
- app.py        Streamlit application
- ingest.py     PDF ingestion and embedding
- requirements.txt
- README.md

## Security

Never commit API keys or private documents to GitHub.

## Author

Your Name
