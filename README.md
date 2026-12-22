# RAG Document Assistant

A **Retrieval-Augmented Generation (RAG)** application that answers user questions using information extracted from PDF documents. It combines semantic search with Large Language Model (LLM) generation to provide context-aware answers grounded in the uploaded documents.

## Features

- **PDF Text Extraction:** Extracts text from PDF documents using PyPDF.
- **Text Chunking:** Splits extracted text into smaller overlapping chunks.
- **Local Text Embeddings:** Generates embeddings using Sentence Transformers.
- **Semantic Search:** Retrieves relevant document passages using FAISS.
- **AI-Powered Answers:** Generates answers using the Groq API.
- **Source Citations:** Displays supporting source filenames and page numbers.
- **Hallucination Control:** Abstains from answering when relevant information cannot be found in the retrieved documents.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| PyPDF | PDF text extraction |
| Sentence Transformers | Text embedding generation |
| FAISS | Vector similarity search |
| Groq API | LLM-based answer generation |
| python-dotenv | Environment variable management |

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd rag-document-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Groq API key

Create a `.env` file in the project root directory and add:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

**Important:** Never upload your `.env` file or expose your API key publicly.

### 6. Add PDF documents

Place your PDF documents inside the `data/` folder.

### 7. Build the vector database

Run the ingestion script:

```bash
python ingest.py
```

This process extracts PDF text, creates overlapping chunks, generates embeddings, and stores the resulting FAISS index and chunk metadata.

### 8. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## Project Structure

```text
rag-document-assistant/
│
├── data/                 # Input PDF documents
├── vectorstore/          # FAISS index and chunk metadata
├── src/                  # Source modules
├── app.py                # Streamlit application
├── ingest.py             # PDF ingestion and embedding pipeline
├── requirements.txt      # Project dependencies
├── .env.example          # Example environment configuration
├── .gitignore            # Git ignored files
└── README.md             # Project documentation
```

## How It Works

1. **Document Ingestion:** PDF files are loaded and their text is extracted.
2. **Text Chunking:** Extracted text is divided into smaller overlapping sections.
3. **Embedding Generation:** Sentence Transformers converts text chunks into numerical vectors.
4. **Vector Storage:** FAISS stores the embeddings for efficient similarity search.
5. **Retrieval:** The user's question is converted into an embedding, and the most relevant document passages are retrieved.
6. **Answer Generation:** Retrieved passages are provided as context to the Groq language model.
7. **Response Generation:** The application generates an answer based on the retrieved content and displays supporting source information.

## Security

- API keys are stored in a local `.env` file.
- The `.env` file must never be committed to GitHub.
- Private PDF documents and generated vector database files should remain excluded from version control.
- Use `.env.example` as a template for configuring environment variables.

## Future Improvements

- Support for additional document formats.
- Improved text chunking strategies.
- Conversation history and multi-turn question answering.
- Advanced retrieval and reranking techniques.
- Direct PDF uploads through the Streamlit interface.

## Author

**Tejas S J**

Internship Project – Retrieval-Augmented Generation (RAG)
