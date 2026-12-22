
from pathlib import Path
import json

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# Project folders
DATA_DIR = Path("data")
VECTOR_DIR = Path("vectorstore")

VECTOR_DIR.mkdir(exist_ok=True)

# Embedding model
MODEL_NAME = "all-MiniLM-L6-v2"

# Chunk settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def extract_text_from_pdfs():
    documents = []

    pdf_files = list(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in the data folder.")
        return documents

    for pdf_file in pdf_files:
        print(f"Reading: {pdf_file.name}")

        reader = PdfReader(str(pdf_file))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                documents.append({
                    "text": text,
                    "source": pdf_file.name,
                    "page": page_number
                })

    return documents


def chunk_text(text):
    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def create_chunks(documents):
    all_chunks = []

    for document in documents:
        chunks = chunk_text(document["text"])

        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "source": document["source"],
                "page": document["page"]
            })

    return all_chunks


def create_vectorstore(chunks):
    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(VECTOR_DIR / "index.faiss"))

    with open(VECTOR_DIR / "chunks.json", "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    print(f"Successfully saved {len(chunks)} chunks!")


def main():
    documents = extract_text_from_pdfs()

    if not documents:
        print("No readable PDF content found.")
        return

    chunks = create_chunks(documents)

    if not chunks:
        print("No text chunks were created.")
        return

    print(f"Created {len(chunks)} chunks.")

    create_vectorstore(chunks)


if __name__ == "__main__":
    main()
