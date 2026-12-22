
import json
import os
from pathlib import Path

import faiss
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

VECTOR_DIR = Path("vectorstore")
MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
TOP_K = 3
MIN_SCORE = 0.30

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource
def load_resources():
    index = faiss.read_index(str(VECTOR_DIR / "index.faiss"))

    with open(VECTOR_DIR / "chunks.json", encoding="utf-8") as file:
        chunks = json.load(file)

    model = SentenceTransformer(MODEL_NAME)

    return model, index, chunks


def retrieve(question, model, index, chunks):
    vector = model.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(
        vector, min(TOP_K, len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append({
                **chunks[idx],
                "score": float(score)
            })

    return results


def generate_answer(question, passages):
    context = "\n\n".join(
        f"Source: {p['source']}, Page: {p['page']}\n{p['text']}"
        for p in passages
    )

    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer only using the supplied document passages. "
                    "If the answer is not supported, say: "
                    "I couldn't find this information in the uploaded documents. "
                    "Cite supporting sources with filename and page number. "
                    "Never invent facts or citations."
                )
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nDocuments:\n{context}"
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content


def main():
    st.title("RAG Document Assistant")
    st.write("Ask questions about your uploaded documents.")

    if not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY is missing. Check your .env file.")
        st.stop()

    try:
        model, index, chunks = load_resources()
    except Exception as error:
        st.error(f"Resource loading failed: {error}")
        st.stop()

    question = st.text_input("Enter your question")

    if st.button("Get Answer") and question.strip():
        with st.spinner("Retrieving relevant passages..."):
            passages = retrieve(question, model, index, chunks)

        if not passages or passages[0]["score"] < MIN_SCORE:
            st.warning(
                "I couldn't find this information in the uploaded documents."
            )
            return

        with st.spinner("Generating answer..."):
            try:
                answer = generate_answer(question, passages)
                st.subheader("Answer")
                st.write(answer)

                st.subheader("Retrieved Sources")

                for i, passage in enumerate(passages, 1):
                    with st.expander(f"Passage {i}"):
                        st.write(passage["text"])
                        st.caption(
                            f"{passage['source']} | "
                            f"Page {passage['page']} | "
                            f"Similarity: {passage['score']:.3f}"
                        )

            except Exception as error:
                st.error(f"Generation failed: {error}")


if __name__ == "__main__":
    main()
