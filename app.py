import os
import hashlib
import pickle
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq
from difflib import SequenceMatcher

# ---- Setup ----
load_dotenv()
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

VECTOR_STORE_DIR = "vector_store"
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBED_BATCH_PAGES = 20   # process this many PDF pages per embedding batch, keeps RAM low
TOP_K = 6

st.set_page_config(page_title="Local Private Document RAG Assistant", page_icon="📄")
st.title("Local RAG Assistant")
st.write("Upload your PDF and ask questions about it.")


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


embedding_model = load_embedding_model()


def get_file_hash(file_bytes):
    return hashlib.md5(file_bytes).hexdigest()


def get_cache_paths(file_hash):
    index_path = os.path.join(VECTOR_STORE_DIR, f"{file_hash}.index")
    meta_path = os.path.join(VECTOR_STORE_DIR, f"{file_hash}_meta.pkl")
    return index_path, meta_path


def load_cached_index(file_hash):
    index_path, meta_path = get_cache_paths(file_hash)
    if os.path.exists(index_path) and os.path.exists(meta_path):
        try:
            index = faiss.read_index(index_path)
            with open(meta_path, "rb") as f:
                chunk_metadata = pickle.load(f)
            return index, chunk_metadata
        except Exception:
            return None, None
    return None, None


def save_cached_index(file_hash, index, chunk_metadata):
    index_path, meta_path = get_cache_paths(file_hash)
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump(chunk_metadata, f)


def process_pdf(uploaded_file):
    """Extracts, chunks, and embeds a PDF in page-batches to keep RAM usage low."""
    try:
        pdf_reader = PdfReader(uploaded_file)
    except Exception as e:
        st.error(f"Could not read this PDF: {type(e).__name__}: {e}")
        return None, None

    total_pages = len(pdf_reader.pages)
    st.write(f"Total pages detected: {total_pages}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    index = None
    chunk_metadata = []  # parallel list: {"text":..., "page":...}, same order as FAISS

    progress_bar = st.progress(0, text="Starting PDF processing...")
    status_text = st.empty()

    batch_texts = []
    batch_pages = []

    try:
        for page_num, page in enumerate(pdf_reader.pages, start=1):
            page_text = page.extract_text()
            if page_text:
                page_chunks = text_splitter.split_text(page_text)
                for chunk in page_chunks:
                    batch_texts.append(chunk)
                    batch_pages.append(page_num)

            # Encode + add to FAISS every EMBED_BATCH_PAGES pages, then clear the buffer
            if page_num % EMBED_BATCH_PAGES == 0 or page_num == total_pages:
                if batch_texts:
                    batch_embeddings = embedding_model.encode(
                        batch_texts, batch_size=32, show_progress_bar=False
                    )
                    batch_embeddings = np.array(batch_embeddings).astype("float32")

                    if index is None:
                        dimension = batch_embeddings.shape[1]
                        index = faiss.IndexFlatL2(dimension)

                    index.add(batch_embeddings)

                    for text, page in zip(batch_texts, batch_pages):
                        chunk_metadata.append({"text": text, "page": page})

                    batch_texts = []
                    batch_pages = []

            progress_bar.progress(
                page_num / total_pages,
                text=f"Processing page {page_num} of {total_pages}..."
            )
            status_text.write(f"Chunks so far: {len(chunk_metadata)}")

    except Exception as e:
        st.error(f"Error while processing PDF: {type(e).__name__}: {e}")
        return None, None

    progress_bar.progress(1.0, text="PDF processing complete.")

    if index is None or index.ntotal == 0:
        st.error("No extractable text found in this PDF (it may be scanned/image-based).")
        return None, None

    return index, chunk_metadata


def is_near_duplicate(text, kept_texts, threshold=0.9):
    """Returns True if `text` is near-identical to any text already kept."""
    for kept in kept_texts:
        similarity = SequenceMatcher(None, text, kept).ratio()
        if similarity >= threshold:
            return True
    return False


# ---- File upload ----
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    st.success("PDF uploaded successfully!")

    file_bytes = uploaded_file.getvalue()
    file_hash = get_file_hash(file_bytes)

    index, chunk_metadata = load_cached_index(file_hash)

    if index is not None:
        st.info("Found a previously processed version of this PDF — reusing saved index, no reprocessing needed.")
    else:
        with st.spinner("Processing PDF for the first time... this may take a while for large files."):
            index, chunk_metadata = process_pdf(uploaded_file)
        if index is not None:
            save_cached_index(file_hash, index, chunk_metadata)
            st.success("Processing complete. Index saved for future reuse.")

    if index is not None:
        st.subheader("PDF Processing Complete")
        st.write(f"Total chunks created: {len(chunk_metadata)}")
        st.write(f"Total vectors stored in FAISS: {index.ntotal}")

        st.subheader("First Chunk")
        st.write(f"(Page {chunk_metadata[0]['page']}) {chunk_metadata[0]['text']}")

        # ---- Similarity Search / Retrieval ----
        st.subheader("Ask a Question")
        user_query = st.text_input("Enter your question about the document:")

        if user_query:
            query_embedding = embedding_model.encode([user_query])
            query_embedding = np.array(query_embedding).astype("float32")

            # Search in expanding rounds until we have TOP_K unique chunks,
            # or we've exhausted all vectors in the index
            unique_matches = []  # list of (idx, distance)
            candidate_k = min(30, index.ntotal)

            while len(unique_matches) < TOP_K and candidate_k <= index.ntotal:
                distances, indices = index.search(query_embedding, candidate_k)

                unique_matches = []
                seen_idx = set()
                for rank, idx in enumerate(indices[0]):
                    if idx in seen_idx:
                        continue
                    seen_idx.add(idx)
                    meta = chunk_metadata[idx]
                    kept_texts = [chunk_metadata[u[0]]["text"] for u in unique_matches]
                    if not is_near_duplicate(meta["text"], kept_texts):
                        unique_matches.append((idx, distances[0][rank]))
                    if len(unique_matches) == TOP_K:
                        break

                if candidate_k == index.ntotal:
                    break  # already searched the whole index, can't expand further
                candidate_k = min(candidate_k * 2, index.ntotal)

            if len(unique_matches) < TOP_K:
                st.info(
                    f"Only found {len(unique_matches)} unique relevant chunk(s) "
                    f"after searching the entire document."
                )

            retrieved_chunks = []
            st.subheader("Top Matching Chunks")
            for display_rank, (idx, dist) in enumerate(unique_matches):
                meta = chunk_metadata[idx]
                retrieved_chunks.append(meta["text"])
                st.markdown(f"**Match {display_rank + 1}** — Page {meta['page']} (distance: {dist:.4f})")
                st.write(meta["text"])
                st.markdown("---")

            indices_for_prompt = [idx for idx, _ in unique_matches]

            # ---- Answer Generation with Groq ----
            st.subheader("Answer")

            api_key = os.environ.get("GROQ_API_KEY")
            if not api_key:
                st.error("GROQ_API_KEY not found. Check that your .env file exists and is being loaded.")
            else:
                with st.spinner("Generating answer..."):
                    try:
                        context = "\n\n".join(
                            f"(Page {chunk_metadata[idx]['page']}) {chunk_metadata[idx]['text']}"
                            for idx in indices_for_prompt
                        )
                        prompt = f"""Answer the question using only the context below.
If the answer isn't in the context, say you don't know.
Mention the page number(s) your answer is based on if possible.

Context:
{context}

Question: {user_query}

Answer:"""

                        completion = groq_client.chat.completions.create(
                            model="openai/gpt-oss-20b",
                            messages=[{"role": "user", "content": prompt}]
                        )

                        answer = completion.choices[0].message.content

                        if not answer or not answer.strip():
                            st.warning("Groq returned an empty response. Full completion object:")
                            st.json(completion.model_dump())
                        else:
                            st.write(answer)

                    except Exception as e:
                        st.error(f"Groq API call failed: {type(e).__name__}: {e}")