
import streamlit as st
from google import genai
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
import os
import hashlib
import io
import re


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI PDF Assistant",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# 2. LOAD API KEY
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()


# ==========================================
# 3. CONNECT TO GEMINI
# ==========================================

client = genai.Client(api_key=api_key)


# ==========================================
# 4. CONNECT TO CHROMADB
# ==========================================

chroma_client = chromadb.PersistentClient(
    path="chroma_db"
)


# ==========================================
# 5. LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


try:
    embedding_model = load_embedding_model()

except Exception as e:
    st.error(f"Embedding model loading error: {e}")
    st.stop()


# ==========================================
# 6. TEXT CHUNKING
# ==========================================

def split_text(text, chunk_size=1000, overlap=150):

    text = re.sub(r"\s+", " ", text).strip()

    chunks = []

    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        if end < len(text):

            boundary = text.rfind(" ", start, end)

            if boundary > start + int(chunk_size * 0.6):
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


# ==========================================
# 7. APP INTERFACE
# ==========================================

st.title("📚 AI PDF Assistant")

st.write(
    "Upload your PDF and ask questions. "
    "Get answers based on your document."
)

st.divider()


# ==========================================
# 8. PDF UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# ==========================================
# 9. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "collection_name" not in st.session_state:
    st.session_state.collection_name = None

if "file_hash" not in st.session_state:
    st.session_state.file_hash = None


# ==========================================
# 10. PROCESS PDF
# ==========================================

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    # Limit file size to 50 MB
    if len(file_bytes) > 50 * 1024 * 1024:

        st.error("PDF is too large. Maximum file size is 50 MB.")

    else:

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        collection_name = "pdf_" + file_hash[:16]

        try:

            collection = chroma_client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )

            # Process only if PDF is not already stored
            if collection.count() == 0:

                with st.spinner("Processing your PDF..."):

                    reader = PdfReader(
                        io.BytesIO(file_bytes)
                    )

                    if reader.is_encrypted:
                        raise ValueError(
                            "This PDF is password-protected."
                        )

                    all_chunks = []
                    all_metadata = []

                    # Extract text page by page
                    for page_number, page in enumerate(
                        reader.pages, start=1
                    ):

                        page_text = page.extract_text() or ""

                        if not page_text.strip():
                            continue

                        page_chunks = split_text(page_text)

                        for chunk in page_chunks:

                            all_chunks.append(chunk)

                            all_metadata.append({
                                "page": page_number,
                                "source": uploaded_file.name
                            })

                    # Check whether readable text exists
                    if not all_chunks:

                        st.error(
                            "No extractable text found. "
                            "This may be a scanned PDF. "
                            "Please upload a text-based PDF."
                        )

                        st.stop()

                    # Generate and store embeddings in batches
                    for start in range(0, len(all_chunks), 500):

                        end = min(start + 500, len(all_chunks))

                        batch_chunks = all_chunks[start:end]

                        batch_embeddings = embedding_model.encode(
                            batch_chunks,
                            normalize_embeddings=True,
                            show_progress_bar=False
                        )

                        collection.add(
                            ids=[
                                f"chunk_{i}"
                                for i in range(start, end)
                            ],
                            documents=batch_chunks,
                            embeddings=batch_embeddings.tolist(),
                            metadatas=all_metadata[start:end]
                        )

                st.success("PDF processed successfully!")

                st.write("Total pages:", len(reader.pages))

                st.write("Total chunks:", len(all_chunks))

                st.write("Total embeddings:", len(all_chunks))

                st.write(
                    "Embedding dimensions:",
                    len(batch_embeddings[0])
                )

            else:

                st.info("This PDF is already processed. Using stored data.")

            st.session_state.collection_name = collection_name

            st.session_state.file_hash = file_hash

        except Exception as e:

            st.error(f"PDF processing error: {e}")

            st.session_state.collection_name = None


# ==========================================
# 11. SIDEBAR
# ==========================================

with st.sidebar:

    st.header("PDF Assistant")

    if st.session_state.collection_name:

        st.success("PDF is ready!")

        st.write("File:", uploaded_file.name)

    else:

        st.info("Upload a PDF to get started.")

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.rerun()


# ==========================================
# 12. CHAT HISTORY
# ==========================================

st.subheader("Ask Questions About Your PDF")

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            if message.get("pages"):

                st.caption(
                    "Source pages: " +
                    ", ".join(map(str, message["pages"]))
                )

            if message.get("chunks"):

                with st.expander("View Retrieved PDF Chunks"):

                    for i, item in enumerate(
                        message["chunks"], start=1
                    ):

                        st.write(f"Chunk {i}")

                        st.write(
                            f"PDF Page: {item['page']}"
                        )

                        st.write(item["text"])

                        st.divider()


# ==========================================
# 13. ASK QUESTION
# ==========================================

if st.session_state.collection_name:

    question = st.chat_input(
        "Ask something about your PDF..."
    )

else:

    st.info("Please upload a PDF before asking questions.")

    question = None


# ==========================================
# 14. RETRIEVAL AND RAG
# ==========================================

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Searching your PDF..."):

                collection = chroma_client.get_collection(
                    name=st.session_state.collection_name
                )

                # Improve retrieval for short follow-up questions
                retrieval_query = question

                previous_questions = [
                    message["content"]
                    for message in st.session_state.messages[:-1]
                    if message["role"] == "user"
                ]

                follow_up_pattern = (
                    r"\b(it|its|they|them|their|this|that|"
                    r"these|those|he|she|what about|and)\b"
                )

                if previous_questions and re.search(
                    follow_up_pattern,
                    question.lower()
                ):

                    retrieval_query = (
                        previous_questions[-1] + " " + question
                    )

                # Convert question into embedding
                question_embedding = embedding_model.encode(
                    [retrieval_query],
                    normalize_embeddings=True
                )[0]

                # Retrieve relevant chunks
                result_count = min(5, collection.count())

                if result_count == 0:
                    raise ValueError("No PDF content is stored.")

                results = collection.query(
                    query_embeddings=[
                        question_embedding.tolist()
                    ],
                    n_results=result_count
                )

                retrieved_chunks = results["documents"][0]

                retrieved_metadata = results["metadatas"][0]

                # Prepare context
                context = "\n\n".join(
                    retrieved_chunks
                )

                # Prepare recent chat history
                recent_messages = st.session_state.messages[-5:]

                chat_history = "\n".join(
                    f"{m['role']}: {m['content']}"
                    for m in recent_messages
                )

            # Generate answer using Gemini
            with st.spinner("Gemini is generating your answer..."):

                prompt = f"""
You are an AI PDF Assistant.

Answer the user's question using ONLY the
information available in the PDF context.

Use the chat history only to understand follow-up
questions and references.

Rules:
1. Do not invent information.
2. If the answer is not in the PDF context,
   clearly say that it is not available in the document.
3. Give simple and clear answers.
4. Do not claim that information is in the PDF
   unless the provided context supports it.

PDF CONTEXT:

{context}

CHAT HISTORY:

{chat_history}

CURRENT QUESTION:

{question}
"""

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )

                answer = response.text

                if not answer:
                    answer = "No answer was generated. Please try again."

            # Collect source pages
            source_pages = sorted({
                item["page"]
                for item in retrieved_metadata
            })

            source_chunks = [
                {
                    "page": metadata["page"],
                    "text": chunk
                }
                for chunk, metadata in zip(
                    retrieved_chunks,
                    retrieved_metadata
                )
            ]

            # Display answer
            st.markdown(answer)

            st.caption(
                "Source pages: " +
                ", ".join(map(str, source_pages))
            )

            # Show retrieved chunks
            with st.expander("View Retrieved PDF Chunks"):

                for i, item in enumerate(
                    source_chunks, start=1
                ):

                    st.write(f"Chunk {i}")

                    st.write(
                        f"PDF Page: {item['page']}"
                    )

                    st.write(item["text"])

                    st.divider()

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "pages": source_pages,
                "chunks": source_chunks
            })

        except Exception as e:

            error_message = f"Something went wrong: {e}"

            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })
