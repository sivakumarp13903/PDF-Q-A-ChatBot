import os
import streamlit as st
import fitz  #PyMuPDF
from PIL import Image
import io
import base64
import google.generativeai as genai
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions

# Load environment variables
load_dotenv()
aip_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=aip_key)

# Initialize ChromaDB client and collection
chroma_client = chromadb.Client()
embedding_model = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

@st.cache_resource
def get_chroma_collection():
    """Returns a ChromaDB collection, using st.cache_resource for efficiency."""
    collection = chroma_client.get_or_create_collection(
        name="pdf_content",
        embedding_function=embedding_model
    )
    return collection

collection = get_chroma_collection()

# Gemini image processor
def process_image_with_gemini(image: Image.Image):
    """Describes an image using Gemini and extracts its topic and description."""
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content([
            image,
            "Describe this image and identify its topic. Return the topic in one line and the description in one paragraph."
        ])
        text = response.text.strip()
        lines = text.split("\n")
        topic = lines[0] if lines else "Unknown"
        description = "\n".join(lines[1:]) if len(lines) > 1 else "No description available."
        return {"topic": topic, "description": description}
    except Exception as e:
        st.error(f"Gemini API error during image processing: {e}")
        return {"topic": "Error", "description": "Could not process image."}

# Store content in ChromaDB
def store_batch_in_chromadb(documents: list, metadatas: list, ids: list):
    """Adds a batch of documents to ChromaDB for efficiency."""
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids,
    )

# Search ChromaDB
def search_chromadb(query: str, top_k: int = 5):
    """Searches the ChromaDB collection for the top_k most relevant documents."""
    return collection.query(
        query_texts=[query],
        n_results=top_k,
    )

# Generate answer using Gemini
def generate_answer_with_gemini(query: str, context_docs: list):
    """Generates an answer using Gemini based on retrieved context."""
    model = genai.GenerativeModel("gemini-2.5-flash")
    context_text = "\n\n".join(context_docs)
    prompt = f"""
    Based on the following PDF content, answer the question below. If the content does not contain the answer, state that you cannot find the answer in the provided document.

    Question: {query}

    Context:
    {context_text}

    Provide a concise and informative answer.
    """
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        st.error(f"Gemini API error during answer generation: {e}")
        return "An error occurred while generating the answer."

# Streamlit UI
st.set_page_config(page_title="PDF Q&A Assistant", layout="wide")
st.title("📄 PDF Q&A Assistant with Gemini + ChromaDB")

# Initialize session state variables
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []
if "sidebar_images" not in st.session_state:
    st.session_state.sidebar_images = []

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

# Sidebar: Display extracted images
with st.sidebar:
    st.header("🖼️ Extracted Images")
    if not st.session_state.sidebar_images:
        st.markdown("No images have been extracted yet.")
    for img in st.session_state.sidebar_images:
        st.markdown(f"**Page {img['page']} - Image {img['image_number']}**")
        st.markdown(f"**Topic:** {img['topic']}")
        st.image(f"data:image/png;base64,{img['image_base64']}", use_container_width=True)

if uploaded_file is None:
    st.markdown(
        """
        <div style='text-align: center; margin-top: 100px;'>
            <h3>📄 Please upload a PDF file to begin</h3>
            <p>This app will extract text and images from your PDF, analyze them using Gemini AI, and store them in a vector database for intelligent Q&A.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    # Use a unique key for the spinner to prevent Streamlit issues
    with st.spinner("Processing PDF... This may take a few minutes for large files."):
        try:
            pdf_doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
            
            # Clear previous data in a safe way
            existing_ids = collection.get()['ids']
            if existing_ids:
                collection.delete(ids=existing_ids)
            st.session_state.sidebar_images = []

            all_documents = []
            all_metadatas = []
            all_ids = []

            for page_index in range(len(pdf_doc)):
                page = pdf_doc[page_index]

                # Extract and prepare text data
                text = page.get_text().strip()
                if text:
                    all_documents.append(text)
                    all_metadatas.append({"type": "text", "page": page_index + 1})
                    all_ids.append(f"text_page_{page_index + 1}")

                # Extract and prepare image data
                images = page.get_images(full=True)
                for img_index, img in enumerate(images):
                    xref = img[0]
                    base_image = pdf_doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image = Image.open(io.BytesIO(image_bytes))

                    # Process image with Gemini
                    result = process_image_with_gemini(image)

                    # Encode image to base64 for display and storage
                    buffered = io.BytesIO()
                    image.save(buffered, format="PNG")
                    img_str = base64.b64encode(buffered.getvalue()).decode()

                    all_documents.append(result["description"])
                    all_metadatas.append({
                        "type": "image",
                        "page": page_index + 1,
                        "topic": result["topic"],
                        "description": result["description"],
                        "image_base64": img_str
                    })
                    all_ids.append(f"image_page_{page_index + 1}_img_{img_index + 1}")

                    # Add image to sidebar state
                    st.session_state.sidebar_images.append({
                        "page": page_index + 1,
                        "image_number": img_index + 1,
                        "image_base64": img_str,
                        "topic": result["topic"]
                    })
            
            # Perform a single, batched insertion into ChromaDB
            if all_documents:
                store_batch_in_chromadb(all_documents, all_metadatas, all_ids)
                st.success("✅ PDF content embedded successfully!")
            else:
                st.warning("No content found in the PDF to embed.")

        except Exception as e:
            st.error(f"Error processing PDF: {e}")
            st.stop()
            
    # Bottom query input and Q&A logic
    with st.container():
        st.markdown("---")
        st.subheader("🔍 Ask a question about the PDF")
        query = st.text_input("Enter your question:", key="query_input")

    if query:
        results = search_chromadb(query)
        context_docs = results["documents"][0]
        answer = generate_answer_with_gemini(query, context_docs)

        st.session_state.qa_history.append({
            "question": query,
            "answer": answer,
            "sources": list(zip(results["documents"][0], results["metadatas"][0]))
        })

        st.markdown("### 🧠 Answer Based on PDF Content")
        st.markdown(f"**Answer:** {answer}")
        st.markdown("---")

    if st.session_state.qa_history:
        st.subheader("📜 Q&A History")
        for i, qa in enumerate(st.session_state.qa_history[::-1], 1):
            with st.expander(f"**{i}. Question:** {qa['question']}"):
                st.markdown(f"**Answer:** {qa['answer']}")
                st.markdown("---")
                # st.markdown("### Sources")
                # for doc, meta in qa["sources"]:
                #     st.markdown(f"**Page:** {meta.get('page', 'N/A')}")
                #     st.markdown(f"**Type:** {meta.get('type', 'N/A')}")
                #     st.markdown(f"**Topic:** {meta.get('topic', 'N/A')}")
                #     st.markdown(f"**Content:** {meta.get('description', doc)}")
                #     if meta.get("type") == "image":
                #         st.image(f"data:image/png;base64,{meta['image_base64']}", use_container_width=True)
                #     st.markdown("---")

        if st.button("🗑️ Clear Q&A History"):
            st.session_state.qa_history = []
            st.experimental_rerun()