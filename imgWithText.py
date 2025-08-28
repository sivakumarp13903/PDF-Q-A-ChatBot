import os
import streamlit as st
import fitz  # PyMuPDF
from PIL import Image
import io
import base64
import google.generativeai as genai
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
from concurrent.futures import ThreadPoolExecutor

# --- Configuration and Initialization ---

load_dotenv()
aip_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=aip_key)

@st.cache_resource
def get_chroma_client():
    return chromadb.Client()

@st.cache_resource
def get_embedding_model():
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

chroma_client = get_chroma_client()
collection = chroma_client.get_or_create_collection(name="pdf_content")
embedding_model = get_embedding_model()

# --- Core Functions ---

def process_single_image(image_info):
    image = Image.open(io.BytesIO(image_info["bytes"]))
    model = genai.GenerativeModel("gemini-1.5-flash")
    
    try:
        response = model.generate_content([
            image,
            "Describe this image and identify its topic. Return the topic in one line and the description in one paragraph."
        ])
        text = response.text.strip()
        lines = text.split("\n")
        topic = lines[0] if lines else "Unknown"
        description = "\n".join(lines[1:]) if len(lines) > 1 else "No description available."
    except Exception as e:
        return None

    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    return {
        "page": image_info["page"],
        "img_index": image_info["img_index"],
        "topic": topic,
        "description": description,
        "image_base64": img_str
    }

@st.cache_data
def process_pdf_and_embed(uploaded_file):
    if uploaded_file is None:
        return {"success": False, "error": "No file uploaded."}

    try:
        chroma_client.delete_collection("pdf_content")
    except Exception:
        pass
    collection = chroma_client.get_or_create_collection(name="pdf_content")

    pdf_doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    texts_to_embed = []
    images_to_process = []
    
    for page_index in range(len(pdf_doc)):
        page = pdf_doc[page_index]
        text = page.get_text().strip()
        if text:
            texts_to_embed.append({
                "content": text,
                "metadata": {"type": "text", "page": page_index + 1},
                "id": f"text_page_{page_index + 1}"
            })
            
        images = page.get_images(full=True)
        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = pdf_doc.extract_image(xref)
            image_bytes = base_image["image"]
            images_to_process.append({
                "bytes": image_bytes,
                "page": page_index + 1,
                "img_index": img_index + 1
            })

    with ThreadPoolExecutor() as executor:
        image_results = list(executor.map(process_single_image, images_to_process))

    image_descriptions_to_embed = []
    for result in image_results:
        if result:
            image_descriptions_to_embed.append({
                "content": result["description"],
                "metadata": {
                    "type": "image",
                    "page": result["page"],
                    "topic": result["topic"],
                    "description": result["description"],
                    "image_base64": result["image_base64"],
                },
                "id": f"image_page_{result['page']}_img_{result['img_index']}"
            })

    all_content = texts_to_embed + image_descriptions_to_embed
    if not all_content:
        return {"success": True, "message": "No content found in PDF."}

    documents = [item["content"] for item in all_content]
    metadatas = [item["metadata"] for item in all_content]
    ids = [item["id"] for item in all_content]

    embeddings = embedding_model(documents)
    collection.add(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=documents,
    )
    
    return {"success": True, "message": "PDF content embedded successfully!"}

def load_images_from_chroma():
    """
    Rebuilds the sidebar images list by querying ChromaDB, handling the KeyError.
    """
    # Query the collection for all items with type 'image' and retrieve both IDs and metadatas
    results = collection.get(where={"type": "image"}, include=["metadatas"])
    
    st.session_state.sidebar_images = []
    if results['ids']:
        # Iterate over both lists using zip to pair each ID with its metadata
        for img_id, metadata in zip(results['ids'], results['metadatas']):
            st.session_state.sidebar_images.append({
                "page": metadata['page'],
                # Use the img_id from the 'ids' list
                "image_number": int(img_id.split('_')[-1]),
                "image_base64": metadata['image_base64'],
                "topic": metadata['topic']
            })

def search_chromadb(query: str, top_k: int = 5):
    embedding = embedding_model([query])[0]
    results = collection.query(query_embeddings=[embedding], n_results=top_k)
    return results

def generate_answer_with_gemini(query: str, context_docs: list):
    model = genai.GenerativeModel("gemini-1.5-flash")
    context_text = "\n\n".join(context_docs)
    prompt = f"""
    Based on the following PDF content, answer the question below:
    
    Question: {query}
    
    Context:
    {context_text}
    
    Provide a concise and informative answer.
    """
    response = model.generate_content(prompt)
    return response.text.strip()

# --- Streamlit UI ---

st.set_page_config(page_title="PDF Q&A Assistant", layout="wide")
st.title("📄 PDF Q&A Assistant 🧠")

if "qa_history" not in st.session_state:
    st.session_state.qa_history = []
if "sidebar_images" not in st.session_state:
    st.session_state.sidebar_images = []

with st.sidebar:
    st.header("🖼️ Extracted Images")
    load_images_from_chroma()
    for img in st.session_state.sidebar_images:
        st.markdown(f"**Page {img['page']} - Image {img['image_number']}**")
        st.markdown(f"*{img['topic']}*")
        st.image(f"data:image/png;base64,{img['image_base64']}", use_container_width=True)

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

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
    with st.spinner("Processing PDF and embedding content... this might take a moment!"):
        result = process_pdf_and_embed(uploaded_file)
    
    if result["success"]:
        st.success(result["message"])

        st.markdown("---")
        st.subheader("🔍 Ask a question about the PDF")
        query = st.text_input("Enter your question:", key="query_input")

        if query:
            with st.spinner("Searching and generating answer..."):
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
                st.markdown(f"**{i}. Question:** {qa['question']}")
                st.markdown(f"**Answer:** {qa['answer']}")
                with st.expander("Sources"):
                    for doc, meta in qa["sources"]:
                        st.markdown(f"**Page:** {meta.get('page', 'N/A')}")
                        st.markdown(f"**Type:** {meta.get('type', 'N/A')}")
                        st.markdown(f"**Topic:** {meta.get('topic', 'N/A')}")
                        st.markdown(f"**Content:** {meta.get('description', doc)}")
                        if meta.get("type") == "image":
                            st.image(f"data:image/png;base64,{meta['image_base64']}", use_container_width=True)
                        st.markdown("---")

        if st.button("🗑️ Clear Q&A History"):
            st.session_state.qa_history = []
            st.experimental_rerun()
    else:
        st.error(result["error"])