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

# Load environment variables
load_dotenv()
aip_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=aip_key)

# Initialize ChromaDB
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="pdf_images")
embedding_model = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

# Function to process image with Gemini
def process_image_with_gemini(image: Image.Image):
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

# Store image data in ChromaDB
def store_in_chromadb(image: Image.Image, topic: str, description: str, image_id: str):
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    # Get embedding and flatten it
    embedding = embedding_model(description)
    if isinstance(embedding, list) and hasattr(embedding[0], "tolist"):
        embedding = embedding[0].tolist()

    collection.add(
        ids=[image_id],
        embeddings=[embedding],
        metadatas=[{
            "topic": topic,
            "description": description,
            "image_base64": img_str,
            "image_id": image_id
        }],
        documents=[description],
    )


# Search ChromaDB
def search_chromadb(query: str, top_k: int = 3):
    embedding = embedding_model(query)
    results = collection.query(query_embeddings=[embedding], n_results=top_k)
    return results

# Streamlit UI
st.set_page_config(page_title="PDF Image Processor", layout="wide")
st.title("📄 PDF Image Processor with Gemini AI + ChromaDB")


uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is None:
    st.markdown(
        """
        <div style='text-align: center; margin-top: 100px;'>
            <h3>📄 Please upload a PDF file to begin</h3>
            <p>This app will extract images from your PDF, analyze them using Gemini AI, and store them in a vector database for search.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    try:
        pdf_doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        image_results = []

        for page_index in range(len(pdf_doc)):
            page = pdf_doc[page_index]
            images = page.get_images(full=True)

            for img_index, img in enumerate(images):
                xref = img[0]
                base_image = pdf_doc.extract_image(xref)
                image_bytes = base_image["image"]
                image = Image.open(io.BytesIO(image_bytes))

                with st.spinner(f"Processing image {img_index + 1} on page {page_index + 1}..."):
                    result = process_image_with_gemini(image)

                image_id = f"page_{page_index + 1}_img_{img_index + 1}"
                store_in_chromadb(image, result["topic"], result["description"], image_id)

                image_results.append({
                    "page": page_index + 1,
                    "image_number": img_index + 1,
                    "image": image,
                    "topic": result["topic"],
                    "description": result["description"],
                    "image_id": image_id
                })

        # Sidebar with thumbnails
        st.sidebar.header("🖼️ Image Index")
        for res in image_results:
            buffered = io.BytesIO()
            res["image"].thumbnail((100, 100))
            res["image"].save(buffered, format="PNG")
            img_b64 = base64.b64encode(buffered.getvalue()).decode()
            st.sidebar.markdown(
                f"""
                <div style="margin-bottom:10px;">
                    <img src="data:image/png;base64,{img_b64}" width="80"/>
                    <p><strong>Page:</strong> {res['page']}<br/>
                    <strong>Topic:</strong> {res['topic']}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Main content
        # st.subheader("🧠 Gemini AI Outputs")
        # for res in image_results:
        #     st.image(res["image"], caption=f"Page {res['page']} - Image {res['image_number']}", use_container_width=True)
        #     st.markdown(f"**Topic:** {res['topic']}")
        #     st.markdown(f"**Description:** {res['description']}")
        #     st.markdown("---")

        # Search box
        st.subheader("🔍 Search Image Descriptions")
        query = st.text_input("Enter a topic or description to search:")
        if query:
            results = search_chromadb(query)
            st.markdown("### 🔎 Search Results")
            for metadata in results["metadatas"][0]:
                img_b64 = metadata["image_base64"]
                st.image(f"data:image/png;base64,{img_b64}", caption=f" {metadata['topic']}", use_container_width=True)
                st.markdown(f"**Description:** {metadata['description']}")
                st.markdown("---")

    except Exception as e:
        st.error(f"Error processing PDF: {e}")
