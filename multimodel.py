

import streamlit as st
import fitz


import os
import base64
from PIL import Image
import asyncio 

import nest_asyncio

# --- LangChain and Google Imports ---
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from google.genai.errors import APIError

from dotenv import load_dotenv

nest_asyncio.apply()
load_dotenv()


# --- State Management and Data Structure ---
if 'vector_store' not in st.session_state:
    st.session_state['vector_store'] = None
if 'image_data_list' not in st.session_state:
    st.session_state['image_data_list'] = []

# --- Helper Functions ---

def convert_image_to_base64(image_bytes):
    """Converts image bytes to base64 string for Streamlit display."""
    return base64.b64encode(image_bytes).decode('utf-8')

# ----------------------------------------------------
# 1. FIX: Use an async wrapper for multimodal calls
# ----------------------------------------------------
def get_multimodal_response(image_b64, prompt):
    """Calls the Multimodal LLM (Gemini) to describe the image."""

    # Define an inner async function
    async def get_response_async():
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2
        )

        image_part = {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
        }

        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                image_part
            ]
        )

        # Use the asynchronous invoke
        response = await llm.ainvoke([message])
        return response.content

    try:
        # Run the async function synchronously using asyncio.run()
        return asyncio.run(get_response_async())

    except APIError as e:
        st.error(f"Error calling Gemini API: {e}. Check your API Key and billing status.")
        return "AI Description Failed: Could not describe the image."
    except Exception as e:
        st.error(f"An unexpected error occurred during image processing: {e}")
        return "AI Description Failed: General error."


def process_pdf(pdf_file):
    """Core function to process the PDF."""
    st.info("Starting PDF processing: Text embedding and image extraction...")

    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        st.error("🚨 GEMINI_API_KEY or GOOGLE_API_KEY environment variable is not set.")
        return

    # --- 1. Text Embedding ---
    with open("temp_pdf.pdf", "wb") as f:
        f.write(pdf_file.getbuffer())

    loader = PyMuPDFLoader("temp_pdf.pdf")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    
    async def get_embeddings():
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        return embeddings

        
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    embeddings = loop.run_until_complete(get_embeddings())




    # Embedding creation can sometimes trigger the error, so we wrap it for safety
    try:
        st.session_state['vector_store'] = FAISS.from_documents(texts, embeddings)
    except Exception as e:
        # This fallback is unlikely but keeps the structure clean
        st.session_state['vector_store'] = FAISS.from_documents(texts, embeddings)

    st.success("Text content embedded successfully.")

    # --- 2. Image Extraction and Multimodal Analysis ---
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    new_image_data = []

    for i in range(doc.page_count):
        page = doc.load_page(i)
        image_list = page.get_images(full=True)

        for image_index, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]

            if len(image_bytes) < 1000: # Skip small/invalid images
                continue

            img_b64 = convert_image_to_base64(image_bytes)
            image_name = f"Image_P{i+1}_I{image_index+1}"

            prompt = (
                f"Analyze the image. Generate a concise, descriptive name (max 5 words) "
                f"and then a detailed description of its content. "
                f"Format the output strictly as: 'Name: [Image Name]\nDescription: [Detailed Description]\nMetadata: [keyword1, keyword2, keyword3]'"
            )

            description_text = get_multimodal_response(img_b64, prompt)

            new_image_data.append({
                "image_b64": img_b64,
                "image_name": image_name,
                "ai_analysis": description_text,
                "page": i + 1,
            })
            st.text(f"Processed {image_name} on page {i+1}")

    st.session_state['image_data_list'] = new_image_data
    st.success(f"Image analysis complete. Found and processed {len(new_image_data)} images.")
    os.remove("temp_pdf.pdf")


# ----------------------------------------------------
# 2. FIX: Use an async wrapper for RAG and Synthesis calls
# ----------------------------------------------------
def answer_query(query):
    """Handles the user query using RAG on text and searching image metadata."""
    if not st.session_state['vector_store'] and not st.session_state['image_data_list']:
        return "Please upload and process a PDF file first."

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    # --- 1. Text Retrieval (RAG) ---
    text_context = ""

    # Define async function for RAG
    async def run_qa_chain_async(qa_chain, query):
        return await qa_chain.ainvoke({"query": query})

    if st.session_state['vector_store']:
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=st.session_state['vector_store'].as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True
        )

        try:
            # Run RAG chain asynchronously
            rag_response = asyncio.run(run_qa_chain_async(qa_chain, query))
        except Exception as e:
            st.error(f"Error during RAG retrieval: {e}. Falling back to sync invoke.")
            # Fallback to synchronous invoke
            rag_response = qa_chain.invoke({"query": query})


        # Prepare text context and sources
        text_context = "\n\n--- Retrieved Text Context ---\n"
        for doc in rag_response.get('source_documents', []):
            text_context += f"From Source Page {doc.metadata.get('page', 'Unknown') + 1}:\n{doc.page_content}\n\n"

        final_answer = rag_response.get('result', "Could not generate text answer.")
    else:
        final_answer = "No text context available to generate a detailed answer."

    # --- 2. Image Retrieval (Simple Keyword Match on Descriptions) ---
    relevant_images = []
    search_keywords = query.lower().split()

    for img_data in st.session_state['image_data_list']:
        description = img_data['ai_analysis'].lower()
        if any(keyword in description for keyword in search_keywords if len(keyword) > 2):
            relevant_images.append(img_data)

    # --- 3. Final Synthesis ---
    if relevant_images:
        image_reference_text = "\n\n--- Relevant Images and Descriptions ---\n"
        for i, img in enumerate(relevant_images[:3]):
            image_reference_text += (
                f"\n**Image {i+1} ({img['image_name']} - Page {img['page']}):**\n"
                f"{img['ai_analysis']}\n"
            )
            st.session_state[f'display_image_{i}'] = img['image_b64']
            st.session_state[f'display_name_{i}'] = img['image_name']

        synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a helpful assistant. Synthesize the retrieved text and image descriptions to answer the user's query comprehensively. Reference the images in your text by their names (e.g., 'As shown in Image_P1_I2...')."),
            ("user",
             f"Query: {query}\n\nRetrieved Text: {text_context}\n\nImage Descriptions: {image_reference_text}\n\nFinal Answer:")
        ])

        synthesis_chain = synthesis_prompt | llm | StrOutputParser()

        # Define async function for synthesis
        async def run_synthesis_chain_async():
            return await synthesis_chain.ainvoke({"query": query, "text_context": text_context, "image_reference_text": image_reference_text})

        try:
            # Run synthesis chain asynchronously
            final_answer = asyncio.run(run_synthesis_chain_async())
        except Exception as e:
            st.error(f"Error during final synthesis: {e}. Falling back to sync invoke.")
            # Fallback to synchronous invoke
            final_answer = synthesis_chain.invoke({"query": query, "text_context": text_context, "image_reference_text": image_reference_text})

    return final_answer

# --- Streamlit UI ---

st.set_page_config(page_title="PDF Chatbot with Image and Text RAG (Gemini)", layout="wide")
st.title("🤖 PDF Chatbot: Text & Image RAG with Gemini")
st.markdown("Upload a PDF to embed its text content and analyze its images using **Google Gemini**.")

with st.sidebar:
    st.header("1. Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file and st.button("Process PDF"):
        # Check for API Key before processing
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            st.error("🚨 GEMINI_API_KEY environment variable is not set. Please set it to proceed with processing.")
        else:
            with st.spinner("Processing... This may take time depending on file size and image count."):
                process_pdf(uploaded_file)

    st.header("2. Status")
    st.metric("Text Chunks Embedded", len(st.session_state.get('vector_store', FAISS).docstore._dict) if st.session_state.get('vector_store') else 0)
    st.metric("Images Processed", len(st.session_state['image_data_list']))

# --- Main Chat Interface ---
st.header("3. Ask a Question")
if st.session_state['vector_store'] or st.session_state['image_data_list']:
    user_query = st.text_input("Enter your question about the document:", key="query_input")

    if user_query:
        st.subheader("Chatbot Response:")

        with st.spinner("Generating response..."):
            response = answer_query(user_query)

        st.markdown(response)

        # Display relevant images below the text response
        image_columns = st.columns(3)
        image_count = 0

        for i in range(3):
            # Check if image data was stored in session state for display
            if f'display_image_{i}' in st.session_state:
                img_b64 = st.session_state[f'display_image_{i}']
                img_name = st.session_state[f'display_name_{i}']

                with image_columns[image_count]:
                    st.image(base64.b64decode(img_b64), caption=f"Retrieved Image: {img_name}", use_column_width=True)
                    image_count += 1

                # Clear session state keys to prevent re-display on next interaction
                del st.session_state[f'display_image_{i}']
                del st.session_state[f'display_name_{i}']

else:
    st.warning("Please upload a PDF file and click 'Process PDF' in the sidebar to start the chat.")
