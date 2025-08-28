import os
import streamlit as st
import fitz  # PyMuPDF
from PIL import Image
import io
import google.generativeai as genai

from dotenv import load_dotenv

load_dotenv()

aip_key = os.getenv("GOOGLE_API_KEY")

genai.configure(api_key=aip_key)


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

    return {
        "topic": topic,
        "description": description
    }


# Streamlit UI
st.set_page_config(page_title="PDF Image Processor", layout="centered")
st.title("📄 PDF Image Processor with Gemini AI")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    try:
        pdf_doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")

        image_found = False
        #-----------

        image_results = []

        for page_index in range(len(pdf_doc)):
            page = pdf_doc[page_index]
            images = page.get_images(full=True)
            
            for img_index, img in enumerate(images):
                xref = img[0]
                base_image = pdf_doc.extract_image(xref)
                image_bytes = base_image["image"]
                image = Image.open(io.BytesIO(image_bytes))

                st.image(image, caption=f"Page {page_index + 1} - Image {img_index + 1}", use_container_width=True)

                with st.spinner(f"Processing image {img_index + 1} on page {page_index + 1} with Gemini AI..."):
                    result = process_image_with_gemini(image)

                image_results.append({
                    "page": page_index + 1,
                    "image_number": img_index + 1,
                    "topic": result["topic"],
                    "description": result["description"]
                })

        if image_results:
            st.subheader("🧠 Gemini AI Outputs")
            for res in image_results:
                st.markdown(f"**Page {res['page']} - Image {res['image_number']}**")
                st.markdown(f"**Topic:** {res['topic']}")
                st.markdown(f"**Description:** {res['description']}")
        else:
            st.warning("No images found in the uploaded PDF.")


        #-------------
        if image_found:
            st.image(image, caption="Extracted Image from PDF", use_container_width=True)

            with st.spinner("Processing image with Gemini AI..."):
                result = process_image_with_gemini(image)

            st.subheader("🧠 Gemini AI Output")
            st.markdown(f"**Topic:** {result['topic']}")
            st.markdown(f"**Description:** {result['description']}")
        else:
            st.warning("No image found in the uploaded PDF.")
    except Exception as e:
        st.error(f"Error processing PDF: {e}")