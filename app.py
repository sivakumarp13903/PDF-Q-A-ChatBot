import streamlit as st
import fitz  # PyMuPDF
from PIL import Image
import torch
import clip
import tempfile
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

def extract_pdf_content(pdf_path):
    doc = fitz.open(pdf_path)
    text_content = ""
    image_descriptions = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text_content += page.get_text()

        images = page.get_images(full=True)
        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]

            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_img_file:
                tmp_img_file.write(image_bytes)
                tmp_img_path = tmp_img_file.name

            image = preprocess(Image.open(tmp_img_path)).unsqueeze(0).to(device)
            with torch.no_grad():
                image_features = model.encode_image(image)

            prompts = [
                "a photo of a cat", "a photo of a dog", "a photo of a person",
                "a landscape", "a chart", "a document", "an artwork"
            ]
            text_tokens = clip.tokenize(prompts).to(device)
            with torch.no_grad():
                text_features = model.encode_text(text_tokens)

            similarities = cosine_similarity(image_features.cpu().numpy(), text_features.cpu().numpy())
            best_match = prompts[np.argmax(similarities)]

            image_descriptions.append(f"Page {page_num + 1}, Image {img_index + 1}: {best_match}")
            os.remove(tmp_img_path)

    return text_content, image_descriptions

def respond_to_prompt(prompt, text_content, image_descriptions):
    all_content = text_content + "\n" + "\n".join(image_descriptions)
    prompt_embedding = model.encode_text(clip.tokenize([prompt]).to(device)).cpu().detach().numpy()
    content_embedding = model.encode_text(clip.tokenize([all_content]).to(device)).cpu().detach().numpy()

    similarity = cosine_similarity(prompt_embedding, content_embedding)[0][0]
    response = f"Similarity score with content: {similarity:.2f}\n\nRelevant content:\n{text_content[:500]}...\n\nImage Descriptions:\n" + "\n".join(image_descriptions)
    return response

# Streamlit UI
st.title("PDF Analyzer with CLIP")
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_pdf:
        tmp_pdf.write(uploaded_file.read())
        tmp_pdf_path = tmp_pdf.name

    st.success("PDF uploaded successfully. Extracting content...")
    text_content, image_descriptions = extract_pdf_content(tmp_pdf_path)

    st.subheader("Extracted Text")
    st.text(text_content[:1000] + "..." if len(text_content) > 1000 else text_content)

    st.subheader("Image Descriptions")
    for desc in image_descriptions:
        st.text(desc)

    prompt = st.text_input("Enter your prompt to query the content:")
    if prompt:
        response = respond_to_prompt(prompt, text_content, image_descriptions)
        st.subheader("Response")
        st.text(response)
