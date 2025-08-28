
import asyncio
import os

import nest_asyncio

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import ConversationalRetrievalChain

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import Chroma

import streamlit as st


from dotenv import load_dotenv

nest_asyncio.apply()
load_dotenv()

aip_key = os.getenv("GOOGLE_API_KEY")


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")  
st.title("Hello!")


with st.sidebar:
    uploaded_files = st.file_uploader("Please upload your files", accept_multiple_files=True, type=None)

if uploaded_files:
    st.write("file uploaded successfully")
try:
    if "processed_data" not in st.session_state:
        documents = []

        if uploaded_files:
            for uploaded_file in uploaded_files:
                file_path = os.path.join(os.getcwd(),uploaded_file.name)

                with open(file_path,'wb') as f:
                    f.write(uploaded_file.getvalue())

                if file_path.endswith(".pdf"):
                    loader = PyPDFLoader(file_path) 
                    loader_documents = loader.load()

                documents.extend(loader_documents)

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500,chunk_overlap=150)
        document_chunks = text_splitter.split_documents(documents)

        if not document_chunks:
            st.write("Please check your uploaded files.")
        else:
            embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
            vectorstore = Chroma.from_documents(document_chunks, embeddings)

        
        st.session_state.processed_data = {
                "document_chunks": document_chunks,
                "vectorstore": vectorstore,
            }
        
    else:
        document_chunks = st.session_state.processed_data["document_chunks"]
        vectorstore = st.session_state.processed_data["vectorstore"]


    qa = ConversationalRetrievalChain.from_llm(model,vectorstore.as_retriever())


except:
    pass



if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])





def run_chain(prompt, chat_history):
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(qa.acall({
        "question": prompt,
        "chat_history": chat_history
    }))



if prompt := st.chat_input("Ask your questions?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

       
        history = [
            f"{message['role']}: {message['content']}"
            for message in st.session_state.messages
        ]

       
        chat_history = [(message.split(": ")[0], message.split(": ")[1]) for message in history]


        result = run_chain(prompt,chat_history)

        
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = result["answer"]
            message_placeholder.markdown(full_response + "|")
        message_placeholder.markdown(full_response)
        print(full_response)
        st.session_state.messages.append({"role": "assistant", "content": full_response})
