
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import ConversationalRetrievalChain
import streamlit as st
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader






from dotenv import load_dotenv

load_dotenv()

aip_key = os.getenv("GOOGLE_API_KEY")


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")  
st.title("Hello Sivakumar")


with st.sidebar:
    uploaded_files = st.file_uploader("Please upload your files", accept_multiple_files=True, type=None)

if uploaded_files:
    st.write("file uploaded successfully")

    

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])



prompt = st.chat_input("whats up?")
if prompt:
        
    chat_prompt = ChatPromptTemplate.from_messages([("human", "{question}")])
    chain = chat_prompt | model | StrOutputParser()

    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.messages.append({"role": "user","content": prompt})

    response = chain.invoke({"question": prompt})

    with st.chat_message('assistant'):
        st.markdown(response)

    st.session_state.messages.append({"role":"assistant","content":response})





# user_input = st.text_input("How can i help you")


# if user_input:
#     prompt = ChatPromptTemplate.from_messages([
#         ("human","{question}")
#     ])
   
#     chain = prompt | model | StrOutputParser()

#     response = chain.invoke({"question": user_input})
   
#     st.write(f"Assistant: {response}")

