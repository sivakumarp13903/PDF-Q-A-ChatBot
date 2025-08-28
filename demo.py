import os
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
 
from dotenv import load_dotenv
 
load_dotenv()
 
aip_key = os.getenv("GOOGLE_API_KEY")
 
 
model = init_chat_model("google_genai:gemini-2.5-flash")
 
 
while True:
    user_input = input("You: ")
   
    if user_input.lower() in ['quit', 'exit']:
        print("The session has ended.")
        break
   
    prompt = ChatPromptTemplate.from_template("{user_input}")
   
    chain = prompt | model | StrOutputParser()
   
    response = chain.invoke({"user_input": user_input})
   
    print(f"Assistant: {response}")
 
    