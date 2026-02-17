import os
from apikey import apikey
from dotenv import load_dotenv

import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda
# from langchain.memory import ConversationBufferMemory
# from langchain_core.chat_history import InMemoryChatMessageHistory
# from langchain_core.runnables.history import RunnableWithMessageHistory
# from langchain_community.chat_message_histories import ChatMessageHistory

# from langchain.utilities import WikipediaAPIWrapper

load_dotenv()

# App framework
st.title("👹🦤 Youtube GPT Creator")
prompt = st.text_input("Plug in your prompt here!")

title_template = PromptTemplate(
    input_variables=["topic"],
    template="Suggest me only a single Youtube video title about {topic}",
)

script_template = PromptTemplate(
    input_variables=["title"],
    template="Write me a Youtube video script based on this TITLE: {title}",
)

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.9)

title_chain = title_template | llm
# script_chain = script_template | llm     # This is for the simple sequencial chain

# Below is the parallel chain where we can run multiple chains at the same time and get the results in a dictionary format. 
# We can also use the output of one chain as the input of another chain. 
# In this case, we are using the output of the title_chain as the input of the script_chain.
script_chain = RunnableParallel(
        {
            "title": lambda x: x.content,
            "script": (
                RunnableLambda(lambda x: {"title": x.content})
                | script_template
                | llm
                | (lambda x: x.content)
            ),
        }
    )

sequential_chain = title_chain | script_chain

# msg_history = {}

# def get_session_history(session_id: str):
#     if session_id not in msg_history:
#         msg_history[session_id] = ChatMessageHistory()
#     return msg_history[session_id]

# chain_with_memory = RunnableWithMessageHistory(
#     title_chain,
#     get_session_history,
#     input_messages_key="topic",
#     history_messages_key="chat_history",
# )

if prompt:
    with st.spinner("Generating response..."):
        response = chain_with_memory.invoke({"topic": prompt}, config={"configurable": {"session_id": "my-session"}})
    st.write(response["title"])
    st.write(response["script"])

    with st.expander("Message History"):
        st.info(get_session_history("my-session").messages)