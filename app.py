from dotenv import load_dotenv

import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
# from langchain.memory import ConversationBufferMemory
# from langchain_community.chat_message_histories import ChatMessageHistory

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun

load_dotenv()

# App framework
st.title("👹🦤 Youtube GPT Creator")
prompt = st.text_input("Plug in your prompt here!")

title_template = PromptTemplate(
    input_variables=["topic"],
    template="Suggest me only a single Youtube video title about {topic}",
)


script_template = PromptTemplate(
    input_variables=["title", "wikipedia_research"],
    template="Write me a Youtube video script based on this TITLE: {title} while leveraging this wikipedia research : {wikipedia_research}",
)

wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.9)

title_chain = title_template | llm
# script_chain = script_template | llm     # This is for the simple sequencial chain

# Below is the parallel chain where we can run multiple chains at the same time and get the results in a dictionary format. 
# We can also use the output of one chain as the input of another chain. 
# In this case, we are using the output of the title_chain as the input of the script_chain.
# script_chain = RunnableParallel(
#         {
#             "title": lambda x: x.content,
#             "script": (
#                 RunnableLambda(lambda x: {"title": x.content})
#                 | script_template
#                 | llm
#                 | (lambda x: x.content)
#             ),
#         }
#     )

# script_chain = RunnableLambda(lambda x: {"title": x.content}) | script_template | llm
script_chain = script_template | llm

# sequential_chain = title_chain | script_chain

# Separate history stores for title and script chains to avoid mixing messages from different chains
# In a more complex application, you might want to use a more sophisticated storage solution (like a database) instead of in-memory dictionaries, especially if you need to persist history across sessions or scale the application.

title_history_store = {}
script_history_store = {}


# def get_session_history(msg_history, session_id: str):
#     if session_id not in msg_history:
#         msg_history[session_id] = InMemoryChatMessageHistory()
#     return msg_history[session_id]

# chain_with_memory = RunnableWithMessageHistory(
#     sequential_chain,
#     get_session_history,
#     input_messages_key="topic",
#     history_messages_key="chat_history",
# )


def get_title_session_history(session_id: str):
    if session_id not in title_history_store:
        title_history_store[session_id] = InMemoryChatMessageHistory()
    return title_history_store[session_id]


def get_script_session_history(session_id: str):
    if session_id not in script_history_store:
        script_history_store[session_id] = InMemoryChatMessageHistory()
    return script_history_store[session_id]


# Wrap chains with memory
title_chain_with_history = RunnableWithMessageHistory(
    title_chain,
    get_title_session_history,
    input_messages_key="topic",
    history_messages_key="chat_history",
)

script_chain_with_history = RunnableWithMessageHistory(
    script_chain,
    get_script_session_history,
    input_messages_key="title",
    history_messages_key="chat_history",
)

config = {"configurable": {"session_id": "my-session"}}


if prompt:
    with st.spinner("Generating response..."):
        # response = chain_with_memory.invoke({"topic": prompt}, config={"configurable": {"session_id": "my-session"}})
        title_response = title_chain_with_history.invoke({"topic": prompt}, config=config)

        wikipedia_response = wikipedia.run(prompt)

        script_response = script_chain_with_history.invoke(
            {
                "title":title_response.content, 
                "wikipedia_research": wikipedia_response
            },
            config=config
        )


    # st.write(response["title"])
    # st.write(response["script"])

    st.write("#### Title:")
    st.write(title_response.content)
    st.write("#### Script:")
    st.write(script_response.content)

    with st.expander("Title Chain Message History"):
        for message in get_title_session_history("my-session").messages:
            st.info(f"{message.type}: {message.content}")

    with st.expander("Script Chain Message History"):
        for message in get_script_session_history("my-session").messages:
            st.info(f"{message.type}: {message.content}")