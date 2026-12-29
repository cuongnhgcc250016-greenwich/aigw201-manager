import os
import streamlit as st
from tools import create_tools
from google import genai
from google.genai import types

st.set_page_config(page_title="Manager AI Assistant", page_icon="🤖")
st.title("Manager AI Assistant")

# 1. Initialize Gemini API client
if "client" not in st.session_state:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        st.error("Please set the GEMINI_API_KEY environment variable.")
        st.stop()
    st.session_state.client = genai.Client(api_key=api_key)

# 2. Create a stateful chat session (provides Agent Memory for Criterion 1.4)
if "chat" not in st.session_state:
    assistant_tools = create_tools()
    st.session_state.chat = st.session_state.client.chats.create(
        model="gemini-helium",
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a professional AI assistant supporting a business manager. "
                "Hold natural conversations in English and remember prior context. "
                "When the manager asks for historical figures, profit, or data analysis "
                "(2011-2014 Superstore data), call `analyze_sales_data`. "
                "When they ask to predict or check whether a planned order or discount "
                "will be profitable or lose money, call `predict_profitability`. "
                "Do not invent numbers—rely on tool outputs."
            ),
            tools=assistant_tools,
            temperature=0.2,
        ),
    )
# 3. Store UI message history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 4. Handle user input
if user_prompt := st.chat_input("Ask your assistant..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.chat.send_message(user_prompt)
            st.markdown(response.text)

    st.session_state.messages.append({"role": "assistant", "content": response.text})