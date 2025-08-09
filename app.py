import streamlit as st
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents.agent_types import AgentType
from langchain.agents import Tool, initialize_agent
from langchain.callbacks import StreamlitCallbackHandler
from langchain.chains import LLMChain
from langchain_experimental.tools import PythonREPLTool  # ✅ Updated import

# --------------------------
# Streamlit App Configuration
# --------------------------
st.set_page_config(page_title="Math + Reasoning Assistant")
st.title("Math + Reasoning Assistant with Symbolic & Numeric Support")

# --------------------------
# Load Groq API Key securely
# --------------------------
try:
    groq_api_key = st.secrets["GROQ_API_KEY"]
except KeyError:
    st.error("❌ Groq API key is not set. Please configure it in `.streamlit/secrets.toml` or in Streamlit Cloud settings.")
    st.stop()

# --------------------------
# Initialize LLM
# --------------------------
llm = ChatGroq(model="Gemma2-9b-It", groq_api_key=groq_api_key)

# --------------------------
# Wikipedia Tool
# --------------------------
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description="Search Wikipedia for various information."
)

# --------------------------
# Python REPL Tool (Preloaded with sympy + numpy)
# --------------------------
preload_code = """
import sympy as sp
import numpy as np
from sympy import symbols, integrate, diff, solve, Eq, simplify, expand, factor, sin, cos, exp, log
x, y, z = sp.symbols('x y z')
"""
python_tool = PythonREPLTool()
python_tool.run(preload_code)  # Preload useful imports
python_tool.description = (
    "A Python shell for math and symbolic computation. "
    "Preloaded with sympy and numpy for integration, differentiation, solving equations, etc."
)

# --------------------------
# Reasoning Tool
# --------------------------
prompt = """
You are a reasoning assistant.
Provide step-by-step logical explanations for the given question,
and only use the Python tool when necessary for calculations.

Question: {question}
Answer:
"""
reasoning_prompt = PromptTemplate(
    input_variables=["question"],
    template=prompt
)
reasoning_chain = LLMChain(llm=llm, prompt=reasoning_prompt)
reasoning_tool = Tool(
    name="Reasoning tool",
    func=reasoning_chain.run,
    description="Answer logic-based and reasoning questions."
)

# --------------------------
# Initialize Agent
# --------------------------
assistant_agent = initialize_agent(
    tools=[wikipedia_tool, python_tool, reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)

# --------------------------
# Chat State Initialization
# --------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I can solve numeric and symbolic math problems, and explain step-by-step."}
    ]

# Display previous messages
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# --------------------------
# User Input
# --------------------------
question = st.text_area(
    "Enter your question:",
    "Integrate x**2 with respect to x"
)

# --------------------------
# Process Question and Clear Previous Conversation
# --------------------------
if st.button("Find my answer"):
    if question:
        with st.spinner("Generating response..."):
            # Clear previous conversation but keep greeting + new user message
            st.session_state["messages"] = [
                {"role": "assistant", "content": "Hi, I can solve numeric and symbolic math problems, and explain step-by-step."},
                {"role": "user", "content": question}
            ]

            st.chat_message("user").write(question)

            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            response = assistant_agent.run(st.session_state.messages, callbacks=[st_cb])

            st.session_state["messages"].append({"role": "assistant", "content": response})
            st.chat_message("assistant").write(response)

            st.write("### Response:")
            st.success(response)
    else:
        st.warning("Please enter the question.")
