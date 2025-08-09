import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import LLMMathChain, LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents.agent_types import AgentType
from langchain.agents import Tool, initialize_agent
from langchain.callbacks import StreamingStdOutCallbackHandler

st.set_page_config(page_title="Text to Math...")
st.title("Text to Math Solver using Google Gemma 2")

groq_api_key = st.sidebar.text_input(label="Groq API Key", type="password")

if not groq_api_key:
    st.info("Please enter the Groq API key to proceed")
    st.stop()

llm = ChatGroq(model="Gemma2-9b-It", groq_api_key=groq_api_key)

# Wikipedia Tool
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="wikipedia",
    func=wikipedia_wrapper.run,
    description="A tool for searching the internet to find various info"
)

# Math Tool
math_chain = LLMMathChain.from_llm(llm=llm)
calculator = Tool(
    name="calculator",
    func=math_chain.run,
    description="A tool answering math questions. Only math-related questions should be provided"
)

# Reasoning Tool
prompt = """
You are an agent used for solving mathematical questions. Logically arrive at the solution and provide a detailed explanation, displaying it in point-wise format.
Question: {question}
Answer:
"""
prompt_template = PromptTemplate(
    input_variables=["question"],
    template=prompt
)
chain = LLMChain(llm=llm, prompt=prompt_template)

reasoning_tool = Tool(
    name="reasoning tool",
    func=chain.run,
    description="A tool used for answering logical-based questions"
)

# Agent
assistant_agent = initialize_agent(
    tools=[wikipedia_tool, calculator, reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)

# Chat Messages
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I am a math chatbot who can answer all your maths questions"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])

def generate_response(question):
    response = assistant_agent.run(question)
    return response

# Input & Button
question = st.text_area("Enter your question:")
if st.button("Find my answer"):
    if question:
        with st.spinner("Generating response..."):
            st.session_state.messages.append({"role": "user", "content": question})
            st.chat_message("user").write(question)

            response = generate_response(question)

            st.session_state.messages.append({"role": "assistant", "content": response})
            st.chat_message("assistant").write(response)
    else:
        st.warning("Please enter a question")
