import streamlit as st 
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain.agents import initialize_agent, AgentType
from langchain.callbacks import StreamlitCallbackHandler
import os 
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
grok_api_key = os.getenv('GROQ_API_KEY')

# Initialize Arxiv and Wikipedia tools
arxiv_wrapper = ArxivAPIWrapper(top_k_results=2, doc_content_chars_max=2000)
arxiv = ArxivQueryRun(api_wrapper=arxiv_wrapper)

wiki_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000)
wiki = WikipediaQueryRun(api_wrapper=wiki_wrapper)

search = DuckDuckGoSearchRun(name='search')

# Sidebar with project info
st.sidebar.title("🔍 GenAI Search Bot")
st.sidebar.markdown("""
**Welcome!**  
Ask me anything and I'll search:
- 📚 Arxiv (Research papers)
- 🌐 Wikipedia 
- 🔍 Web (DuckDuckGo)

*Part of my GenAI learning journey*
""")
st.sidebar.markdown("---")
st.sidebar.info("Powered by LangChain + Groq + Streamlit")

# Main UI
st.title("🤖 AI Search Assistant")
st.markdown("Ask me anything - I'll search multiple sources to give you the best answer!")

# Initialize chat history
if 'messages' not in st.session_state:
    st.session_state['messages'] = [
        {'role': 'assistant', 'content': 'Hi! I can search Arxiv, Wikipedia, and the web to answer your questions. What would you like to know?'}
    ]

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask me anything..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Initialize LLM and tools
    llm = ChatGroq(model='gemma2-9b-it', api_key=grok_api_key, streaming=True)
    tools = [arxiv, search, wiki]

    search_agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        handle_parsing_errors=True
    )

    # Generate assistant response
    with st.chat_message("assistant"):
        st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
        response = search_agent.run(prompt, callbacks=[st_cb])
        st.markdown(response)
        
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})
    # Run the agent with Streamlit callback
    with st.chat_message('assistant'):
        st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=True)

        # Pass only the latest user message (string) to the agent
        response = search_agent.run(prompt, callbacks=[st_cb])

        # Add assistant response to chat history
        st.session_state['messages'].append({'role': 'assistant', 'content': response})
        st.write(response)
