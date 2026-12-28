# AI Research Agent

A single-agent research app built with CrewAI, Groq (openai/gpt-oss-120b), DuckDuckGo search and Streamlit.

## Deploy on Streamlit Community Cloud
1. Upload these files to a GitHub repository.
2. On share.streamlit.io, create an app from the repository with `app.py` as the main file.
3. In Advanced settings choose Python 3.12 and add this secret:

       GROQ_API_KEY = "your_key_here"
