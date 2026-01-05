# Hospital RAG App

A simple Hospital Management System Query Assistant using **LangChain**, **LangGraph**, and **Streamlit**.

## Features
- **Data Source**: Custom hospital data (doctors, timings, etc.) stored in vector database.
- **RAG Architecture**: Retrieves relevant info before answering.
- **Interactive UI**: Chat interface built with Streamlit.

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Variables**
   The `.env` file is pre-configured with the API key provided.
   Ensure `OPENAI_API_KEY` is set.

3. **Run the App**
   ```bash
   streamlit run app.py
   ```

## How it Works
1. **Ingestion**: `backend.py` loads `data/hospital_data.txt` and chunks it into a Chroma vector store.
2. **Retrieval**: When you ask a question, the system searches for similar chunks.
3. **Generation**: An LLM generates an answer using the retrieved context.
4. **Orchestration**: LangGraph manages the flow.
