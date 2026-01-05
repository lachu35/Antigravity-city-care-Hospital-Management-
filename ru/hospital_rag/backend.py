import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List
from langchain_core.documents import Document

# Load environment variables
load_dotenv()

# define state
class State(TypedDict):
    question: str
    context: List[Document]
    answer: str

# 1. Initialize Components
class HospitalRAG:
    def __init__(self):
        self.vectorstore = self._setup_vectorstore()
        # Using OpenRouter/OpenAI compatible setup
        self.llm = ChatOpenAI(
            model="google/gemini-2.0-flash-001", # Using a reliable model from OpenRouter
            temperature=0
        )
        self.retriever = self.vectorstore.as_retriever()
        self.graph = self._build_graph()

    def _setup_vectorstore(self):
        # Load data
        loader = TextLoader("data/hospital_data.txt")
        documents = loader.load()
        
        # Split text
        text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(documents)
        
        # Create Vector Store (using OpenAI Embeddings - requires valid key)
        embeddings = OpenAIEmbeddings(
             model="text-embedding-3-small"
        )
        
        # Switch to FAISS
        vectorstore = FAISS.from_documents(
            documents=chunks, 
            embedding=embeddings
        )
        return vectorstore

    def _build_graph(self):
        # Define Nodes
        
        def retrieve(state: State):
            print(f"Retrieving for: {state['question']}")
            documents = self.retriever.invoke(state["question"])
            return {"context": documents}

        def generate(state: State):
            print("Generating answer...")
            template = """Answer the question based only on the following context:

            {context}

            Question: {question}
            """
            prompt = ChatPromptTemplate.from_template(template)
            chain = prompt | self.llm
            
            # Format context for prompt
            context_text = "\n\n".join([doc.page_content for doc in state["context"]])
            
            response = chain.invoke({
                "question": state["question"], 
                "context": context_text
            })
            return {"answer": response.content}

        # Build Graph
        workflow = StateGraph(State)
        workflow.add_node("retrieve", retrieve)
        workflow.add_node("generate", generate)

        workflow.add_edge(START, "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def ask(self, question: str):
        result = self.graph.invoke({"question": question})
        return {
            "answer": result["answer"],
            "context": [doc.page_content for doc in result["context"]]
        }

# Singleton instance for the app to use
# In a real app, you might manage this differently
rag_app = None

def get_rag_app():
    global rag_app
    if rag_app is None:
        rag_app = HospitalRAG()
    return rag_app
