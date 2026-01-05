import streamlit as st
from backend import get_rag_app

st.set_page_config(page_title="City Care Hospital Bot", page_icon="🏥")

st.title("🏥 City Care Hospital Assistant")
st.markdown("Ask me about doctors, departments, timings, or booking appointments!")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
tab1, tab2 = st.tabs(["💬 Chat", "🖼️ Architecture & Visuals"])

with tab1:
    if prompt := st.chat_input("How can I help you today?"):
        # Display user message in chat message container
        st.chat_message("user").write(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})

        try:
            with st.spinner("Consulting hospital records..."):
                # Get response from RAG backend
                app = get_rag_app()
                result = app.ask(prompt)
                answer = result["answer"]
                context = result["context"]
                
                # Display assistant response in chat message container
                with st.chat_message("assistant"):
                    st.markdown(answer)
                    
                    # Visuals Section
                    with st.expander("See Visual Explanation (Graph & Image)", expanded=True):
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("Process Graph")
                            st.graphviz_chart("""
                            digraph G {
                              rankdir=LR;
                              node [shape=box, style=filled, fillcolor=lightblue];
                              Query -> Retrieve -> Generate -> Answer;
                            }
                            """)
                        
                        with col2:
                            st.subheader("Context Visual")
                            
                            # Dynamic Image Logic
                            query_lower = prompt.lower()
                            image_path = "mockup.png" # Default
                            caption = "General Hospital Context"
                            
                            if "cardio" in query_lower or "heart" in query_lower:
                                image_path = "cardiology.png"
                                caption = "Cardiology Department"
                            elif "pediatric" in query_lower or "child" in query_lower or "baby" in query_lower:
                                image_path = "pediatrics.png"
                                caption = "Pediatrics Department"
                                
                            st.image(image_path, caption=caption, use_column_width=True)

                    with st.expander("View Retrieved Context"):
                        for i, doc in enumerate(context):
                            st.markdown(f"**Source {i+1}:**\n{doc}")
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as e:
            st.error(f"An error occurred: {e}")

with tab2:
    st.header("Project Architecture")
    
    st.subheader("1. LangGraph Workflow")
    st.graphviz_chart("""
    digraph G {
      rankdir=LR;
      node [shape=box, style=filled, fillcolor=lightblue];
      Start [shape=oval];
      End [shape=oval];
      Start -> Retrieve;
      Retrieve -> Generate;
      Generate -> End;
    }
    """)

    st.subheader("2. RAG Data Flow")
    st.graphviz_chart("""
    digraph RAG {
      rankdir=TD;
      node [shape=box];
      Docs [label="Hospital Data"];
      VectorDB [label="FAISS Vector Store", shape=cylinder, fillcolor=yellow, style=filled];
      LLM [label="LLM (Gemini/OpenAI)", shape=component, fillcolor=lightgreen, style=filled];
      
      Docs -> Chunks;
      Chunks -> VectorDB;
      User -> VectorDB;
      VectorDB -> Context;
      Context -> Prompt;
      User -> Prompt;
      Prompt -> LLM;
      LLM -> Answer;
    }
    """)

    st.subheader("3. Planned UI Design Mockup")
    st.image("mockup.png", caption="Initial Design Concept")
