import streamlit as st
from rag_pipeline import load_vectorstore, retrieve_context, build_prompt, generate_answer

st.set_page_config(
    page_title="MedExplain RAG",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 MedExplain RAG")
st.write("Patient-friendly lab report explanation using Retrieval-Augmented Generation.")

model_name = st.selectbox(
    "Choose a model",
    ["phi3", "gemma:2b", "tinyllama"]
)

question = st.text_input("Ask a question:")

if "vectorstore" not in st.session_state:
    with st.spinner("Loading medical knowledge base..."):
        st.session_state.vectorstore = load_vectorstore()

if st.button("Generate Answer"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving context and generating answer..."):
            context = retrieve_context(st.session_state.vectorstore, question)
            prompt = build_prompt(context, question)
            answer = generate_answer(prompt, model_name=model_name)

        st.subheader("Answer")
        st.write(answer)

        #st.caption("Disclaimer: This tool is for educational purposes only and does not provide medical diagnosis.")