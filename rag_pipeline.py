import subprocess
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import re

# 1. Load FAISS vectorstore
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore


# 2. Retrieve relevant chunks
def retrieve_context(vectorstore, query, k=3):
    results = vectorstore.similarity_search(query, k=k)
    context = "\n\n".join([doc.page_content for doc in results])
    return context


# 3. Build prompt
def build_prompt(context, query):
    prompt = f"""
You are MedExplain RAG, a patient-friendly medical lab report explainer.

Use only the context below to answer the question.
Explain the answer in simple language.
Do not diagnose.
Do not make up information.
If the context is not enough, say that clearly.
Encourage the user to consult a healthcare professional for personal medical advice.

Context:
{context}

Question:
{query}

Answer:
"""
    return prompt


# 4. Generate answer using Ollama
def clean_output(text):
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    return ansi_escape.sub('', text).strip()


def generate_answer(prompt, model_name="phi3"):
    result = subprocess.run(
        f'ollama run {model_name}',
        input=prompt,
        capture_output=True,
        text=True,
        shell=True,
        encoding="utf-8"
    )

    if result.returncode != 0:
        return f"ERROR: {result.stderr.strip()}"

    return clean_output(result.stdout)

# 5. Main pipeline
def main():
    vectorstore = load_vectorstore()

    query = input("Enter your medical question: ")

    context = retrieve_context(vectorstore, query)

    prompt = build_prompt(context, query)

    print("\nRAG pipeline ready. Generating answer...\n")

    answer = generate_answer(prompt)

    print("Final Answer:\n")
    print(answer)


if __name__ == "__main__":
    main()