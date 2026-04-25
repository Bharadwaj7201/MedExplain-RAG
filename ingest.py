import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_PATH = "data"

all_documents = []

for file in os.listdir(DATA_PATH):
    if file.endswith(".pdf"):
        file_path = os.path.join(DATA_PATH, file)
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        all_documents.extend(documents)

print(len(all_documents))
print(all_documents[0].page_content[:300])

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(all_documents)

print(len(chunks))
print(chunks[0].page_content[:300])

# Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create FAISS index
vectorstore = FAISS.from_documents(chunks, embeddings)

# Save index
vectorstore.save_local("faiss_index")

print("FAISS index created and saved")