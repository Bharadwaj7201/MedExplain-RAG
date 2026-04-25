# MedExplain RAG

MedExplain RAG is a patient-friendly system that explains medical lab test results using **Retrieval-Augmented Generation (RAG)**.

Instead of relying only on Large Language Models (LLMs), the system retrieves relevant information from trusted medical documents and generates accurate, easy-to-understand explanations.

---

## Features

- Medical knowledge base using lab test PDFs  
- FAISS-based semantic search for context retrieval  
- Multiple LLMs (Phi-3, Gemma 2B, TinyLlama via Ollama)  
- Interactive chatbot using Streamlit  
- Model evaluation and comparison framework  
- Safe, patient-friendly responses (non-diagnostic)

---

## How It Works
1. User asks a medical lab-related question  
2. System retrieves relevant content from medical PDFs  
3. Retrieved context is combined with the question  
4. LLM generates a simplified explanation based on that context

```text
User Question → FAISS Retrieval → Context → LLM → Answer
```

## Tech Stack
- Python
- LangChain
- FAISS
- Ollama (Local LLMs)
- Streamlit

## Models Used
- Phi-3 → Detailed and structured explanations
- Gemma 2B → Concise and stable responses
- TinyLlama → Lightweight and fast

## Evaluation

The system was evaluated using:

- Accuracy
- Completeness
- Clarity
- Performance

Results show:
- Larger models provide better explanations
- Smaller models are faster but less detailed

## How to Run
1. Install dependencies
pip install -r requirements.txt
2. Run ingestion (build vector DB)
python ingest.py
3. Start chatbot
streamlit run app.py

Project Structure
<img width="735" height="339" alt="image" src="https://github.com/user-attachments/assets/4ad1a7aa-63d3-4155-853f-1d56b3624da5" />

## Demo Link
```text
https://youtu.be/cgaPHO9fCps?si=E-ztFruP5o7HEqZo
```
