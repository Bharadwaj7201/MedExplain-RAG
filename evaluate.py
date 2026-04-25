import json
import csv
from rag_pipeline import load_vectorstore, retrieve_context, build_prompt, generate_answer

MODELS = ["phi3", "gemma:2b", "tinyllama"]

def load_questions(file_path="questions.json"):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    vectorstore = load_vectorstore()
    questions = load_questions()

    with open("outputs.csv", "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["question", "model", "answer"])

        for question in questions:
            print(f"\nQuestion: {question}")
            context = retrieve_context(vectorstore, question)
            prompt = build_prompt(context, question)

            for model in MODELS:
                print(f"  Running model: {model}")
                answer = generate_answer(prompt, model_name=model)
                writer.writerow([question, model, answer])

    print("\n3-model evaluation completed. Results saved to outputs.csv")

if __name__ == "__main__":
    main()