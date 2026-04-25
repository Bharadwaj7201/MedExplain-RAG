import csv
from collections import defaultdict

input_file = "outputs.csv"
output_file = "comparison_outputs.csv"

# Store answers by question and model
data = defaultdict(dict)
models = set()

with open(input_file, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        question = row["question"]
        model = row["model"]
        answer = row["answer"]

        data[question][model] = answer
        models.add(model)

# Keep model columns in a fixed order if present
preferred_order = ["phi3", "gemma:2b", "tinyllama"]
ordered_models = [m for m in preferred_order if m in models] + sorted(models - set(preferred_order))

# Write comparison table
with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["question"] + ordered_models)

    for question, answers in data.items():
        row = [question] + [answers.get(model, "") for model in ordered_models]
        writer.writerow(row)

print(f"Comparison table saved to {output_file}")