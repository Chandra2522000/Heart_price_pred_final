mport json
from pathlib import Path
import hybrid_backend as backend

BASE_DIR = Path(r"D:\Hybrid_RAG_SQL_Chatbot")
EVAL_FILE = Path(r"D:\seed_data\eval_questions.json")
OUTPUT_FILE = BASE_DIR / "eval_results.json"

print("\n========== CHATBOT EVALUATION ==========")

# Initialize chatbot
backend.initialize_system()

# Load assessment questions
with open(EVAL_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)

results = []

for item in questions:

    question_id = item["id"]
    question = item["question"]

    print("\n" + "=" * 70)
    print("QUESTION ID:", question_id)
    print("QUESTION:", question)

    record = {
        "id": question_id,
        "question": question
    }

    try:
        response = backend.answer_question(question)

        record["route"] = response.get("route")
        record["answer"] = response.get("answer")
        record["sql"] = response.get("sql")
        record["citations"] = response.get("citations")
        record["database_results"] = response.get(
            "database_results"
        )

        print("\nROUTE:", record["route"])
        print("\nANSWER:", record["answer"])

        if record["sql"]:
            print("\nGENERATED SQL:")
            print(record["sql"])

    except Exception as error:
        record["error"] = str(error)
        print("\nERROR:", error)

    results.append(record)

# Save evaluation results
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False, default=str)

print("\n========== EVALUATION COMPLETED ==========")
print("Total Questions:", len(questions))
print("Results Saved:", OUTPUT_FILE)