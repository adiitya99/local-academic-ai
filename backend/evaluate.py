import json
import time
import tracemalloc
from pathlib import Path

from backend.generation import generate_response


QUESTIONS_PATH = Path("evaluation/questions.json")
REPORT_PATH = Path("reports/evaluation_results.json")

ABSTENTION_TEXT = "I don't know based on the provided documents."


def evaluate():
    with open(QUESTIONS_PATH, "r", encoding="utf-8-sig") as file:
        questions = json.load(file)

    results = []
    correct = 0
    total_time = 0
    memory_values = []

    print(f"Starting evaluation of {len(questions)} questions...\n")

    for item in questions:
        question = item["question"]
        expected_type = item["type"]

        tracemalloc.start()
        start_time = time.perf_counter()

        try:
            result = generate_response(question)
            elapsed = time.perf_counter() - start_time

            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            answer = result["answer"]
            sources = result.get("sources", [])

            abstained = ABSTENTION_TEXT.lower() in answer.lower()

            passed = (
                not abstained if expected_type == "answerable"
                else abstained
            )

            if passed:
                correct += 1

            memory_mb = peak / (1024 * 1024)
            total_time += elapsed
            memory_values.append(memory_mb)

            record = {
                "id": item["id"],
                "question": question,
                "expected_type": expected_type,
                "answer": answer,
                "sources": sources,
                "abstained": abstained,
                "passed": passed,
                "response_time_seconds": round(elapsed, 3),
                "peak_python_memory_mb": round(memory_mb, 3)
            }

            results.append(record)

            status = "PASS" if passed else "FAIL"

            print(
                f"[{status}] Q{item['id']} | "
                f"{elapsed:.2f}s | {memory_mb:.2f} MB"
            )

        except Exception as error:
            tracemalloc.stop()

            results.append({
                "id": item["id"],
                "question": question,
                "expected_type": expected_type,
                "error": str(error),
                "passed": False
            })

            print(f"[ERROR] Q{item['id']}: {error}")

    total = len(questions)
    failed = total - correct

    accuracy = (correct / total * 100) if total else 0
    avg_time = (total_time / total) if total else 0
    avg_memory = (
        sum(memory_values) / len(memory_values)
        if memory_values else 0
    )

    summary = {
        "total_questions": total,
        "correct": correct,
        "incorrect": failed,
        "answerability_accuracy_percent": round(accuracy, 2),
        "average_response_time_seconds": round(avg_time, 3),
        "total_response_time_seconds": round(total_time, 3),
        "average_peak_python_memory_mb": round(avg_memory, 3),
        "memory_measurement": (
            "Python allocations measured using tracemalloc; "
            "excludes native and external process memory."
        )
    }

    report = {
        "summary": summary,
        "results": results
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== EVALUATION SUMMARY ==========")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    evaluate()
