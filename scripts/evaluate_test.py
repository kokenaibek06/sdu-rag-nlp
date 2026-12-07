"""Join locked prompts, retrieval, answers and independent answer annotations."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from protocol import TOP_K, VARIANTS, read_jsonl, write_jsonl


VARIANT_NAMES = {"llm_only": "Без поиска", "bm25_rag": "BM25 + LLM", "e5_rag": "E5 + LLM"}
LIMITS = (1, 3, 5)


def identity(row):
    return row["question_id"], row["variant"]


def index(rows, key):
    indexed = {key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Repeated ID in evaluation input")
    return indexed


def retrieval_rows(data, gold):
    outputs = {}
    for variant, filename in (("bm25_rag", "bm25_test_rankings.jsonl"), ("e5_rag", "e5_test_rankings.jsonl")):
        rows = index(read_jsonl(data/filename), lambda r: r["question_id"])
        if rows.keys() != gold.keys():
            raise ValueError(f"Question set mismatch for {variant}")
        outputs[variant] = {}
        for qid, ranking in rows.items():
            expected = set(gold[qid]["gold_doc_ids"])
            if ranking["question"] != gold[qid]["question"]:
                raise ValueError(f"Question text mismatch for {qid}")
            hits = ranking["top_documents"]
            ids = [item["doc_id"] for item in hits]
            if len(ids) != len(set(ids)) or ids != ranking["ranked_doc_ids"][:len(ids)]:
                raise ValueError(f"Invalid ranking for {qid}")
            evidence = defaultdict(list)
            for fragment in gold[qid]["evidence"]:
                evidence[fragment["doc_id"]].append(fragment["quote"])
            covered = any(hit["doc_id"] in evidence and all(q in hit["text"] for q in evidence[hit["doc_id"]])
                          for hit in hits[:TOP_K])
            outputs[variant][qid] = {
                "hits": {str(k): bool(set(ids[:k]) & expected) for k in LIMITS},
                "all_gold_quotes_in_context": covered, "ids": ids[:TOP_K],
            }
    return outputs


def read_answers(path, prompt_map, complete):
    rows = index(read_jsonl(path), identity)
    if (complete and rows.keys() != prompt_map.keys()) or not rows.keys() <= prompt_map.keys():
        raise ValueError("Answer set does not match expected prompts")
    for key, row in rows.items():
        p = prompt_map[key]
        if row["prompt_sha256"] != p["prompt_sha256"] or row["context_doc_ids"] != p["context_doc_ids"]:
            raise ValueError(f"Answer source does not match prompt for {key}")
        if not isinstance(row["answer"], str):
            raise ValueError(f"Answer is not a string for {key}")
    return rows


def review_id(key):
    qid, variant = key
    return hashlib.sha256(f"sdu-test-review-v1:{qid}:{variant}".encode()).hexdigest()[:12]


def write_review_packet(path, answers, gold):
    rows = []
    for key, response in answers.items():
        qid, variant = key
        g = gold[qid]
        rows.append({"review_id": review_id(key), "question_id": qid, "question": g["question"],
                     "reference_answer": g["reference_answer"],
                     "required_facts": json.dumps(g["required_facts"], ensure_ascii=False),
                     "answer": response["answer"], "correct": "", "reason": ""})
    rows.sort(key=lambda item: (item["question_id"], item["review_id"]))
    write_csv(path, rows)


def human_labels(path, answers):
    keys = {review_id(key): key for key in answers}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = index(list(csv.DictReader(stream)), lambda row: row["review_id"])
    if rows.keys() != keys.keys():
        raise ValueError("Human review CSV must contain exactly the 300 exported review IDs")
    labels = {}
    for ident, row in rows.items():
        key = keys[ident]
        if row["question_id"] != key[0] or row["answer"] != safe_csv_value(answers[key]["answer"]):
            raise ValueError(f"Human review answer does not match the export for {ident}")
        if row["correct"] not in ("0", "1") or not row["reason"].strip():
            raise ValueError(f"Human review needs a 0 or 1 and a reason for {ident}")
        labels[key] = {"correct": int(row["correct"]), "reason": row["reason"].strip()}
    return labels


def safe_csv_value(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: safe_csv_value(v) for k, v in row.items()} for row in rows)


def metrics_for(answers, labels, retrieval, gold):
    if labels is not None and answers.keys() != labels.keys():
        raise ValueError("Review does not cover the exact answer set")
    totals = {}
    trace = []
    for variant in VARIANTS:
        expected = retrieval.get(variant)
        total = sum(v == variant for _, v in answers)
        correct = 0 if labels is not None else None
        category_counts = Counter()
        for qid, answer_variant in sorted(answers):
            if answer_variant != variant:
                continue
            row = answers[qid, variant]
            lab = labels[qid, variant] if labels is not None else None
            facts = gold[qid]
            paths = expected[qid] if expected is not None else None
            grade, reason, category = None, "", ""
            if lab is not None:
                grade, reason = lab["correct"], lab["reason"]
                if type(grade) is not int or grade not in (0, 1) or not reason.strip():
                    raise ValueError(f"Invalid review for {qid}")
                correct += grade
                if not grade:
                    if paths is None:
                        category = "Ошибка ответа без поиска"
                    elif not paths["hits"][str(TOP_K)]:
                        category = "Эталонная страница вне контекста"
                    elif not paths["all_gold_quotes_in_context"]:
                        category = "В контексте нет полной эталонной цитаты"
                    else:
                        category = "Ошибка ответа при наличии эталонной цитаты"
                    category_counts[category] += 1
            trace.append({"question_id": qid, "variant": variant, "question": facts["question"],
                          "reference_answer": facts["reference_answer"], "answer": row["answer"],
                          "correct": grade, "reason": reason, "category": category,
                          "context_doc_ids": row["context_doc_ids"], "gold_doc_ids": facts["gold_doc_ids"],
                          "gold_hit_at_3": None if paths is None else paths["hits"][str(TOP_K)],
                          "exact_gold_evidence_in_context": None if paths is None else paths["all_gold_quotes_in_context"]})
        totals[variant] = {
            "correct": correct, "total": total, "accuracy": None if correct is None or not total else correct/total,
            "hit_at": None if expected is None else {str(k): sum(v["hits"][str(k)] for v in expected.values()) for k in LIMITS},
            "errors": dict(category_counts),
        }
    return totals, trace


def choose_best(metrics):
    peak = max(row["correct"] for row in metrics.values())
    leaders = [v for v in VARIANTS if metrics[v]["correct"] == peak]
    selected = max(leaders, key=lambda v: (metrics[v]["hit_at"] or {}).get(str(TOP_K), 0))
    return leaders, selected


def run(data, results, out, human_review=None):
    data, results, out = map(Path, (data, results, out))
    out.mkdir(parents=True, exist_ok=True)
    prompts = index(read_jsonl(data/"test_prompts.jsonl"), identity)
    gold = index(read_jsonl(data/"test_answer_key.jsonl"), lambda r: r["question_id"])
    if len(gold) != 100 or len(prompts) != 300:
        raise ValueError("Expected 100 Test questions and 300 prompts")
    retrieval = retrieval_rows(data, gold)
    answers = read_answers(results/"qwen/generation_answers.jsonl", prompts, complete=True)
    if human_review is None:
        labels = index(read_jsonl(results/"qwen_review.jsonl"), identity)
        reviewer_status = "Предварительная поэлементная разметка Codex"
    else:
        labels = human_labels(human_review, answers)
        reviewer_status = "Оценки из заполненной командой таблицы"
    write_review_packet(out/"qwen_review_blind.csv", answers, gold)
    metrics, trace = metrics_for(answers, labels, retrieval, gold)
    write_jsonl(out/"qwen_review_all.jsonl", trace)
    leaders, selected = choose_best(metrics)
    errors = sorted((row for row in trace if row["variant"] == selected and row["correct"] == 0),
                    key=lambda row: (row["category"], row["question_id"]))
    write_jsonl(out/"best_errors.jsonl", errors)
    write_csv(out/"best_errors.csv", errors)

    summary = {"questions": 100, "review_status": reviewer_status, "variants": metrics,
               "best_variants": leaders, "selected_best": selected,
               "error_counts": metrics[selected]["errors"], "error_examples": errors}
    (out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--output", type=Path, default=Path("reports"))
    cli.add_argument("--human-review", type=Path, help="Filled blind review CSV with a score and reason per answer")
    args = cli.parse_args()
    result = run(args.data, args.results, args.output, human_review=args.human_review)
    print(json.dumps({k: v for k, v in result.items() if k != "error_examples"}, ensure_ascii=False, indent=2))
