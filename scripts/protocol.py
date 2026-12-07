"""Frozen prompt construction, carried over from the SDU Dev experiment."""
import hashlib
import json
from pathlib import Path

TOP_K = 3
MAX_NEW_TOKENS = 96
VARIANTS = ("llm_only", "bm25_rag", "e5_rag")
SYSTEM_PROMPT = (
    "Ты отвечаешь на вопросы о SDU University. Пиши кратко и по-русски. "
    "Если переданы фрагменты сайта SDU, используй их для ответа. Укажи ID "
    "использованной страницы в квадратных скобках. Если во фрагментах не хватает "
    "сведений, скажи, чего не удалось найти. Если фрагменты не переданы, "
    "ответь по своим знаниям и сообщи, если не уверен."
)


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                          encoding="utf-8")


def build_inputs(questions, bm25_rows, e5_rows):
    ranks = {"bm25_rag": {r["question_id"]: r for r in bm25_rows},
             "e5_rag": {r["question_id"]: r for r in e5_rows}}
    result = []
    for row in questions:
        question_id, question = row["question_id"], row["question"]
        for variant in VARIANTS:
            hits = []
            if variant in ranks:
                ranking = ranks[variant][question_id]
                if ranking["question"] != question:
                    raise ValueError(f"Different text for {question_id}")
                hits = ranking["top_documents"][:TOP_K]
            ids = [h["doc_id"] for h in hits]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Repeated doc_id for {question_id}")
            context = "\n\n".join(f"[{hit['doc_id']}] {hit['title']}\n{hit['text']}" for hit in hits)
            user = f"Вопрос: {question}"
            if context:
                user += "\n\nФрагменты сайта SDU:\n" + context
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user}]
            digest = hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            result.append({"question_id": question_id, "question": question, "variant": variant,
                           "messages": messages, "context_doc_ids": ids, "prompt_sha256": digest})
    return result


def prepare(data_dir):
    data_dir = Path(data_dir)
    questions = read_jsonl(data_dir/"test_questions.jsonl")
    assert len(questions) == 100
    assert [row["question_id"] for row in questions] == [f"test_{i:03d}" for i in range(1, 101)]
    cases = build_inputs(questions, read_jsonl(data_dir/"bm25_test_rankings.jsonl"),
                         read_jsonl(data_dir/"e5_test_rankings.jsonl"))
    assert len(cases) == len({(r["question_id"], r["variant"]) for r in cases}) == 300
    path = data_dir/"test_prompts.jsonl"
    write_jsonl(path, cases)
    return path


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-dir", type=Path, default=Path("data"))
    print(prepare(cli.parse_args().data_dir))
