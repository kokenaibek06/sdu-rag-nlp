"""Ask a new question against the frozen SDU retrieval setup."""

import argparse
import hashlib
import importlib.util
import io
import json
import math
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from protocol import MAX_NEW_TOKENS, TOP_K, VARIANTS, build_inputs, read_jsonl


HERE = Path(__file__).resolve().parent
ASSET_NAMES = (
    "corpus.jsonl", "SDU_Retrieval_Dev.ipynb", "retrieval_dev_metrics.json",
    "e5_encoder.py", "e5_cache_manifest.json", "e5_embeddings_dev.npz",
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def asset_files(assets_dir):
    if assets_dir is not None:
        return {name: assets_dir / name for name in ASSET_NAMES}
    packaged = HERE / "demo_assets"
    if packaged.is_dir():
        return {name: packaged / name for name in ASSET_NAMES}
    dev = HERE.parent / "retrieval_dev"
    return {
        "corpus.jsonl": HERE.parents[1] / "outputs/sdu_rag_ru/corpus.jsonl",
        "SDU_Retrieval_Dev.ipynb": dev / "SDU_Retrieval_Dev.ipynb",
        "retrieval_dev_metrics.json": dev / "results/retrieval_dev_metrics.json",
        "e5_encoder.py": dev / "e5_encoder.py",
        "e5_cache_manifest.json": dev / "data/e5_cache_manifest.json",
        "e5_embeddings_dev.npz": dev / "data/e5_embeddings_dev.npz",
    }


def load_index(assets):
    metrics = json.loads(assets["retrieval_dev_metrics.json"].read_bytes())
    corpus = assets["corpus.jsonl"]
    if sha256(corpus.read_bytes()) != metrics["inputs_sha256"]["corpus.jsonl"]:
        raise ValueError("Корпус не соответствует зафиксированному запуску Dev.")
    documents = read_jsonl(corpus)
    notebook = json.loads(assets["SDU_Retrieval_Dev.ipynb"].read_bytes())
    code_cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    chunk_code = next(code for code in code_cells if code.startswith("TOKEN_PATTERN ="))
    bm25_code = next(code for code in code_cells if code.startswith("class BM25:"))
    scope = {
        "__name__": __name__, "re": re, "dataclass": dataclass, "unicodedata": unicodedata,
        "defaultdict": defaultdict, "Counter": Counter, "math": math,
        "CHUNK_WORDS": metrics["shared_config"]["chunk_words"],
        "OVERLAP_WORDS": metrics["shared_config"]["overlap_words"],
        "K1": metrics["bm25_config"]["k1"], "B": metrics["bm25_config"]["b"],
    }
    exec(compile(chunk_code.split("\nchunks =", 1)[0], str(assets["SDU_Retrieval_Dev.ipynb"]), "exec"), scope)
    exec(compile(bm25_code.split("\nbm25 =", 1)[0], str(assets["SDU_Retrieval_Dev.ipynb"]), "exec"), scope)
    chunks = [chunk for doc in documents for chunk in scope["chunk_document"](doc)]
    if len(chunks) != metrics["chunks"]:
        raise ValueError("Число фрагментов отличается от зафиксированного запуска Dev.")
    return chunks, scope["BM25"], metrics


def rank_e5(assets, chunks, metrics, question, local_only):
    try:
        import numpy as np
    except ImportError:
        raise RuntimeError("Для E5 установите numpy, torch и transformers.") from None

    spec = importlib.util.spec_from_file_location("sdu_e5_encoder", assets["e5_encoder.py"])
    encoder = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(encoder)
    except ImportError:
        raise RuntimeError("Для E5 установите numpy, torch и transformers.") from None
    passages = [f"{chunk.title} {chunk.text}" for chunk in chunks]
    manifest = json.loads(assets["e5_cache_manifest.json"].read_bytes())
    cache = assets["e5_embeddings_dev.npz"].read_bytes()
    if (
        sha256(cache) != manifest["vectors_sha256"]
        or sha256(json.dumps(passages, ensure_ascii=False).encode("utf-8"))
        != manifest["provenance"]["passages_sha256"]
        or encoder.MODEL_ID != metrics["embeddings"]["model"]
        or encoder.MODEL_REVISION != metrics["embeddings"]["revision"]
        or encoder.MODEL_ID != manifest["provenance"]["model"]
        or encoder.MODEL_REVISION != manifest["provenance"]["revision"]
    ):
        raise ValueError("Кэш E5 не соответствует зафиксированным входам Dev.")
    with np.load(io.BytesIO(cache), allow_pickle=False) as saved:
        vectors = saved["passage_vectors"]
    if vectors.shape != (len(chunks), encoder.EMBEDDING_DIM) or not np.isfinite(vectors).all():
        raise ValueError("Не удалось проверить форму и значения кэша E5.")
    reference, query, _ = encoder.encode_e5(passages[:1], [question], device="cpu", local_files_only=local_only)
    if not np.allclose(reference[0], vectors[0], rtol=1e-3, atol=1e-5):
        raise ValueError("Сверка локальной модели с кэшем E5 не прошла.")
    scores = query[0] @ vectors.T
    ranked = sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i].doc_id, chunks[i].number))
    by_doc = {}
    for i in ranked:
        chunk = chunks[i]
        by_doc.setdefault(chunk.doc_id, (chunk, float(scores[i])))
    return list(by_doc.values())[:TOP_K]


def find_sources(args, question):
    if args.variant == "llm_only":
        return []
    if args.variant == "e5_rag" and args.e5_python is not None:
        command = [str(args.e5_python.expanduser()), str(Path(__file__).resolve()),
                   "--variant", "e5_rag", "--search-only", "--json-sources"]
        if args.assets_dir is not None:
            command.extend(["--assets-dir", str(args.assets_dir)])
        if args.e5_local_only:
            command.append("--e5-local-only")
        result = subprocess.run([*command, "--", question], capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        return json.loads(result.stdout)
    assets = asset_files(args.assets_dir)
    chunks, bm25, metrics = load_index(assets)
    if args.variant == "bm25_rag":
        ranked = bm25(chunks).search(question, limit=TOP_K)
    else:
        ranked = rank_e5(assets, chunks, metrics, question, args.e5_local_only)
    return [
        {"doc_id": chunk.doc_id, "title": chunk.title, "url": chunk.url,
         "text": chunk.text, "chunk_number": chunk.number, "score": score}
        for chunk, score in ranked
    ]


def demo_case(question, variant, hits):
    row = {"question_id": "demo_001", "question": question}
    empty = {**row, "top_documents": []}
    found = {**row, "top_documents": hits}
    cases = build_inputs([row], [found if variant == "bm25_rag" else empty],
                         [found if variant == "e5_rag" else empty])
    return next(case for case in cases if case["variant"] == variant)


def complete_mlx(case, model_dir):
    try:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
    except ImportError:
        raise RuntimeError("Для локального Qwen на Apple Silicon установите mlx-lm.") from None
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Папка модели не найдена: {model_dir}")
    model, tokenizer = load(str(model_dir))
    prompt = tokenizer.apply_chat_template(case["messages"], add_generation_prompt=True, tokenize=True)
    if not isinstance(prompt, list):
        prompt = prompt["input_ids"]
    return generate(model, tokenizer, prompt=prompt, max_tokens=MAX_NEW_TOKENS,
                    sampler=make_sampler(temp=0.0), verbose=False).strip()


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Демонстрация поиска и ответов по зафиксированному корпусу SDU.",
        epilog="Для поиска BM25 достаточно Python. Для E5 нужны numpy, torch, transformers и веса E5. "
               "Для локального Qwen нужны Apple Silicon, mlx-lm и папка весов.",
    )
    p.add_argument("question", nargs="?", help="новый вопрос на русском языке")
    p.add_argument("--variant", choices=VARIANTS, default="bm25_rag")
    p.add_argument("--model-dir", type=Path, help="путь к весам mlx-community/Qwen2.5-3B-Instruct-4bit")
    p.add_argument("--assets-dir", type=Path, help="папка с файлами корпуса и замороженного поиска")
    p.add_argument("--e5-local-only", action="store_true", help="использовать только уже скачанные веса E5")
    p.add_argument("--e5-python", type=Path, help="путь к Python с PyTorch, если MLX находится в другом окружении")
    p.add_argument("--search-only", action="store_true", help="вывести найденные источники без генерации")
    p.add_argument("--json-sources", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.search_only and args.variant == "llm_only":
        p.error("Для --search-only выберите bm25_rag или e5_rag.")
    if not args.search_only and args.model_dir is None:
        p.error("Для локального ответа укажите --model-dir.")
    question = (args.question if args.question is not None else input("Вопрос: ")).strip()
    if not question:
        p.error("Введите непустой вопрос.")
    try:
        hits = find_sources(args, question)
        if args.json_sources:
            print(json.dumps(hits, ensure_ascii=False))
            return
        if not args.search_only:
            case = demo_case(question, args.variant, hits)
            answer = complete_mlx(case, args.model_dir.expanduser())
            print(f"Ответ\n{answer}\n")
        print(f"Вопрос\n{question}\n")
        if hits:
            print("Найденные источники")
            for i, hit in enumerate(hits, start=1):
                snippet = " ".join(hit["text"].split())
                print(f"{i}. [{hit['doc_id']}] {hit['title']} · {hit['score']:.4f}")
                print(hit["url"])
                print(snippet[:240] + ("…" if len(snippet) > 240 else ""))
        elif args.variant != "llm_only":
            print("Поиск не нашёл фрагментов для этого вопроса.")
    except (FileNotFoundError, ValueError, RuntimeError, TimeoutError) as exc:
        p.exit(1, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
