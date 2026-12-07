"""Replay frozen SDU retrieval on the test questions using the verified Dev cache."""

import argparse
import hashlib
import importlib.util
import io
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV = HERE.parent / "retrieval_dev"
OUT = HERE / "data"
DEV_NOTEBOOK = DEV / "SDU_Retrieval_Dev.ipynb"
DEV_CACHE = DEV / "data/e5_embeddings_dev.npz"
DEV_MANIFEST = DEV / "data/e5_cache_manifest.json"
DEV_METRICS = DEV / "results/retrieval_dev_metrics.json"
CORPUS = ROOT / "outputs/sdu_rag_ru/corpus.jsonl"
TEST = ROOT / "outputs/sdu_rag_qa/test_questions.jsonl"
DEV_ASSETS = {
    "corpus.jsonl": CORPUS,
    "SDU_Retrieval_Dev.ipynb": DEV_NOTEBOOK,
    "retrieval_dev_metrics.json": DEV_METRICS,
    "e5_encoder.py": DEV / "e5_encoder.py",
    "e5_cache_manifest.json": DEV_MANIFEST,
    "e5_embeddings_dev.npz": DEV_CACHE,
    "dev_questions.jsonl": DEV / "data/dev_questions.jsonl",
    "bm25_dev_rankings.jsonl": DEV / "results/bm25_dev_rankings.jsonl",
    "e5_dev_rankings.jsonl": DEV / "results/e5_dev_rankings.jsonl",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(texts):
    return sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8"))


def jsonl(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def replay_dev_code(documents, dev_metrics, notebook_path=DEV_NOTEBOOK):
    """Use the exact tokenization and BM25 definitions frozen on Dev."""
    notebook = json.loads(notebook_path.read_bytes())
    source_cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    token_code = next(c for c in source_cells if c.startswith("TOKEN_PATTERN ="))
    token_code = token_code.split("\nchunks =", maxsplit=1)[0]
    bm25_code = next(c for c in source_cells if c.startswith("class BM25:"))
    bm25_code = bm25_code.split("\nbm25 =", maxsplit=1)[0]
    scope = {
        "__name__": __name__,
        "re": re, "unicodedata": unicodedata, "dataclass": dataclass,
        "Counter": Counter, "defaultdict": defaultdict, "math": math,
        "CHUNK_WORDS": dev_metrics["shared_config"]["chunk_words"],
        "OVERLAP_WORDS": dev_metrics["shared_config"]["overlap_words"],
        "K1": dev_metrics["bm25_config"]["k1"], "B": dev_metrics["bm25_config"]["b"],
    }
    exec(compile(token_code, str(notebook_path), "exec"), scope)
    exec(compile(bm25_code, str(notebook_path), "exec"), scope)
    chunks = [chunk for doc in documents for chunk in scope["chunk_document"](doc)]
    return chunks, scope["BM25"](chunks), sha256((token_code + bm25_code).encode("utf-8"))


def dense_rank(chunks, scores):
    indices = sorted(range(len(chunks)), key=lambda i: (
        -scores[i], chunks[i].doc_id, chunks[i].number
    ))
    by_doc = {}
    for i in indices:
        chunk = chunks[i]
        by_doc.setdefault(chunk.doc_id, (chunk, float(scores[i])))
    return list(by_doc.values())


def make_rows(questions, rank):
    rows = []
    for i, question in enumerate(questions):
        ranking = rank(i, question["question"])
        rows.append({
            "question_id": question["question_id"], "question": question["question"],
            "ranked_doc_ids": [chunk.doc_id for chunk, _ in ranking],
            "top_documents": [
                {"rank": rank_num, "doc_id": chunk.doc_id, "title": chunk.title,
                 "url": chunk.url, "score": round(score, 6), "chunk_number": chunk.number,
                 "start_char": chunk.start_char, "end_char": chunk.end_char, "text": chunk.text}
                for rank_num, (chunk, score) in enumerate(ranking[:5], start=1)
            ],
        })
    return rows


def verify_replay(dev_questions, bm25, chunks, passage_vectors, dev_vectors, assets):
    expected_bm25 = jsonl(assets["bm25_dev_rankings.jsonl"].read_bytes())
    expected_e5 = jsonl(assets["e5_dev_rankings.jsonl"].read_bytes())
    similarities = dev_vectors @ passage_vectors.T
    for actual, expected in (
        (make_rows(dev_questions, lambda i, text: bm25.search(text)), expected_bm25),
        (make_rows(dev_questions, lambda i, text: dense_rank(chunks, similarities[i])), expected_e5),
    ):
        assert len(actual) == len(expected) == len(dev_questions)
        for got, want in zip(actual, expected):
            assert got["question_id"] == want["question_id"]
            assert got["top_documents"] == want["top_documents"]


def validate(rows, questions, documents):
    by_id = {doc["doc_id"]: doc for doc in documents}
    for row, question in zip(rows, questions):
        assert row["question_id"] == question["question_id"]
        assert row["question"] == question["question"]
        assert len(row["ranked_doc_ids"]) == len(set(row["ranked_doc_ids"]))
        assert set(row["ranked_doc_ids"]) <= by_id.keys()
        top = row["top_documents"]
        assert [item["rank"] for item in top] == list(range(1, 6))
        assert [item["doc_id"] for item in top] == row["ranked_doc_ids"][:5]
        for item in top:
            source = by_id[item["doc_id"]]
            assert item["title"] == source["title"] and item["url"] == source["url"]
            assert item["text"] == source["text"][item["start_char"]:item["end_char"]]


def save(path, contents):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(contents, encoding="utf-8")
    temp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, help="Flat directory containing the frozen Dev assets.")
    parser.add_argument("--test-questions", type=Path, default=TEST,
                        help="Test question JSONL with no answer key fields.")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--allow-model-download", action="store_true",
                        help="Allow downloading the frozen E5 model revision if it is absent locally.")
    args = parser.parse_args(argv)
    assets = ({name: args.assets_dir / name for name in DEV_ASSETS}
              if args.assets_dir is not None else DEV_ASSETS)
    encoder_path = assets["e5_encoder.py"]
    spec = importlib.util.spec_from_file_location("sdu_frozen_e5_encoder", encoder_path)
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    corpus_raw = assets["corpus.jsonl"].read_bytes()
    questions_raw = args.test_questions.read_bytes()
    documents, questions = jsonl(corpus_raw), jsonl(questions_raw)
    assert len(questions) == 100 and len(documents) == 79
    assert [q["question_id"] for q in questions] == [f"test_{i:03d}" for i in range(1, 101)]
    assert all(set(q) == {"question_id", "question", "language", "corpus_snapshot_date"} for q in questions)
    dev_metrics = json.loads(assets["retrieval_dev_metrics.json"].read_bytes())
    assert dev_metrics["inputs_sha256"]["corpus.jsonl"] == sha256(corpus_raw)
    chunks, bm25, indexing_code_hash = replay_dev_code(documents, dev_metrics, assets["SDU_Retrieval_Dev.ipynb"])
    assert len(chunks) == 441
    passages = [f"{chunk.title} {chunk.text}" for chunk in chunks]
    passage_fingerprint = fingerprint(passages)
    cache_manifest = json.loads(assets["e5_cache_manifest.json"].read_bytes())
    cache_provenance = cache_manifest["provenance"]
    assert cache_provenance["model"] == encoder.MODEL_ID and cache_provenance["revision"] == encoder.MODEL_REVISION
    assert cache_provenance["passages_sha256"] == passage_fingerprint
    assert cache_manifest["execution"]["max_tokens"] == encoder.MAX_TOKENS
    assert cache_manifest["execution"]["passages"] == len(chunks)
    cache_bytes = assets["e5_embeddings_dev.npz"].read_bytes()
    assert sha256(cache_bytes) == cache_manifest["vectors_sha256"]
    with np.load(io.BytesIO(cache_bytes), allow_pickle=False) as cached:
        passage_vectors = cached["passage_vectors"]
        dev_question_vectors = cached["question_vectors"]
    assert passage_vectors.shape == (len(chunks), encoder.EMBEDDING_DIM)
    assert passage_vectors.dtype == np.float32 and np.isfinite(passage_vectors).all()
    assert np.allclose(np.linalg.norm(passage_vectors, axis=1), 1, atol=1e-5)
    dev_questions = jsonl(assets["dev_questions.jsonl"].read_bytes())
    assert fingerprint([q["question"] for q in dev_questions]) == cache_provenance["questions_sha256"]
    verify_replay(dev_questions, bm25, chunks, passage_vectors, dev_question_vectors, assets)
    print("Frozen BM25 and E5 rankings match the saved Dev top-5 outputs exactly.", flush=True)

    bm25_rows = make_rows(questions, lambda i, text: bm25.search(text))
    validate(bm25_rows, questions, documents)
    bm25_path = args.output_dir / "bm25_test_rankings.jsonl"
    save(bm25_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in bm25_rows))
    print("BM25 ranked 100 questions. Encoding Test queries with frozen E5 weights.", flush=True)

    question_texts = [q["question"] for q in questions]
    # The existing encoder takes passages and questions. One repeated passage verifies the
    # active model revision and numerical agreement with the hash-verified cache.
    anchor_vector, test_vectors, execution = encoder.encode_e5(
        passages[:1], question_texts, device="cpu", local_files_only=not args.allow_model_download,
    )
    assert np.allclose(anchor_vector[0], passage_vectors[0], rtol=1e-3, atol=1e-5)
    assert test_vectors.shape == (len(questions), encoder.EMBEDDING_DIM) and np.isfinite(test_vectors).all()
    similarities = test_vectors @ passage_vectors.T
    e5_rows = make_rows(questions, lambda i, text: dense_rank(chunks, similarities[i]))
    validate(e5_rows, questions, documents)
    e5_path = args.output_dir / "e5_test_rankings.jsonl"
    save(e5_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in e5_rows))

    provenance = {
        "split": "test", "questions": len(questions), "documents": len(documents),
        "chunks": len(chunks), "snapshot_date": documents[0]["snapshot_date"],
        "shared_config": dev_metrics["shared_config"], "bm25_config": dev_metrics["bm25_config"],
        "e5_config": {"model": encoder.MODEL_ID, "revision": encoder.MODEL_REVISION,
                      "dimension": encoder.EMBEDDING_DIM, "max_tokens": encoder.MAX_TOKENS,
                      "batch_size": encoder.BATCH_SIZE, "device": execution["device"],
                      "truncated_passages": cache_manifest["execution"]["truncated_passages"],
                      "truncated_test_questions": execution["truncated_questions"]},
        "source_hashes": {"corpus": sha256(corpus_raw), "test_questions": sha256(questions_raw),
                          "passages": passage_fingerprint, "dev_embedding_vectors": sha256(cache_bytes),
                          "dev_indexing_code": indexing_code_hash,
                          "dev_e5_encoder": sha256(encoder_path.read_bytes())},
        "output_hashes": {path.name: sha256(path.read_bytes()) for path in (bm25_path, e5_path)},
        "verification": {"dev_top_5_replayed": True, "e5_passage_cache_verified": True,
                         "test_answer_key_loaded": False, "top_5_chunks_match_corpus": True},
    }
    save(args.output_dir / "retrieval_provenance.json", json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(f"Frozen test rankings verified and saved: {bm25_path.name}, {e5_path.name}.", flush=True)


if __name__ == "__main__":
    main()
