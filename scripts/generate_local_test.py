"""Generate Test answers from frozen prompts with the Dev Qwen settings."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time


MODEL = 'mlx-community/Qwen2.5-3B-Instruct-4bit'
MAX_NEW_TOKENS = 96
TOP_K = 3
VARIANTS = ('llm_only', 'bm25_rag', 'e5_rag')
DEV_WEIGHTS = {
    'model.safetensors': 'f212cf6fb9923281a09c135e05d43a052ee5ef7121f5b1dc0b0fb2de80f97cfd'
}


def row_key(row):
    return row['question_id'], row['variant']


def jsonl(raw):
    return [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]


def validate_prompts(raw):
    cases = jsonl(raw)
    expected = {(f'test_{n:03d}', variant) for variant in VARIANTS for n in range(1, 101)}
    keys = [row_key(row) for row in cases]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Expected one row for each of the 100 Test questions in each variant.')
    for row in cases:
        messages = row['messages']
        ids = row['context_doc_ids']
        if (not isinstance(messages, list) or len(messages) != 2
                or [m['role'] for m in messages] != ['system', 'user']
                or not all(isinstance(m['content'], str) and m['content'] for m in messages)):
            raise ValueError(f'Invalid messages for {row_key(row)}')
        encoded = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode('utf-8')
        if hashlib.sha256(encoded).hexdigest() != row['prompt_sha256']:
            raise ValueError(f'Prompt SHA-256 mismatch for {row_key(row)}')
        if (not isinstance(ids, list) or not all(isinstance(doc, str) for doc in ids)
                or len(ids) > TOP_K or len(ids) != len(set(ids))
                or (row['variant'] == 'llm_only' and ids)):
            raise ValueError(f'Invalid context document IDs for {row_key(row)}')
    return cases


def hash_weights(model_dir):
    hashes = {}
    for path in sorted(model_dir.glob('*.safetensors')):
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        hashes[path.name] = digest.hexdigest()
    return hashes


def encode(tokenizer, messages):
    tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    return tokens if isinstance(tokens, list) else tokens['input_ids']


@contextmanager
def output_lock(directory):
    with (directory / '.generation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Another generation process is writing to {directory}.') from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def atomic_write(path, text):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def load_resume(path, cases):
    expected = {row_key(case): case for case in cases}
    complete = {}
    if not path.exists():
        return complete
    for row in jsonl(path.read_bytes()):
        key = row_key(row)
        case = expected.get(key)
        if (case is None or key in complete or row['prompt_sha256'] != case['prompt_sha256']
                or row['context_doc_ids'] != case['context_doc_ids']
                or not isinstance(row['answer'], str)):
            raise ValueError(f'Invalid checkpoint answer for {key}.')
        complete[key] = row
    return complete


def save_answers(path, cases, complete):
    atomic_write(path, ''.join(json.dumps(complete[row_key(case)], ensure_ascii=False) + '\n'
                              for case in cases if row_key(case) in complete))


def verify_dev(model, tokenizer, sampler, prompts_file, answers_file, batch_size):
    from mlx_lm import batch_generate, generate

    cases = jsonl(prompts_file.read_bytes())
    known = {row_key(row): row for row in jsonl(answers_file.read_bytes())}
    if not cases or any(not row['question_id'].startswith('dev_') or row_key(row) not in known for row in cases):
        raise ValueError('Inputs for verification must come from the recorded Dev run.')
    prompts = [encode(tokenizer, row['messages']) for row in cases]
    for row, tokens in zip(cases, prompts):
        record = known[row_key(row)]
        if (row['prompt_sha256'] != record['prompt_sha256'] or len(tokens) != record['input_tokens']
                or row['context_doc_ids'] != record['context_doc_ids']):
            raise ValueError(f'Dev prompt or token count differs for {row_key(row)}')
    start = time.monotonic()
    batched = []
    for offset in range(0, len(cases), batch_size):
        batch = prompts[offset:offset + batch_size]
        response = batch_generate(model, tokenizer, batch, max_tokens=MAX_NEW_TOKENS,
                                  sampler=sampler, completion_batch_size=batch_size,
                                  prefill_batch_size=batch_size, verbose=False)
        batched.extend(text.strip() for text in response.texts)
    elapsed = time.monotonic() - start
    print(f'Batched Dev check: {len(cases)} prompts in {elapsed:.2f}s.', flush=True)
    counts = Counter()
    for case, tokens, batch_answer in zip(cases, prompts, batched):
        key = row_key(case)
        serial = generate(model, tokenizer, prompt=tokens, max_tokens=MAX_NEW_TOKENS,
                          sampler=sampler, verbose=False).strip()
        same_saved = serial == known[key]['answer']
        same_batch = serial == batch_answer
        counts.update({'saved': same_saved, 'batched': same_batch})
        print(f'{key[0]} {key[1]} | serial matches saved: {same_saved} | batch matches serial: {same_batch}', flush=True)
        if not same_batch:
            print(f'  Serial: {serial}\n  Batch: {batch_answer}', flush=True)
    print(f"Saved parity {counts['saved']}/{len(cases)}. Batch parity {counts['batched']}/{len(cases)}.", flush=True)
    return 0 if counts['saved'] == counts['batched'] == len(cases) else 1


def run(args):
    from mlx_lm import batch_generate, generate, load
    from mlx_lm.sample_utils import make_sampler

    model_dir = args.model_dir.resolve()
    if hash_weights(model_dir) != DEV_WEIGHTS:
        raise ValueError('Model weights differ from the weights used on Dev.')
    if args.verify_dev_answers:
        model, tokenizer = load(str(model_dir))
        return verify_dev(model, tokenizer, make_sampler(temp=0.0), args.prompts,
                          args.verify_dev_answers, args.batch_size)

    raw = args.prompts.read_bytes()
    prompt_file_hash = hashlib.sha256(raw).hexdigest()
    if args.expected_sha256 and prompt_file_hash != args.expected_sha256:
        raise ValueError('Frozen prompt file SHA-256 differs from --expected-sha256.')
    cases = validate_prompts(raw)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / 'generation_config.json'
    answer_path = args.output_dir / 'generation_answers.jsonl'
    backend_versions = {'mlx': version('mlx'), 'mlx_lm': version('mlx-lm')}
    configuration = {
        'model': MODEL, 'weights_sha256': DEV_WEIGHTS, 'backend': 'mlx',
        'backend_versions': backend_versions, 'top_k': TOP_K, 'max_new_tokens': MAX_NEW_TOKENS,
        'decoding': 'greedy', 'split': 'test', 'frozen_prompts_sha256': prompt_file_hash,
        'mode': args.mode, 'batch_size': args.batch_size if args.mode == 'batch' else 1,
        'timing': 'elapsed_batch_seconds_per_answer' if args.mode == 'batch' else 'wall_seconds_per_answer',
    }
    with output_lock(args.output_dir):
        if config_path.exists():
            if json.loads(config_path.read_text(encoding='utf-8')) != configuration:
                raise ValueError('Existing experiment settings differ. Use a separate output directory.')
        elif answer_path.exists():
            raise ValueError('Existing answers have no experiment settings. Use a separate output directory.')
        else:
            atomic_write(config_path, json.dumps(configuration, ensure_ascii=False, indent=2) + '\n')
        complete = load_resume(answer_path, cases)
        print(f'Checkpoint: {len(complete)}/{len(cases)} answers. Prompt SHA-256: {prompt_file_hash}.', flush=True)
        if len(complete) == len(cases):
            return 0

        model, tokenizer = load(str(model_dir))
        sampler = make_sampler(temp=0.0)
        encoded = [(case, encode(tokenizer, case['messages'])) for case in cases]
        # Form predetermined batches so a resumed run uses the same padded groups.
        if args.mode == 'batch':
            encoded.sort(key=lambda item: (len(item[1]), row_key(item[0])))
        batch_size = configuration['batch_size']
        started = time.monotonic()
        for offset in range(0, len(encoded), batch_size):
            batch = encoded[offset:offset + batch_size]
            if all(row_key(case) in complete for case, _ in batch):
                continue
            if any(row_key(case) in complete for case, _ in batch):
                raise ValueError('Checkpoint contains part of a batch.')
            before = time.monotonic()
            if args.mode == 'batch':
                response = batch_generate(model, tokenizer, [tokens for _, tokens in batch],
                                          max_tokens=MAX_NEW_TOKENS, sampler=sampler,
                                          completion_batch_size=batch_size, prefill_batch_size=batch_size,
                                          verbose=False)
                answers = response.texts
            else:
                answers = [generate(model, tokenizer, prompt=batch[0][1], max_tokens=MAX_NEW_TOKENS,
                                    sampler=sampler, verbose=False)]
            elapsed = time.monotonic() - before
            if len(answers) != len(batch):
                raise RuntimeError('The model returned a different number of answers than prompts.')
            for (case, tokens), answer in zip(batch, answers):
                result = {k: case[k] for k in ('question_id', 'variant', 'prompt_sha256', 'context_doc_ids')}
                result.update(input_tokens=len(tokens), generation_seconds=round(elapsed / len(batch), 3),
                              answer=answer.strip())
                complete[row_key(case)] = result
            save_answers(answer_path, cases, complete)
            print(f'{len(complete)}/{len(cases)} answers | batch {elapsed:.2f}s | current run '
                  f'{time.monotonic() - started:.1f}s', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--prompts', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--expected-sha256')
    parser.add_argument('--mode', choices=('serial', 'batch'), default='serial')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--verify-dev-answers', type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if not args.verify_dev_answers and args.output_dir is None:
        parser.error('--output-dir is required for a Test run')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
