import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


MODEL_ID = "intfloat/multilingual-e5-base"
MODEL_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
MAX_TOKENS = 512
EMBEDDING_DIM = 768
BATCH_SIZE = 16


def encode_e5(passages, questions, device=None, local_files_only=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=local_files_only,
        trust_remote_code=False,
    )
    model = AutoModel.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=local_files_only,
        trust_remote_code=False, use_safetensors=True,
    ).to(device).eval()

    def encode(texts, prefix):
        prefixed = [prefix + text for text in texts]
        lengths = tokenizer(prefixed, return_length=True, verbose=False)["length"]
        indices = sorted(range(len(texts)), key=lengths.__getitem__)
        vectors = np.empty((len(texts), EMBEDDING_DIM), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(indices), BATCH_SIZE):
                batch = indices[start:start + BATCH_SIZE]
                inputs = tokenizer(
                    [prefixed[i] for i in batch], max_length=MAX_TOKENS,
                    truncation=True, padding=True, return_tensors="pt",
                ).to(device)
                hidden = model(**inputs).last_hidden_state.float()
                mask = inputs.attention_mask.unsqueeze(-1).bool()
                mean = hidden.masked_fill(~mask, 0.0).sum(dim=1) / mask.sum(dim=1)
                vectors[batch] = F.normalize(mean, p=2, dim=1).cpu().numpy()
        return vectors, sum(length > MAX_TOKENS for length in lengths)

    passage_vectors, truncated_passages = encode(passages, "passage: ")
    question_vectors, truncated_questions = encode(questions, "query: ")
    if not np.allclose(np.linalg.norm(passage_vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Неверная нормализация векторов фрагментов.")
    if not np.allclose(np.linalg.norm(question_vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Неверная нормализация векторов вопросов.")

    stats = {
        "device": device,
        "passages": len(passages), "questions": len(questions),
        "dimension": EMBEDDING_DIM, "max_tokens": MAX_TOKENS,
        "truncated_passages": truncated_passages,
        "truncated_questions": truncated_questions,
    }
    return passage_vectors, question_vectors, stats
