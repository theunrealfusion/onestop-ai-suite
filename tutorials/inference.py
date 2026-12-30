"""CPU inference for short English questions. No network calls at run time."""
import json
import re
import sys
import unicodedata
from functools import lru_cache

import numpy as np
import onnxruntime as ort
import sentencepiece as sp

from download_models import CACHE


@lru_cache
def session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(CACHE / (name + "_quantized.onnx")), options,
                                providers=["CPUExecutionProvider"])


@lru_cache
def tokenizer():
    return sp.SentencePieceProcessor(model_file=str(CACHE / "spiece.model"))


remote = False


def generate(prompt, limit=32):
    """Encode once, then greedily decode until EOS or the token budget."""
    if remote:
        # The parent process owns provider credentials and validates the budget.
        print("GENERATE " + json.dumps(dict(prompt=prompt, limit=limit)), flush=True)
        reply = json.loads(sys.stdin.readline())
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply["answer"]
    tok = tokenizer()
    pieces = tok.encode(prompt)
    if len(pieces) > 511:
        raise ValueError("Shorten the question or the retrieved passages to fit 511 tokens.")
    ids = np.array([pieces + [tok.eos_id()]], dtype=np.int64)
    mask = np.ones_like(ids)
    hidden = session("encoder_model").run(None, {"input_ids": ids, "attention_mask": mask})[0]
    output = [tok.pad_id()]
    for _ in range(limit):
        logits = session("decoder_model").run(["logits"], {
            "encoder_attention_mask": mask, "encoder_hidden_states": hidden,
            "input_ids": np.array([output], dtype=np.int64)
        })[0]
        # Exclude padded vocabulary entries, sentinel, pad and unknown tokens.
        scores = logits[0, -1, :tok.get_piece_size()].copy()
        scores[[tok.pad_id(), tok.unk_id()]] = -np.inf
        token = int(scores.argmax())
        if token == tok.eos_id():
            break
        output.append(token)
    return tok.decode(output[1:])


@lru_cache
def vocab():
    return json.loads((CACHE / "tokenizer.json").read_text(encoding="utf8"))["model"]["vocab"]


def wordpieces(text):
    """Uncased WordPiece for English. Greedily take the longest suffix-compatible piece."""
    table = vocab()
    normalized = unicodedata.normalize("NFD", text.lower())
    clean = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    ids = [table["[CLS]"]]
    for word in re.findall(r"[^\W_]+|[^\w\s]|_", clean):
        parts, start = [], 0
        while start < len(word):
            for end in range(min(len(word), start + 100), start, -1):
                piece = ("##" if start else "") + word[start:end]
                if piece in table:
                    parts.append(table[piece])
                    start = end
                    break
            else:
                parts = [table["[UNK]"]]
                break
        ids.extend(parts)
    if len(ids) > 255:
        raise ValueError("Use shorter passages, up to 254 WordPiece tokens each.")
    return ids + [table["[SEP]"]]


def embed(text):
    ids = np.array([wordpieces(text)], dtype=np.int64)
    tokens = session("model").run(None, {
        "input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)
    })[0]
    # Each call has a single unpadded sequence, so the mean includes no padding.
    vector = tokens[0].mean(axis=0)
    return vector / max(float(np.linalg.norm(vector)), 1e-12)
