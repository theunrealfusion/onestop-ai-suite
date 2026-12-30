"""Fetch the exact CPU weights and tokenizer data used by the labs."""
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

CACHE = Path(__file__).resolve().parents[1] / "models"
FLAN = "Xenova/flan-t5-small/resolve/main/onnx/"
MINI = "Xenova/all-MiniLM-L6-v2/resolve/main/"
FILES = {
    "google/flan-t5-small/resolve/main/spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    FLAN + "encoder_model_quantized.onnx": "968ce399b8dcdfd4c36833db51e9f78f327f7272ee9e2777fc2b3c8693208e90",
    FLAN + "decoder_model_quantized.onnx": "7f090cbd1281a9c896a070b424ceb18df45da6e78d16895a14c72387708db216",
    MINI + "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    MINI + "onnx/model_quantized.onnx": "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
}


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def install():
    CACHE.mkdir(exist_ok=True)
    for source, expected in FILES.items():
        target = CACHE / Path(source).name
        print(target.name, flush=True)
        if valid(target, expected):
            continue
        with tempfile.TemporaryDirectory(dir=CACHE) as temp:
            partial = Path(temp) / target.name
            for query in ("?download=true", ""):
                try:
                    with urlopen("https://huggingface.co/" + source + query, timeout=60) as response:
                        with partial.open("wb") as f:
                            shutil.copyfileobj(response, f)
                    if not valid(partial, expected):
                        raise ValueError(f"Checksum mismatch for {target.name}")
                    partial.replace(target)
                    break
                except (OSError, ValueError):
                    if not query:
                        raise


if __name__ == "__main__":
    install()
