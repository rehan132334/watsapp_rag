from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LOCAL_DIR = PROJECT_ROOT / "conversation_service" / "models" / "all-MiniLM-L6-v2"


class EmbeddingProvider(Protocol):
    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class LocalOnnxEmbeddings:
    def __init__(self, model_dir: Path):
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        if self.tokenizer.padding is None:
            pad_token_id = self.tokenizer.token_to_id("[PAD]")
            if pad_token_id is None:
                raise ValueError("The local embedding tokenizer has no [PAD] token")
            self.tokenizer.enable_padding(pad_id=pad_token_id, pad_token="[PAD]")

        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "model.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.output_name = self.session.get_outputs()[0].name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        encodings = self.tokenizer.encode_batch(texts)
        input_ids = np.asarray([encoding.ids for encoding in encodings], dtype=np.int64)
        attention_mask = np.asarray(
            [encoding.attention_mask for encoding in encodings], dtype=np.int64
        )
        arrays = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": np.asarray(
                [encoding.type_ids for encoding in encodings], dtype=np.int64
            ),
        }
        feed = {name: arrays[name] for name in self.input_names if name in arrays}
        token_embeddings = self.session.run([self.output_name], feed)[0]
        mask = attention_mask[:, :, np.newaxis].astype(token_embeddings.dtype)
        pooled = (token_embeddings * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1.0)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.maximum(norms, 1e-12)
        return normalized.astype(np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class LazyHuggingFaceEmbeddings:
    """Loads the locally stored MiniLM ONNX model once per process."""

    def __init__(self, model_name: str = DEFAULT_MODEL, local_dir: Path = DEFAULT_LOCAL_DIR):
        self.model_name = model_name
        self.local_dir = local_dir
        self._embeddings: LocalOnnxEmbeddings | None = None
        self._lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self._embeddings is not None

    def download(self) -> Path:
        self.local_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=self.model_name,
            local_dir=str(self.local_dir),
        )
        return self.local_dir

    def _get_embeddings(self) -> LocalOnnxEmbeddings:
        if self._embeddings is None:
            with self._lock:
                if self._embeddings is None:
                    model_file = self.local_dir / "onnx" / "model.onnx"
                    tokenizer_file = self.local_dir / "tokenizer.json"
                    if not model_file.exists() or not tokenizer_file.exists():
                        self.download()
                    self._embeddings = LocalOnnxEmbeddings(self.local_dir)
        return self._embeddings

    def preload(self) -> EmbeddingProvider:
        return self._get_embeddings()

    def embed_query(self, text: str) -> list[float]:
        return self._get_embeddings().embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._get_embeddings().embed_documents(texts)
