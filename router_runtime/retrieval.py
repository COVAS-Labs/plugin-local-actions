"""Embedding-based, schema-compatible Top-2 support retrieval."""
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .codec import dump, encode, normalize_text, parse, schemas
from .native import NativeEmbedder

if TYPE_CHECKING:
    from tokenizers import Tokenizer

DEFAULT_EMBEDDER = "granite-embedding-97m-q8_0.gguf"


def _read_embeddings(path):
    """Read Potion's single float32 tensor with a read-only NumPy mapping."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 0 < header_size <= min(size - 8, 100_000_000):
            raise ValueError(f"Invalid safetensors header in {path}")
        tensor = json.loads(stream.read(header_size))["embeddings"]
    start, end = tensor["data_offsets"]
    shape = tuple(tensor["shape"])
    if (tensor["dtype"] != "F32" or len(shape) != 2 or min(shape) <= 0
            or end - start != 4 * shape[0] * shape[1]
            or not 0 <= start < end <= size - 8 - header_size):
        raise ValueError(f"Invalid embedding tensor in {path}")
    return np.memmap(path, mode="r", dtype="<f4", offset=8 + header_size + start, shape=shape)


class StaticEncoder:
    def __init__(self, tokenizer: "Tokenizer", embeddings: np.ndarray, metadata: dict):
        self.metadata = metadata
        self._embeddings = embeddings
        self._tokenizer = tokenizer
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(512)
        model = tokenizer.model
        if hasattr(model, "unk_token"):
            token = model.unk_token
            self._unknown_id = tokenizer.token_to_id(token) if token is not None else None
        else:
            self._unknown_id = json.loads(tokenizer.to_str())["model"].get("unk_id")

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return a float32 matrix of unit vectors (zero for tokenless inputs)."""
        out = np.zeros((len(texts), self._embeddings.shape[1]), dtype=np.float32)
        for index, encoding in enumerate(self._tokenizer.encode_batch(texts, add_special_tokens=False)):
            ids = [token_id for token_id in encoding.ids if token_id != self._unknown_id]
            if ids:
                out[index] = self._embeddings[ids].mean(axis=0)
        out /= np.linalg.norm(out, axis=1, keepdims=True) + np.float32(1e-32)
        return out

    @classmethod
    def load(cls, encoder_dir: str | Path):
        from tokenizers import Tokenizer

        directory = Path(encoder_dir)
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        path = directory / "model.safetensors"
        try:
            from safetensors import safe_open
        except (ImportError, OSError):
            embeddings = _read_embeddings(path)
        else:
            with safe_open(str(path), framework="np", device="cpu") as weights:
                if weights.keys() != ["embeddings"]:
                    raise ValueError(f"Unexpected tensors in {path}")
                embeddings = weights.get_tensor("embeddings")
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        if (
            config.get("model_type") != "model2vec"
            or config.get("normalize") is not True
            or embeddings.shape != (tokenizer.get_vocab_size(), config.get("hidden_dim"))
            or embeddings.dtype != np.float32
        ):
            raise ValueError(f"Incompatible Potion assets in {directory}")
        return cls(tokenizer, embeddings, config)


def load_encoder(path, native_dir=None, *, threads=4, device="cpu", verbose=False):
    path = Path(path)
    if path.is_file():
        if native_dir is None:
            native_dir = Path(__file__).resolve().parents[1] / "native"
        return NativeEmbedder(path, native_dir, threads=threads, n_gpu_layers=0,
                              device=device, verbose=verbose)
    if not path.is_dir():
        raise FileNotFoundError(f"Missing encoder asset: {path}")
    return StaticEncoder.load(path)


@dataclass(frozen=True)
class Support:
    utterance: str
    output: str
    name: str | None
    decision: dict | str | None = field(default=None, compare=False, repr=False)


def make_support(utterance, decision):
    name = decision["name"] if isinstance(decision, dict) else decision
    return Support(utterance, encode(decision), name, decision)


def load_lookup_json(path: str | Path) -> list[Support]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["entries"] if isinstance(data, dict) else data
    return [make_support(row["utterance"], row["decision"]) for row in rows]


def tool_text(fn):
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", fn["name"]).replace("_", " ")
    return f"{spaced}: {fn.get('description', '')}"


def interleave(list_a, list_b, n):
    out, seen = [], set()
    ia = ib = 0
    while len(out) < n and (ia < len(list_a) or ib < len(list_b)):
        while ia < len(list_a) and list_a[ia] in seen:
            ia += 1
        if ia < len(list_a) and len(out) < n:
            out.append(list_a[ia])
            seen.add(list_a[ia])
            ia += 1
        while ib < len(list_b) and list_b[ib] in seen:
            ib += 1
        if ib < len(list_b) and len(out) < n:
            out.append(list_b[ib])
            seen.add(list_b[ib])
            ib += 1
    return out


class Retriever:
    def __init__(self, supports, encoder):
        self.supports = tuple(supports)
        self.encoder = encoder
        self.matrix = encoder.encode([item.utterance for item in self.supports])
        self.normalized = [normalize_text(item.utterance) for item in self.supports]
        self.valid = lru_cache(maxsize=4096)(self._valid)
        self.tool_vectors = {}
        self.by_name = {}
        for index, item in enumerate(self.supports):
            self.by_name.setdefault(item.name, []).append(index)

    def _valid(self, name, spec, policy=None):
        offered = {name: json.loads(spec)}
        rendered = {}
        for i in self.by_name.get(name, ()):
            try:
                item = self.supports[i]
                output = item.output
                if policy is not None and item.decision is not None:
                    output = encode(item.decision, offered, policy)
                if parse(output, offered, policy) is not None:
                    rendered[i] = item if output == item.output else Support(
                        item.utterance, output, name, item.decision,
                    )
            except ValueError:
                continue
        return rendered

    def select(self, utterance, tools, limit=10, *, exclude_exact=False, min_neighbor_sim=None, policy=None):
        vector = self.encoder.encode([utterance])[0]
        scores = self.matrix @ vector
        normalized = normalize_text(utterance)
        active = {}
        for name, spec in schemas(tools).items():
            try:
                active[name] = self.valid(name, dump(spec), policy)
            except (ValueError, RecursionError):
                active[name] = {}

        def rank(indices):
            indices = np.array(sorted(indices), dtype=np.intp)
            indices = indices[np.argsort(-scores[indices], kind="stable")]
            return (
                i for i in indices
                if (not exclude_exact or self.normalized[i] != normalized)
                and (min_neighbor_sim is None or scores[i] >= min_neighbor_sim)
            )

        if limit is not None and 0 < limit < len(tools):
            top = islice(rank(i for valid in active.values() for i in valid), 10)
            utterance_names = list(dict.fromkeys(self.supports[i].name for i in top))
            names, vectors = [], []
            for tool in tools:
                fn = tool["function"]
                key = (fn["name"], fn.get("description", ""))
                if key not in self.tool_vectors:
                    self.tool_vectors[key] = self.encoder.encode([tool_text(fn)])[0]
                names.append(key[0])
                vectors.append(self.tool_vectors[key])
            description_names = [names[i] for i in np.argsort(-(np.stack(vectors) @ vector), kind="stable")]
            keep = set(interleave(utterance_names, description_names, limit))
            tools = [t for t in tools if t["function"]["name"] in keep]
            active = {name: valid for name, valid in active.items() if name in keep}

        indices = list(self.by_name.get(None, ())) + [i for valid in active.values() for i in valid]
        neighbors, seen = [], set()
        for i in rank(indices):
            if self.normalized[i] not in seen:
                item = self.supports[i]
                neighbors.append(active[item.name][i] if item.name is not None else item)
                seen.add(self.normalized[i])
                if len(neighbors) == 2:
                    break
        return tools, neighbors
