"""ctypes binding for the packaged llama.cpp bridge."""
import ctypes as C
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from .grammar import compile_grammar


class Sample(C.Structure):
    _fields_ = [
        ("raw_logprob", C.c_float),
        ("raw_margin", C.c_float),
        ("masked_logprob", C.c_float),
        ("masked_margin", C.c_float),
        ("grammar_ms", C.c_double),
    ]


@dataclass
class Generation:
    completion: str
    pieces: list[bytes]
    ids: list[int]
    samples: list[Sample]
    generated_count: int
    aborted: str | None = None
    eos: Sample | None = None

    @property
    def grammar_ms(self):
        return sum(sample.grammar_ms for sample in self.samples) + (self.eos.grammar_ms if self.eos else 0)


def _library(native_dir):
    directory = Path(native_dir).resolve()
    dll_directory = os.add_dll_directory(str(directory)) if os.name == "nt" else None
    library_name = "router_bridge.dll" if os.name == "nt" else "librouter_bridge.so"
    try:
        lib = C.CDLL(str(directory / library_name))
        ptr, integer, string, boolean = C.c_void_p, C.c_int, C.c_char_p, C.c_bool
        specs = {
            "init_backends": (integer, string, integer),
            "device_count": (integer,),
            "device_info": (integer, integer, ptr, integer, ptr, integer, C.POINTER(integer)),
            "open": (ptr, string, string, integer, integer, string, integer, integer),
            "close": (None, ptr),
            "tokenize": (integer, ptr, string, integer, ptr, integer),
            "piece": (integer, ptr, integer, ptr, integer),
            "eog": (boolean, ptr, integer),
            "clear": (None, ptr),
            "decode": (integer, ptr, ptr, integer, integer, integer),
            "hidden": (C.POINTER(C.c_float), ptr),
            "compile": (boolean, ptr, string),
            "start_grammar": (boolean, ptr, string),
            "constrained": (integer, ptr, C.POINTER(Sample), boolean),
            "allows": (boolean, ptr, string, string, integer),
        }
        for name, (result, *args) in specs.items():
            symbol = getattr(lib, "router_" + name)
            symbol.restype, symbol.argtypes = result, args
        embedder_specs = {
            "embedder_open": (ptr, string, string, integer, integer, string, integer, integer),
            "embedder_close": (None, ptr),
            "embedder_dim": (integer, ptr),
            "embedder_encode": (integer, ptr, string, integer, C.POINTER(C.c_float), integer),
        }
        for name, (result, *args) in embedder_specs.items():
            symbol = getattr(lib, name)
            symbol.restype, symbol.argtypes = result, args
    except (OSError, AttributeError):
        if dll_directory is not None:
            dll_directory.close()
        raise
    lib.dll_directory = dll_directory
    return lib


def list_devices(native_dir: str | Path) -> list[tuple[str, str, int]]:
    try:
        lib = _library(native_dir)
    except (OSError, AttributeError):
        return []
    try:
        if not lib.router_init_backends(str(Path(native_dir).resolve()).encode("utf-8"), 0):
            return []
        devices = []
        for index in range(lib.router_device_count()):
            name, desc = C.create_string_buffer(256), C.create_string_buffer(1024)
            dev_type = C.c_int()
            if lib.router_device_info(index, name, len(name), desc, len(desc), C.byref(dev_type)):
                devices.append((name.value.decode("utf-8", "replace"),
                                desc.value.decode("utf-8", "replace"), dev_type.value))
        return devices
    finally:
        if lib.dll_directory is not None:
            lib.dll_directory.close()


class NativeBridge:
    def __init__(self, model_path, native_dir, threads=4, n_gpu_layers=-1, device="auto",
                 n_ctx=4096, verbose=False, *, adapter_path=None, response_adapter_path=None,
                 qa_adapter_path=None, event_adapter_path=None):
        if response_adapter_path is not None and adapter_path is None:
            raise ValueError("A response adapter requires a routing adapter")
        if (response_adapter_path is not None
                and Path(response_adapter_path).resolve() == Path(adapter_path).resolve()):
            raise ValueError("Routing and response adapters must be separate files")
        if (qa_adapter_path is not None and adapter_path is not None
                and Path(qa_adapter_path).resolve() == Path(adapter_path).resolve()):
            raise ValueError("Routing and Q&A adapters must be separate files")
        if (qa_adapter_path is not None and response_adapter_path is not None
                and Path(qa_adapter_path).resolve() == Path(response_adapter_path).resolve()):
            raise ValueError("Response and Q&A adapters must be separate files")
        if event_adapter_path is not None:
            event_adapter_path = Path(event_adapter_path).resolve()
            for label, path in (("Routing", adapter_path), ("Response", response_adapter_path),
                                ("Q&A", qa_adapter_path)):
                if path is not None and event_adapter_path == Path(path).resolve():
                    raise ValueError(f"{label} and event adapters must be separate files")
        self.lib = _library(native_dir)
        self.n_ctx = n_ctx if n_ctx > 0 else 4096
        self.position = 0
        self.ctx = self.lib.router_open(
            str(Path(model_path).resolve()).encode("utf-8"),
            str(Path(native_dir).resolve()).encode("utf-8"),
            threads, n_gpu_layers, device.encode("utf-8"), self.n_ctx, int(verbose),
        )
        if not self.ctx:
            self.close()
            raise RuntimeError(f"Failed to load Qwen GGUF on {device}")
        self.has_adapter = adapter_path is not None
        self.has_response_adapter = response_adapter_path is not None
        self.has_qa_adapter = qa_adapter_path is not None
        self.has_event_adapter = event_adapter_path is not None
        ptr = C.c_void_p
        try:
            self._has_sampler = False
            self._has_token_logprobs = False
            if hasattr(self.lib, "router_token_logprobs"):
                self.lib.router_token_logprobs.argtypes = [ptr, C.POINTER(C.c_int), C.c_int, C.POINTER(C.c_float)]
                self.lib.router_token_logprobs.restype = C.c_int
                self._has_token_logprobs = True
            if all(hasattr(self.lib, name) for name in (
                "router_feedback_sampler_open", "router_feedback_sample", "router_feedback_sampler_close",
            )):
                self.lib.router_feedback_sampler_open.argtypes = [
                    ptr, C.c_int, C.c_float, C.c_float, C.c_float, C.c_float, C.c_int, C.c_uint32
                ]
                self.lib.router_feedback_sampler_open.restype = ptr
                self.lib.router_feedback_sample.argtypes = [ptr, ptr]
                self.lib.router_feedback_sample.restype = C.c_int
                self.lib.router_feedback_sampler_close.argtypes = [ptr]
                self.lib.router_feedback_sampler_close.restype = None
                self._has_sampler = True
            if self.has_adapter:
                self.lib.router_load_adapter.argtypes = [ptr, C.c_char_p]
                self.lib.router_load_adapter.restype = C.c_bool
                self.lib.router_use_adapter.argtypes = [ptr, C.c_bool]
                self.lib.router_use_adapter.restype = C.c_bool
                path = Path(adapter_path).resolve()
                if not self.lib.router_load_adapter(self.ctx, str(path).encode("utf-8")):
                    raise RuntimeError(f"Could not attach the routing adapter {path}")
            if self.has_response_adapter:
                try:
                    self.lib.router_load_response_adapter.argtypes = [ptr, C.c_char_p]
                    self.lib.router_load_response_adapter.restype = C.c_bool
                    self.lib.router_use_response_adapter.argtypes = [ptr]
                    self.lib.router_use_response_adapter.restype = C.c_bool
                    if not self._has_sampler:
                        raise AttributeError("Missing feedback sampler symbols")
                except AttributeError as exc:
                    raise RuntimeError("The response adapter requires an updated native bridge") from exc
                path = Path(response_adapter_path).resolve()
                if not self.lib.router_load_response_adapter(self.ctx, str(path).encode("utf-8")):
                    raise RuntimeError(f"Could not load the response adapter {path}")
            for slot, label, path in (("qa", "Q&A", qa_adapter_path), ("event", "event", event_adapter_path)):
                if path is None:
                    continue
                try:
                    load_adapter = getattr(self.lib, f"router_load_{slot}_adapter")
                    load_adapter.argtypes = [ptr, C.c_char_p]
                    load_adapter.restype = C.c_bool
                    use_adapter = getattr(self.lib, f"router_use_{slot}_adapter")
                    use_adapter.argtypes = [ptr]
                    use_adapter.restype = C.c_bool
                    if not self._has_sampler:
                        raise AttributeError("Missing feedback sampler symbols")
                except AttributeError as exc:
                    raise RuntimeError(f"The {label} adapter requires an updated native bridge") from exc
                path = Path(path).resolve()
                if not load_adapter(self.ctx, str(path).encode("utf-8")):
                    raise RuntimeError(f"Could not load the {label} adapter {path}")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.ctx:
            self.lib.router_close(self.ctx)
            self.ctx = None
        if self.lib.dll_directory is not None:
            self.lib.dll_directory.close()
            self.lib.dll_directory = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def tokens(self, text):
        if not self.ctx:
            raise RuntimeError("The native router is closed")
        raw = text.encode("utf-8")
        tokens = np.empty(len(raw) + 1, np.int32)
        size = self.lib.router_tokenize(self.ctx, raw, len(raw), tokens.ctypes.data, len(tokens))
        if size < 0:
            raise RuntimeError("Prompt tokenization failed")
        return tokens[:size]

    def decode(self, tokens, output=0):
        if not self.ctx:
            raise RuntimeError("The native router is closed")
        if not len(tokens):
            return
        if self.position + len(tokens) > self.n_ctx:
            raise ValueError("Context limit exceeded")
        status = self.lib.router_decode(self.ctx, tokens.ctypes.data, len(tokens), self.position, output)
        if status:
            raise RuntimeError(f"llama_decode failed ({status})")
        self.position += len(tokens)

    def prefill(self, prompt):
        if not self.ctx:
            raise RuntimeError("The native router is closed")
        self.lib.router_clear(self.ctx)
        self.position = 0
        self.decode(self.tokens(prompt), output=1)

    def token_logprobs(self, token_ids: list[int]) -> list[float]:
        """Return exact full-vocabulary log-probabilities for the given token IDs at the current state."""
        if not self.ctx:
            raise RuntimeError("The native router is closed")
        if not self._has_token_logprobs:
            raise RuntimeError("router_token_logprobs requires an updated native bridge")
        if not token_ids:
            return []
        ids = (C.c_int * len(token_ids))(*token_ids)
        out = (C.c_float * len(token_ids))()
        if self.lib.router_token_logprobs(self.ctx, ids, len(token_ids), out) != len(token_ids):
            raise RuntimeError("Could not compute token log-probabilities")
        return [float(out[i]) for i in range(len(token_ids))]

    def qa(
        self,
        prompt,
        limit=192,
        *,
        top_k=40,
        top_p=0.9,
        min_p=0.06,
        temperature=0.4,
        repeat_penalty=1.08,
        repeat_last_n=64,
        seed=0,
    ) -> tuple[str, int, int]:
        """Generate a grounded context-Q&A completion using the loaded Q&A LoRA adapter."""
        if not self.has_qa_adapter:
            raise RuntimeError("Grounded Q&A requires the Q&A adapter")
        return self._complete_with_adapter(
            self.lib.router_use_qa_adapter, "Q&A", prompt, limit, top_k, top_p,
            min_p, temperature, repeat_penalty, repeat_last_n, seed,
        )

    def event(
        self,
        prompt,
        limit=192,
        *,
        top_k=40,
        top_p=0.9,
        min_p=0.06,
        temperature=0.5,
        repeat_penalty=1.08,
        repeat_last_n=64,
        seed=0,
    ) -> tuple[str, int, int]:
        """Generate an event reaction using the loaded event LoRA adapter."""
        if not self.has_event_adapter:
            raise RuntimeError("Event reactions require the event adapter")
        return self._complete_with_adapter(
            self.lib.router_use_event_adapter, "event", prompt, limit, top_k, top_p,
            min_p, temperature, repeat_penalty, repeat_last_n, seed,
        )

    def _complete_with_adapter(
        self, use_adapter, label, prompt, limit, top_k, top_p, min_p,
        temperature, repeat_penalty, repeat_last_n, seed,
    ) -> tuple[str, int, int]:
        if not self.ctx:
            raise RuntimeError("The native router is closed")
        tokens = self.tokens(prompt)
        prompt_tokens = len(tokens)
        budget = min(limit, self.n_ctx - prompt_tokens)
        if budget < 1:
            raise ValueError(f"No context space for {label} reply")
        sampler = self.lib.router_feedback_sampler_open(
            self.ctx, int(top_k), float(top_p), float(min_p), float(temperature),
            float(repeat_penalty), int(repeat_last_n), int(seed),
        )
        if not sampler:
            raise RuntimeError(f"Could not initialize the {label} sampler")
        try:
            if not use_adapter(self.ctx):
                raise RuntimeError(f"Could not activate the {label} adapter")
            self.position = 0
            self.decode(tokens, output=1)
            pieces = []
            for _ in range(budget):
                token = self.lib.router_feedback_sample(self.ctx, sampler)
                if token < 0:
                    raise RuntimeError(f"No next token for the {label} reply")
                if self.lib.router_eog(self.ctx, token):
                    break
                pieces.append(self.piece(token))
                self.decode(np.array([token], np.int32), output=1)
            return b"".join(pieces).decode("utf-8", "replace"), prompt_tokens, len(pieces)
        finally:
            self.position = 0
            try:
                self.lib.router_feedback_sampler_close(sampler)
            finally:
                if self.has_adapter:
                    if not self.lib.router_use_adapter(self.ctx, True):
                        self.close()
                        raise RuntimeError("Could not restore the routing adapter")
                else:
                    self.lib.router_use_adapter(self.ctx, False)

    def feedback(
        self,
        prompt,
        limit=256,
        *,
        top_k=40,
        top_p=0.9,
        min_p=0.06,
        temperature=0.5,
        repeat_penalty=1.08,
        repeat_last_n=64,
        seed=0,
    ):
        if not self.has_response_adapter:
            raise RuntimeError("Character feedback requires the response adapter")
        tokens = self.tokens(prompt)
        limit = min(limit, self.n_ctx - len(tokens))
        if limit < 1:
            raise ValueError("No context space for a tool reply")
        sampler = self.lib.router_feedback_sampler_open(
            self.ctx, int(top_k), float(top_p), float(min_p), float(temperature),
            float(repeat_penalty), int(repeat_last_n), int(seed),
        )
        if not sampler:
            raise RuntimeError("Could not initialize the tool reply sampler")
        try:
            if not self.lib.router_use_response_adapter(self.ctx):
                raise RuntimeError("Could not activate the response adapter")
            self.position = 0
            self.decode(tokens, output=1)
            pieces = []
            for _ in range(limit):
                token = self.lib.router_feedback_sample(self.ctx, sampler)
                if token < 0:
                    raise RuntimeError("No next token for the tool reply")
                if self.lib.router_eog(self.ctx, token):
                    return b"".join(pieces).decode("utf-8", "replace")
                pieces.append(self.piece(token))
                self.decode(np.array([token], np.int32), output=1)
            raise RuntimeError("Tool reply exhausted its token budget")
        finally:
            self.position = 0
            try:
                self.lib.router_feedback_sampler_close(sampler)
            finally:
                if not self.lib.router_use_adapter(self.ctx, True):
                    self.close()
                    raise RuntimeError("Could not restore the routing adapter")

    def complete(
        self,
        prompt,
        limit=256,
        *,
        top_k=40,
        top_p=0.9,
        min_p=0.06,
        temperature=0.6,
        repeat_penalty=1.08,
        repeat_last_n=64,
        seed=0,
    ) -> tuple[str, int, int]:
        """Generate a completion on the base model without any LoRA adapter."""
        if not self.ctx:
            raise RuntimeError("The native router is closed")
        tokens = self.tokens(prompt)
        prompt_tokens = len(tokens)
        budget = min(limit, self.n_ctx - prompt_tokens)
        if budget < 1:
            raise ValueError("No context space for local completion")
        sampler = self.lib.router_feedback_sampler_open(
            self.ctx, int(top_k), float(top_p), float(min_p), float(temperature),
            float(repeat_penalty), int(repeat_last_n), int(seed),
        )
        if not sampler:
            raise RuntimeError("Could not initialize the local completion sampler")
        try:
            if self.has_adapter:
                if not self.lib.router_use_adapter(self.ctx, False):
                    raise RuntimeError("Could not detach the routing adapter")
            else:
                self.lib.router_clear(self.ctx)
            self.position = 0
            self.decode(tokens, output=1)
            pieces = []
            for _ in range(budget):
                token = self.lib.router_feedback_sample(self.ctx, sampler)
                if token < 0:
                    raise RuntimeError("No next token for local completion")
                if self.lib.router_eog(self.ctx, token):
                    break
                pieces.append(self.piece(token))
                self.decode(np.array([token], np.int32), output=1)
            return b"".join(pieces).decode("utf-8", "replace"), prompt_tokens, len(pieces)
        finally:
            self.position = 0
            try:
                self.lib.router_feedback_sampler_close(sampler)
            finally:
                if self.has_adapter and not self.lib.router_use_adapter(self.ctx, True):
                    self.close()
                    raise RuntimeError("Could not restore the routing adapter")

    def piece(self, token):
        piece = C.create_string_buffer(1024)
        length = self.lib.router_piece(self.ctx, token, piece, len(piece))
        if length < 0:
            raise RuntimeError("Token piece exceeded buffer")
        return piece.raw[:length]

    def compile(self, tools, policy=None, *, triage_mode="v4"):
        if not self.ctx:
            raise RuntimeError("The native router is closed")
        grammar = compile_grammar(tools, policy, triage_mode=triage_mode).encode("utf-8")
        if not self.lib.router_compile(self.ctx, grammar):
            raise ValueError("libllama rejected an offered catalog grammar")
        return grammar

    def allows(self, grammar, text):
        if not self.ctx:
            raise RuntimeError("The native router is closed")
        raw = text.encode("utf-8")
        return self.lib.router_allows(self.ctx, grammar, raw, len(raw))

    def generate(self, grammar, limit=64, abort=None, need_masked=True):
        if not self.ctx:
            raise RuntimeError("The native router is closed")
        if not self.lib.router_start_grammar(self.ctx, grammar):
            raise RuntimeError("Could not start catalog grammar")
        pieces, ids, samples = [], [], []
        for count in range(limit + 1):
            sample = Sample()
            token = self.lib.router_constrained(self.ctx, C.byref(sample), bool(need_masked))
            if token < 0:
                raise RuntimeError("No grammar-valid next token")
            if self.lib.router_eog(self.ctx, token):
                return Generation(b"".join(pieces).decode(), pieces, ids, samples, count, eos=sample)
            chunk = self.piece(token)
            pieces.append(chunk)
            ids.append(token)
            samples.append(sample)
            if abort and (reason := abort(chunk, samples)):
                return Generation(b"".join(pieces).decode("utf-8", "replace"), pieces, ids, samples, count, reason)
            if count == limit:
                raise RuntimeError("Constrained generation exhausted token limit before EOS")
            self.decode(np.array([token], np.int32), output=1)


class NativeEmbedder:
    _CACHE_LIMIT = 4096

    def __init__(self, model_path, native_dir, threads=4, n_gpu_layers=0, device="cpu",
                 n_ctx=512, verbose=False):
        self._lock = Lock()
        self._cache: dict[str, np.ndarray] = {}
        self.lib = _library(native_dir)
        self.ctx = self.lib.embedder_open(
            str(Path(model_path).resolve()).encode("utf-8"),
            str(Path(native_dir).resolve()).encode("utf-8"),
            threads, n_gpu_layers, device.encode("utf-8"), n_ctx, int(verbose),
        )
        self.dim = self.lib.embedder_dim(self.ctx) if self.ctx else 0
        if self.dim <= 0:
            self.close()
            raise RuntimeError(f"Failed to load embedding GGUF {model_path} on {device}")

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        with self._lock:
            if not self.ctx:
                raise RuntimeError("The native embedder is closed")
            for index, text in enumerate(texts):
                vector = self._cache.get(text)
                if vector is None:
                    raw = text.encode("utf-8")
                    vector = np.empty(self.dim, dtype=np.float32)
                    size = self.lib.embedder_encode(
                        self.ctx, raw, len(raw), vector.ctypes.data_as(C.POINTER(C.c_float)), self.dim,
                    )
                    if size != self.dim:
                        raise RuntimeError(f"Native embedding failed ({size})")
                    # The bridge L2-normalizes each vector before returning it.
                    if len(self._cache) >= self._CACHE_LIMIT:
                        del self._cache[next(iter(self._cache))]
                    self._cache[text] = vector
                out[index] = vector
        return out

    def close(self):
        with self._lock:
            if self.ctx:
                self.lib.embedder_close(self.ctx)
                self.ctx = None
            self._cache.clear()
            if self.lib.dll_directory is not None:
                self.lib.dll_directory.close()
                self.lib.dll_directory = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
