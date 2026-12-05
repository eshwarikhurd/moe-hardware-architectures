"""Stage 1: record OLMoE router decisions into a Parquet trace (meant for Colab).

How it works
------------
A forward hook on every layer's router (``model.model.layers[i].mlp.gate``) captures the
router logits. From them we take softmax and top-k, the same way OLMoE routes
(``norm_topk_prob`` is False, so the kept weights are not renormalized).

Each text sequence goes through one forward pass. The model is causal, so the routing
for token t depends only on tokens 0..t. That makes one pass over the sequence give the
same routing as decoding it token by token, apart from floating-point noise.

Text
----
- prose: WikiText-2 (raw) test split, ``Salesforce/wikitext``
- code:  HumanEval prompts + canonical solutions, ``openai/openai_humaneval`` (MIT license)

Output
------
``<out>.parquet`` in the format of ``moe_sim.traces.schema`` and ``<out>.json`` with the
model's real layer/expert/top-k values, dtype, library versions and token counts.

Usage::

    python -m moe_sim.traces.collect --out data/traces/olmoe_traces.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from moe_sim.traces.schema import COLUMNS, validate, write_trace


@dataclass
class Settings:
    model_name: str = "allenai/OLMoE-1B-7B-0924"
    tokens_per_domain: int = 2500
    seq_len: int = 512
    out_path: str = "data/traces/olmoe_traces.parquet"
    # "auto" = bfloat16 if the GPU supports it (L4, A100), else float16 (T4). Also: "8bit".
    dtype: str = "auto"


# ---------------------------------------------------------------------------
# Pure helpers (no torch; unit-tested in CI)
# ---------------------------------------------------------------------------


def pack(token_lists: Iterable[list[int]], budget: int, seq_len: int) -> list[list[int]]:
    """Cut token lists into sequences of at most ``seq_len`` until ``budget`` tokens are used.

    Each input list (one document) is split on its own, so a sequence never mixes two
    documents. The last sequence is truncated so the total is exactly ``budget`` when
    enough text is available.
    """
    out: list[list[int]] = []
    remaining = budget
    for ids in token_lists:
        for start in range(0, len(ids), seq_len):
            if remaining <= 0:
                return out
            chunk = ids[start : start + seq_len][:remaining]
            if chunk:
                out.append(list(chunk))
                remaining -= len(chunk)
    return out


def route(logits: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Softmax over experts, then top-k. Returns ``(experts, weights)``, highest weight first.

    ``logits`` has shape ``(num_tokens, num_experts)``.
    """
    z = logits.astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    probs = np.exp(z)
    probs /= probs.sum(axis=1, keepdims=True)
    order = np.argsort(-probs, axis=1, kind="stable")[:, :top_k]
    weights = np.take_along_axis(probs, order, axis=1)
    return order.astype(np.int16), weights.astype(np.float32)


def sequence_rows(
    seq_id: int,
    domain: str,
    token_offset: int,
    token_ids: list[int],
    layer_logits: list[np.ndarray],
    top_k: int,
) -> list[dict[str, Any]]:
    """Trace rows for one sequence; ``layer_logits[l]`` has shape ``(len(token_ids), E)``."""
    rows = []
    for layer, logits in enumerate(layer_logits):
        if logits.shape[0] != len(token_ids):
            raise ValueError(f"layer {layer}: {logits.shape[0]} logits for {len(token_ids)} tokens")
        if not np.isfinite(logits).all():
            raise FloatingPointError(
                f"non-finite router logits at layer {layer}; float16 may be overflowing. "
                "Retry with dtype='8bit' or on a GPU with bfloat16 support."
            )
        experts, weights = route(logits, top_k)
        for t, tok in enumerate(token_ids):
            rows.append(
                {
                    "seq_id": seq_id,
                    "token_idx": token_offset + t,
                    "token_id": int(tok),
                    "domain": domain,
                    "layer": layer,
                    "experts": experts[t],
                    "weights": weights[t],
                }
            )
    return rows


MODEL_KEYS = {
    # base.yaml key -> Hugging Face config attribute
    "num_layers": "num_hidden_layers",
    "num_experts": "num_experts",
    "top_k": "num_experts_per_tok",
    "hidden_size": "hidden_size",
    "expert_intermediate_size": "intermediate_size",
}


def compare_with_base(model_meta: dict[str, Any], base_model_cfg: dict[str, Any]) -> list[str]:
    """List every place where configs/base.yaml disagrees with the recorded model config."""
    problems = []
    for ours, theirs in MODEL_KEYS.items():
        if base_model_cfg.get(ours) != model_meta.get(theirs):
            problems.append(
                f"model.{ours}: base.yaml has {base_model_cfg.get(ours)}, "
                f"model has {model_meta.get(theirs)}"
            )
    return problems


# ---------------------------------------------------------------------------
# Text loading
# ---------------------------------------------------------------------------


def prose_documents(max_chars: int) -> list[str]:
    """WikiText-2 test split as one running text (enough characters for the token budget)."""
    from datasets import load_dataset

    lines, total = [], 0
    for row in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test"):
        text = row["text"]
        if text.strip():
            lines.append(text)
            total += len(text)
            if total >= max_chars:
                break
    return ["".join(lines)]


def code_documents() -> list[str]:
    """One document per HumanEval problem: the prompt followed by its reference solution."""
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    return [row["prompt"] + row["canonical_solution"] for row in ds]


# ---------------------------------------------------------------------------
# Model (torch only from here on)
# ---------------------------------------------------------------------------


def load_model(settings: Settings):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        print("WARNING: no GPU found; this will be very slow.")
        print("In Colab: Runtime > Change runtime type > T4 GPU.")

    kwargs: dict[str, Any] = {"device_map": "auto", "low_cpu_mem_usage": True}
    dtype_name = settings.dtype
    if dtype_name == "auto":
        # Native bfloat16 needs compute capability 8.0+ (A100, L4); a T4 is 7.5.
        bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        dtype_name = "bfloat16" if bf16 else "float16"
    if dtype_name == "8bit":
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(load_in_8bit=True)
    else:
        # transformers 5 renamed torch_dtype to dtype
        key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        kwargs[key] = getattr(torch, dtype_name)
        kwargs["offload_folder"] = "offload"  # used only if the GPU is too small

    tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
    model = AutoModelForCausalLM.from_pretrained(settings.model_name, **kwargs)
    model.eval()
    return model, tokenizer, dtype_name


def router_modules(model) -> list[Any]:
    layers = model.model.layers
    gates = [layer.mlp.gate for layer in layers]
    if len(gates) != model.config.num_hidden_layers:
        raise RuntimeError("could not find one router per layer")
    return gates


def _logits_from_output(output: Any) -> Any:
    # transformers 4.x: the gate is nn.Linear and returns logits.
    # transformers 5.x: OlmoeTopKRouter returns (logits, scores, indices).
    return output[0] if isinstance(output, tuple) else output


def collect_rows(model, domains: dict[str, list[list[int]]]) -> pd.DataFrame:
    """Run every sequence through ``model`` and return the validated routing trace."""
    import torch

    cfg = model.config
    num_experts, top_k = cfg.num_experts, cfg.num_experts_per_tok
    captured: dict[int, np.ndarray] = {}

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            logits = _logits_from_output(output)
            captured[layer_idx] = logits.detach().float().cpu().numpy().reshape(-1, num_experts)

        return hook

    handles = [g.register_forward_hook(make_hook(i)) for i, g in enumerate(router_modules(model))]
    device = model.get_input_embeddings().weight.device
    rows: list[dict[str, Any]] = []
    seq_id, offset = 0, 0
    try:
        for domain, sequences in domains.items():
            for i, ids in enumerate(sequences):
                captured.clear()
                with torch.inference_mode():
                    model(torch.tensor([ids], device=device), use_cache=False)
                layer_logits = [captured[layer] for layer in range(cfg.num_hidden_layers)]
                rows += sequence_rows(seq_id, domain, offset, ids, layer_logits, top_k)
                seq_id += 1
                offset += len(ids)
                print(f"{domain}: sequence {i + 1}/{len(sequences)} ({len(ids)} tokens)")
    finally:
        for h in handles:
            h.remove()

    df = pd.DataFrame(rows, columns=COLUMNS)
    validate(df, cfg.num_hidden_layers, num_experts, top_k)
    return df


def run(settings: Settings) -> dict[str, Any]:
    import torch
    import transformers

    started = time.time()
    model, tokenizer, dtype_name = load_model(settings)
    cfg = model.config

    def tokenize(docs: list[str]) -> list[list[int]]:
        return [tokenizer(d, add_special_tokens=False)["input_ids"] for d in docs]

    budget, seq_len = settings.tokens_per_domain, settings.seq_len
    domains = {
        "prose": pack(tokenize(prose_documents(max_chars=budget * 8)), budget, seq_len),
        "code": pack(tokenize(code_documents()), budget, seq_len),
    }

    df = collect_rows(model, domains)
    out = Path(settings.out_path)
    write_trace(df, out)

    meta = {
        "settings": asdict(settings),
        "dtype_used": dtype_name,
        "model_config": {
            k: getattr(cfg, k, None) for k in [*MODEL_KEYS.values(), "norm_topk_prob", "vocab_size"]
        },
        "device_map": {k: str(v) for k, v in (getattr(model, "hf_device_map", {}) or {}).items()},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "datasets": {
            "prose": "Salesforce/wikitext wikitext-2-raw-v1 test",
            "code": "openai/openai_humaneval test",
        },
        "tokens": {d: sum(map(len, s)) for d, s in domains.items()},
        "sequences": {d: len(s) for d, s in domains.items()},
        "rows": len(df),
        "seconds": round(time.time() - started, 1),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(df):,} rows to {out} in {meta['seconds']} s")
    return meta


def main(argv: list[str] | None = None) -> None:
    defaults = Settings()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=defaults.model_name)
    p.add_argument("--tokens-per-domain", type=int, default=defaults.tokens_per_domain)
    p.add_argument("--seq-len", type=int, default=defaults.seq_len)
    p.add_argument("--out", default=defaults.out_path)
    dtypes = ["auto", "float16", "bfloat16", "8bit"]
    p.add_argument("--dtype", default=defaults.dtype, choices=dtypes)
    a = p.parse_args(argv)
    run(Settings(a.model, a.tokens_per_domain, a.seq_len, a.out, a.dtype))


if __name__ == "__main__":
    main()
