"""Tests for the torch-free parts of trace collection."""

from pathlib import Path

import numpy as np
import pytest

from moe_sim.config import load_config
from moe_sim.traces.collect import (
    _logits_from_output,
    compare_with_base,
    pack,
    route,
    sequence_rows,
)
from moe_sim.traces.schema import read_trace, synthetic_trace, validate, write_trace

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_pack_respects_budget_and_seq_len():
    docs = [list(range(10)), list(range(100, 107))]
    seqs = pack(docs, budget=15, seq_len=4)
    assert [len(s) for s in seqs] == [4, 4, 2, 4, 1]
    assert sum(map(len, seqs)) == 15
    assert seqs[2] == [8, 9]  # a sequence never runs across two documents


def test_pack_stops_when_text_runs_out():
    assert sum(map(len, pack([[1, 2, 3]], budget=100, seq_len=2))) == 3


def test_route_matches_softmax_topk():
    logits = np.array([[0.0, 2.0, 1.0, -1.0], [3.0, 0.0, 0.0, 5.0]])
    experts, weights = route(logits, top_k=2)
    assert experts.tolist() == [[1, 2], [3, 0]]
    probs = np.exp(logits[0]) / np.exp(logits[0]).sum()
    np.testing.assert_allclose(weights[0], probs[[1, 2]], rtol=1e-6)
    assert (weights.sum(axis=1) < 1).all()  # OLMoE does not renormalize top-k weights


def test_sequence_rows_build_a_valid_trace():
    rng = np.random.default_rng(0)
    logits = [rng.normal(size=(5, 8)) for _ in range(3)]
    rows = sequence_rows(0, "prose", 10, [7, 8, 9, 10, 11], logits, top_k=2)
    import pandas as pd

    df = pd.DataFrame(rows)
    validate(df, num_layers=3, num_experts=8, top_k=2)
    assert df["token_idx"].min() == 10


def test_sequence_rows_reject_nan_logits():
    bad = np.full((2, 4), np.nan)
    with pytest.raises(FloatingPointError):
        sequence_rows(0, "code", 0, [1, 2], [bad], top_k=1)


def test_logits_from_router_output_both_transformers_versions():
    logits = np.zeros((2, 4))
    assert _logits_from_output(logits) is logits  # 4.x: plain logits
    assert _logits_from_output((logits, "scores", "idx")) is logits  # 5.x: tuple


def test_base_yaml_matches_olmoe_config():
    # Values from allenai/OLMoE-1B-7B-0924 config.json, checked 2026-12-04.
    olmoe = {
        "num_hidden_layers": 16,
        "num_experts": 64,
        "num_experts_per_tok": 8,
        "hidden_size": 2048,
        "intermediate_size": 1024,
    }
    assert compare_with_base(olmoe, load_config(CONFIGS / "base.yaml")["model"]) == []
    assert compare_with_base(
        {**olmoe, "num_experts": 60}, load_config(CONFIGS / "base.yaml")["model"]
    )


def test_parquet_round_trip(tmp_path):
    df = synthetic_trace()
    write_trace(df, tmp_path / "t.parquet")
    back = read_trace(tmp_path / "t.parquet")
    validate(back, num_layers=4, num_experts=16, top_k=2)
    np.testing.assert_array_equal(back["experts"][5], df["experts"][5])


def test_hooks_match_the_models_own_router_on_a_tiny_olmoe():
    """Build a tiny random OLMoE (no download) and check our routing against its router."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from moe_sim.traces.collect import collect_rows, router_modules

    torch.manual_seed(0)
    cfg = transformers.OlmoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
    )
    model = transformers.OlmoeForCausalLM(cfg).eval()

    # Independently record what the model's own routers chose.
    reference = {}

    def ref_hook(i):
        def hook(_m, _inp, out):
            logits = _logits_from_output(out).detach().float()
            reference[i] = torch.topk(torch.softmax(logits, -1), 2, -1).indices.numpy()

        return hook

    gates = router_modules(model)
    handles = [g.register_forward_hook(ref_hook(i)) for i, g in enumerate(gates)]
    ids = [[5, 17, 3, 99, 42, 7]]
    with torch.inference_mode():
        model(torch.tensor(ids))
    for h in handles:
        h.remove()

    df = collect_rows(model, {"prose": ids})
    for layer in range(3):
        ours = np.stack(df[df["layer"] == layer]["experts"].to_numpy())
        np.testing.assert_array_equal(np.sort(ours, 1), np.sort(reference[layer], 1))

    # transformers 5.x routers also return the chosen indices: compare against those too.
    out = gates[0](torch.randn(4, 32))
    if isinstance(out, tuple):
        mine, _ = route(out[0].detach().numpy(), 2)
        np.testing.assert_array_equal(np.sort(mine, 1), np.sort(out[2].numpy(), 1))
