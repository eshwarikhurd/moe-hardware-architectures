import numpy as np
import pytest

from moe_sim.traces.schema import synthetic_trace, validate


def test_synthetic_trace_is_valid():
    df = synthetic_trace(num_tokens=32, num_layers=4, num_experts=16, top_k=2)
    validate(df, num_layers=4, num_experts=16, top_k=2)
    assert len(df) == 32 * 4


def test_weights_sorted_descending():
    df = synthetic_trace()
    for w in df["weights"]:
        assert np.all(np.diff(w) <= 0)


def test_skew_concentrates_routing():
    def top_share(skew):
        df = synthetic_trace(num_tokens=500, num_layers=1, skew=skew, seed=1)
        counts = np.bincount(np.concatenate(df["experts"].to_numpy()), minlength=16)
        return counts.max() / counts.sum()

    assert top_share(2.0) > top_share(0.0)


def test_validate_rejects_bad_expert_id():
    df = synthetic_trace(num_experts=16)
    df.at[0, "experts"] = np.array([0, 99], dtype=np.int16)
    with pytest.raises(ValueError):
        validate(df, num_layers=4, num_experts=16, top_k=2)
