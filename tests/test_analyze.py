import numpy as np
import pandas as pd

from moe_sim.predictor import TransitionPredictor
from moe_sim.traces.analyze import (
    characterize,
    cooccurrence,
    lift,
    normalized_entropy,
    overlap_with_previous,
    popularity,
    popularity_recall,
    prediction_recall,
    top_share,
    train_mask,
)
from moe_sim.traces.schema import synthetic_trace, to_arrays


def test_uniform_popularity_gives_entropy_one_and_uniform_top_share():
    counts = np.full((2, 64), 10)
    np.testing.assert_allclose(normalized_entropy(counts), 1.0)
    np.testing.assert_allclose(top_share(counts, 8), 8 / 64)


def test_popularity_counts_every_selection():
    experts = np.array([[[0, 1]], [[1, 2]]])  # 2 tokens, 1 layer, top-2
    assert popularity(experts, 4).tolist() == [[1, 2, 1, 0]]


def test_overlap_counts_shared_experts_and_skips_sequence_starts():
    # layer 0: token1 repeats token0 fully; token2 starts a new sequence (ignored).
    experts = np.array([[[0, 1]], [[1, 0]], [[2, 3]]])
    seq = np.array([0, 0, 1])
    assert overlap_with_previous(experts, seq).tolist() == [1.0]
    experts[1, 0] = [1, 5]
    assert overlap_with_previous(experts, seq).tolist() == [0.5]


def _patterned(num_tokens=200, seed=0):
    """Two token types: {0,1} at layer 0 always leads to {2,3} at layer 1, {4,5} to {6,7}."""
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 2, num_tokens)
    l0 = np.where(kind[:, None] == 0, [0, 1], [4, 5])
    l1 = np.where(kind[:, None] == 0, [2, 3], [6, 7])
    return np.stack([l0, l1], axis=1)  # (tokens, 2 layers, top-2)


def test_predictor_learns_a_deterministic_transition():
    ex = _patterned()
    pred = TransitionPredictor(2, 8).fit(ex[:100])
    assert set(pred.predict(0, np.array([0, 1]), 2)) == {2, 3}
    assert prediction_recall(pred, ex[100:], m=2)[0] == 1.0
    # Always guessing the 2 most popular layer-1 experts gets about half right.
    assert popularity_recall(ex[:100], ex[100:], 8, m=2)[0] < 0.75


def test_predict_batch_matches_predict():
    ex = synthetic_trace(num_tokens=50, num_layers=3, num_experts=16, top_k=2, seed=3)
    arr = to_arrays(ex, 3)["experts"]
    pred = TransitionPredictor(3, 16).fit(arr)
    batch = pred.predict_batch(1, arr[:, 1], 4)
    for t in range(len(arr)):
        assert batch[t].tolist() == pred.predict(1, arr[t, 1], 4).tolist()


def test_lift_is_high_for_experts_always_chosen_together():
    ex = _patterned()[:, 0]  # layer 0: {0,1} or {4,5}
    lf = lift(cooccurrence(ex, 8), len(ex))
    assert lf[0, 1] > 1.5 and lf[0, 4] == 0.0
    assert np.isnan(lf[0, 0])


def test_train_mask_takes_the_first_fraction_of_each_domain():
    dom = np.array(["a"] * 4 + ["b"] * 6)
    m = train_mask(dom, 0.5)
    assert m.tolist() == [True, True, False, False, True, True, True, False, False, False]


def test_characterize_on_two_domains():
    a = synthetic_trace(num_tokens=60, num_layers=3, num_experts=16, top_k=2, seed=1)
    b = synthetic_trace(num_tokens=40, num_layers=3, num_experts=16, top_k=2, seed=2)
    b["domain"], b["seq_id"], b["token_idx"] = "code", 1, b["token_idx"] + 60
    a["domain"] = "prose"
    arrays = to_arrays(pd.concat([a, b]), 3)
    tables = characterize(arrays, 16, train_fraction=0.5, m=2)
    assert tables["summary"]["domain"].tolist() == ["prose", "code"]
    assert tables["summary"]["tokens"].tolist() == [60, 40]
    assert len(tables["per_layer"]) == 2 * 3
    assert len(tables["popularity"]) == 2 * 3 * 16
    s = tables["summary"].iloc[0]
    assert 0 <= s["predictor_recall"] <= 1 and 0 <= s["reuse_shuffled"] <= 1


def test_usage_probability_is_certain_for_deterministic_transitions():
    ex = _patterned()
    pred = TransitionPredictor(2, 8).fit(ex)
    prob = pred.usage_probability(0, np.array([[0, 1]]), top_k=2)
    np.testing.assert_allclose(prob[[2, 3]], 1.0)
    np.testing.assert_allclose(prob[[0, 1, 4, 5, 6, 7]], 0.0)
