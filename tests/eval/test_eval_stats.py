import numpy as np

from ttm.eval import stats


def _table(seed=1, n=3000, years=10):
    rng = np.random.default_rng(seed)
    blocks = rng.integers(2010, 2010 + years, n)
    x = rng.normal(0.02, 1.0, n) + 0.05 * (blocks - 2010)
    return x, blocks


def test_bootstrap_is_seeded_and_deterministic():
    x, blocks = _table()
    one = np.ones(len(x))
    a = stats.block_ratio(x, one, blocks, n_resamples=500, seed=7)
    b = stats.block_ratio(x, one, blocks, n_resamples=500, seed=7)
    c = stats.block_ratio(x, one, blocks, n_resamples=500, seed=8)
    assert (a.est, a.lo, a.hi) == (b.est, b.lo, b.hi)
    assert np.array_equal(a.reps, b.reps)
    assert (a.lo, a.hi) != (c.lo, c.hi)


def test_ci_contains_point_estimate_and_n_is_reported():
    x, blocks = _table()
    b = stats.block_ratio(x, np.ones(len(x)), blocks, n_resamples=2000, seed=0)
    assert b.lo <= b.est <= b.hi
    assert b.n == len(x) and b.n_blocks == 10
    assert abs(b.est - x.mean()) < 1e-12


def test_ci_covers_the_true_mean_most_of_the_time():
    rng = np.random.default_rng(3)
    hits = 0
    for s in range(60):
        blocks = np.repeat(np.arange(12), 40)
        x = rng.normal(0.5, 1.0, blocks.size)
        b = stats.block_ratio(x, np.ones(x.size), blocks, n_resamples=400, seed=s)
        hits += b.lo <= 0.5 <= b.hi
    assert hits >= 50  # nominal 95 percent of 60 is 57


def test_ratio_of_sums_share():
    good = np.array([1, 1, 1, 0, 1, 1, 0, 1.0])
    agreed = np.array([1, 0, 1, 0, 1, 0, 0, 0.0])
    b = stats.block_ratio(agreed * good, good, np.array([0, 0, 1, 1, 2, 2, 3, 3]),
                          n_resamples=200)
    assert b.est == 3 / 6
    assert b.lo <= b.est <= b.hi


def test_single_block_has_no_interval():
    b = stats.block_ratio(np.arange(5.0), np.ones(5), np.zeros(5, int))
    assert np.isnan(b.lo) and np.isnan(b.hi) and b.est == 2.0 and b.contains_estimate()


def test_paired_difference_uses_same_blocks():
    x, blocks = _table()
    one = np.ones(len(x))
    r = stats.block_ratios({"a": (x, one), "b": (x * 0.5, one)}, blocks, n_resamples=300)
    d = stats.diff_boot(r["a"], r["b"])
    assert abs(d.est - 0.5 * x.mean()) < 1e-12 and d.lo <= d.est <= d.hi
    # paired: a - 0.5a on the SAME draws is exactly half of a in every replicate
    assert np.allclose(d.reps, 0.5 * r["a"].reps)


def test_auc_matches_exact_rank_auc_and_ci_contains_it():
    rng = np.random.default_rng(5)
    n = 2000
    y = rng.random(n) < 0.3
    p = np.clip(0.3 + 0.2 * y + rng.normal(0, 0.2, n), 0, 1)
    blocks = rng.integers(0, 8, n)
    b = stats.block_auc(p, y, blocks, n_resamples=300, seed=1)
    pos, neg = p[y], p[~y]
    exact = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) \
        / (len(pos) * len(neg))
    assert abs(b.est - exact) < 0.002  # binning only
    assert b.lo <= b.est <= b.hi and b.est > 0.6


def test_ece_matches_direct_computation_and_ci_contains_it():
    rng = np.random.default_rng(7)
    n = 4000
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < np.clip(p + 0.05, 0, 1)).astype(float)
    blocks = rng.integers(0, 9, n)
    b = stats.block_ece(p, y, blocks, n_resamples=300, seed=2)
    bins = np.clip((p * 10).astype(int), 0, 9)
    direct = sum(abs(p[bins == k].mean() - y[bins == k].mean()) * (bins == k).sum()
                 for k in range(10)) / n
    assert abs(b.est - direct) < 1e-12 and b.lo <= b.est <= b.hi
    assert stats.block_ece(p, y, blocks, n_resamples=300, seed=2).lo == b.lo  # seeded


def test_paired_difference_ci_contains_estimate_and_is_seeded():
    rng = np.random.default_rng(11)
    n = 3000
    y = rng.random(n) < 0.3
    blocks = rng.integers(0, 10, n)
    good = np.clip(0.3 + 0.25 * y + rng.normal(0, 0.15, n), 0, 1)
    noisy = np.clip(good + rng.normal(0, 0.1, n), 0, 1)
    one = np.ones(n)
    spec = {"a": ((good - y) ** 2, one), "b": ((noisy - y) ** 2, one)}
    r = stats.block_ratios(spec, blocks, n_resamples=400, seed=4)
    d = stats.diff_boot(r["b"], r["a"])
    assert d.lo <= d.est <= d.hi and d.est > 0  # the noisier score has the larger Brier
    r2 = stats.block_ratios(spec, blocks, n_resamples=400, seed=4)
    d2 = stats.diff_boot(r2["b"], r2["a"])
    assert (d.lo, d.hi) == (d2.lo, d2.hi)
    ra, rb = (stats.block_auc(v, y, blocks, n_resamples=400, seed=4) for v in (good, noisy))
    da = stats.diff_boot(rb, ra)
    assert da.lo <= da.est <= da.hi and da.est < 0
