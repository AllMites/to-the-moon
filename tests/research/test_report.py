"""The verdict report re-scores every trial with the final trial count. Synthetic only."""
import re
from datetime import date

import numpy as np
import pytest
from _synth import EdgeSignal, NoiseSignal, make_panel

from ttm.research import court, registry, report, stats

SMALL_EDGE = 0.0005


@pytest.fixture(scope="module")
def panel():
    # 2012-01-02 + 900 business days crosses the FMETF start (2013-12-02).
    return make_panel(900, 40, seed=2, edge=SMALL_EDGE, start=date(2012, 1, 2))


def _edge_row(df):
    return df.filter(df["family"] == "planted").row(0, named=True)


def test_dsr_final_drops_as_noise_trials_are_added(panel, tmp_path):
    v = court.judge(EdgeSignal(), panel, root=tmp_path)
    alone = _edge_row(report.final_table(tmp_path, days=panel.days))
    assert alone["dsr_final"] == pytest.approx(v.deflated_sharpe_p)
    assert alone["dsr_at_judgement"] == pytest.approx(v.deflated_sharpe_p)

    for i in range(30):
        court.judge(NoiseSignal(i), panel, root=tmp_path)
    df = report.final_table(tmp_path, days=panel.days)
    after = _edge_row(df)
    assert df.height == 31
    assert after["dsr_final"] < alone["dsr_final"]
    assert after["dsr_at_judgement"] == alone["dsr_at_judgement"]   # stored, not rewritten
    # The last noise trial was judged with the full count, so its score is unchanged.
    last = next(t for t in registry.all_trials(tmp_path) if t.name == "noise_29")
    row = df.filter(df["trial_id"] == last.trial_id).row(0, named=True)
    assert row["dsr_final"] == pytest.approx(last.verdict["deflated_sharpe_p"])
    assert row["passed_final"] == (row["first_fail"] is None)


def test_split_by_benchmark_period(panel, tmp_path):
    court.judge(EdgeSignal(), panel, root=tmp_path)
    row = _edge_row(report.final_table(tmp_path, days=panel.days))
    x = np.load(registry.trials_dir(tmp_path) / f"{row['trial_id']}.npy")
    cut = np.array(panel.days) < report.FMETF_FROM
    assert row["excess_proxy_bench"] == pytest.approx(stats.ann_mean(x[cut]))
    assert row["excess_fmetf"] == pytest.approx(stats.ann_mean(x[~cut]))


def test_day_index_must_match_stored_returns(panel, tmp_path):
    court.judge(EdgeSignal(), panel, root=tmp_path)
    with pytest.raises(ValueError):
        report.final_table(tmp_path, days=panel.days[:-1])


def test_summary_and_markdown(panel, tmp_path):
    court.judge(EdgeSignal(), panel, root=tmp_path)
    for i in range(5):
        court.judge(NoiseSignal(i), panel, root=tmp_path)
    s = report.search_summary(tmp_path, days=panel.days)
    assert s["trials"] == 6
    assert s["per_family"] == {"noise": 5, "planted": 1}
    assert s["pbo"] is not None and 0.0 <= s["pbo"] <= 1.0
    assert s["pbo_by_family"]["planted"] is None

    out = report.write_markdown(tmp_path / "verdict.md", root=tmp_path, days=panel.days)
    text = out.read_text("utf-8")
    first = text.splitlines()[0]
    k = s["passed_final"]
    assert re.match(rf"^(Nothing passed: )?{k} of 6 tested", first)
    assert ("Nothing passed" in first) == (k == 0)
    assert "—" not in text
    for word in ("Survivors only", "unverified", "placeholders", "stand-in"):
        assert word in text
    assert "### noise" in text and "### planted" in text


def test_search_pbo_veto():
    from ttm.research import report
    df = report.pl.DataFrame({"trial_id": ["a", "b"], "family": ["x", "x"],
                              "passed_final": [True, False], "dsr_final": [0.99, 0.1]})
    orig = report._pbo
    try:
        report._pbo = lambda ids, root: 0.7
        assert report.search_summary(table=df)["survivors"] == 0
        report._pbo = lambda ids, root: 0.2
        assert report.search_summary(table=df)["survivors"] == 1
    finally:
        report._pbo = orig


def test_export_trials_copies_json_only(tmp_path):
    from ttm.research import report
    src = tmp_path / "trials"
    src.mkdir()
    (src / "a.json").write_text("{}")
    (src / "a.npy").write_bytes(b"x")
    assert report.export_trials(tmp_path, tmp_path / "out") == 1
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["a.json"]
