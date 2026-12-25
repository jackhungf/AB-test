"""Run from project root: python -m pytest tests/test_simulate.py."""
from math import erfc, sqrt
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.simulate import SimConfig, main, product_page_scenario, simulate


def small(**kwargs):
    return simulate(SimConfig(pre_days=3, experiment_days=9, visitors_per_day=500, **kwargs))


def test_seed_reproduces_every_table():
    one = small(seed=19, duplicate_rate=0.1, bot_visitors=8, srm_loss_rate=0.4)
    two = small(seed=19, duplicate_rate=0.1, bot_visitors=8, srm_loss_rate=0.4)
    for key in one:
        if key == "truth":
            assert one[key] == two[key]
        else:
            pd.testing.assert_frame_equal(one[key], two[key])


def test_no_lift_conversion():
    c = SimConfig(step_lifts={})
    data = simulate(c)
    for prefix in ("pre_", ""):
        n = len(data[prefix + "assignments"])
        conversion = data[prefix + "orders"].visitor_id.nunique() / n
        se = sqrt(c.target_conversion * (1 - c.target_conversion) / n)
        assert abs(conversion - c.target_conversion) < 4 * se


@pytest.mark.parametrize("share", [0.5, 0.30])
def test_randomisation_and_integrity(share):
    data = simulate(SimConfig(treatment_share=share, pre_days=2))
    a, s, o = (data[name] for name in ("assignments", "sessions", "orders"))
    assert a.visitor_id.is_unique
    assert set(a.variant) == {"control", "treatment"}
    assert set(s.visitor_id) == set(a.visitor_id)
    assert s.session_id.is_unique and o.order_id.is_unique
    assert set(o.session_id) == set(s.loc[s.purchased, "session_id"])
    assert (a.set_index("visitor_id").first_exposure_ts.sort_index() ==
            s.groupby("visitor_id").session_start_ts.min()).all()
    observed = (a.variant == "treatment").sum()
    chi2 = (observed - share * len(a))**2 / (len(a) * share * (1 - share))
    assert erfc(sqrt(chi2 / 2)) > 0.001  # chi-square survival function, 1 df


def test_segment_specific_assignment_loss():
    clean = small()
    broken = small(srm_loss_rate=1.0, srm_days=3)
    a = clean["assignments"]
    affected = (a.variant == "treatment") & (a.browser == "Safari") & (
        a.first_exposure_ts < pd.Timestamp("2025-09-04"))
    orphan_ids = set(broken["sessions"].visitor_id) - set(broken["assignments"].visitor_id)
    assert orphan_ids and orphan_ids == set(a.loc[affected, "visitor_id"])
    assert len(orphan_ids) == broken["truth"]["injected"]["lost_assignments"]


def test_duplicate_orders():
    data = small(duplicate_rate=0.25)
    o = data["orders"]
    assert 0 < o.order_id.duplicated().sum() == data["truth"]["injected"]["duplicate_orders"]
    pd.testing.assert_frame_equal(o.drop_duplicates("order_id"), small()["orders"])
    reloaded = o[o.order_id.duplicated(keep=False)]
    assert reloaded.groupby("order_id").visitor_id.nunique().eq(1).all()
    assert reloaded.groupby("order_id").revenue.nunique().eq(1).all()
    delay = reloaded.groupby("order_id").order_ts.diff().dropna().dt.total_seconds()
    assert delay.between(3, 120).all()


def test_bot_cluster():
    data = small(bot_visitors=11, bot_sessions=95, bot_treatment_share=0.2)
    grouped = data["sessions"].groupby("visitor_id")
    bots = grouped.size().loc[lambda x: x > 50].index
    assert len(bots) == 11 and (grouped.size()[bots] == 95).all()
    assert grouped.purchased.sum()[bots].sum() == 0
    assert 1 < grouped.browser.first()[bots].nunique() <= 3
    a = data["assignments"].set_index("visitor_id").loc[bots]
    assert a.first_exposure_ts.dt.date.nunique() > 1
    assert (a.variant == "treatment").sum() == 2


def test_selective_tracking_loss_inflates_observed_treatment_conversion():
    data = simulate(SimConfig(pre_days=2, srm_loss_rate_bounced=0.70, srm_loss_rate_engaged=0.02))
    a, s, o = (data[name] for name in ("assignments", "sessions", "orders"))
    orphans = s[~s.visitor_id.isin(a.visitor_id)].sort_values("session_start_ts")
    first = orphans.drop_duplicates("visitor_id")
    assert first.viewed_product.mean() < 0.10
    lost = first.visitor_id.isin(o.visitor_id)
    retained = a.loc[a.variant == "treatment", "visitor_id"].isin(o.visitor_id)
    assert retained.mean() > pd.concat([retained, lost]).mean()
    assert lost.mean() == pytest.approx(data["truth"]["injected"]["lost_conversion"])


def test_baseline_traffic_funnel_and_order_distribution():
    data = simulate()
    a, s, o = (data[name] for name in ("pre_assignments", "pre_sessions", "pre_orders"))
    assert 1.32 < len(s) / len(a) < 1.48
    assert 0.48 < s.viewed_product.mean() < 0.52
    assert 0.055 < s.added_to_bag.mean() < 0.065
    assert 0.020 < s.began_checkout.mean() < 0.026
    assert 0.43 < s.purchased.sum() / s.began_checkout.sum() < 0.53
    assert 0.009 < s.purchased.mean() < 0.013
    assert o.revenue.between(40, 900).all()
    assert 150 < o.revenue.mean() < 170
    assert 125 < o.revenue.median() < 145
    buyer = a.visitor_id.isin(o.visitor_id)
    by_type = buyer.groupby(a.visitor_type).mean()
    assert 1.4 < by_type.returning / by_type.new < 2.0
    by_device = buyer.groupby(a.device).mean()
    assert 1.05 < by_device.desktop / by_device.mobile < 1.6
    by_channel = buyer.groupby(a.channel).mean()
    assert by_channel.idxmax() == "email" and by_channel.idxmin() == "paid social"
    aov = o.merge(a, on="visitor_id").groupby("device").revenue.mean()
    assert 1.04 < aov.desktop / aov.mobile < 1.3


def test_session_outage():
    data = small(outage_start_day=2)
    a, s = data["assignments"], data["sessions"]
    assert not (s.session_start_ts.dt.day == 3).any()
    assert a.loc[a.first_exposure_ts.dt.day == 3, "variant"].nunique() == 2
    assert data["truth"]["injected"]["missing_sessions"] > 0


def test_exposure_precedes_affected_step():
    data = small(qualifying_event="added_to_bag", step_lifts={"began_checkout": 0.1})
    first = data["sessions"].groupby("visitor_id").first()
    assert first.added_to_bag.all()
    assert set(first.index) == set(data["assignments"].visitor_id)
    with pytest.raises(ValueError, match="follow exposure"):
        small(qualifying_event="added_to_bag", step_lifts={"viewed_product": 0.1})


def test_empty_triggered_cohort_keeps_schema():
    data = simulate(SimConfig(pre_days=1, experiment_days=1, visitors_per_day=8,
                              qualifying_event="began_checkout"))
    assert data["assignments"].empty and "variant" in data["assignments"]
    assert data["sessions"].empty and "session_id" in data["sessions"]
    assert data["orders"].empty and "order_id" in data["orders"]


def test_aov_only_lift():
    clean = small(step_lifts={})
    lifted = small(step_lifts={}, order_value_lift=0.25)
    pd.testing.assert_frame_equal(clean["sessions"], lifted["sessions"])
    o = lifted["orders"].merge(lifted["assignments"], on="visitor_id", sort=False)
    factor = o.variant.map({"treatment": 1.25, "control": 1.0})
    expected = (clean["orders"].revenue * factor).clip(upper=900)
    assert (o.revenue - expected).abs().max() < 0.02


def test_product_page_scenario_and_matched_clean_run():
    clean = simulate(product_page_scenario(clean=True))
    logged = simulate(product_page_scenario())
    for name in ("sessions", "pre_assignments", "pre_sessions", "pre_orders"):
        pd.testing.assert_frame_equal(clean[name], logged[name])
    assert "variant" not in logged["pre_assignments"]
    for prefix in ("pre_", ""):
        first = clean[prefix + "sessions"].groupby("visitor_id").first()
        a = clean[prefix + "assignments"].set_index("visitor_id")
        assert first.viewed_product.all()
        assert set(first.index) == set(a.index)
        assert (a.first_exposure_ts - first.session_start_ts).eq(pd.Timedelta(minutes=2)).all()
    orders = logged["orders"]
    pd.testing.assert_frame_equal(orders.drop_duplicates("order_id"), clean["orders"])
    lost = a.loc[~a.index.isin(logged["assignments"].visitor_id)]
    assert lost.variant.eq("treatment").all() and lost.browser.eq("Safari").all()
    assert lost.first_exposure_ts.lt(pd.Timestamp("2025-09-08")).all()
    assert first.loc[lost.index, "added_to_bag"].mean() < 0.05
    truth = logged["truth"]["injected"]
    assert 0 < len(lost) == truth["lost_assignments"]
    assert 0 < orders.order_id.duplicated().sum() == truth["duplicate_orders"]
    assert truth["bot_visitors"] == truth["missing_sessions"] == 0
    groups = truth["treatment_groups"]
    for metric in ("added_to_bag_rate", "purchase_rate"):
        assert groups["lost"][metric] < groups["kept"][metric]
    assert clean["truth"]["true_effect"] == logged["truth"]["true_effect"]


def test_counterfactuals_reproduce_all_control_and_all_treatment():
    settings = dict(clean=True, experiment_days=12, pre_days=2, visitors_per_day=700)
    actual = simulate(product_page_scenario(**settings))
    control = simulate(product_page_scenario(**settings, step_lifts={}))
    # Force essentially all visitors into treatment without changing funnel draws.
    treatment = simulate(product_page_scenario(**settings, treatment_share=1 - 1e-12))
    assert treatment["assignments"].variant.eq("treatment").all()
    for step in ("added_to_bag", "purchased"):
        effects = actual["truth"]["true_effect"]["visitor_effects"][step]
        control_rate = control["sessions"].groupby("visitor_id")[step].any().mean()
        treatment_rate = treatment["sessions"].groupby("visitor_id")[step].any().mean()
        assert effects["all_control_rate"] == pytest.approx(control_rate)
        assert effects["all_treatment_rate"] == pytest.approx(treatment_rate)
        assert effects["relative_lift"] == pytest.approx(treatment_rate / control_rate - 1)


def test_refund_lift_is_relative_and_only_affects_treatment_orders():
    settings = dict(clean=True, pre_days=2, experiment_days=7, visitors_per_day=500,
                    refund_rate=0.5)
    base = simulate(product_page_scenario(**settings))
    raised = simulate(product_page_scenario(**settings, refund_rate_lift=1.0))
    assert SimConfig().refund_rate_lift == base["truth"]["true_effect"]["refund_rate_lift"] == 0
    assert raised["truth"]["true_effect"]["refund_rate_lift"] == 1.0
    flag = "refunded_within_30d"
    pd.testing.assert_frame_equal(base["pre_orders"], raised["pre_orders"])
    pd.testing.assert_frame_equal(base["orders"].drop(columns=flag), raised["orders"].drop(columns=flag))
    a = base["assignments"]
    treated = base["orders"].visitor_id.isin(a.loc[a.variant == "treatment", "visitor_id"])
    assert not base["orders"].loc[treated, flag].all()
    assert raised["orders"].loc[treated, flag].all()
    assert base["orders"].loc[~treated, flag].equals(raised["orders"].loc[~treated, flag])
    with pytest.raises(ValueError, match="refund probability"):
        simulate(product_page_scenario(**settings, refund_rate_lift=1.1))


def test_cli_keeps_truth_private(monkeypatch, tmp_path):
    import json
    # Isolate both output paths from the project's real data.
    monkeypatch.setitem(main.__globals__, "__file__", str(tmp_path / "src" / "simulate.py"))
    folder = tmp_path / "clean"
    main(["--days", "7", "--clean", "--outdir", str(folder)])
    assert len(list(folder.glob("*.csv"))) == 6
    assert not list(folder.glob("*.json"))
    truth = json.loads((tmp_path / "private" / "truth.json").read_text())
    assert truth["config"]["experiment_days"] == 7
    assert truth["config"]["duplicate_rate"] == 0
    assert truth["config"]["srm_loss_rate_quick_exit"] is None
