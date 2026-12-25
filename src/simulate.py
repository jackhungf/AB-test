"""Generate synthetic, visitor-randomised storefront data. No real customers."""
import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


DEVICES = ("mobile", "desktop", "tablet")
CHANNELS = ("organic", "paid social", "email", "direct")
STEPS = ("viewed_product", "added_to_bag", "began_checkout", "purchased")


@dataclass
class SimConfig:
    seed: int = 42
    experiment_start: str = "2025-09-01"
    pre_days: int = 56
    experiment_days: int = 28
    visitors_per_day: int = 1530
    weekday_weights: tuple = (0.95, 0.93, 0.95, 0.98, 1.02, 1.10, 1.07)
    traffic_noise: float = 0.05
    device_mix: tuple = (0.68, 0.29, 0.03)
    channel_mix: tuple = (0.40, 0.30, 0.10, 0.20)
    returning_share: float = 0.51
    returning_multiplier: float = 1.7
    channel_multipliers: tuple = (1.0, 0.85, 1.20, 1.05)
    session_count_probs: tuple = (0.70, 0.19, 0.08, 0.03)
    max_revisit_gap_days: int = 3
    funnel_by_device: tuple = (
        (0.485, 0.117, 0.38, 0.46),
        (0.54, 0.125, 0.385, 0.485),
        (0.50, 0.12, 0.38, 0.47),
    )
    target_conversion: float = 0.015
    mean_order_value: float = 160.0
    value_multipliers: tuple = (1.0, 1.15, 1.0)
    log_value_sd: float = 0.68
    order_floor: float = 40.0
    order_cap: float = 900.0
    unit_probs: tuple = (0.72, 0.22, 0.05, 0.01)
    discount_rate: float = 0.22
    refund_rate: float = 0.09
    treatment_share: float = 0.5
    salt: str = "storefront-01"
    qualifying_event: str = "any_session"
    step_lifts: dict = field(default_factory=lambda: {"purchased": 0.10})
    order_value_lift: float = 0.0
    refund_rate_lift: float = 0.0
    device_multipliers: tuple = (1.0, 1.0, 1.0)
    novelty_half_life_days: Optional[float] = None
    srm_loss_rate: float = 0.0
    srm_loss_rate_bounced: Optional[float] = None
    srm_loss_rate_quick_exit: Optional[float] = None
    srm_loss_rate_engaged: Optional[float] = None
    srm_browser: str = "Safari"
    srm_start_day: int = 0
    srm_days: int = 7
    duplicate_rate: float = 0.0
    bot_visitors: int = 0
    bot_sessions: int = 80
    bot_treatment_share: Optional[float] = None
    outage_start_day: Optional[int] = None
    outage_days: int = 1


def product_page_scenario(experiment_days=28, clean=False, **overrides):
    """Delivery date, free returns and gift box block under Add to bag."""
    settings = dict(experiment_days=experiment_days, qualifying_event="viewed_product",
                    step_lifts={"added_to_bag": 0.09, "began_checkout": -0.03},
                    srm_loss_rate_quick_exit=0.45, srm_loss_rate_engaged=0.02,
                    duplicate_rate=0.02, refund_rate_lift=0.0)
    settings.update(overrides)
    if clean:
        settings.update(srm_loss_rate=0.0, srm_loss_rate_bounced=None,
                        srm_loss_rate_quick_exit=None, srm_loss_rate_engaged=None,
                        duplicate_rate=0.0, bot_visitors=0, outage_start_day=None)
    return SimConfig(**settings)


class Simulation(dict):
    """Table names map to DataFrames; truth stays out of the CSV directory."""

    def write_csvs(self, outdir):
        folder = Path(outdir)
        folder.mkdir(parents=True, exist_ok=True)
        for name, table in self.items():
            if name != "truth":
                table.to_csv(folder / f"{name}.csv", index=False)

    def write_truth(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self["truth"], indent=2) + "\n", encoding="utf-8")


def _validate(c):
    if c.qualifying_event not in ("any_session", *STEPS[:-1]):
        raise ValueError("Unknown qualifying event")
    for step in c.step_lifts:
        if step not in STEPS:
            raise ValueError("Unknown effect step")
        if c.qualifying_event != "any_session" and STEPS.index(step) <= STEPS.index(c.qualifying_event):
            raise ValueError("The affected step must follow exposure")
    if min(c.pre_days, c.experiment_days, c.visitors_per_day, c.max_revisit_gap_days,
           c.bot_sessions, c.srm_days, c.outage_days) < 1 or c.bot_visitors < 0:
        raise ValueError("Invalid duration or count")
    if c.novelty_half_life_days is not None and c.novelty_half_life_days <= 0:
        raise ValueError("Half-life must be positive")
    if not 0 < c.treatment_share < 1 or not 0 < c.target_conversion < 1:
        raise ValueError("Allocation and conversion must lie strictly between 0 and 1")
    if not 0 <= c.order_floor < c.mean_order_value < c.order_cap or c.log_value_sd < 0:
        raise ValueError("Invalid order value distribution")
    if len(c.weekday_weights) != 7 or min(c.weekday_weights) <= 0 or c.traffic_noise < 0:
        raise ValueError("Expected seven positive traffic weights and nonnegative noise")
    if np.shape(c.funnel_by_device) != (3, 4) or len(c.device_multipliers) != 3:
        raise ValueError("Expected three devices and four funnel steps")
    if len(c.channel_multipliers) != 4 or len(c.value_multipliers) != 3:
        raise ValueError("Expected four channel and three order value multipliers")
    if min(c.returning_multiplier, *c.channel_multipliers, *c.value_multipliers) <= 0:
        raise ValueError("Baseline multipliers must be positive")
    probs = [c.returning_share, c.discount_rate, c.refund_rate, c.srm_loss_rate,
             c.duplicate_rate, *np.ravel(c.funnel_by_device)]
    probs.extend([c.bot_treatment_share, c.srm_loss_rate_bounced, c.srm_loss_rate_engaged,
                  c.srm_loss_rate_quick_exit])
    if c.srm_loss_rate_bounced is not None and c.srm_loss_rate_quick_exit is not None:
        raise ValueError("Choose either bounce-based or quick-exit-based loss")
    if not all(0 <= p <= 1 for p in probs if p is not None):
        raise ValueError("Probabilities must be between 0 and 1")
    if not 0 <= c.srm_start_day < c.experiment_days:
        raise ValueError("SRM window must start during the experiment")
    if c.outage_start_day is not None and not 0 <= c.outage_start_day < c.experiment_days:
        raise ValueError("Outage must start during the experiment")


def _variant(vid, c):
    """An eight-byte digest gives a stable bucket independent of row order."""
    digest = hashlib.blake2b(f"{c.salt}:{vid}".encode(), digest_size=8).digest()
    return "treatment" if int.from_bytes(digest, "big") / 2**64 < c.treatment_share else "control"


def _arrivals(c, start, days, rng):
    """Draw each day's first-time-in-cohort traffic, including returning shoppers."""
    dates = pd.date_range(start, periods=days)
    weights = np.array(c.weekday_weights) / np.mean(c.weekday_weights)
    means = c.visitors_per_day * weights[dates.day_of_week]
    noise = rng.lognormal(-c.traffic_noise**2 / 2, c.traffic_noise, days)
    arrivals = rng.poisson(means * noise)
    if arrivals.sum() == 0:
        raise ValueError("No visitors generated; increase traffic or duration")
    return np.repeat(np.arange(days), arrivals)


def _visitor_attributes(c, first_day, prefix, rng):
    """Device, acquisition channel and browser stay fixed across visits."""
    n = len(first_day)
    device = rng.choice(DEVICES, n, p=c.device_mix)
    channel = rng.choice(CHANNELS, n, p=c.channel_mix)
    returning = rng.random(n) < c.returning_share
    safari_share = pd.Series(device).map({"mobile": 0.54, "desktop": 0.18, "tablet": 0.65})
    others = rng.choice(["Chrome", "Firefox", "Edge"], n, p=[0.80, 0.08, 0.12])
    return pd.DataFrame({
        "visitor_id": [f"{prefix}{i:08d}" for i in range(n)],
        "first_day": first_day,
        "device": device,
        "browser": np.where(rng.random(n) < safari_share, "Safari", others),
        "channel": channel,
        "visitor_type": np.where(returning, "returning", "new"),
    })


def _sessions(c, visitors, prefix, start, days, rng):
    """Generate planned visits, censoring any after the end of the period."""
    n = len(visitors)
    max_visits = len(c.session_count_probs)
    planned = 1 + rng.choice(max_visits, n, p=c.session_count_probs)
    day = visitors.first_day.to_numpy().copy()
    visits = []
    for visit_number in range(1, max_visits + 1):
        if visit_number > 1:
            day += rng.integers(1, c.max_revisit_gap_days + 1, size=n)
        active = (planned >= visit_number) & (day < days)
        visit = visitors.loc[active, ["visitor_id", "device", "browser", "channel"]].copy()
        visit["day"] = day[active]
        visits.append(visit)
    sessions = pd.concat(visits, ignore_index=True)
    # Evening-heavy shopping. Leave at least 30 minutes for checkout before midnight.
    hours = np.array([2, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 6, 7, 7, 6, 6, 6, 7, 8, 9, 10, 9, 7, 4])
    hour = rng.choice(24, len(sessions), p=hours / hours.sum())
    seconds = hour * 3600 + rng.integers(np.where(hour == 23, 1800, 3600))
    sessions["session_start_ts"] = start + pd.to_timedelta(sessions.day * 86400 + seconds, unit="s")
    sessions["session_id"] = [f"{prefix}S{i:09d}" for i in range(len(sessions))]
    return sessions


def _baseline_probabilities(c, visitors, sessions):
    """Adjust cart propensity for customer mix and calibrate checkout completion."""
    funnel = pd.DataFrame(c.funnel_by_device, columns=STEPS, index=DEVICES, dtype=float)
    probabilities = funnel.loc[visitors.device].reset_index(drop=True)
    # Normalise the relative propensities to keep the blended cart rate near 6%.
    channel_weights = dict(zip(CHANNELS, c.channel_multipliers))
    propensity = visitors.channel.map(channel_weights)
    propensity *= np.where(visitors.visitor_type == "returning", c.returning_multiplier, 1)
    probabilities["added_to_bag"] *= propensity / propensity.mean()
    if probabilities.added_to_bag.max() > 1:
        raise ValueError("Cart propensity exceeds one; reduce baseline multipliers")

    # Find a common checkout multiplier. Given n independent visits, a visitor
    # buys at least once with probability 1 - (1 - session_conversion)**n.
    counts = visitors.visitor_id.map(sessions.visitor_id.value_counts()).to_numpy()
    per_session = probabilities.prod(axis=1).to_numpy()
    low, high = 0.0, 1.0 / max(probabilities.purchased.max(), 1e-12)

    def visitor_conversion(multiplier):
        return np.mean(1 - (1 - multiplier * per_session) ** counts)

    if visitor_conversion(high) < c.target_conversion:
        raise ValueError("Target conversion is unreachable with this funnel")
    for _ in range(35):
        mid = (low + high) / 2
        if visitor_conversion(mid) < c.target_conversion:
            low = mid
        else:
            high = mid
    probabilities["purchased"] *= high
    probabilities.index = visitors.visitor_id
    return probabilities, float(high)


def _visitor_effects(sessions, keep, baseline, alternative):
    """Compare the same exposed visitors under all-control and all-treatment."""
    exposed = sessions.loc[keep, "visitor_id"].nunique()
    effects = {}
    for step in ("added_to_bag", "purchased"):
        control = sessions.loc[keep & baseline[step], "visitor_id"].nunique()
        treatment = sessions.loc[keep & alternative[step], "visitor_id"].nunique()
        effects[step] = {
            "all_control_count": control, "all_treatment_count": treatment,
            "all_control_rate": control / exposed if exposed else None,
            "all_treatment_rate": treatment / exposed if exposed else None,
            "relative_lift": treatment / control - 1 if control else None,
        }
    return effects


def _funnel_outcomes(c, visitors, sessions, pre, rng):
    """Determine eligibility before applying lift; reuse draws for the control benchmark."""
    probabilities, multiplier = _baseline_probabilities(c, visitors, sessions)
    chances = sessions[["visitor_id"]].join(probabilities, on="visitor_id")
    draws = pd.DataFrame(rng.random((len(sessions), 4)), columns=STEPS)
    baseline = (draws < chances[list(STEPS)]).cummin(axis=1)
    trigger = ("any_session", *STEPS).index(c.qualifying_event)
    qualifying = sessions.loc[baseline[c.qualifying_event]] if trigger else sessions
    first = qualifying.groupby("visitor_id").session_start_ts.min()
    assignments = visitors[visitors.visitor_id.isin(first.index)].copy()
    assignments = assignments.join(first.rename("first_exposure_ts"), on="visitor_id")
    assignments["first_exposure_ts"] += pd.Timedelta(minutes=2 * trigger)
    assignments["variant"] = "control" if pre else assignments.visitor_id.map(lambda vid: _variant(vid, c))
    variants = assignments.set_index("visitor_id").variant
    qualified_at = sessions.join(first.rename("qualified_at"), on="visitor_id").qualified_at
    keep = sessions.session_start_ts >= qualified_at
    treated = keep & (sessions.visitor_id.map(variants) == "treatment")
    scale = sessions.device.map(dict(zip(DEVICES, c.device_multipliers))).where(keep, 0.0)
    if pre:
        scale = scale * 0.0
    if c.novelty_half_life_days is not None:
        scale *= 0.5 ** (sessions.day / c.novelty_half_life_days)
    for step, lift in c.step_lifts.items():
        chances[step] *= 1 + lift * scale
        if not chances[step].between(0, 1).all():
            raise ValueError("Lift makes a probability invalid")
    if (1 + c.order_value_lift * scale <= 0).any():
        raise ValueError("Lift makes an order value invalid")
    # A failed step stops the funnel. Only emit the outcome for the assigned arm.
    alternative = (draws < chances[list(STEPS)]).cummin(axis=1)
    for step in STEPS:
        sessions[step] = baseline[step].where(~treated, alternative[step])
    sessions["value_factor"] = 1 + c.order_value_lift * scale.where(treated, 0.0)
    # Refund probability is conditional on an order, not on exposure.
    sessions["refund_probability"] = c.refund_rate * (1 + c.refund_rate_lift * scale.where(treated, 0.0))
    if not sessions.refund_probability.between(0, 1).all():
        raise ValueError("Lift makes the refund probability invalid")
    effects = _visitor_effects(sessions, keep, baseline, alternative)
    stats = {"arrivals": len(visitors), "exposed": len(assignments),
             "checkout_multiplier": multiplier,
             "visitor_effects": effects,
             "buyers_if_all_control": effects["purchased"]["all_control_count"],
             "actual_buyers": sessions.loc[keep & sessions.purchased, "visitor_id"].nunique()}
    columns = ["visitor_id", "variant", "first_exposure_ts", "device", "browser", "channel", "visitor_type"]
    if pre:
        columns.remove("variant")
    return assignments[columns].reset_index(drop=True), sessions.loc[keep].copy(), stats


def _orders(c, sessions, prefix, rng):
    """One order per converting visit. Gross sales are after discounts, before refunds."""
    paid = sessions.loc[sessions.purchased].reset_index(drop=True)
    m = len(paid)
    # Device-specific means blend to the requested AOV before treatment and capping.
    weights = paid.device.map(dict(zip(DEVICES, c.value_multipliers))).astype(float)
    means = c.mean_order_value * weights / weights.mean()
    if (means <= c.order_floor).any():
        raise ValueError("Order floor must be below each device's mean")
    mu = np.log(means - c.order_floor) - c.log_value_sd**2 / 2
    amounts = (c.order_floor + rng.lognormal(mu, c.log_value_sd)) * paid.value_factor
    return pd.DataFrame({
        "order_id": [f"{prefix}O{i:07d}" for i in range(m)],
        "visitor_id": paid.visitor_id, "session_id": paid.session_id,
        "order_ts": paid.session_start_ts + pd.to_timedelta(rng.integers(420, 1800, m), unit="s"),
        "revenue": amounts.clip(c.order_floor, c.order_cap).round(2),
        "units": 1 + rng.choice(len(c.unit_probs), m, p=c.unit_probs),
        "discount_code_used": rng.random(m) < c.discount_rate,
        "refunded_within_30d": rng.random(m) < paid.refund_probability,
    })


def _cohort(c, start, days, pre, rng):
    """Assemble one independent period; exclude visits before first qualification."""
    prefix = "P" if pre else "E"
    first_day = _arrivals(c, start, days, rng)
    visitors = _visitor_attributes(c, first_day, prefix, rng)
    sessions = _sessions(c, visitors, prefix, start, days, rng)
    assignments, sessions, stats = _funnel_outcomes(c, visitors, sessions, pre, rng)
    orders = _orders(c, sessions, prefix, rng)
    columns = ["session_id", "visitor_id", "session_start_ts", "device", "browser", "channel", *STEPS]
    return assignments, sessions[columns].reset_index(drop=True), orders, stats


def _bots(c, start, rng):
    """Spread automated bursts over the run; optionally oversample one hash bucket."""
    count = c.bot_visitors
    ids, variants = [], []
    candidate = 0
    desired = None if c.bot_treatment_share is None else round(count * c.bot_treatment_share)
    while len(ids) < count:
        if candidate > max(10000, 1000 * count):
            raise ValueError("Requested bot split is too extreme for this allocation")
        vid = f"E{100000000 + candidate}"
        candidate += 1
        variant = _variant(vid, c)
        if desired is not None and (variant == "treatment") != (len(ids) < desired):
            continue
        ids.append(vid)
        variants.append(variant)
    seconds = rng.integers(c.experiment_days, size=count) * 86400 + rng.integers(3600, 21600, count)
    times = start + pd.to_timedelta(seconds, unit="s")
    browsers = rng.choice(["HeadlessChrome/129", "HeadlessChrome/130", "WebKitTestRunner/17"], count)
    assignments = pd.DataFrame(dict(visitor_id=ids, variant=variants, first_exposure_ts=times,
                                    device="desktop", browser=browsers, channel="direct", visitor_type="new"))
    total = count * c.bot_sessions
    offsets = np.arange(total) % c.bot_sessions * 4
    trigger = ("any_session", *STEPS).index(c.qualifying_event)
    visits = pd.DataFrame(dict(
        session_id=[f"ES{100000000 + i:09d}" for i in range(total)],
        visitor_id=np.repeat(ids, c.bot_sessions),
        session_start_ts=times.repeat(c.bot_sessions) + pd.to_timedelta(offsets, unit="s"),
        device="desktop", browser=np.repeat(browsers, c.bot_sessions), channel="direct",
        viewed_product=True, added_to_bag=trigger >= 2, began_checkout=trigger >= 3, purchased=False))
    return assignments, visits


def _assignment_loss(c, start, assignments, sessions, rng):
    """A slow script can miss fast exits more often than engaged visitors."""
    if assignments.empty:
        return pd.Series(False, index=assignments.index, dtype=bool)
    day = (assignments.first_exposure_ts - start).dt.days
    affected = ((assignments.variant == "treatment") & (assignments.browser == c.srm_browser)
                & day.between(c.srm_start_day, c.srm_start_day + c.srm_days - 1))
    first = sessions.sort_values("session_start_ts").drop_duplicates("visitor_id")
    first = first.set_index("visitor_id")
    # At a product-page trigger every exposed visitor viewed a product.
    # No cart addition in the first exposed visit proxies a fast exit instead.
    if c.srm_loss_rate_quick_exit is not None:
        engaged = assignments.visitor_id.map(first.added_to_bag)
        exit_rate = c.srm_loss_rate_quick_exit
    else:
        engaged = assignments.visitor_id.map(first.viewed_product)
        exit_rate = c.srm_loss_rate_bounced
    rates = pd.Series(c.srm_loss_rate, index=assignments.index, dtype=float)
    if exit_rate is not None:
        rates.loc[~engaged] = exit_rate
    if c.srm_loss_rate_engaged is not None:
        rates.loc[engaged] = c.srm_loss_rate_engaged
    return affected & (rng.random(len(assignments)) < rates)


def _inject(c, start, a, s, o, loss_rng, dup_rng, bot_rng):
    """Corrupt only the experiment logs, retaining the pre-injection buyer count."""
    if c.bot_visitors:
        bots, visits = _bots(c, start, bot_rng)
        a = pd.concat([a, bots], ignore_index=True)
        s = pd.concat([s, visits], ignore_index=True)
    lost = _assignment_loss(c, start, a, s, loss_rng)
    lost_buyers = a.loc[lost, "visitor_id"].isin(o.visitor_id)
    added_ids = s.loc[s.added_to_bag, "visitor_id"]
    treatment_groups = {}
    for name, selected in (("lost", lost), ("kept", ~lost)):
        ids = a.loc[selected & (a.variant == "treatment"), "visitor_id"]
        treatment_groups[name] = {
            "visitors": len(ids),
            "added_to_bag_rate": float(ids.isin(added_ids).mean()) if len(ids) else None,
            "purchase_rate": float(ids.isin(o.visitor_id).mean()) if len(ids) else None,
        }
    duplicates = o.loc[dup_rng.random(len(o)) < c.duplicate_rate].copy()
    duplicates["order_ts"] += pd.to_timedelta(dup_rng.integers(3, 121, len(duplicates)), unit="s")
    missing = np.zeros(len(s), dtype=bool)
    if c.outage_start_day is not None:
        day = (s.session_start_ts - start).dt.days
        missing = day.between(c.outage_start_day, c.outage_start_day + c.outage_days - 1)
    defects = {"lost_assignments": int(lost.sum()), "lost_buyers": int(lost_buyers.sum()),
               "treatment_groups": treatment_groups,
               "lost_conversion": float(lost_buyers.mean()) if lost.any() else None,
               "duplicate_orders": len(duplicates), "bot_visitors": c.bot_visitors,
               "missing_sessions": int(missing.sum())}
    orders = pd.concat([o, duplicates], ignore_index=True)
    return a.loc[~lost].reset_index(drop=True), s.loc[~missing].reset_index(drop=True), orders, defects


def simulate(config=None):
    """Return six tables and private truth. Independent streams isolate each defect."""
    c = config or SimConfig()
    _validate(c)
    start = pd.Timestamp(c.experiment_start).normalize()
    streams = np.random.SeedSequence(c.seed).spawn(5)
    pre_rng, exp_rng, loss_rng, dup_rng, bot_rng = map(np.random.default_rng, streams)
    pre = _cohort(c, start - pd.Timedelta(days=c.pre_days), c.pre_days, True, pre_rng)
    a, s, o, stats = _cohort(c, start, c.experiment_days, False, exp_rng)
    a, s, o, defects = _inject(c, start, a, s, o, loss_rng, dup_rng, bot_rng)
    truth = {"config": asdict(c), "pre": pre[3], "experiment": stats, "injected": defects,
             "true_effect": {"step_lifts": c.step_lifts, "visitor_effects": stats["visitor_effects"],
                             "order_value_lift": c.order_value_lift,
                             "refund_rate_lift": c.refund_rate_lift,
                             "device_multipliers": c.device_multipliers,
                             "novelty_half_life_days": c.novelty_half_life_days}}
    return Simulation(pre_assignments=pre[0], pre_sessions=pre[1], pre_orders=pre[2],
                      assignments=a, sessions=s, orders=o, truth=truth)


def write_csvs(outdir, config=None):
    """Convenience wrapper for generating and exporting one run."""
    result = simulate(config)
    result.write_csvs(outdir)
    return result


def main(argv=None):
    """Export the chosen product-page scenario, keeping truth outside the CSVs."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Simulate the product-page experiment.")
    parser.add_argument("--days", type=int, default=28, help="Experiment duration in days (default: 28)")
    parser.add_argument("--clean", action="store_true", help="Disable all logging defects")
    parser.add_argument("--outdir", type=Path, default=root / "data", help="CSV folder (default: data)")
    args = parser.parse_args(argv)
    if args.days < 1:
        parser.error("--days must be a positive integer")
    config = product_page_scenario(experiment_days=args.days, clean=args.clean)
    run = write_csvs(args.outdir, config)
    run.write_truth(root / "private" / "truth.json")


if __name__ == "__main__":
    main()
