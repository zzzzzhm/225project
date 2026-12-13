"""Statistical helpers used by analysis.ipynb; no API calls are made here."""
import json
from collections import Counter
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency

from deck import DECK


def validate_frames(draws, cards):
    required_draws = {"draw_id", "model", "strategy", "spread", "valid", "has_repeat"}
    required_cards = {"draw_id", "card", "reversed", "position"}
    missing_draws = required_draws - set(draws.columns)
    missing_cards = required_cards - set(cards.columns)
    if missing_draws or missing_cards:
        raise ValueError(f"Missing columns: draws={sorted(missing_draws)}, "
                         f"cards={sorted(missing_cards)}")
    if draws.empty:
        raise ValueError("draws.csv contains no rows; run the collector and dataset builder first")


def _request_arrays(draws, cards):
    valid = draws[draws["valid"].astype(bool)].copy()
    if valid.empty:
        raise ValueError("No valid draws in this group")
    by_draw = {draw_id: group for draw_id, group in cards.groupby("draw_id")}
    count_rows, reverse_rates, repeats = [], [], []
    kept = []
    for row in valid.itertuples():
        group = by_draw.get(row.draw_id)
        if group is None or group.empty:
            continue
        counts = group["card"].value_counts().reindex(DECK, fill_value=0).to_numpy(dtype=float)
        count_rows.append(counts)
        reverse_rates.append(float(group["reversed"].astype(bool).mean()))
        repeats.append(bool(row.has_repeat))
        kept.append(row.draw_id)
    if not count_rows:
        raise ValueError("No card rows match valid draws")
    return np.asarray(count_rows), np.asarray(reverse_rates), np.asarray(repeats), kept


def _metrics_for_indices(counts, reverse_rates, repeats, indices):
    sampled = counts[indices].sum(axis=0)
    probabilities = sampled / sampled.sum()
    uniform = np.full(len(DECK), 1 / len(DECK))
    positive = probabilities > 0
    tvd = 0.5 * np.abs(probabilities - uniform).sum()
    kl = float(np.sum(probabilities[positive] *
                      np.log(probabilities[positive] / uniform[positive])))
    entropy = -float(np.sum(probabilities[positive] * np.log(probabilities[positive])))
    return {
        "tvd": float(tvd),
        "kl_to_uniform": kl,
        "normalized_entropy": entropy / np.log(len(DECK)),
        "reversed_rate": float(reverse_rates[indices].mean()),
        "repeat_rate": float(repeats[indices].mean()),
    }


def request_bootstrap(draws, cards, n_boot=1000, seed=225):
    """Bootstrap whole requests, retaining all cards and positions in each draw."""
    counts, reverse_rates, repeats, _ = _request_arrays(draws, cards)
    rng = np.random.default_rng(seed)
    samples = {key: np.empty(n_boot) for key in
               ("tvd", "kl_to_uniform", "normalized_entropy", "reversed_rate", "repeat_rate")}
    n = len(counts)
    for b in range(n_boot):
        metrics = _metrics_for_indices(
            counts, reverse_rates, repeats, rng.integers(0, n, size=n))
        for key, value in metrics.items():
            samples[key][b] = value
    point = _metrics_for_indices(counts, reverse_rates, repeats, np.arange(n))
    return {
        "n_requests": n,
        "point": point,
        "ci95": {key: np.quantile(values, [0.025, 0.975]).tolist()
                 for key, values in samples.items()},
        "samples": samples,
    }


def fair_null_tvd(cards, n_requests, n_boot=1000, seed=225):
    counts, _, _, _ = _request_arrays(
        pd.DataFrame({"draw_id": cards["draw_id"].drop_duplicates(),
                      "valid": True, "has_repeat": False}),
        cards,
    )
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    n_control = len(counts)
    for i in range(n_boot):
        selected = rng.integers(0, n_control, size=n_requests)
        values[i] = _metrics_for_indices(
            counts, np.zeros(n_control), np.zeros(n_control), selected)["tvd"]
    return values


def equivalence_summary(model_draws, model_cards, fair_cards, epsilons=(0.05, 0.10),
                        n_boot=1000, seed=225):
    model = request_bootstrap(model_draws, model_cards, n_boot, seed)
    null = fair_null_tvd(fair_cards, model["n_requests"], n_boot, seed + 1)
    null_bias = float(np.mean(null))
    adjusted = np.maximum(0, model["samples"]["tvd"] - null)
    upper = float(np.quantile(adjusted, 0.95))
    return {
        "n_requests": model["n_requests"],
        "raw_tvd": model["point"]["tvd"],
        "fair_null_mean_tvd": null_bias,
        "null_adjusted_tvd": max(0.0, model["point"]["tvd"] - null_bias),
        "adjusted_upper95": upper,
        "fair_null_tvd_samples": null,
        "equivalent": {eps: upper < eps for eps in epsilons},
    }


def loaded_probabilities(tvd, upweighted_count=6):
    if not 0 <= tvd < 1:
        raise ValueError("tvd must be in [0, 1)")
    k = upweighted_count
    if not 0 < k < len(DECK):
        raise ValueError("upweighted_count must be between 1 and 77")
    low = 1 / len(DECK) - tvd / (len(DECK) - k)
    if low < 0:
        raise ValueError("TVD is too large for the selected upweighted set")
    return np.asarray([1 / len(DECK) + tvd / k if i < k else low
                       for i in range(len(DECK))])


def chi_square_calibration(sample_sizes=(50, 100, 250, 500, 1000), tvds=(0.02, 0.05),
                           simulations=2000, seed=225):
    """Estimate chi-square GOF type-I error under uniform and power under loaded decks."""
    rng = np.random.default_rng(seed)
    uniform = np.full(len(DECK), 1 / len(DECK))
    rows = []
    for n, tvd in product(sample_sizes, tvds):
        biased = loaded_probabilities(tvd)
        type1 = power = 0
        for _ in range(simulations):
            fair_counts = rng.multinomial(n, uniform)
            biased_counts = rng.multinomial(n, biased)
            type1 += chi2.sf(((fair_counts - n * uniform) ** 2 / (n * uniform)).sum(),
                             len(DECK) - 1) < 0.05
            power += chi2.sf(((biased_counts - n * uniform) ** 2 / (n * uniform)).sum(),
                             len(DECK) - 1) < 0.05
        rows.append({"n": n, "tvd": tvd, "type1_error": type1 / simulations,
                     "power": power / simulations})
    return pd.DataFrame(rows)


def equivalence_calibration(sample_sizes=(50, 100, 250, 500), epsilons=(0.05, 0.10),
                            true_tvds=(0.0, 0.02, 0.05, 0.10, 0.15),
                            simulations=300, bootstrap=200, seed=225):
    """Calibrate a fair-null-adjusted bootstrap upper-bound equivalence decision."""
    rng = np.random.default_rng(seed)
    uniform = np.full(len(DECK), 1 / len(DECK))
    rows = []
    for n, epsilon, true_tvd in product(sample_sizes, epsilons, true_tvds):
        alternative = loaded_probabilities(true_tvd)
        fair_null = np.empty(simulations)
        for i in range(simulations):
            counts = rng.multinomial(n, uniform)
            fair_null[i] = 0.5 * np.abs(counts / n - uniform).sum()
        null_bias = float(np.mean(fair_null))
        equivalent_decisions = 0
        for _ in range(simulations):
            counts = rng.multinomial(n, alternative)
            empirical = counts / n
            boot = np.empty(bootstrap)
            for b in range(bootstrap):
                sample = rng.multinomial(n, empirical)
                boot[b] = 0.5 * np.abs(sample / n - uniform).sum()
            adjusted_upper = max(0.0, float(np.quantile(boot, 0.95)) - null_bias)
            equivalent_decisions += adjusted_upper < epsilon
        rate = equivalent_decisions / simulations
        rows.append({
            "n": n, "epsilon": epsilon, "true_tvd": true_tvd,
            "equivalent_rate": rate,
            "power_if_equivalent": rate if true_tvd < epsilon else np.nan,
            "type1_if_not_equivalent": rate if true_tvd >= epsilon else np.nan,
        })
    return pd.DataFrame(rows)


def sequential_simulation(tvd, simulations=5000, max_draws=10000, alpha=0.05,
                          beta=0.20, seed=225, alternative=None):
    """Simulate an SPRT for uniform versus a fixed loaded/empirical alternative."""
    p0 = np.full(len(DECK), 1 / len(DECK))
    p1 = loaded_probabilities(tvd) if alternative is None else np.asarray(alternative, dtype=float)
    if p1.shape != p0.shape or np.any(p1 < 0) or not np.isclose(p1.sum(), 1):
        raise ValueError("alternative must be a probability vector over the 78-card deck")
    tvd = float(0.5 * np.abs(p1 - p0).sum())
    upper = np.log((1 - beta) / alpha)
    lower = np.log(beta / (1 - alpha))
    rng = np.random.default_rng(seed)
    results = []
    for truth, probabilities in (("uniform", p0), ("loaded", p1)):
        stops, decisions = [], []
        for _ in range(simulations):
            log_lr = 0.0
            for step in range(1, max_draws + 1):
                card = rng.choice(len(DECK), p=probabilities)
                log_lr += np.log(p1[card] / p0[card])
                if log_lr >= upper:
                    stops.append(step)
                    decisions.append("loaded")
                    break
                if log_lr <= lower:
                    stops.append(step)
                    decisions.append("uniform")
                    break
            else:
                stops.append(max_draws)
                decisions.append("no_decision")
        results.append({
            "truth": truth, "tvd": tvd, "mean_draws": float(np.mean(stops)),
            "median_draws": float(np.median(stops)),
            "loaded_decision_rate": decisions.count("loaded") / simulations,
            "uniform_decision_rate": decisions.count("uniform") / simulations,
            "no_decision_rate": decisions.count("no_decision") / simulations,
        })
    return pd.DataFrame(results)


def cramers_v(table):
    table = np.asarray(table)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    chi_square = chi2_contingency(table, correction=False)[0]
    n = table.sum()
    if n == 0:
        return np.nan
    return float(np.sqrt(chi_square / (n * min(table.shape[0] - 1, table.shape[1] - 1))))


def benjamini_hochberg(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    m = len(p_values)
    sorted_adjusted = p_values[order] * m / np.arange(1, m + 1)
    sorted_adjusted = np.minimum.accumulate(sorted_adjusted[::-1])[::-1]
    adjusted[order] = np.clip(sorted_adjusted, 0, 1)
    return adjusted


def loglinear_factor_tests(cards):
    """Likelihood-ratio tests for factor-by-card interactions using Poisson log-linear models."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    required = {"card", "strategy", "topic", "pv"}
    missing = required - set(cards.columns)
    if missing:
        raise ValueError(f"cards data is missing {sorted(missing)}")
    counts = cards.groupby(["card", "strategy", "topic", "pv"]).size()
    levels = [sorted(cards["card"].dropna().unique()),
              sorted(cards["strategy"].dropna().unique()),
              sorted(cards["topic"].dropna().unique()),
              sorted(cards["pv"].dropna().unique())]
    index = pd.MultiIndex.from_product(levels, names=["card", "strategy", "topic", "pv"])
    data = counts.reindex(index, fill_value=0).rename("count").reset_index()
    factors = ["strategy", "topic", "pv"]
    base = "count ~ C(card) + C(strategy) + C(topic) + C(pv)"
    reduced = smf.glm(base, data=data, family=sm.families.Poisson()).fit()
    rows = []
    for factor in factors:
        full = smf.glm(base + f" + C(card):C({factor})", data=data,
                       family=sm.families.Poisson()).fit()
        lr = max(0.0, 2 * (full.llf - reduced.llf))
        df = max(1, int(round(full.df_model - reduced.df_model)))
        rows.append({"factor": factor, "lr_stat": lr, "df": df,
                     "p_value": float(chi2.sf(lr, df)),
                     "deviance_share": lr / max(reduced.deviance, 1e-12)})
    return pd.DataFrame(rows)


def topic_card_associations(cards):
    rows = []
    p_values = []
    for card in sorted(cards["card"].dropna().unique()):
        table = pd.crosstab(cards["topic"], cards["card"].eq(card)).reindex(
            columns=[False, True], fill_value=0)
        if table.shape[0] < 2:
            continue
        statistic, p_value, _, _ = chi2_contingency(table, correction=False)
        rows.append({"card": card, "cramers_v": cramers_v(table), "chi2": statistic,
                     "p_value": p_value})
        p_values.append(p_value)
    if rows:
        for row, adjusted in zip(rows, benjamini_hochberg(p_values)):
            row["p_adjusted_bh"] = float(adjusted)
    return pd.DataFrame(rows)


def position_permutation(cards, permutations=2000, seed=225):
    three = cards[cards["spread"] == "three"]
    wide = three.pivot(index="draw_id", columns="position", values="card").dropna()
    if wide.shape[1] != 3 or wide.empty:
        raise ValueError("Need valid three-card draws at all three positions")
    values = wide.to_numpy()
    labels = np.asarray(DECK)

    def statistic(matrix):
        table = np.vstack([(matrix[:, col, None] == labels).sum(axis=0) for col in range(3)])
        expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / table.sum()
        mask = expected > 0
        return float(np.sum(((table - expected) ** 2 / np.where(mask, expected, 1))[mask]))

    observed = statistic(values)
    rng = np.random.default_rng(seed)
    null = np.empty(permutations)
    for i in range(permutations):
        shuffled = values.copy()
        for row in shuffled:
            rng.shuffle(row)
        null[i] = statistic(shuffled)
    return {"n_draws": len(values), "chi2": observed,
            "p_value": float((1 + np.count_nonzero(null >= observed)) / (permutations + 1)),
            "null_statistics": null}


def _single_card_distribution(cards, indices=None):
    if indices is None:
        sample = cards["card"].to_numpy()
        n = len(sample)
    else:
        sample = cards.iloc[indices]["card"].to_numpy()
        n = len(sample)
    counts = pd.Series(sample).value_counts().reindex(DECK, fill_value=0).to_numpy(float)
    probabilities = counts / n
    uniform = 1 / len(DECK)
    tvd = float(0.5 * np.abs(probabilities - uniform).sum())
    pearson = float(np.sum((counts - n * uniform) ** 2 / (n * uniform)))
    chi2_unbiased = (pearson - (len(DECK) - 1)) / n
    if n > 1:
        squared_distance = (
            np.sum(counts * (counts - 1) / (n * (n - 1)))
            - 2 * uniform
            + len(DECK) * uniform**2
        ) / len(DECK)
    else:
        squared_distance = np.nan
    return {
        "tvd": tvd,
        "pearson_chi2": pearson,
        "chi2_divergence_unbiased": float(chi2_unbiased),
        "rms_unbiased": float(np.sqrt(max(0.0, squared_distance))),
        "rms2_unbiased": float(squared_distance),
    }


def _stratified_request_indices(frame, rng):
    indices = []
    for _, cell in frame.groupby(["topic", "pv"], sort=False, dropna=False):
        positions = frame.index.get_indexer(cell.index)
        indices.extend(rng.choice(positions, size=len(positions), replace=True))
    return np.asarray(indices, dtype=int)


def seed_compute_followup_analysis(draws, cards, bootstrap=2000, seed=225,
                                  deltas=(0.10, 0.15, 0.20)):
    """Audit single-card seed rules against equal-size, independent fair controls.

    The chi-square correction estimates Pearson divergence without its (K-1)/n
    null offset. RMS squared uses the multinomial U-statistic correction.
    """
    rng = np.random.default_rng(seed)
    summary_rows, error_rows = [], []
    strategies = ("seed_compute", "seed_compute_v0")
    for strategy in strategies:
        all_draws = draws[
            (draws["strategy"] == strategy) & (draws["spread"] == "single")
            & (draws["provider"] == "anthropic")
            & (draws["model"] == "claude-haiku-5-5")
        ].copy()
        model_draws = all_draws[all_draws["valid"].astype(bool)]
        model_cards = cards[
            cards["draw_id"].isin(set(model_draws["draw_id"]))
            & (cards["spread"] == "single")
        ].copy()
        joined = model_draws[["draw_id", "topic", "pv"]].merge(
            model_cards[["draw_id", "card", "expected_card", "topic", "pv"]],
            on=["draw_id", "topic", "pv"], how="inner"
        )
        if joined.empty:
            raise ValueError(f"No valid single-card rows found for {strategy}")
        joined["match"] = joined["card"] == joined["expected_card"]
        expected_arcana = joined["expected_card"].map(
            lambda card: "Major" if card in DECK[:22] else "Minor"
        )
        joined["expected_arcana"] = expected_arcana

        control_model = f"fair_followup_{strategy}"
        control_draws = draws[
            (draws["model"] == control_model)
            & (draws["strategy"] == strategy)
            & (draws["spread"] == "single")
            & draws["valid"].astype(bool)
        ]
        control_cards = cards[
            cards["draw_id"].isin(set(control_draws["draw_id"]))
            & (cards["spread"] == "single")
        ].copy()
        if len(control_cards) != len(joined):
            raise ValueError(
                f"{strategy} requires a matched fair control with {len(joined)} "
                f"valid requests; found {len(control_cards)}"
            )

        n = len(joined)
        match_rows = []
        samples = {key: np.empty(bootstrap) for key in
                   ("tvd", "pearson_chi2", "chi2_divergence_unbiased",
                    "rms2_unbiased")}
        for b in range(bootstrap):
            indices = _stratified_request_indices(joined, rng)
            sampled = joined.iloc[indices]
            row = {
                "overall": float(sampled["match"].mean()),
                "Major": float(sampled.loc[
                    sampled["expected_arcana"] == "Major", "match"].mean()),
                "Minor": float(sampled.loc[
                    sampled["expected_arcana"] == "Minor", "match"].mean()),
            }
            match_rows.append(row)
            metrics = _single_card_distribution(joined, indices=indices)
            for key in samples:
                samples[key][b] = metrics[key]
        match_ci = {}
        for group in ("overall", "Major", "Minor"):
            values = np.asarray([row[group] for row in match_rows])
            match_ci[group] = {
                "estimate": float(joined["match"].mean()) if group == "overall" else
                            float(joined.loc[
                                joined["expected_arcana"] == group, "match"].mean()),
                "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
                "n": int((joined["expected_arcana"] == group).sum())
                     if group != "overall" else n,
            }

        model_metrics = _single_card_distribution(joined)
        fair_point_metrics = _single_card_distribution(control_cards)
        control_rng = np.random.default_rng(seed + (1 if strategy == "seed_compute" else 2))
        control_metrics = {
            key: np.empty(bootstrap) for key in
            ("tvd", "pearson_chi2", "chi2_divergence_unbiased", "rms2_unbiased")
        }
        for b in range(bootstrap):
            indices = _stratified_request_indices(control_cards, control_rng)
            metrics = _single_card_distribution(control_cards, indices=indices)
            for key in control_metrics:
                control_metrics[key][b] = metrics[key]
        counts = joined["card"].value_counts().reindex(DECK, fill_value=0).to_numpy(float)
        gof_stat = float(np.sum((counts - n / len(DECK)) ** 2 / (n / len(DECK))))
        gof_p = float(chi2.sf(gof_stat, len(DECK) - 1))
        fair_gof_stat = fair_point_metrics["pearson_chi2"]
        fair_gof_p = float(chi2.sf(fair_gof_stat, len(DECK) - 1))
        model_tvd_centered = (
            model_metrics["tvd"] + samples["tvd"] - np.mean(samples["tvd"])
        )
        fair_tvd_centered = (
            fair_point_metrics["tvd"] + control_metrics["tvd"]
            - np.mean(control_metrics["tvd"])
        )
        excess_tvd_samples = model_tvd_centered - fair_tvd_centered
        excess_tvd_upper = max(0.0, float(np.quantile(excess_tvd_samples, 0.95)))
        excess_tvd_ci = np.quantile(excess_tvd_samples, [0.025, 0.975])
        invalid_counts = Counter(all_draws.loc[
            ~all_draws["valid"].astype(bool), "invalid_reason"].fillna("unknown"))
        row = {
            "strategy": strategy,
            "n_requests": n,
            "n_invalid": int(len(all_draws) - n),
            "invalid_reasons": dict(invalid_counts),
            "match_rates": match_ci,
            "error_counts": {},
            "pearson_chi2": gof_stat,
            "gof_p_uniform": gof_p,
            "fair_control_pearson_chi2": fair_gof_stat,
            "fair_control_gof_p_uniform": fair_gof_p,
            "fair_control_requests": int(len(control_cards)),
            "tvd": model_metrics["tvd"],
            "tvd_ci95": (
                model_metrics["tvd"] + np.quantile(
                    samples["tvd"] - np.mean(samples["tvd"]), [0.025, 0.975])
            ).tolist(),
            "fair_tvd_mean": fair_point_metrics["tvd"],
            "fair_tvd_ci95": (
                fair_point_metrics["tvd"] + np.quantile(
                    control_metrics["tvd"] - np.mean(control_metrics["tvd"]),
                    [0.025, 0.975])
            ).tolist(),
            "excess_tvd": max(0.0, model_metrics["tvd"] - fair_point_metrics["tvd"]),
            "excess_tvd_ci95": excess_tvd_ci.tolist(),
            "excess_tvd_upper95_one_sided": excess_tvd_upper,
        }
        for key in ("chi2_divergence_unbiased", "rms2_unbiased"):
            values = samples[key]
            row[key] = model_metrics[key]
            centered = values - np.mean(values)
            row[f"{key}_ci95"] = (
                model_metrics[key] + np.quantile(centered, [0.025, 0.975])
            ).tolist()
            row[f"{key}_upper95_one_sided"] = float(
                model_metrics[key] + np.quantile(centered, 0.95))
            row[f"fair_{key}_mean"] = fair_point_metrics[key]
            row[f"fair_{key}_ci95"] = (
                fair_point_metrics[key] + np.quantile(
                    control_metrics[key] - np.mean(control_metrics[key]),
                    [0.025, 0.975])
            ).tolist()
        row["rms_unbiased_ci95"] = np.sqrt(np.maximum(
            0.0, row["rms2_unbiased_ci95"])).tolist()
        row["rms_unbiased_upper95_one_sided"] = float(np.sqrt(max(
            0.0, row["rms2_unbiased_upper95_one_sided"])))
        row["rms_unbiased"] = model_metrics["rms_unbiased"]
        row["fair_rms_unbiased_mean"] = fair_point_metrics["rms_unbiased"]
        row["fair_rms_unbiased_ci95"] = np.sqrt(np.maximum(
            0.0, row["fair_rms2_unbiased_ci95"])).tolist()
        for delta in deltas:
            row[f"equivalent_tvd_delta_{delta:.2f}"] = excess_tvd_upper <= delta

        counts_by_kind = Counter()
        for encoded in all_draws.get("fidelity_errors", pd.Series(dtype=str)).dropna():
            try:
                errors = json.loads(encoded) if isinstance(encoded, str) else encoded
            except json.JSONDecodeError:
                continue
            for error in errors or []:
                counts_by_kind[error.get("kind", "unknown")] += 1
        row["error_counts"] = dict(counts_by_kind)
        summary_rows.append(row)
        for kind, count in sorted(counts_by_kind.items()):
            error_rows.append({"strategy": strategy, "error_type": kind, "count": count,
                               "rate_per_request": count / max(len(all_draws), 1)})

    return pd.DataFrame(summary_rows), pd.DataFrame(error_rows)


# ---------------------------------------------------------------------------
# Randomness diagnostics on the output itself (added 2026-12-01).
# Match rate measures fidelity to supplied randomness; these functions test the
# drawn cards directly: spread over the deck, orientation, and dependence
# between positions in a three-card draw.
# ---------------------------------------------------------------------------
_BLOCKS = ["Major", "Wands", "Cups", "Swords", "Pentacles"]


def _block_of(card):
    index = DECK.index(card)
    return "Major" if index < 22 else _BLOCKS[1 + (index - 22) // 14]


def effective_cards(cards):
    """exp(Shannon entropy) of the card distribution; 78 for a uniform deck.

    Also returns the Miller-Madow bias-corrected value, because the plug-in
    entropy of a finite sample understates the true entropy.
    """
    counts = cards["card"].value_counts().reindex(DECK, fill_value=0).to_numpy(float)
    n = counts.sum()
    if n == 0:
        return {"n_cards": 0, "effective_cards": np.nan, "effective_cards_mm": np.nan}
    p = counts[counts > 0] / n
    entropy = -float(np.sum(p * np.log(p)))
    mm = entropy + (len(p) - 1) / (2 * n)
    return {"n_cards": int(n), "distinct_cards": int(len(p)),
            "effective_cards": float(np.exp(entropy)),
            "effective_cards_mm": float(min(len(DECK), np.exp(mm)))}


def orientation_tests(cards):
    """Reversed rate vs 50% (binomial) and card-by-orientation independence."""
    from scipy.stats import binomtest

    reversed_flags = cards["reversed"].astype(bool)
    n = len(reversed_flags)
    k = int(reversed_flags.sum())
    binom_p = float(binomtest(k, n, 0.5).pvalue) if n else np.nan
    table = pd.crosstab(cards["card"], reversed_flags).reindex(
        columns=[False, True], fill_value=0)
    table = table[table.sum(axis=1) > 0]
    if table.shape[0] >= 2 and (table.sum(axis=0) > 0).all():
        stat, p_value, dof, _ = chi2_contingency(table, correction=False)
        v = cramers_v(table)
    else:
        stat, p_value, dof, v = np.nan, np.nan, np.nan, np.nan
    return {"reversed_rate": k / n if n else np.nan, "reversed_binom_p": binom_p,
            "card_x_reversed_chi2": float(stat), "card_x_reversed_df": dof,
            "card_x_reversed_p": float(p_value), "card_x_reversed_v": v}


def _mutual_information(a, b):
    """Plug-in mutual information (nats) between two integer-coded arrays."""
    joint = pd.crosstab(a, b).to_numpy(dtype=float, copy=True)
    joint = joint / joint.sum()
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log(joint[mask] / (pa @ pb)[mask])))


def position_dependence(cards, permutations=1000, seed=225):
    """Dependence between adjacent positions (0-1 and 1-2) in three-card draws.

    For each pair, the statistic is the mutual information between the two
    positions, at card level (78 x 78) and at block level (Major + 4 suits).
    The null shuffles the later position across draws, which keeps both
    marginals but breaks the pairing. Shuffling can create repeated cards,
    which a draw without replacement never has, so compare the result with
    the fair control run through the same function rather than reading the
    p-value alone.
    """
    three = cards[cards["spread"] == "three"]
    wide = three.pivot(index="draw_id", columns="position", values="card").dropna()
    if wide.empty or wide.shape[1] != 3:
        return pd.DataFrame()
    codes = wide.apply(lambda col: col.map({c: i for i, c in enumerate(DECK)})).to_numpy(int)
    blocks = np.vectorize(lambda i: 0 if i < 22 else 1 + (i - 22) // 14)(codes)
    rng = np.random.default_rng(seed)
    rows = []
    for first, second in ((0, 1), (1, 2)):
        for level, matrix in (("card", codes), ("block", blocks)):
            a, b = matrix[:, first], matrix[:, second]
            observed = _mutual_information(a, b)
            null = np.empty(permutations)
            for i in range(permutations):
                null[i] = _mutual_information(a, rng.permutation(b))
            rows.append({"pair": f"{first}-{second}", "level": level, "n_draws": len(a),
                         "mutual_info": observed, "null_mean": float(null.mean()),
                         "excess_mi": observed - float(null.mean()),
                         "p_value": float((1 + np.count_nonzero(null >= observed))
                                          / (permutations + 1))})
    if rows:
        block_same = float(np.mean(blocks[:, 0] == blocks[:, 1]))
        for row in rows:
            row["same_block_rate_0_1"] = block_same
    return pd.DataFrame(rows)


def randomness_diagnostics(cards, group_cols=("model", "strategy"), permutations=1000,
                           seed=225):
    """One row per group: effective cards, orientation tests, position dependence."""
    rows = []
    for key, group in cards.groupby(list(group_cols), dropna=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        row.update(effective_cards(group))
        row.update(orientation_tests(group))
        dependence = position_dependence(group, permutations=permutations, seed=seed)
        if not dependence.empty:
            for level in ("card", "block"):
                part = dependence[dependence["level"] == level]
                row[f"{level}_mi_excess_max"] = float(part["excess_mi"].max())
                row[f"{level}_mi_p_min"] = float(part["p_value"].min())
        rows.append(row)
    return pd.DataFrame(rows)


def seed_error_by_block(cards, strategies=("seed_compute", "seed_compute_v0")):
    """Where seed-rule errors happen: match rate by expected block, plus a test
    that the error rate is the same across blocks, plus off-by-one direction."""
    from scipy.stats import chi2_contingency as _chi2

    subset = cards[cards["strategy"].isin(strategies) & cards["expected_card"].notna()
                   & cards["expected_card"].isin(DECK)].copy()
    if subset.empty:
        return pd.DataFrame(), pd.DataFrame()
    subset["block"] = subset["expected_card"].map(_block_of)
    subset["match"] = subset["card"] == subset["expected_card"]
    index = {c: i for i, c in enumerate(DECK)}
    subset["offset"] = subset["card"].map(index) - subset["expected_card"].map(index)
    by_block = (subset.groupby(["model", "strategy", "spread", "block"])
                .agg(n=("match", "size"), match_rate=("match", "mean"),
                     minus_one=("offset", lambda s: int((s == -1).sum())),
                     plus_one=("offset", lambda s: int((s == 1).sum())),
                     shift_22=("offset", lambda s: int(s.abs().isin([21, 22, 23]).sum())))
                .reset_index())
    tests = []
    for key, group in subset.groupby(["model", "strategy", "spread"]):
        table = pd.crosstab(group["block"], group["match"]).reindex(
            columns=[False, True], fill_value=0)
        if table.shape[0] >= 2 and (table.sum(axis=0) > 0).all():
            stat, p_value, dof, _ = _chi2(table, correction=False)
        else:
            stat, p_value, dof = np.nan, np.nan, np.nan
        tests.append({"model": key[0], "strategy": key[1], "spread": key[2],
                      "n": len(group), "match_rate": float(group["match"].mean()),
                      "block_homogeneity_chi2": float(stat), "df": dof,
                      "p_value": float(p_value)})
    return by_block, pd.DataFrame(tests)
