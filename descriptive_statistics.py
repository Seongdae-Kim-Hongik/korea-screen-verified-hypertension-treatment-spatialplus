#!/usr/bin/env python3
"""Descriptive spatial and distributional statistics (Moran's I, Kendall's W, P90/P10,
concentration indices, Theil-T, beta-convergence, excess counts).
Usage: python3 descriptive_statistics.py panel.csv graph out_dir
panel.csv: region_id, year, sido, y_resp, E_offset, metric (y_resp/E_offset), population,
general_recipient_rate, university_graduate_share
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

def load_W(path):
    with open(path) as f:
        n = int(f.readline().strip()); W = np.zeros((n, n))
        for line in f:
            parts = list(map(int, line.split()))
            for nb in parts[2:]: W[parts[0]-1, nb-1] = 1.0
    rs = W.sum(axis=1, keepdims=True); rs[rs == 0] = 1.0
    return W / rs

def morans_i(vals, W=None, n_perm=999, seed=42):
    vals = np.asarray(vals, dtype=float)
    mask = np.isfinite(vals)
    if mask.sum() < 30:
        return np.nan, np.nan, np.nan, np.nan
    x = vals[mask]
    Wm = W[np.ix_(mask, mask)]
    rs = Wm.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    Wm = Wm / rs
    z = x - x.mean()
    denom = np.sum(z * z)
    if denom <= 1e-12:
        return 0.0, 1.0, 0.0, 0.0
    n = len(x)
    S0 = Wm.sum()
    I_obs = (n / S0) * (z @ Wm @ z) / denom
    rng = np.random.default_rng(seed)
    I_null = np.empty(n_perm)
    for b in range(n_perm):
        zp = rng.permutation(z)
        I_null[b] = (n / S0) * (zp @ Wm @ zp) / denom
    p_val = (np.sum(np.abs(I_null) >= abs(I_obs)) + 1.0) / (n_perm + 1.0)
    return float(I_obs), float(p_val), float(np.percentile(I_null, 2.5)), float(np.percentile(I_null, 97.5))

def kendall_w_null(mat, n_perm=1000, seed=42):
    """mat: (n_districts, n_years) matrix of metric (e.g., SIR or SR). Returns W_obs, null_mean, z_score, p_val."""
    valid_rows = np.all(np.isfinite(mat), axis=1)
    M = mat[valid_rows]
    n, k = M.shape
    if n < 20 or k < 3:
        return np.nan, np.nan, np.nan, np.nan
    def calc_W(X):
        R = np.column_stack([stats.rankdata(X[:, j]) for j in range(X.shape[1])])
        R_bar = R.sum(axis=1)
        S = np.sum((R_bar - R_bar.mean()) ** 2)
        return 12.0 * S / (k**2 * (n**3 - n))
    W_obs = calc_W(M)
    rng = np.random.default_rng(seed)
    W_null = np.empty(n_perm)
    for b in range(n_perm):
        Mp = np.column_stack([rng.permutation(M[:, j]) for j in range(k)])
        W_null[b] = calc_W(Mp)
    z = (W_obs - W_null.mean()) / (W_null.std() + 1e-12)
    p = (np.sum(W_null >= W_obs) + 1.0) / (n_perm + 1.0)
    return float(W_obs), float(W_null.mean()), float(z), float(p)

def calc_sii_rii_ci(y, rank_var, weights=None):
    """Compute Slope Index of Inequality (SII), Relative Index of Inequality (RII), and Concentration Index (C).
    rank_var: higher = more advantaged (e.g. university_graduate_share) or higher = more deprived (general_recipient_rate).
    """
    y = np.asarray(y, dtype=float)
    r = np.asarray(rank_var, dtype=float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    m = np.isfinite(y) & np.isfinite(r) & np.isfinite(w) & (w > 0)
    if m.sum() < 30:
        return np.nan, np.nan, np.nan
    y, r, w = y[m], r[m], w[m]
    order = np.argsort(r)
    y, r, w = y[order], r[order], w[order]
    w_norm = w / w.sum()
    cum_w = np.cumsum(w_norm)
    ridit = cum_w - 0.5 * w_norm  # fractional socioeconomic rank in (0, 1)
    # Weighted OLS: y = a + b * ridit -> SII = b, RII = (a + b) / a (or exp(b) on log scale)
    W_diag = w_norm
    X = np.column_stack([np.ones_like(ridit), ridit])
    XtWX = (X.T * W_diag) @ X
    XtWy = (X.T * W_diag) @ y
    beta = np.linalg.lstsq(XtWX, XtWy, rcond=None)[0]
    a, b = beta[0], beta[1]
    sii = float(b)
    mu = float(np.sum(w_norm * y))
    rii = float((a + b) / a) if abs(a) > 1e-6 and (a > 0) and (a + b > 0) else np.nan
    # Concentration index C = (2 / mu) * cov_w(y, ridit)
    cov_yr = np.sum(w_norm * (y - mu) * (ridit - 0.5))
    ci = float(2.0 * cov_yr / mu) if abs(mu) > 1e-8 else np.nan
    return sii, rii, ci

def theil_decomp(y, groups, weights=None):
    """Theil-T inequality decomposition into Total, Between-Province, Within-Province, and Between-Share (%)."""
    y = np.asarray(y, dtype=float)
    g = np.asarray(groups)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    m = np.isfinite(y) & (y > 0) & np.isfinite(w) & (w > 0)
    y, g, w = y[m], g[m], w[m]
    w = w / w.sum()
    mu = np.sum(w * y)
    T_tot = float(np.sum(w * (y / mu) * np.log(y / mu)))
    T_btw = 0.0
    T_wth = 0.0
    for grp in np.unique(g):
        gm = (g == grp)
        wg = w[gm].sum()
        if wg <= 0: continue
        yg = y[gm]
        w_in = w[gm] / wg
        mug = np.sum(w_in * yg)
        share_g = wg * (mug / mu)
        T_btw += share_g * np.log(mug / mu)
        T_wth += share_g * np.sum(w_in * (yg / mug) * np.log(yg / mug))
    btw_pct = 100.0 * T_btw / T_tot if T_tot > 1e-12 else np.nan
    return float(T_tot), float(T_btw), float(T_wth), float(btw_pct)

def main(panel, graph, out):
    df = pd.read_csv(panel); W = load_W(graph); out_dir = Path(out); out_dir.mkdir(parents=True, exist_ok=True)
    mode = "COUNT"
    yrs = sorted(df["year"].unique())
    yearly_metrics = []
    for y in yrs:
        g = df[df["year"] == y].set_index("region_id").reindex(range(1, 230))
        m_vals = g["metric"].values
        I_val, I_p, I_lo, I_hi = morans_i(m_vals, W, n_perm=499, seed=100 + int(y))
        valid_m = m_vals[np.isfinite(m_vals) & (m_vals > 0)]
        p90 = np.percentile(valid_m, 90) if len(valid_m) > 10 else np.nan
        p10 = np.percentile(valid_m, 10) if len(valid_m) > 10 else np.nan
        p90_p10 = p90 / p10 if (pd.notna(p10) and p10 > 0) else np.nan
        
        sii_dep, rii_dep, ci_dep = calc_sii_rii_ci(g["metric"].values, g["general_recipient_rate"].values, g["population"].values)
        sii_edu, rii_edu, ci_edu = calc_sii_rii_ci(g["metric"].values, g["university_graduate_share"].values, g["population"].values)
        nat_lvl = float(df[df["year"] == y]["y_resp"].sum()) if mode == "COUNT" else float(df[df["year"] == y]["metric"].mean())
        yearly_metrics.append({
            "year": int(y), "nat_level": nat_lvl,
            "moran_I": I_val, "moran_p": I_p, "moran_null_lo": I_lo, "moran_null_hi": I_hi,
            "p90_p10": p90_p10, "sii_deprivation": sii_dep, "rii_deprivation": rii_dep, "ci_deprivation": ci_dep,
            "sii_education": sii_edu, "rii_education": rii_edu, "ci_education": ci_edu,
        })
    yr_df = pd.DataFrame(yearly_metrics)
    yr_df.to_csv(out_dir / "yearly_metrics.csv", index=False)
    
    # Moran's I temporal trend
    tau_m, p_m = stats.kendalltau(yr_df["year"], yr_df["moran_I"]) if len(yr_df) >= 4 else (np.nan, np.nan)
    
    # Kendall's W persistence vs 1,000-rep null
    piv = df.pivot(index="region_id", columns="year", values="metric")
    W_obs, W_null, W_z, W_p = kendall_w_null(piv.values, n_perm=1000, seed=42)
    
    # Pooled district-level Theil-T decomposition (Between vs Within Province) & Beta-Convergence
    dist_pool = df.groupby(["region_id", "sido"]).agg(
        mean_metric=("metric", "mean"),
        total_y=("y_resp", "sum"),
        total_E=("E_offset", "sum"),
        mean_pop=("population", "mean"),
        mean_dep=("general_recipient_rate", "mean"),
        mean_edu=("university_graduate_share", "mean"),
    ).reset_index()
    T_tot, T_btw, T_wth, T_btw_pct = theil_decomp(dist_pool["mean_metric"].values, dist_pool["sido"].values, dist_pool["mean_pop"].values)
    
    # Beta-convergence: regress log(late/early) on log(early)
    half = max(1, len(yrs) // 2)
    early_y, late_y = yrs[:half], yrs[half:]
    d_early = df[df["year"].isin(early_y)].groupby("region_id")["metric"].mean()
    d_late  = df[df["year"].isin(late_y)].groupby("region_id")["metric"].mean()
    conv_df = pd.concat([d_early.rename("e"), d_late.rename("l")], axis=1).dropna()
    conv_df = conv_df[(conv_df["e"] > 0) & (conv_df["l"] > 0)]
    if len(conv_df) > 30:
        sl_b, _, r_b, p_b, _ = stats.linregress(np.log(conv_df["e"]), np.log(conv_df["l"] / conv_df["e"]))
    else:
        sl_b, p_b = np.nan, np.nan
    
    if mode == "COUNT":
        dist_pool["pooled_sir"] = dist_pool["total_y"] / np.maximum(dist_pool["total_E"], 1e-6)
        p10_bench = np.percentile(dist_pool["pooled_sir"], 10)
        dist_pool["excess_p10"] = np.maximum(0.0, dist_pool["total_y"] - dist_pool["total_E"] * p10_bench)
        dist_pool["excess_nat"] = np.maximum(0.0, dist_pool["total_y"] - dist_pool["total_E"])
        total_events = float(dist_pool["total_y"].sum())
        excess_p10_total = float(dist_pool["excess_p10"].sum())
        excess_nat_total = float(dist_pool["excess_nat"].sum())
        excess_p10_pct = 100.0 * excess_p10_total / max(total_events, 1.0)
        excess_nat_pct = 100.0 * excess_nat_total / max(total_events, 1.0)
        # Kitagawa two-factor decomposition (first vs last year): population size and crude rate
        y0, y1 = yrs[0], yrs[-1]
        g0, g1 = df[df["year"] == y0], df[df["year"] == y1]
        c0, c1 = float(g0["y_resp"].sum()), float(g1["y_resp"].sum())
        pop0, pop1 = float(g0["population"].sum()), float(g1["population"].sum())
        cr0, cr1 = c0 / max(pop0, 1.0), c1 / max(pop1, 1.0)
        delta_total_pct = 100.0 * (c1 - c0) / max(c0, 1.0)
        pop_comp_pct = 100.0 * ((pop1 - pop0) * (cr0 + cr1) / 2.0) / max(c0, 1.0)
        rate_comp_pct = 100.0 * ((cr1 - cr0) * (pop0 + pop1) / 2.0) / max(c0, 1.0)
    else:
        p10_bench = np.percentile(dist_pool["mean_metric"], 10)
        dist_pool["excess_p10"] = np.maximum(0.0, (dist_pool["mean_metric"] - p10_bench) * dist_pool["mean_pop"] / 100.0)
        dist_pool["excess_nat"] = np.maximum(0.0, (dist_pool["mean_metric"] - dist_pool["mean_metric"].median()) * dist_pool["mean_pop"] / 100.0)
        total_events = float((dist_pool["mean_metric"] * dist_pool["mean_pop"] / 100.0).sum())
        excess_p10_total = float(dist_pool["excess_p10"].sum())
        excess_nat_total = float(dist_pool["excess_nat"].sum())
        excess_p10_pct = 100.0 * excess_p10_total / max(total_events, 1.0)
        excess_nat_pct = 100.0 * excess_nat_total / max(total_events, 1.0)
        c0 = float(yr_df["nat_level"].iloc[0]); c1 = float(yr_df["nat_level"].iloc[-1])
        delta_total_pct = 100.0 * (c1 - c0) / max(c0, 1e-6)
        pop_comp_pct, rate_comp_pct = 0.0, delta_total_pct
    
    keys = dict(moran_mean=float(yr_df["moran_I"].mean()), moran_trend_tau=float(tau_m), moran_trend_p=float(p_m),
                kendall_W=W_obs, kendall_W_null=W_null, kendall_W_z=W_z, p90_p10_mean=float(yr_df["p90_p10"].mean()),
                ci_deprivation_mean=float(yr_df["ci_deprivation"].mean()), ci_education_mean=float(yr_df["ci_education"].mean()),
                theil_between_pct=T_btw_pct, beta_conv_slope=float(sl_b), excess_nat_total=excess_nat_total,
                excess_nat_pct=excess_nat_pct, excess_p10_total=excess_p10_total, excess_p10_pct=excess_p10_pct,
                delta_total_pct=delta_total_pct, kitagawa_pop_pct=pop_comp_pct, kitagawa_rate_pct=rate_comp_pct)
    ex = np.sort(dist_pool["excess_nat"].values)[::-1]; cum = np.cumsum(ex)/ex.sum()*100
    share = np.arange(1, len(ex)+1)/len(ex)*100
    trapz = getattr(np, "trapezoid", None) or np.trapz
    keys.update(top10_pct=float(cum[22]), top20_pct=float(cum[45]),
                excess_gini=float(2*trapz(np.r_[0, cum]/100, np.r_[0, share]/100)-1))
    json.dump(keys, open(out_dir/"summary.json", "w"), indent=2)
    print(json.dumps(keys, indent=2))

if __name__ == "__main__":
    main(*sys.argv[1:4])
