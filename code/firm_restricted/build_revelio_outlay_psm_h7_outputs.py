#!/usr/bin/env python3
"""Reporting files for exact-state outlay PSM with h=-8,...,7."""

from pathlib import Path
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("outputs/iija_revelio_state_psm_cem_final/outlay_psm_h7")


def smd(a, b):
    a = pd.to_numeric(a, errors="coerce").dropna().to_numpy()
    b = pd.to_numeric(b, errors="coerce").dropna().to_numpy()
    variance = (a.var(ddof=0) + b.var(ddof=0)) / 2
    return (a.mean() - b.mean()) / np.sqrt(variance) if variance > 0 else 0.0


def main():
    treated = pd.read_csv(OUT / "treated_pre_match_covariates.csv")
    controls = pd.read_csv(OUT / "control_pre_match_covariates.csv.gz")
    after = pd.read_csv(OUT / "psm_matched_balance.csv")
    before = pd.DataFrame([{
        "sample": "Before matching", "variable": variable,
        "treated_mean": treated[variable].mean(), "control_mean": controls[variable].mean(),
        "standardized_mean_difference": smd(treated[variable], controls[variable]),
        "abs_smd": abs(smd(treated[variable], controls[variable])),
        "treated_firms": treated.rcid.nunique(), "control_firms": controls.rcid.nunique(),
    } for variable in after.variable])
    after = after.rename(columns={"method": "sample", "matched_treated_firms": "treated_firms", "matched_control_firms": "control_firms"})
    after["sample"] = "After PSM"
    balance = pd.concat([before, after[before.columns]], ignore_index=True)
    balance.to_csv(OUT / "balance_before_after.csv", index=False)

    event = pd.read_csv(OUT / "psm_event_study_h7.csv")
    use = event.reference_period.eq(0)
    fig, ax = plt.subplots(figsize=(10.8, 5.3))
    ax.errorbar(event.loc[use, "event_time"], event.loc[use, "coefficient"],
                yerr=1.96 * event.loc[use, "std_error"], fmt="o-", capsize=3,
                color="#9E2F2F", linewidth=1.9, markersize=4.8)
    ax.scatter([-1], [0], marker="s", s=34, color="#333333", zorder=5, label="Reference: h=-1")
    ax.axhline(0, color="#555555", lw=0.9); ax.axvline(-0.5, color="#888888", lw=0.9, ls="--")
    ax.set_xticks(range(-8, 8)); ax.set_xlabel("Quarters relative to first positive DOT IIJA outlay")
    ax.set_ylabel("Effect on log(1 + New Postings)")
    ax.set_title("Outlay–PSM event study: eight post-treatment quarters", weight="bold")
    ax.grid(axis="y", color="#DDDDDD", lw=0.6); ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "event_study_h7.png", dpi=220, bbox_inches="tight"); fig.savefig(OUT / "event_study_h7.pdf", bbox_inches="tight"); plt.close(fig)

    labels = {"pre_mean_log_postings": "Mean pre-period postings", "pre_posting_slope": "Pre-period posting trend",
              "pre_zero_share": "Zero-posting share", "pre_early_mean": "Early pre-period mean",
              "pre_late_mean": "Late pre-period mean", "ln_employee_size": "Log employee size",
              **{f"pre_log_m{j}": f"Postings at t-{j}" for j in range(8, 0, -1)}}
    order = balance[balance["sample"].eq("Before matching")].sort_values("abs_smd").variable.tolist()
    fig, ax = plt.subplots(figsize=(8.3, 6.7))
    for sample, color, marker in [("Before matching", "#777777", "x"), ("After PSM", "#9E2F2F", "s")]:
        values = balance[balance["sample"].eq(sample)].set_index("variable").reindex(order)
        ax.scatter(values.abs_smd, np.arange(len(order)), label=sample, color=color, marker=marker, s=44)
    ax.axvline(0.10, color="#B7791F", ls="--", lw=1.2, label="0.10 threshold")
    ax.set_yticks(np.arange(len(order)), [labels.get(v, v) for v in order]); ax.set_xlabel("Absolute standardized mean difference")
    ax.set_title("Outlay–PSM h=7 covariate balance", weight="bold"); ax.grid(axis="x", color="#E1E1E1", lw=0.6); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "covariate_balance.png", dpi=220, bbox_inches="tight"); fig.savefig(OUT / "covariate_balance.pdf", bbox_inches="tight"); plt.close(fig)
    event[event.event_time.ge(0)].to_csv(OUT / "ppt_event_effects_h0_h7.csv", index=False)


if __name__ == "__main__":
    main()
