"""
At what number of people out do abandoned calls start to rise?

Demo for "Harborview Pet Health", a fictional company. The daily history is
generated below, so every number is made up.

Steps
-----
1. Build two years of fictional daily data: who was out (phone team vs everyone,
   planned vs unplanned), people pulled off phones to cover other work, calls,
   and the share of calls abandoned.
2. Compare two measures of "out": the whole department vs phone-eligible staff
   only (people out plus people pulled to cover).
3. Average the abandon rate for each number of phone staff out, with a 95%
   confidence interval.
4. Find the tipping point with a two-segment ("broken stick") regression: try
   every breakpoint and keep the one with the smallest error.
5. Check whether unplanned absences hurt more than planned ones.

Run:  python src/outage_impact.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "output"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(23)

# ------------------------------------------------------------------ 1. fictional history
days = pd.bdate_range("2025-01-01", "2026-10-30")
n = len(days)
planned_phone = rng.poisson(2.6, n)
unplanned_phone = rng.poisson(1.1, n)
pulled = rng.binomial(2, 0.25, n)                       # pulled off phones to cover other work
nonphone_out = rng.poisson(1.8, n)
phone_out = planned_phone + unplanned_phone + pulled
calls = np.round(420 * np.where(days.weekday == 0, 1.15, 1.0) * rng.normal(1, 0.06, n))
TRUE_KNEE = 6                                          # hidden in the fake data; the analysis has to find it
abandon = (0.035 + 0.0035 * phone_out
           + 0.012 * np.clip(phone_out - TRUE_KNEE, 0, None)
           + 0.004 * unplanned_phone                     # no time to plan around a sick call
           + rng.normal(0, 0.008, n)).clip(0.005)
df = pd.DataFrame({"date": days, "calls": calls.astype(int), "planned_phone_out": planned_phone,
                   "unplanned_phone_out": unplanned_phone, "pulled_to_cover": pulled,
                   "nonphone_out": nonphone_out, "abandon_rate": abandon.round(4)})
df.to_csv(DATA / "daily_outages_and_abandons.csv", index=False)

df["phone_out"] = df["planned_phone_out"] + df["unplanned_phone_out"] + df["pulled_to_cover"]
df["total_out"] = df["planned_phone_out"] + df["unplanned_phone_out"] + df["nonphone_out"]

# ------------------------------------------------------------------ 2. which measure matters
r_phone = df["phone_out"].corr(df["abandon_rate"])
r_total = df["total_out"].corr(df["abandon_rate"])
r_nonphone = df["nonphone_out"].corr(df["abandon_rate"])
print(f"Correlation with abandon rate: phone staff out {r_phone:.2f} | whole department out {r_total:.2f} | "
      f"non-phone staff out {r_nonphone:.2f}")

# ------------------------------------------------------------------ 3. abandon rate by people out
df["phone_out_band"] = df["phone_out"].clip(upper=10)
by_out = (df.groupby("phone_out_band")["abandon_rate"]
            .agg(days="size", mean="mean", sd="std").reset_index())
by_out["ci95"] = 1.96 * by_out["sd"] / np.sqrt(by_out["days"])
by_out = by_out[by_out["days"] >= 5]
print(by_out.round(4).to_string(index=False))

# ------------------------------------------------------------------ 4. broken-stick breakpoint
x, y = df["phone_out"].to_numpy(float), df["abandon_rate"].to_numpy()
best = None
for k in range(2, 10):
    X = np.column_stack([np.ones_like(x), x, np.clip(x - k, 0, None)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    sse = ((X @ coef - y) ** 2).sum()
    if best is None or sse < best[1]:
        best = (k, sse, coef)
knee, _, coef = best
X1 = np.column_stack([np.ones_like(x), x])
sse_line = ((X1 @ np.linalg.lstsq(X1, y, rcond=None)[0] - y) ** 2).sum()
r2_gain = 1 - best[1] / sse_line
below = df.loc[df["phone_out"] <= knee, "abandon_rate"].mean()
above = df.loc[df["phone_out"] > knee, "abandon_rate"].mean()
print(f"Tipping point: {knee} phone staff out. Each extra person adds {coef[1]:.2%} before it and "
      f"{coef[1] + coef[2]:.2%} after it. Average abandon rate {below:.1%} at or below vs {above:.1%} above. "
      f"Days above: {(df['phone_out'] > knee).mean():.0%}")

# ------------------------------------------------------------------ 5. planned vs unplanned
X = np.column_stack([np.ones(len(df)), df["planned_phone_out"], df["unplanned_phone_out"], df["pulled_to_cover"]])
c = np.linalg.lstsq(X, y, rcond=None)[0]
print(f"Abandon-rate change per person: planned {c[1]:.2%}, unplanned {c[2]:.2%}, pulled to cover {c[3]:.2%}")

# ------------------------------------------------------------------ outputs
findings = pd.DataFrame([
    ["Best measure of 'out'", f"Phone staff out incl. pulled to cover (r = {r_phone:.2f}) vs whole department (r = {r_total:.2f})"],
    ["Tipping point", f"More than {knee} phone staff out"],
    ["Slope before / after", f"+{coef[1]*100:.2f} / +{(coef[1] + coef[2])*100:.2f} percentage points per extra person"],
    ["Average abandon rate", f"{below:.1%} with {knee} or fewer out, {above:.1%} with more than {knee}"],
    ["Share of days above the tipping point", f"{(df['phone_out'] > knee).mean():.0%}"],
    ["Planned vs unplanned", f"+{c[1]*100:.2f} vs +{c[2]*100:.2f} percentage points per person"],
], columns=["Finding", "Result"])
with pd.ExcelWriter(OUT / "outage_impact.xlsx", engine="openpyxl") as xw:
    findings.to_excel(xw, sheet_name="Findings", index=False)
    by_out.round(4).to_excel(xw, sheet_name="Abandon by people out", index=False)
    df.drop(columns=["phone_out_band"]).to_excel(xw, sheet_name="Daily data", index=False)
    for ws in xw.book.worksheets:
        ws.freeze_panes = "A2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = max(12, min(70, max(len(str(cc.value or "")) for cc in col) + 2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 4))
colors = np.where(by_out["phone_out_band"] > knee, "#E08A3C", "#1F3A5F")
ax.bar(by_out["phone_out_band"], by_out["mean"] * 100, color=colors, width=0.7)
ax.errorbar(by_out["phone_out_band"], by_out["mean"] * 100, yerr=by_out["ci95"] * 100, fmt="none", ecolor="#5F6368", capsize=3, lw=1)
for r in by_out.itertuples():
    ax.text(r.phone_out_band, -0.9, f"{r.days}d", ha="center", fontsize=7, color="#787774")
ax.axvline(knee + 0.5, color="#C62828", ls="--", lw=1.2)
ax.text(knee + 0.6, ax.get_ylim()[1] * 0.92, f"Steeper above {knee} out", color="#C62828", fontsize=9)
ax.set_xticks(by_out["phone_out_band"])
ax.set_xticklabels([f"{int(v)}+" if v == 10 else str(int(v)) for v in by_out["phone_out_band"]])
ax.set_xlabel("Phone staff out that day (incl. pulled to cover)   ·   d = number of days")
ax.set_ylabel("Abandon rate (%)")
ax.set_ylim(bottom=-1.5)
ax.set_title("Abandon rate by number of phone staff out, with 95% intervals (fictional data)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "abandon_by_people_out.png", dpi=160)
print("Wrote outage_impact.xlsx and abandon_by_people_out.png")
