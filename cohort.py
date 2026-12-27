"""Generate fictional account snapshots, then label cancellation in the next month."""
import numpy as np
import pandas as pd

SEED = 83
N = 8000


def generate(n=N, seed=SEED):
    rng = np.random.default_rng(seed)
    pick = lambda options, p: rng.choice(options, n, p=p)
    plan = pick(["Monthly", "Annual", "Two years"], [.55, .28, .17])
    network = pick(["Fibre", "DSL", "Mobile"], [.45, .27, .28])
    tenure = rng.integers(1, 73, n)
    support = rng.poisson(0.85, n)
    outages = rng.poisson(0.55, n)
    late = rng.binomial(3, .11, n)
    auto = rng.binomial(1, .58, n)
    usage = rng.lognormal(3.2, .65, n).round(1)
    lines = rng.integers(1, 5, n)
    bill = (310 + 220 * (network == "Fibre") + 55 * lines + 2.3 * usage +
            rng.normal(0, 70, n)).clip(150, 2400).round(2)
    discount = pick([0, 5, 10, 15], [.55, .15, .2, .1])
    days_idle = rng.geometric(.19, n) - 1
    df = pd.DataFrame({
        "account_id": np.arange(n), "contract": plan, "network": network,
        "tenure": tenure, "monthly_bill": bill, "tickets": support, "outages": outages,
        "late_payments": late, "autopay": auto, "lines": lines, "data_gb": usage,
        "discount_pct": discount, "idle_days": days_idle,
        "payment": pick(["Card", "UPI", "Bank"], [.28, .49, .23]),
        "streaming": rng.binomial(1, .4, n), "backup": rng.binomial(1, .39, n),
        "security": rng.binomial(1, .35, n), "roaming": rng.binomial(1, .13, n),
        "voice_minutes": rng.poisson(170, n), "paperless": rng.binomial(1, .72, n),
        "usage_change": rng.normal(0, .27, n).clip(-1, 2).round(3),
        "region": pick(["North", "West", "South", "East"], [.3, .2, .3, .2])
    })
    # Fictional relationships, with interactions and stochastic outcomes.
    log_odds = (-2.8 + 1.45 * (plan == "Monthly") - .85 * (plan == "Two years")
                + .65 * support + .58 * outages + .86 * late - .62 * auto
                + .004 * (bill - 600) - .024 * tenure - .045 * discount
                + 1.5 * ((support >= 2) & (outages > 0)) + 1.2 * (tenure < 9)
                + 1.4 * (days_idle > 9) + 1.25 * (df.usage_change < -.32))
    df["churn"] = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    # A small proportion of billing data is missing at the snapshot date.
    df.loc[rng.random(n) < .018, "monthly_bill"] = np.nan
    return df
