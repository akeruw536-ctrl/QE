"""
Risk of ruin by staking rule and win probability.

    python -I tools/risk_sim.py [start_balance] [n_trades] [paths]

Prices are taken as FAIR (payout multiplier = 1 / win probability, i.e. zero expected
value per trade), so any difference between rows is purely the staking rule and the
win probability -- not Deriv's margin. "Ruin" = balance below the minimum stake (0.35).
"""
import sys

import numpy as np

MIN_STAKE = 0.35


def simulate(stake_rule, p, start, n_trades, paths, seed=1):
    rng = np.random.default_rng(seed)
    bal = np.full(paths, start, dtype=float)
    losses = np.zeros(paths, dtype=int)
    peak = bal.copy()
    max_dd = np.zeros(paths)
    ruined = np.zeros(paths, bool)
    pm = 1.0 / p
    for _ in range(n_trades):
        stake = stake_rule(bal, losses)
        stake = np.minimum(stake, bal)
        alive = (bal >= MIN_STAKE) & ~ruined
        ruined |= ~alive
        win = rng.random(paths) < p
        delta = np.where(win, stake * (pm - 1.0), -stake)
        bal = np.where(alive, bal + delta, bal)
        losses = np.where(win, 0, losses + 1)
        peak = np.maximum(peak, bal)
        max_dd = np.maximum(max_dd, (peak - bal) / np.maximum(peak, 1e-9))
    ruined |= bal < MIN_STAKE
    return ruined.mean(), float(np.median(bal)), float(np.mean(max_dd > 0.5)), float(np.median(max_dd))


LADDER = [0.71, 0.71, 2.03, 5.5, 5.5, 5.5]          # the journal's observed stake after 0..5 losses, then back to 0.71


def ladder(bal, losses):
    return np.array([LADDER[l] if l < len(LADDER) else 0.71 for l in losses])


RULES = {
    "your ladder (0.71 / 2.03 / 5.50)": ladder,
    "flat 0.35": lambda bal, l: np.full(len(bal), 0.35),
    "flat 0.71": lambda bal, l: np.full(len(bal), 0.71),
    "1% of balance (min 0.35)": lambda bal, l: np.maximum(MIN_STAKE, np.floor(bal * 0.01 * 100) / 100),
    "2% of balance (min 0.35)": lambda bal, l: np.maximum(MIN_STAKE, np.floor(bal * 0.02 * 100) / 100),
}

if __name__ == "__main__":
    start = float(sys.argv[1]) if len(sys.argv) > 1 else 27.27
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    paths = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    print(f"Start balance {start:.2f}, {n} trades, {paths} simulated accounts, FAIR prices (EV = 0 before staking)\n")
    for p in (0.52, 0.70, 0.85, 0.95):
        print(f"--- win probability {p:.0%}  (payout x{1/p:.2f}: a win pays {(1/p-1)*100:.0f}% of the stake, a loss costs 100%) ---")
        print(f"{'staking rule':<36}{'accounts blown':>15}{'median final':>14}{'lost >50% at some point':>26}")
        for name, rule in RULES.items():
            ruin, med, dd50, _ = simulate(rule, p, start, n, paths)
            print(f"{name:<36}{ruin*100:14.1f}%{med:14.2f}{dd50*100:25.1f}%")
        print()
