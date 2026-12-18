"""Fit a tiny linear prior: news features -> 60s mid bp return."""
from pathlib import Path

import numpy as np

from read_market import transitions


def mid_map(obs):
    out = {}
    for s, book in obs["books"].items():
        if book["bids"] and book["asks"]:
            out[s] = 0.5 * (book["bids"][0][0] + book["asks"][0][0])
    return out


def sentiment(text):
    t = text.casefold()
    demand = any(w in t for w in (
        "выкуп", "продал", "платн", "заказ", "выруч", "спрос", "аншлаг",
        "рост", "прибыл", "рекорд", "успех", "открыл", "запуск", "билет",
        "диагностик", "голосован",
    ))
    cost = any(w in t for w in (
        "оплат", "смет", "расход", "дорог", "штраф", "убыт", "срыв",
        "закрыл", "банкрот", "жалоб", "протест", "кризис",
    ))
    change = any(w in t for w in (
        "отмен", "перенос", "перенес", "верну", "опроверж", "фейк",
    ))
    return int(demand), int(cost), int(change)


def main():
    xs, ys = [], []
    for day in sorted(Path("train").glob("train-*.zip")):
        hist = {}
        events = []
        for obs, *_ in transitions(day, "maker"):
            m = mid_map(obs)
            hist[obs["step"]] = m
            for n in obs["news"]:
                events.append((obs["step"], n, dict(m)))
        for step, n, m0 in events:
            dem, cost, chg = sentiment(n.get("headline", "") + " " + n.get("text", ""))
            for s in n.get("mentioned_symbols") or []:
                if s not in m0:
                    continue
                m1 = hist.get(step + 60, {})
                if s not in m1 or not m0[s]:
                    continue
                bp = 10000 * (m1[s] / m0[s] - 1)
                # [bias, dem, cost, change, dem*(1-change), cost*(1-change)]
                xs.append([1.0, dem, cost, chg, dem * (1 - chg), cost * (1 - chg)])
                ys.append(bp)
    X = np.asarray(xs)
    y = np.asarray(ys)
    # ridge
    lam = 1.0
    xtx = X.T @ X + lam * np.eye(X.shape[1])
    xty = X.T @ y
    w = np.linalg.solve(xtx, xty)
    print("n", len(y), "mean_y", y.mean(), "w", w.tolist())
    pred = X @ w
    print("corr", np.corrcoef(pred, y)[0, 1], "mae", np.mean(np.abs(pred - y)))


if __name__ == "__main__":
    main()
