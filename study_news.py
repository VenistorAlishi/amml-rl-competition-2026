"""Aggregate forward mid returns after news across train days."""
from collections import defaultdict
from pathlib import Path

from read_market import transitions

BUCKETS = (30, 60, 120, 300)


def mid_map(obs):
    out = {}
    for s, book in obs["books"].items():
        if book["bids"] and book["asks"]:
            out[s] = 0.5 * (book["bids"][0][0] + book["asks"][0][0])
    return out


def sentiment(text):
    t = text.casefold()
    demand = any(w in t for w in ("выкуп", "продал", "платн", "заказ", "выруч", "спрос", "аншлаг", "рост", "прибыл", "рекорд", "успех", "открыл", "запуск"))
    cost = any(w in t for w in ("оплат", "смет", "расход", "дорог", "возврат", "штраф", "убыт", "срыв", "закрыл", "банкрот", "жалоб", "протест", "кризис", "пауз"))
    clarify = "что выяснилось" in t or "апдейт" in t
    cancel = any(w in t for w in ("отмен", "перенос", "перенес", "опроверж", "фейк"))
    return demand, cost, clarify, cancel


def main():
    stats = defaultdict(list)  # key -> list of bp@60
    for day in sorted(Path("train").glob("train-*.zip"))[:24]:
        hist = {}
        events = []
        for obs, *_ in transitions(day, "maker"):  # quieter books
            m = mid_map(obs)
            hist[obs["step"]] = m
            for n in obs["news"]:
                events.append((obs["step"], n, dict(m)))
        for step, n, m0 in events:
            text = n.get("headline", "") + " " + n.get("text", "")
            dem, cost, clar, canc = sentiment(text)
            label = ("clar" if clar else "") + ("dem" if dem else "") + ("cost" if cost else "") + ("canc" if canc else "") or "neutral"
            syms = n.get("mentioned_symbols") or []
            if not syms and n.get("mentioned_sectors"):
                continue
            for s in syms:
                if s not in m0:
                    continue
                for dt in BUCKETS:
                    m1 = hist.get(step + dt, {})
                    if s in m1 and m0[s]:
                        bp = 10000 * (m1[s] / m0[s] - 1)
                        stats[(label, dt)].append(bp)
    print(f"{'label':12s} {'dt':>4s} {'n':>5s} {'mean_bp':>9s} {'med_bp':>9s}")
    for (label, dt), xs in sorted(stats.items()):
        xs = sorted(xs)
        mean = sum(xs) / len(xs)
        med = xs[len(xs) // 2]
        print(f"{label:12s} {dt:4d} {len(xs):5d} {mean:9.1f} {med:9.1f}")


if __name__ == "__main__":
    main()
