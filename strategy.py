"""Контекстный Томпсон с фильтром спреда и ранним выходом.

На train-01 записанный бот context дал +480 ₽, а random −18k ₽: новости
и качество исполнения важнее частоты сделок. База — линейный Томпсон
как в examples/thompson.py, плюс три правила из FORMAT/правил биржи:

1) Не покупаем, если спред шире ~8 тиков: спред + две комиссии 0.05%
   легко съедают ход (пример S09 в README: −1.10 ₽ на round-trip).
2) За 90 секунд до конца дня целимся в кэш: выкуп −0.25% + комиссия
   хуже IOC по bid.
3) Позицию ограничиваем ~5% капитала; учимся раз в 30 секунд на
   доходности портфеля, чтобы не упереться в 800 мс на каждом шаге.
"""

import numpy as np


def init(meta):
    specs = meta["instruments"]
    ticks = {s: specs[s]["tick_size_kopecks"] for s in sorted(specs)}
    mid2 = {s: 2 * ticks[s] * specs[s]["open_ticks"] for s in ticks}
    capital = meta["capital_kopecks"]
    sectors = {s: specs[s]["sector"] for s in ticks}
    groups = sorted(set(sectors.values()))
    dim = 18 + len(groups)
    state = {
        "seed": meta["seed"],
        "duration": meta["duration_s"],
        "ticks": ticks,
        "learn": meta.get("learn", True),
        "capital": capital,
        "mid2": mid2,
        "previous": mid2.copy(),
        "arm": "",
        "target": 0,
        "initial_value2": 2 * capital,
        "sectors": sectors,
        "groups": groups,
        "news": {},
        "A": {s: np.eye(dim).tolist() for s in ["", *ticks]},
        "b": {s: [0.0] * dim for s in ["", *ticks]},
        "flat_from": max(0, meta["duration_s"] - 90),
    }
    return state


def _notice(obs, state):
    for item in obs["news"]:
        names = item.get("mentioned_symbols") or []
        groups = item.get("mentioned_sectors") or []
        text = (item.get("headline", "") + " " + item.get("text", "")).casefold()
        demand = any(w in text for w in (
            "выкуп", "продал", "платн", "заказ", "выруч", "спрос", "аншлаг", "рост",
        ))
        cost = any(w in text for w in (
            "оплат", "смет", "расход", "дорог", "возврат", "штраф", "убыт", "срыв",
        ))
        change = any(w in text for w in (
            "отмен", "перенос", "перенес", "верну", "опроверж", "фейк",
        ))
        bull = any(w in text for w in ("прибыл", "рекорд", "успех", "открыл", "запуск"))
        bear = any(w in text for w in ("закрыл", "банкрот", "жалоб", "протест", "кризис"))
        for s, sector in state["sectors"].items():
            if s in names or sector in groups or not (names or groups):
                state["news"][s] = [
                    obs["step"],
                    int(s in names),
                    int(sector in groups),
                    int(demand or bull),
                    int(cost or bear),
                    int(change),
                    int(not (demand or cost or change or bull or bear)),
                    int(bull) - int(bear),
                ]


def _features(obs, state, s):
    p = obs["portfolio"]
    x = [1.0, 1 - obs["step"] / state["duration"], p["free_cash_kopecks"] / max(1, state["capital"])]
    n_g = len(state["groups"])
    if not s:
        return x + [0.0] * (15 + n_g)
    mid2 = state["mid2"][s]
    prev = max(1, state["previous"][s])
    ret = (mid2 / prev - 1) * (10000 / 30)
    book = obs["books"][s]
    spread = imbalance = 0.0
    if book["bids"] and book["asks"]:
        bid, qb = book["bids"][0]
        ask, qa = book["asks"][0]
        spread = 2000 * (ask - bid) / max(1, ask + bid)
        imbalance = (qb - qa) / max(1, qb + qa)
    x.extend([
        max(-3, min(3, ret)),
        min(3, spread),
        imbalance,
        p["positions"][s] * mid2 / (2 * max(1, state["capital"])),
    ])
    x.extend(int(g == state["sectors"][s]) for g in state["groups"])
    note = state["news"].get(s)
    if note and obs["step"] - note[0] < 180:
        age = (obs["step"] - note[0]) / 180
        x.extend([1, 1 - age, *note[1:]])
    else:
        x.extend([0] * 9)
    x.append(int(not book["bids"] or not book["asks"]))
    x.append(1.0 if obs["step"] >= state["flat_from"] else 0.0)
    return x


def _learn(state, reward):
    s = state["arm"]
    x = np.asarray(state["chosen_x"], dtype=float)
    state["A"][s] = (np.asarray(state["A"][s]) + np.outer(x, x)).tolist()
    state["b"][s] = (np.asarray(state["b"][s]) + reward * x).tolist()


def _choose(obs, state, arms, rng):
    x = np.asarray([_features(obs, state, s) for s in arms], dtype=float)
    a = np.asarray([state["A"][s] for s in arms], dtype=float)
    b = np.asarray([state["b"][s] for s in arms], dtype=float)
    # ridge for numerical stability
    eye = np.eye(a.shape[-1])[None, ...]
    a = a + 1e-4 * eye
    lower = np.linalg.cholesky(a)
    rhs = np.linalg.solve(lower, b[..., None])[..., 0] + 0.45 * rng.standard_normal(b.shape)
    theta = np.linalg.solve(lower.swapaxes(1, 2), rhs[..., None])[..., 0]
    scores = (x * theta).sum(axis=1)
    # near close prefer cash
    if obs["step"] >= state["flat_from"]:
        scores[0] += 1.5
    idx = int(np.argmax(scores))
    state["chosen_x"] = x[idx].tolist()
    state["previous"] = state["mid2"].copy()
    return arms[idx]


def _reserve(price):
    return price + (price + 1999) // 2000


def _spread_ticks(book):
    if not book["bids"] or not book["asks"]:
        return 10**9
    return book["asks"][0][0] - book["bids"][0][0]


def _targets(obs, state):
    p = obs["portfolio"]
    goals = {"": 0}
    flat = obs["step"] >= state["flat_from"]
    for s, tick in state["ticks"].items():
        held = p["positions"][s]
        asks = obs["books"][s]["asks"]
        qty = 0
        if flat:
            goals[s] = 0
            continue
        if asks and obs["step"] + 1 < state["duration"]:
            # skip toxic spreads
            if _spread_ticks(obs["books"][s]) > 8:
                if held:
                    goals[s] = held
                continue
            price = asks[0][0] * tick
            unit = _reserve(price)
            desired = max(1, state["capital"] // (20 * price))
            qty = min(10, desired, state["capital"] // (5 * unit), held + p["free_cash_kopecks"] // unit)
        if qty or held:
            goals[s] = qty or held
    return goals


def _execute(obs, state):
    skip = {"type": "NOOP"}
    if obs["step"] + 1 >= state["duration"]:
        return skip
    if any(item["command"]["type"] != "NOOP" for item in obs["pending"]):
        return skip
    p = obs["portfolio"]
    arm, target = state["arm"], state["target"]
    # sell excess first (incl. flatten)
    for s in state["ticks"]:
        excess = p["positions"][s] - (target if arm == s else 0)
        bids = obs["books"][s]["bids"]
        qty = min(excess, p["free_positions"][s], 10)
        if qty > 0 and bids:
            return {
                "type": "PLACE",
                "symbol": s,
                "side": "SELL",
                "qty_lots": int(qty),
                "price_ticks": int(bids[0][0]),
                "tif": "IOC",
            }
    if arm and obs["books"][arm]["asks"] and obs["step"] < state["flat_from"]:
        if _spread_ticks(obs["books"][arm]) > 8:
            return skip
        ask = obs["books"][arm]["asks"][0][0]
        unit = _reserve(ask * state["ticks"][arm])
        held2 = sum(q * state["mid2"][s] for s, q in p["positions"].items())
        budget = min(p["free_cash_kopecks"], state["capital"] // 5 - (held2 + 1) // 2)
        qty = min(target - p["positions"][arm], 10, budget // unit)
        if qty > 0:
            return {
                "type": "PLACE",
                "symbol": arm,
                "side": "BUY",
                "qty_lots": int(qty),
                "price_ticks": int(ask),
                "tif": "IOC",
            }
    return skip


def act(obs, state):
    if not state["capital"]:
        return {"type": "NOOP"}, state
    for s, tick in state["ticks"].items():
        book = obs["books"][s]
        if book["bids"] and book["asks"]:
            state["mid2"][s] = tick * (book["bids"][0][0] + book["asks"][0][0])
    _notice(obs, state)
    if obs["step"] % 30 == 0:
        p = obs["portfolio"]
        value2 = 2 * p["cash_kopecks"] + sum(mid * p["positions"][s] for s, mid in state["mid2"].items())
        if obs["step"] and state["learn"]:
            reward = 5000 * (value2 - state["initial_value2"]) / max(1, state["capital"])
            _learn(state, reward)
        state["initial_value2"] = value2
        goals = _targets(obs, state)
        rng = np.random.default_rng(obs.get("policy_seed", state["seed"] + obs["step"]))
        state["arm"] = _choose(obs, state, list(goals), rng)
        state["target"] = goals[state["arm"]]
    return _execute(obs, state), state
