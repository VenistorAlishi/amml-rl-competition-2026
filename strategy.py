"""Снайпер по новостям: редкие IOC и быстрый выход в кэш.

Context на части дней в плюсе, но без фильтра Томпсон сливает сотни ₽
на комиссиях 0.05% и выкупе −0.25%. Оффлайн mid@60с: cost-слова
(оплат/смет/заказ) без отмены дают край, нейтраль — минус. Поэтому:

1) Лонг только по прямому тегу бумаги и score≥1, спред ≤4 тика.
2) Держим ≤75 с или до +20 б.п. mid — IOC sell по bid.
3) Отмена новости / 120 с до close — flatten.
4) Томпсон выбирает между кэшем и кандидатами; кэш сильно смещён.
"""

import numpy as np


def init(meta):
    specs = meta["instruments"]
    ticks = {s: specs[s]["tick_size_kopecks"] for s in sorted(specs)}
    mid2 = {s: 2 * ticks[s] * specs[s]["open_ticks"] for s in ticks}
    capital = meta["capital_kopecks"]
    sectors = {s: specs[s]["sector"] for s in ticks}
    groups = sorted(set(sectors.values()))
    dim = 14 + len(groups)
    return {
        "seed": meta["seed"],
        "duration": meta["duration_s"],
        "ticks": ticks,
        "learn": meta.get("learn", True),
        "capital": capital,
        "mid2": mid2,
        "previous": mid2.copy(),
        "entry_mid2": {},
        "arm": "",
        "target": 0,
        "initial_value2": 2 * capital,
        "sectors": sectors,
        "groups": groups,
        "news": {},
        "A": {s: np.eye(dim).tolist() for s in ["", *ticks]},
        "b": {s: [0.0] * dim for s in ["", *ticks]},
        "flat_from": max(0, meta["duration_s"] - 120),
        "hold_s": 75,
        "max_spread": 4,
        "tp_bp": 20,
    }


def _sentiment(text):
    t = text.casefold()
    demand = any(w in t for w in (
        "выкуп", "продал", "платн", "заказ", "выруч", "спрос", "аншлаг",
        "рост", "прибыл", "рекорд", "успех", "открыл", "запуск", "билет",
        "диагностик", "голосован",
    ))
    cost = any(w in t for w in (
        "оплат", "смет", "расход", "дорог", "заказ", "платн", "выруч",
    ))
    bad = any(w in t for w in (
        "штраф", "убыт", "срыв", "закрыл", "банкрот", "жалоб", "протест",
        "кризис", "пауз",
    ))
    change = any(w in t for w in (
        "отмен", "перенос", "перенес", "верну", "опроверж", "фейк",
    ))
    score = 2 * int(cost) + int(demand) - 2 * int(bad) - 2 * int(change)
    return demand, cost, change, score


def _notice(obs, state):
    for item in obs["news"]:
        names = item.get("mentioned_symbols") or []
        groups = item.get("mentioned_sectors") or []
        text = item.get("headline", "") + " " + item.get("text", "")
        demand, cost, change, score = _sentiment(text)
        for s, sector in state["sectors"].items():
            if s in names or sector in groups or not (names or groups):
                state["news"][s] = [
                    obs["step"], int(s in names), int(sector in groups),
                    int(demand), int(cost), int(change), score,
                ]


def _fresh(obs, state, s):
    note = state["news"].get(s)
    if not note:
        return None
    age = obs["step"] - note[0]
    if age < 0 or age >= state["hold_s"]:
        return None
    return note, age


def _spread_ticks(book):
    if not book["bids"] or not book["asks"]:
        return 10**9
    return book["asks"][0][0] - book["bids"][0][0]


def _features(obs, state, s):
    p = obs["portfolio"]
    x = [1.0, 1 - obs["step"] / state["duration"], p["free_cash_kopecks"] / max(1, state["capital"])]
    n_g = len(state["groups"])
    if not s:
        return x + [0.0] * (11 + n_g)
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
        max(-3, min(3, ret)), min(3, spread), imbalance,
        p["positions"][s] * mid2 / (2 * max(1, state["capital"])),
    ])
    x.extend(int(g == state["sectors"][s]) for g in state["groups"])
    fresh = _fresh(obs, state, s)
    if fresh:
        note, age = fresh
        x.extend([1.0, 1 - age / state["hold_s"], note[1], note[3], note[4], note[6] / 2])
    else:
        x.extend([0.0] * 6)
    x.append(int(not book["bids"] or not book["asks"]))
    return x


def _learn(state, reward):
    s = state["arm"]
    x = np.asarray(state["chosen_x"], dtype=float)
    state["A"][s] = (np.asarray(state["A"][s]) + np.outer(x, x)).tolist()
    state["b"][s] = (np.asarray(state["b"][s]) + reward * x).tolist()


def _should_exit(obs, state, s):
    if obs["step"] >= state["flat_from"]:
        return True
    fresh = _fresh(obs, state, s)
    if not fresh:
        return True
    note, _ = fresh
    if note[5] or note[6] <= 0:
        return True
    entry = state["entry_mid2"].get(s)
    if entry and state["mid2"][s] > 0:
        if 10000 * (state["mid2"][s] / entry - 1) >= state["tp_bp"]:
            return True
    return False


def _eligible(obs, state):
    arms = [""]
    if obs["step"] >= state["flat_from"]:
        return arms
    for s in state["ticks"]:
        held = obs["portfolio"]["positions"][s] > 0
        if held and not _should_exit(obs, state, s):
            arms.append(s)
            continue
        fresh = _fresh(obs, state, s)
        if not fresh:
            continue
        note, age = fresh
        if note[1] < 1 or note[6] < 1 or note[5]:
            continue
        if _spread_ticks(obs["books"][s]) > state["max_spread"]:
            continue
        book = obs["books"][s]
        if book["bids"] and book["asks"]:
            qb, qa = book["bids"][0][1], book["asks"][0][1]
            if qa > 3 * max(1, qb) and age < 5:
                continue
        arms.append(s)
    return arms


def _choose(obs, state, arms, rng):
    x = np.asarray([_features(obs, state, s) for s in arms], dtype=float)
    a = np.asarray([state["A"][s] for s in arms], dtype=float)
    b = np.asarray([state["b"][s] for s in arms], dtype=float)
    eye = np.eye(a.shape[-1])[None, ...]
    a = a + 1e-4 * eye
    lower = np.linalg.cholesky(a)
    rhs = np.linalg.solve(lower, b[..., None])[..., 0] + 0.3 * rng.standard_normal(b.shape)
    theta = np.linalg.solve(lower.swapaxes(1, 2), rhs[..., None])[..., 0]
    scores = (x * theta).sum(axis=1)
    scores[0] += 0.7
    if obs["step"] >= state["flat_from"]:
        scores[0] += 2.0
    for i, s in enumerate(arms):
        if not s:
            continue
        fresh = _fresh(obs, state, s)
        if fresh and fresh[0][6] > 0:
            scores[i] += 0.3 * fresh[0][6]
    idx = int(np.argmax(scores))
    state["chosen_x"] = x[idx].tolist()
    state["previous"] = state["mid2"].copy()
    return arms[idx]


def _reserve(price):
    return price + (price + 1999) // 2000


def _targets(obs, state, arms):
    p = obs["portfolio"]
    goals = {"": 0}
    for s in state["ticks"]:
        if s not in arms:
            goals[s] = 0
            continue
        held = p["positions"][s]
        asks = obs["books"][s]["asks"]
        qty = held
        if asks and obs["step"] + 1 < state["duration"] and _spread_ticks(obs["books"][s]) <= state["max_spread"]:
            price = asks[0][0] * state["ticks"][s]
            unit = _reserve(price)
            desired = max(1, state["capital"] // (20 * price))
            qty = min(5, desired, state["capital"] // (5 * unit), held + p["free_cash_kopecks"] // unit)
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
    for s in state["ticks"]:
        want = target if arm == s else 0
        if _should_exit(obs, state, s):
            want = 0
        excess = p["positions"][s] - want
        bids = obs["books"][s]["bids"]
        qty = min(excess, p["free_positions"][s], 10)
        if qty > 0 and bids:
            if s in state["entry_mid2"] and want == 0:
                state["entry_mid2"].pop(s, None)
            return {
                "type": "PLACE", "symbol": s, "side": "SELL",
                "qty_lots": int(qty), "price_ticks": int(bids[0][0]), "tif": "IOC",
            }
    if arm and obs["books"][arm]["asks"] and obs["step"] < state["flat_from"]:
        if _should_exit(obs, state, arm):
            return skip
        if _spread_ticks(obs["books"][arm]) > state["max_spread"]:
            return skip
        ask = obs["books"][arm]["asks"][0][0]
        unit = _reserve(ask * state["ticks"][arm])
        held2 = sum(q * state["mid2"][s] for s, q in p["positions"].items())
        budget = min(p["free_cash_kopecks"], state["capital"] // 5 - (held2 + 1) // 2)
        qty = min(target - p["positions"][arm], 5, budget // unit)
        if qty > 0:
            if arm not in state["entry_mid2"]:
                state["entry_mid2"][arm] = state["mid2"][arm]
            return {
                "type": "PLACE", "symbol": arm, "side": "BUY",
                "qty_lots": int(qty), "price_ticks": int(ask), "tif": "IOC",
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
    if obs["step"] % 15 == 0 or obs["news"]:
        p = obs["portfolio"]
        value2 = 2 * p["cash_kopecks"] + sum(mid * p["positions"][s] for s, mid in state["mid2"].items())
        if obs["step"] and state["learn"] and obs["step"] % 30 == 0:
            reward = 5000 * (value2 - state["initial_value2"]) / max(1, state["capital"])
            _learn(state, reward)
            state["initial_value2"] = value2
        arms = _eligible(obs, state)
        goals = _targets(obs, state, arms)
        goals = {s: goals.get(s, 0) for s in arms}
        rng = np.random.default_rng(obs.get("policy_seed", state["seed"] + obs["step"]))
        state["arm"] = _choose(obs, state, arms, rng)
        state["target"] = goals.get(state["arm"], 0)
    return _execute(obs, state), state
