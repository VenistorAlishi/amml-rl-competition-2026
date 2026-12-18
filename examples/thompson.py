"""Раз в 30 секунд бот сравнивает акции и возможность остаться в деньгах.
Для каждого варианта он оценивает доходность по стакану и свежим новостям.
Метод Томпсона позволяет чаще пробовать варианты, о которых пока мало данных.
После каждого интервала бот обновляет модель выбранного варианта.
"""

import numpy as np


def init(meta):
    specs = meta["instruments"]
    ticks = {s: specs[s]["tick_size_kopecks"] for s in sorted(specs)}
    mid2 = {s: 2 * ticks[s] * specs[s]["open_ticks"] for s in ticks}
    capital = meta["capital_kopecks"]
    state = {
        "seed": meta["seed"], "duration": meta["duration_s"], "ticks": ticks,
        "learn": meta.get("learn", True), "capital": capital, "mid2": mid2,
        "arm": "", "target": 0, "initial_value2": 2 * capital,
    }
    sectors = {s: specs[s]["sector"] for s in ticks}
    state.update(sectors=sectors, groups=sorted(set(sectors.values())),
                 previous=mid2.copy(), news={})
    dim = 16 + len(state["groups"])
    state["A"] = {s: np.eye(dim).tolist() for s in ["", *ticks]}
    state["b"] = {s: [0.0] * dim for s in ["", *ticks]}
    return state


def _notice(obs, state):
    # Для каждой бумаги храним последнее публичное сообщение, включая уточнения.
    for item in obs["news"]:
        names, groups = item["mentioned_symbols"], item["mentioned_sectors"]
        text = (item["headline"] + " " + item["text"]).casefold()
        demand = any(w in text for w in ("выкуп", "продал", "платн", "заказ", "выруч"))
        cost = any(w in text for w in ("оплат", "смет", "расход", "дорог", "возврат"))
        change = any(w in text for w in ("отмен", "перенос", "перенес", "верну"))
        for s, sector in state["sectors"].items():
            if s in names or sector in groups or not (names or groups):
                state["news"][s] = [obs["step"], int(s in names), int(sector in groups),
                                    int(demand), int(cost), int(change),
                                    int(not (demand or cost or change))]


def _features(obs, state, s):
    p = obs["portfolio"]
    x = [1.0, 1 - obs["step"] / state["duration"],
         p["free_cash_kopecks"] / state["capital"]]
    if not s:
        return x + [0.0] * (13 + len(state["groups"]))
    mid2 = state["mid2"][s]
    # Явные единицы признаков. Доходность в долях 30 б.п., спред в долях 10 б.п.
    ret = (mid2 / state["previous"][s] - 1) * (10000 / 30)
    book = obs["books"][s]
    spread = imbalance = 0.0
    if book["bids"] and book["asks"]:
        bid, qb = book["bids"][0]
        ask, qa = book["asks"][0]
        spread = 2000 * (ask - bid) / (ask + bid)
        imbalance = (qb - qa) / (qb + qa)
    x.extend([max(-3, min(3, ret)), min(3, spread), imbalance,
              p["positions"][s] * mid2 / (2 * state["capital"])])
    x.extend(int(g == state["sectors"][s]) for g in state["groups"])
    note = state["news"].get(s)
    if note and obs["step"] - note[0] < 180:
        age = (obs["step"] - note[0]) / 180
        x.extend([1, 1 - age, *note[1:]])
    else:
        x.extend([0] * 8)
    x.append(int(not book["bids"] or not book["asks"]))
    return x


def _learn(state, reward):
    s = state["arm"]
    x = np.asarray(state["chosen_x"])
    state["A"][s] = (np.asarray(state["A"][s]) + np.outer(x, x)).tolist()
    state["b"][s] = (np.asarray(state["b"][s]) + reward * x).tolist()


def _choose(obs, state, arms, rng):
    x = np.asarray([_features(obs, state, s) for s in arms])
    a = np.asarray([state["A"][s] for s in arms])
    b = np.asarray([state["b"][s] for s in arms])
    # A = LLᵀ. Решаем Lᵀθ = L⁻¹b + αz, z ~ N(0,I). α = 0,5.
    lower = np.linalg.cholesky(a)
    rhs = np.linalg.solve(lower, b[..., None])[..., 0] + 0.5 * rng.standard_normal(b.shape)
    theta = np.linalg.solve(lower.swapaxes(1, 2), rhs[..., None])[..., 0]
    idx = int(np.argmax((x * theta).sum(axis=1)))
    state["chosen_x"] = x[idx].tolist()
    state["previous"] = state["mid2"].copy()
    return arms[idx]


# Боты epsilon и thompson одинаково рассчитывают объём заявки.
def _reserve(price):
    return price + (price + 1999) // 2000


def _targets(obs, state):
    p = obs["portfolio"]
    goals = {"": 0}  # Пустая строка означает, что бот хочет остаться в деньгах.
    for s, tick in state["ticks"].items():
        held = p["positions"][s]
        asks = obs["books"][s]["asks"]
        qty = 0
        if asks and obs["step"] + 1 < state["duration"]:
            price = asks[0][0] * tick
            # Обычный размер позиции — 5% старта по цене продажи в стакане.
            # На малом счёте допускаем один лот в пределах 20% с комиссией.
            unit = _reserve(price)
            desired = max(1, state["capital"] // (20 * price))
            qty = min(10, desired, state["capital"] // (5 * unit),
                      held + p["free_cash_kopecks"] // unit)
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
    for s in state["ticks"]:
        excess = p["positions"][s] - (target if arm == s else 0)
        bids = obs["books"][s]["bids"]
        qty = min(excess, p["free_positions"][s], 10)
        if qty > 0 and bids:
            return {"type": "PLACE", "symbol": s, "side": "SELL", "qty_lots": qty,
                    "price_ticks": bids[0][0], "tif": "IOC"}
    if arm and obs["books"][arm]["asks"]:
        ask = obs["books"][arm]["asks"][0][0]
        unit = _reserve(ask * state["ticks"][arm])
        # Пока нет покупателя на старую позицию, она тоже расходует лимит 20%.
        held2 = sum(q * state["mid2"][s] for s, q in p["positions"].items())
        budget = min(p["free_cash_kopecks"], state["capital"] // 5 - (held2 + 1) // 2)
        qty = min(target - p["positions"][arm], 10, budget // unit)
        if qty > 0:
            return {"type": "PLACE", "symbol": arm, "side": "BUY", "qty_lots": qty,
                    "price_ticks": ask, "tif": "IOC"}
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
        value2 = 2 * p["cash_kopecks"] + sum(
            mid * p["positions"][s] for s, mid in state["mid2"].items())
        if obs["step"] and state["learn"]:
            reward = 5000 * (value2 - state["initial_value2"]) / state["capital"]
            _learn(state, reward)
        state["initial_value2"] = value2
        goals = _targets(obs, state)
        rng = np.random.default_rng(obs.get("policy_seed", state["seed"] + obs["step"]))
        state["arm"] = _choose(obs, state, list(goals), rng)
        state["target"] = goals[state["arm"]]
    return _execute(obs, state), state
