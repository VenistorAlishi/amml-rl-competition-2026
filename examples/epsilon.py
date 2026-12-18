"""Раз в 30 секунд бот выбирает одну акцию или оставляет деньги на счёте.
В 10% случаев он выбирает случайный доступный вариант, в остальных — вариант
с лучшей оценкой. Оценка меняется по доходности за последние 30 секунд.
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
    state["q"] = dict.fromkeys(["", *ticks], 0.0)
    return state


def _notice(obs, state):
    pass


def _learn(state, reward):
    arm = state["arm"]
    state["q"][arm] += 0.1 * (reward - state["q"][arm])


def _choose(obs, state, arms, rng):
    if rng.random() >= 0.1:
        best = max(state["q"][s] for s in arms)
        arms = [s for s in arms if state["q"][s] == best]
    return arms[int(rng.integers(len(arms)))]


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
