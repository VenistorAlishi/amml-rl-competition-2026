"""Замените этот текст своим обоснованием.

Какие данные вы используете и чему научился ваш бот? Как он выбирает
между сделкой и ожиданием? Приведите пример из учебного дня и объясните,
как вы учли спред, комиссии и задержку. Если бот всегда оставляет деньги
на счёте, обоснуйте этот выбор по результатам своей проверки.
"""
import re


def init(meta):
    """Биржа вызывает init один раз в начале дня. Верните начальную память бота."""
    instruments = meta["instruments"]
    return {
        "symbols": sorted(instruments),
        "tick": {s: item["tick_size_kopecks"] for s, item in instruments.items()},
        "fee_bps": meta["fee_bps"],
        "max_position": meta["max_position"],
        "capital": meta["capital_kopecks"],
        "duration": meta["duration_s"],
        "last_tags": [],
        "steps_seen": 0,
    }


def buy_one(obs, state, symbol):
    """Пример покупки одной акции по лучшему предложению продавца."""
    asks = obs["books"][symbol]["asks"]
    if not asks:
        return {"type": "NOOP"}
    # В стакане пары [цена в тиках, объём в лотах]. На счёте деньги в копейках.
    price_ticks = asks[0][0]
    price = price_ticks * state["tick"][symbol]
    # Комиссию за исполнение округлите вверх до целой копейки.
    fee = (price * state["fee_bps"] + 9999) // 10000
    p = obs["portfolio"]
    if p["free_cash_kopecks"] < price + fee:
        return {"type": "NOOP"}
    if p["positions"][symbol] + p["pending_buys"][symbol] >= state["max_position"]:
        return {"type": "NOOP"}
    # Пока заявка идёт, цена может измениться. Неисполненный остаток IOC снимается.
    return {"type": "PLACE", "symbol": symbol, "side": "BUY",
            "price_ticks": price_ticks, "qty_lots": 1, "tif": "IOC"}


def cancel_first(obs):
    """Пример отмены первой из ваших действующих заявок DAY."""
    if not obs["open_orders"]:
        return {"type": "NOOP"}
    order = obs["open_orders"][0]
    return {"type": "CANCEL", "order_id": order["order_id"]}


def decide(obs, state):
    """Напишите свою стратегию здесь. За шаг выберите одну команду на весь рынок."""
    # obs["step"] начинается с 0. В obs["reports"] ищите исполнения OWN_FILL.
    # В obs["pending"] видны команды, которые ещё не дошли до биржи.
    # Чтобы попробовать покупку или отмену, замените последнюю строку на одну из этих.
    # return buy_one(obs, state, "S01")
    # return cancel_first(obs)
    # Для продажи проверьте bids и obs["portfolio"]["free_positions"][symbol].
    return {"type": "NOOP"}


def act(obs, state):
    """Вход — текущий срез и память. Выход — (команда, обновлённая память)."""
    state["steps_seen"] += 1
    # Сохраните теги всех сообщений последнего шага с новостями.
    # Например, #GBLN обозначает S01, #STROY — строительство, #IKNM — весь рынок.
    if obs["news"]:
        tags = []
        for item in obs["news"]:
            tags.extend(re.findall(r"(?<!\S)#[A-Z]{4,6}(?!\S)", item["text"].splitlines()[-1]))
        state["last_tags"] = list(dict.fromkeys(tags))
    command = decide(obs, state)
    # В памяти оставляйте только словари со строковыми ключами, списки,
    # строки, числа Python, bool или None. Преобразуйте тензоры через .tolist().
    return command, state
