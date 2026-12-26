"""Торгуем только собственную недельную сводку эмитента.

В ленте шуточный заголовок почти ничего не говорит о цене. В конце
многих сообщений касса приводит долю оплат, отмен, повторных заказов
или доработок и сравнивает её с прогнозом либо планом. Если цифры
про «свою сеть», «наши точки» или «свои площадки», расхождение с
планом за 30–90 секунд сдвигает mid на десятки тиков. Цифры соседней
сети и конкурентов для нашей бумаги не используем.

Правило: лучше плана — покупаем IOC с запасом 2 тика, потому что
команда доходит до биржи через секунду. Набираем до 50 лотов и в
одной заявке берём видимые продажи до ask+2, чтобы не ждать тонкий
верх стакана. Если сводка касается одной бумаги и спред шире 12
тиков, всё равно покупаем, пока ask не ушёл больше чем на 4 тика
от первой увиденной цены. В секторной корзине широкий спред
пропускаем, чтобы первая бумага не забрала секунды у тех, кто уже
движется. На учебной истории край держится и при капитале
100 000 ₽, и когда уже снятый нами объём больше не появляется в
стакане. Хуже плана — выходим. Слух без цифр пропускаем. За 90
секунд до close продаём остаток по bid, чтобы не отдавать 0,25%
на выкупе.
"""

import re

_PCT = re.compile(r"(\d+)\s*%")
_TAG = re.compile(r"#([A-Z]{4,6})")

_SYM = {
    "GBLN": "S01", "STDPSS": "S02", "CHVKI": "S03", "MTGLB": "S04",
    "VZPTR": "S05", "RMNT": "S06", "FLPPN": "S07", "IKSC": "S08",
    "TNCPK": "S09", "PSVYT": "S10", "MEGA": "S11", "SHLN": "S12",
    "PRKSH": "S13", "GNMVLR": "S14", "HDBTK": "S15",
}
_SEC = {
    "STROY": "Строительство",
    "VNPRM": "Военная промышленность",
    "RITL": "Ритейл",
    "OBRZ": "Образование",
    "RZVL": "Развлечения",
}
_OWN = ("свою сеть", "наших точек", "своих площадок", "своей сет")
_NEI = ("соседн", "конкурент")
_LOWER = (
    "отменённых заказов", "отмененных заказов",
    "просроченных оплат",
    "заявок с доработкой",
    "расторгнутых договоров",
)
_HIGHER = (
    "оплат в срок",
    "повторных заказов",
    "заявок без доработки",
    "продлённых договоров", "продленных договоров",
)


def init(meta):
    specs = meta["instruments"]
    ticks = {s: specs[s]["tick_size_kopecks"] for s in sorted(specs)}
    by_sector = {}
    for s, spec in specs.items():
        by_sector.setdefault(spec["sector"], []).append(s)
    return {
        "duration": meta["duration_s"],
        "ticks": ticks,
        "capital": meta["capital_kopecks"],
        "max_order": meta["max_order"],
        "max_position": meta["max_position"],
        "fee_bps": meta["fee_bps"],
        "by_sector": by_sector,
        "symbols": sorted(specs),
        "want": {},
        "until": {},
        "queue": [],
        "flat_from": max(0, meta["duration_s"] - 90),
        "hold_s": 80,
        "entry_s": 8,
        "max_spread": 12,
        "target_lots": 50,
        "entry_until": {},
        "cap_ask": {},
        "wide_cap": 4,
    }


def _scope(text):
    t = text.casefold()
    own = any(w in t for w in _OWN)
    nei = any(w in t for w in _NEI)
    if own and not nei:
        return "own"
    if nei and not own:
        return "nei"
    return "none"


def _pair(text):
    t = text.casefold()
    nums = [int(x) for x in _PCT.findall(t)]
    if len(nums) < 2:
        return None
    patterns = (
        (r"прогноз\w*\s*[—\-:]?\s*(\d+)\s*%.*?отч[её]т\w*\s*[—\-:]?\s*(\d+)\s*%", "ea"),
        (r"отч[её]т\w*\s*[—\-:]?\s*(\d+)\s*%.*?прогноз\w*\s*[—\-:]?\s*(\d+)\s*%", "ae"),
        (r"ждал[иа]?\s*(\d+)\s*%.*?(\d+)\s*%", "ea"),
        (r"(\d+)\s*%.*?ждал[иа]?\s*(\d+)\s*%", "ae"),
        (r"план\w*.*?залож\w*\s*(\d+)\s*%.*?(\d+)\s*%", "ea"),
        (r"(\d+)\s*%.*?план\w*.*?залож\w*\s*(\d+)\s*%", "ae"),
    )
    for pat, order in patterns:
        m = re.search(pat, t)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        return (b, a) if order == "ea" else (a, b)
    return nums[-1], nums[-2]


def _surprise(text):
    if _scope(text) != "own":
        return 0
    t = text.casefold()
    lower = any(w in t for w in _LOWER)
    higher = any(w in t for w in _HIGHER)
    if lower == higher:
        return 0
    pair = _pair(text)
    if not pair:
        return 0
    actual, expected = pair
    if actual == expected:
        return 0
    if lower:
        return 1 if actual < expected else -1
    return 1 if actual > expected else -1


def _targets_from_news(item, state):
    names = list(item.get("mentioned_symbols") or [])
    sectors = list(item.get("mentioned_sectors") or [])
    tags = _TAG.findall(item.get("text", "").splitlines()[-1] if item.get("text") else "")
    for tag in tags:
        if tag in _SYM:
            names.append(_SYM[tag])
        elif tag in _SEC:
            sectors.append(_SEC[tag])
        elif tag == "IKNM":
            names.extend(state["symbols"])
    out = []
    for s in names:
        if s in state["ticks"] and s not in out:
            out.append(s)
    for sec in sectors:
        for s in state["by_sector"].get(sec, []):
            if s not in out:
                out.append(s)
    return out


def _notice(obs, state):
    step = obs["step"]
    for item in obs["news"]:
        text = item.get("headline", "") + " " + item.get("text", "")
        surprise = _surprise(text)
        if not surprise:
            continue
        for s in _targets_from_news(item, state):
            if surprise > 0:
                state["want"][s] = 1
                state["until"][s] = step + state["hold_s"]
                state["entry_until"][s] = step + state["entry_s"]
                state["cap_ask"].pop(s, None)
                if s not in state["queue"]:
                    state["queue"].append(s)
            else:
                state["want"][s] = 0
                state["until"][s] = step
                if s in state["queue"]:
                    state["queue"] = [x for x in state["queue"] if x != s]


def _spread(book):
    if not book["bids"] or not book["asks"]:
        return 10**9
    return book["asks"][0][0] - book["bids"][0][0]


def _reserve(price, fee_bps):
    return price + (price * fee_bps + 9999) // 10000


def _refresh_wants(obs, state):
    step = obs["step"]
    flat = step >= state["flat_from"]
    for s in list(state["want"]):
        if flat or step >= state["until"].get(s, 0):
            state["want"][s] = 0
    if flat:
        state["queue"] = []


def _execute(obs, state):
    skip = {"type": "NOOP"}
    if obs["step"] + 1 >= state["duration"]:
        return skip
    if any(item["command"]["type"] != "NOOP" for item in obs["pending"]):
        return skip
    p = obs["portfolio"]
    # сначала выход: отрицательная сводка, конец окна, close
    for s in state["symbols"]:
        want = 1 if state["want"].get(s) else 0
        if want:
            continue
        qty = min(p["positions"][s], p["free_positions"][s], state["max_order"])
        bids = obs["books"][s]["bids"]
        if qty > 0 and bids:
            return {
                "type": "PLACE",
                "symbol": s,
                "side": "SELL",
                "qty_lots": int(qty),
                "price_ticks": int(max(1, bids[0][0] - 2)),
                "tif": "IOC",
            }
    # набор по свежему положительному сюрпризу
    kept = []
    chosen = None
    for s in state["queue"]:
        if chosen is not None:
            kept.append(s)
            continue
        if (not state["want"].get(s) or obs["step"] >= state["flat_from"]
                or obs["step"] > state["entry_until"].get(s, -1)):
            continue
        book = obs["books"][s]
        held = p["positions"][s] + p["pending_buys"][s]
        if held >= state["target_lots"]:
            continue
        if not book["asks"]:
            kept.append(s)
            continue
        ask = book["asks"][0][0]
        if s not in state["cap_ask"]:
            state["cap_ask"][s] = ask
        wide = _spread(book) > state["max_spread"]
        ran = ask > state["cap_ask"][s] + state["wide_cap"]
        live = sum(
            1 for x in state["symbols"]
            if state["want"].get(x) and obs["step"] <= state["entry_until"].get(x, -1)
        )
        if wide and (ran or live > 1):
            kept.append(s)
            continue
        price = ask * state["ticks"][s]
        unit = _reserve(price, state["fee_bps"])
        depth = 0
        for px, avail in book["asks"]:
            if px > ask + 2:
                break
            depth += avail
        qty = min(
            state["max_order"],
            state["target_lots"] - held,
            state["max_position"] - held,
            p["free_cash_kopecks"] // unit,
            depth,
            10,
        )
        if qty <= 0:
            kept.append(s)
            continue
        if held + qty < state["target_lots"]:
            kept.append(s)
        chosen = {
            "type": "PLACE",
            "symbol": s,
            "side": "BUY",
            "qty_lots": int(qty),
            "price_ticks": int(ask + 2),
            "tif": "IOC",
        }
    state["queue"] = kept
    return chosen or skip


def act(obs, state):
    if not state["capital"]:
        return {"type": "NOOP"}, state
    _notice(obs, state)
    _refresh_wants(obs, state)
    return _execute(obs, state), state
