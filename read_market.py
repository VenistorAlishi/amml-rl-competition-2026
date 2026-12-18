"""Читайте историю одного дня по шагам и проверьте итоговый баланс.
Пример запуска из папки комплекта
python -B read_market.py train/train-01.zip --policy context
Для работы в Python импортируйте transitions из read_market. Примеры есть в FORMAT.md.
"""
import argparse
import csv
import heapq
import io
import json
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile


_NUMBERS = set(("seq step decision_step price_kopecks qty_lots remaining_lots "
                "tick_size_kopecks low_ticks high_ticks fee_kopecks cash_kopecks "
                "reserved_cash_kopecks free_cash_kopecks position_lots reserved_lots "
                "free_lots fees_kopecks cutoff_seq policy_seed delay_s arrival_step").split())


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _events(rows, manifest):
    for row in rows:
        _check(row.pop("session_id") == manifest["session_id"] and
               row.pop("stream_id") == manifest["stream_id"], "Другая сессия или ветка")
        event = {k: (int(v) if k in _NUMBERS else v) for k, v in row.items() if v}
        if event["event_type"] == "OWN_INTENT":
            event["command"] = json.loads(event["command"])
            event.setdefault("delay_s", None)
            event.setdefault("arrival_step", None)
        yield event


class _Reader:
    def __init__(self, meta):
        self.meta = meta
        specs = meta["instruments"]
        self.tick = {s: r["tick_size_kopecks"] for s, r in specs.items()}
        self.mark = {s: 2 * r["open_ticks"] * self.tick[s] for s, r in specs.items()}
        self.queues = {s: {"BUY": {}, "SELL": {}} for s in specs}
        self.bands, self.orders, self.pending, self.fixings = {}, {}, {}, {}
        self.cash, self.fees = meta["capital_kopecks"], 0
        self.positions = dict.fromkeys(specs, 0)
        self.changes, self.reports, self.news = [], [], []

    def book(self, row):
        s, side, ident = row["symbol"], row["side"], row["book_order_id"]
        price, mod = divmod(row["price_kopecks"], self.tick[s])
        _check(not mod, "Цена не кратна тику")
        levels = self.queues[s][side]
        queue = levels.setdefault(price, {})
        qty, left = row["qty_lots"], row["remaining_lots"]
        if row["event_type"] == "ADD":
            _check(ident not in queue and qty == left > 0, "Ошибка постановки заявки")
        else:
            _check(ident in queue and queue[ident] - qty == left >= 0, "Ошибка остатка")
            if row["event_type"] == "TRADE":
                best = (max if side == "BUY" else min)(levels)
                _check(best == price and ident == next(iter(queue)), "Нарушена очередь")
        if left:
            queue[ident] = left
        else:
            del queue[ident]
            if not queue:
                del levels[price]
        self.changes.append(row)

    def report(self, r):
        kind, step, s = r["event_type"], r.get("decision_step"), r.get("symbol")
        if kind == "OWN_INTENT":
            if r["arrival_step"] is not None:
                self.pending[step] = {k:deepcopy(r[k]) for k in ("arrival_step", "decision_step", "command")}
        elif kind in ("OWN_REJECT", "OWN_NOOP", "OWN_ACCEPT", "OWN_CANCEL"):
            self.pending.pop(step, None)
        if kind == "OWN_REST":
            self.orders[r["order_id"]] = (s, r["side"], r["price_kopecks"], r["book_order_id"])
        if kind in ("OWN_FILL", "OWN_CANCEL") and not r["remaining_lots"]:
            self.orders.pop(r["order_id"], None)
        if kind in ("OWN_FILL", "OWN_CLOSE"):
            sign = 1 if r["side"] == "BUY" else -1
            q, price = r["qty_lots"], r["price_kopecks"]
            fee = (price * q * 5 + 9999) // 10000
            _check(r["fee_kopecks"] == fee, "Расхождение комиссии")
            if kind == "OWN_CLOSE":
                _check(price == self.fixings[s] * 9975 // 10000, "Расхождение выкупа")
            self.cash -= sign * price * q + fee
            self.positions[s] += sign * q
            self.fees += fee
        if "cash_kopecks" in r:
            _check(self.cash == r["cash_kopecks"] and self.fees == r["fees_kopecks"],
                   "Расхождение денег")
            if s:
                _check(self.positions[s] == r["position_lots"], "Расхождение позиции")
        self.reports.append(r)

    def snapshot(self, event, step):
        books = {}
        for s, sides in self.queues.items():
            bids, asks = ([[p, sum(side[p].values())] for p in sorted(side, reverse=reverse)]
                          for side, reverse in ((sides["BUY"], True), (sides["SELL"], False)))
            books[s] = {"bids": bids, "asks": asks}
            if bids and asks:
                self.mark[s] = (bids[0][0] + asks[0][0]) * self.tick[s]
        reserved, buys = dict.fromkeys(books, 0), dict.fromkeys(books, 0)
        held, orders = 0, []
        for oid, (s, side, price, bid) in self.orders.items():
            ticks = price // self.tick[s]
            queue = self.queues[s][side][ticks]
            qty, ahead = queue[bid], 0
            for other, volume in queue.items():
                if other == bid:
                    break
                ahead += volume
            if side == "BUY":
                held += qty * (price + (price + 1999) // 2000)
                buys[s] += qty
            else:
                reserved[s] += qty
            orders.append(dict(order_id=oid, book_order_id=bid, symbol=s, side=side,
                               price_ticks=ticks, remaining_lots=qty, ahead_lots=ahead))
        portfolio = dict(cash_kopecks=self.cash, free_cash_kopecks=self.cash-held,
                         reserved_cash_kopecks=held, fees_kopecks=self.fees,
                         positions=self.positions.copy(), reserved_positions=reserved,
                         pending_buys=buys, free_positions={s:q-reserved[s] for s,q in self.positions.items()})
        value = 2*self.cash + sum(q*self.mark[s] for s,q in self.positions.items())
        _check(value == int(step["value_half_kopecks"]), "Расхождение оценки портфеля")
        pending = sorted(self.pending.values(), key=lambda p:(p["arrival_step"],p["decision_step"]))
        obs = dict(session_id=self.meta["session_id"], step=event["step"], cutoff_seq=event["seq"],
                   sim_at=event["sim_at"], policy_seed=int(step["policy_seed"]),
                   books=books, price_bands=deepcopy(self.bands), portfolio=portfolio,
                   pending=deepcopy(pending), news=self.news, reports=self.reports,
                   trades=[v for v in self.changes if v["event_type"] == "TRADE"],
                   book_events=self.changes, open_orders=orders, value_half_kopecks=value)
        self.changes, self.reports, self.news = [], [], []
        return obs


def _scan(source):
    meta = json.load(source("meta.json"))
    manifest = json.load(source("manifest.json"))
    _check(manifest["session_id"] == meta["session_id"], "Другая сессия в манифесте")
    reader = _Reader(meta)
    market, own, news, steps = (csv.DictReader(source(k+".csv"))
                                 for k in ("market", "own", "news", "steps"))
    events = heapq.merge(_events(market, manifest), _events(own, manifest),
                         key=lambda r:r["seq"])
    count = 0
    prev = None
    closed = False
    for seq, row in enumerate(events, 1):
        _check(not closed and row["seq"] == seq, f"Нарушен seq {seq}")
        kind = row["event_type"]
        if kind in ("ADD", "CANCEL", "TRADE"):
            reader.book(row)
        elif kind == "BAND":
            reader.bands[row["symbol"]] = [row["low_ticks"], row["high_ticks"]]
        elif kind == "NEWS":
            item = next(news, None)
            _check(item and item["news_id"] == row["news_id"] and int(item["seq"]) == seq
                   and item["session_id"] == meta["session_id"], "Ошибка ссылки на новость")
            item["seq"] = seq
            for field in ("mentioned_symbols", "mentioned_sectors"):
                item[field] = json.loads(item[field])
            reader.news.append(item)
        elif kind.startswith("OWN_"):
            reader.report(row)
            if kind == "OWN_INTENT":
                _check(prev and prev[1] == row["command"] and prev[0]["step"] == row["step"]
                       and prev[0]["policy_seed"] == row["policy_seed"]
                       and prev[0]["cutoff_seq"] == row["cutoff_seq"],
                       "Журнал команд не совпадает с действием")
        elif kind == "FIXING":
            reader.fixings[row["symbol"]] = row["price_kopecks"]
        elif kind == "SNAPSHOT":
            step = next(steps, None)
            _check(step and step["episode_id"] == manifest["stream_id"] and
                   count == row["step"] == int(step["step"]) and
                   int(step["cutoff_seq"]) == seq, "Неверная граница наблюдения")
            obs = reader.snapshot(row, step)
            if prev:
                _check(not prev[3] and prev[2] == obs["value_half_kopecks"]-prev[0]["value_half_kopecks"],
                       "Неверная награда")
                yield prev
            prev = (obs, json.loads(step["action"]), int(step["reward_half_kopecks"]), bool(int(step["terminal"])))
            count += 1
        elif kind == "CLOSE":
            _check(seq == manifest["cutoff_seq"], "Неверная граница закрытия")
            closed = True
    _check(closed and prev and prev[3] and count == meta["duration_s"] and
           not next(steps, None) and not next(news, None), "Неполная сессия")
    _check(not any(side for sides in reader.queues.values() for side in sides.values())
           and not reader.orders and not reader.pending and not any(reader.positions.values())
           and 2*reader.cash == prev[0]["value_half_kopecks"] + prev[2], "Расхождение на закрытии")
    result = json.load(source("result.json"))
    _check(reader.cash == result["final_kopecks"] and reader.fees == result["fees_kopecks"],
           "Расхождение итоговой выписки")
    yield prev


def transitions(path, policy="context"):
    """Поток (obs, action, reward_half_kopecks, terminal) из одного дня.

    Срез фиксируется по cutoff_seq. Действие, награда и терминальный флаг
    выдаются отдельно от obs. Следующий срез используется для сверки награды.
    Поддерживаются ZIP дня, распакованный день и каталог отдельной траектории.
    """
    path = Path(path)
    with ExitStack() as stack:
        if path.is_file():
            archive = stack.enter_context(ZipFile(path))
            choices = [p[:-9] for p in archive.namelist()
                       if p.endswith("/"+policy+"/meta.json") or p == policy+"/meta.json"]
            _check(len(choices)==1, f"Не найдена единственная траектория {policy}")
            def source(name):
                return stack.enter_context(io.TextIOWrapper(archive.open(choices[0]+name),
                                                            encoding="utf-8-sig", newline=""))
        else:
            if not (path/"meta.json").is_file():
                path = path / policy
            def source(name):
                return stack.enter_context((path/name).open(encoding="utf-8-sig", newline=""))
        yield from _scan(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--policy", default="context")
    args = parser.parse_args()
    reward = messages = trades = 0
    for obs, action, delta, done in transitions(args.path, args.policy):
        reward += delta
        messages += len(obs["news"])
        trades += len(obs["trades"])
    print(f"Шагов {obs['step']+1}, новостей {messages}, сделок до последнего среза {trades}, "
          f"изменение капитала {reward / 200:+.2f} ₽")
