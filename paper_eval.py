"""Грубая бумажная оценка стратегии против стаканов записанной траектории.

IOC исполняется по видимому top-of-book без влияния на чужие заявки.
Это не биржа, но удобно сравнивать варианты локально.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from zipfile import ZipFile

from read_market import transitions


def _load_strategy(path: Path):
    spec = importlib.util.spec_from_file_location("student_strategy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fee(price_kopecks: int, qty: int) -> int:
    return (price_kopecks * qty * 5 + 9999) // 10000


def _reserve_unit(price: int) -> int:
    return price + (price + 1999) // 2000


def _mark_value(cash: int, positions: dict, mid2: dict) -> int:
    return 2 * cash + sum(q * mid2[s] for s, q in positions.items())


def _mids(obs, ticks):
    out = {}
    for s, tick in ticks.items():
        book = obs["books"][s]
        if book["bids"] and book["asks"]:
            out[s] = tick * (book["bids"][0][0] + book["asks"][0][0])
        elif book["bids"]:
            out[s] = 2 * tick * book["bids"][0][0]
        elif book["asks"]:
            out[s] = 2 * tick * book["asks"][0][0]
        else:
            out[s] = 2 * tick * obs["price_bands"].get(s, [0, 0])[0]
    return out


def _apply_place(cmd, cash, positions, books, ticks, resting):
    """IOC сразу; DAY — грубо: BUY на bid через 8с, SELL на ask через 5с."""
    if cmd["type"] == "CANCEL":
        oid = cmd.get("order_id")
        resting.pop(oid, None)
        return cash, positions, False
    if cmd["type"] != "PLACE":
        return cash, positions, False
    s, side, qty = cmd["symbol"], cmd["side"], int(cmd["qty_lots"])
    if qty <= 0:
        return cash, positions, False
    book = books[s]
    price_ticks = int(cmd["price_ticks"])
    tif = cmd.get("tif", "IOC")
    if tif == "DAY":
        oid = f"p{len(resting)+1}_{s}_{side}"
        resting[oid] = {
            "symbol": s, "side": side, "qty": qty,
            "price_ticks": price_ticks, "age": 0, "order_id": oid,
        }
        return cash, positions, False
    levels = book["asks"] if side == "BUY" else book["bids"]
    if not levels:
        return cash, positions, False
    remain = qty
    filled_any = False
    for best, avail in levels:
        if remain <= 0:
            break
        if side == "BUY" and best > price_ticks:
            break
        if side == "SELL" and best < price_ticks:
            break
        take = min(remain, avail)
        if side == "SELL":
            take = min(take, positions.get(s, 0))
        if take <= 0:
            break
        price = best * ticks[s]
        if side == "BUY":
            affordable = 0
            while affordable < take:
                nxt = affordable + 1
                if price * nxt + _fee(price, nxt) > cash:
                    break
                affordable = nxt
            take = affordable
            if take <= 0:
                break
            fee = _fee(price, take)
            cash -= price * take + fee
            positions[s] = positions.get(s, 0) + take
        else:
            fee = _fee(price, take)
            cash += price * take - fee
            positions[s] -= take
        remain -= take
        filled_any = True
    return cash, positions, filled_any


def _age_resting(resting, cash, positions, books, ticks):
    filled = 0
    done = []
    for oid, o in resting.items():
        o["age"] += 1
        s, side = o["symbol"], o["side"]
        book = books[s]
        wait = 8 if side == "BUY" else 5
        if o["age"] < wait:
            continue
        if side == "BUY" and book["bids"] and o["price_ticks"] >= book["bids"][0][0]:
            price = o["price_ticks"] * ticks[s]
            qty = o["qty"]
            fee = _fee(price, qty)
            cost = price * qty + fee
            if cost <= cash:
                cash -= cost
                positions[s] = positions.get(s, 0) + qty
                filled += 1
                done.append(oid)
        elif side == "SELL" and book["asks"] and o["price_ticks"] <= book["asks"][0][0]:
            qty = min(o["qty"], positions.get(s, 0))
            if qty > 0:
                price = o["price_ticks"] * ticks[s]
                fee = _fee(price, qty)
                cash += price * qty - fee
                positions[s] -= qty
                filled += 1
            done.append(oid)
        elif o["age"] > 40:
            done.append(oid)
    for oid in done:
        resting.pop(oid, None)
    return cash, positions, filled


def paper_day(day: Path, strategy_path: Path, policy: str = "context"):
    mod = _load_strategy(strategy_path)
    with ZipFile(day) as z:
        base = [p for p in z.namelist() if p.endswith(f"/{policy}/meta.json")][0][:-9]
        meta = json.loads(z.read(base + "meta.json"))
    ticks = {s: meta["instruments"][s]["tick_size_kopecks"] for s in meta["instruments"]}
    state = mod.init(meta)
    cash = meta["capital_kopecks"]
    positions = {s: 0 for s in ticks}
    start = cash
    last_value = 2 * cash
    fills = 0
    resting = {}
    delayed = None
    t0 = time.perf_counter()
    for obs, _action, _reward, done in transitions(day, policy):
        mid2 = _mids(obs, ticks)
        cash, positions, nfill = _age_resting(resting, cash, positions, obs["books"], ticks)
        fills += nfill
        if delayed is not None:
            cash, positions, ok = _apply_place(delayed, cash, positions, obs["books"], ticks, resting)
            fills += int(ok)
            delayed = None
        reserved_cash = 0
        pending_buys = {s: 0 for s in ticks}
        reserved_pos = {s: 0 for s in ticks}
        open_orders = []
        for o in resting.values():
            px = o["price_ticks"] * ticks[o["symbol"]]
            if o["side"] == "BUY":
                reserved_cash += o["qty"] * _reserve_unit(px)
                pending_buys[o["symbol"]] += o["qty"]
            else:
                reserved_pos[o["symbol"]] += o["qty"]
            open_orders.append({
                "order_id": o["order_id"],
                "symbol": o["symbol"],
                "side": o["side"],
                "price_ticks": o["price_ticks"],
                "remaining_lots": o["qty"],
                "ahead_lots": 0,
            })
        obs = dict(obs)
        obs["portfolio"] = {
            "cash_kopecks": cash,
            "free_cash_kopecks": cash - reserved_cash,
            "reserved_cash_kopecks": reserved_cash,
            "fees_kopecks": 0,
            "positions": positions.copy(),
            "reserved_positions": reserved_pos,
            "pending_buys": pending_buys,
            "free_positions": {s: positions[s] - reserved_pos[s] for s in ticks},
        }
        obs["pending"] = []
        obs["open_orders"] = open_orders
        obs["value_half_kopecks"] = _mark_value(cash, positions, mid2)
        if delayed is None:
            obs["pending"] = []
        cmd, state = mod.act(obs, state)
        if cmd.get("type") != "NOOP":
            delayed = cmd
        last_value = obs["value_half_kopecks"]
        if done:
            # EOD buyback −0.25%
            for s, q in list(positions.items()):
                if q > 0 and mid2.get(s):
                    px = (mid2[s] // 2) * 9975 // 10000
                    fee = _fee(px, q)
                    cash += px * q - fee
                    positions[s] = 0
            last_value = 2 * cash
    elapsed = time.perf_counter() - t0
    pnl_rub = (cash - start) / 100
    return {
        "day": day.name,
        "pnl_rub": pnl_rub,
        "fills": fills,
        "sec": elapsed,
        "final_kopecks": cash,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", type=Path, default=Path("strategy.py"))
    p.add_argument("--days", type=int, default=3)
    p.add_argument("--split", choices=["train", "validation"], default="train")
    p.add_argument("--policy", default="maker")
    args = p.parse_args()
    root = Path(args.split)
    days = sorted(root.glob(f"{args.split}-*.zip"))[: args.days]
    rows = []
    for day in days:
        row = paper_day(day, args.strategy, args.policy)
        rows.append(row)
        print(f"{row['day']}: {row['pnl_rub']:+.2f} ₽  fills={row['fills']}  {row['sec']:.1f}s")
    avg = sum(r["pnl_rub"] for r in rows) / max(1, len(rows))
    print(f"avg {avg:+.2f} ₽ over {len(rows)} days")


if __name__ == "__main__":
    main()
