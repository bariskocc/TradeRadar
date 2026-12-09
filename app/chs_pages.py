"""CHS sayfalari (06.12.2026): /chs?view=signals|radar|stats -- veri hazirlama. Motor: app/chs_engine.py, besleme app/chs_scanner.py.

Olcum modu: sinyal / Telegram yok. R duz TP/SL (kismi kar / BE yok), dolmayan emir 0R ve R ortalamasina girmez.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app import chs_scanner
from app.exchange import from_display_symbol, session_symbols, to_display_symbol, market_of

TSI = timedelta(hours=3)
MARKET_LABELS = {"crypto": "Crypto (BTC/ETH)", "fx": "FX", "metal": "Metal", "index": "Index", "oil": "Oil"}
STATUS_META = {
    "waiting": ("Waiting entry", "bg-amber-500/15 text-amber-400"),
    "active": ("Active", "bg-blue-500/15 text-blue-400"),
    "win": ("TP", "bg-green-500/15 text-green-400"),
    "loss": ("SL", "bg-red-500/15 text-red-400"),
    "missed": ("TP before fill", "bg-gray-500/15 text-gray-400"),
    "expired": ("Expired", "bg-gray-500/15 text-gray-500"),
}
STAGE_LABELS = {"sweep": "Waiting sweep", "reclaim": "Swept · waiting reclaim close", "fvg": "Swept · waiting FVG"}


def tsi(dt) -> str:
    if dt is None:
        return "—"
    if getattr(dt, "tzinfo", None) is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return (dt + TSI).strftime("%d.%m %H:%M")


def week_start_utc(now: datetime | None = None) -> datetime:
    """Bu haftanin Pazartesi 00:00 TSİ'si (UTC naive)."""
    now = (now or datetime.now(timezone.utc)).replace(tzinfo=None) + TSI
    mon = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    return mon - TSI


def _last_price(store, raw: str) -> float | None:
    try:
        df = store.get_df(raw, "15m")
        return float(df["close"].iloc[-1]) if df is not None and not df.empty else None
    except Exception:
        return None


def signal_rows(rows, store) -> list[dict]:
    out = []
    for r in rows:
        d = 1 if r.direction == "LONG" else -1
        risk = (r.entry - r.sl) * d
        price = _last_price(store, r.raw_symbol) if r.status in ("waiting", "active") else None
        live_r = dist_r = None
        if price is not None and risk > 0:
            if r.status == "active":
                live_r = (price - r.entry) * d / risk
            else:
                dist_r = (price - r.entry) * d / risk
        label, cls = STATUS_META.get(r.status, (r.status, "bg-gray-500/15 text-gray-400"))
        out.append(dict(
            id=r.id, symbol=r.symbol, raw=r.raw_symbol, market=r.market, market_label=MARKET_LABELS.get(r.market, r.market),
            direction=r.direction, status=r.status, status_label=label, status_cls=cls,
            ema=r.ema_dir, ema_ok=r.ema_ok, backfill=r.backfill,
            choch=tsi(r.choch_time), sweep=tsi(r.sweep_time), liq=tsi(r.liq_time), fvg=tsi(r.fvg_time),
            filled=tsi(r.filled_at) if r.filled_at else None, closed=tsi(r.closed_at) if r.closed_at else None,
            entry=r.entry, sl=r.sl, tp=r.tp, rr=r.rr, price=price, live_r=live_r, dist_r=dist_r,
            result_r=r.result_r if r.status in ("win", "loss") else None,
            choch_level=r.choch_level, liq_level=r.liq_level, fvg_low=r.fvg_low, fvg_high=r.fvg_high,
        ))
    return out


def agg(rows) -> dict:
    """Siparis kumesi ozeti. WR = W / (W + L); R yalniz sonuclanan islemlerden."""
    w = sum(1 for r in rows if r.status == "win")
    l_ = sum(1 for r in rows if r.status == "loss")
    act = sum(1 for r in rows if r.status == "active")
    wait = sum(1 for r in rows if r.status == "waiting")
    missed = sum(1 for r in rows if r.status == "missed")
    expired = sum(1 for r in rows if r.status == "expired")
    total = sum((r.result_r or 0.0) for r in rows if r.status in ("win", "loss"))
    n_res = w + l_
    filled = n_res + act
    decided_fill = filled + missed + expired
    return dict(
        n=len(rows), wins=w, losses=l_, active=act, waiting=wait, missed=missed, expired=expired, filled=filled,
        win_rate=(w / n_res * 100) if n_res else None,
        total_r=round(total, 2) if n_res else None,
        avg_r=round(total / n_res, 3) if n_res else None,
        fill_rate=(filled / decided_fill * 100) if decided_fill else None,
        avg_rr=(sum(r.rr for r in rows) / len(rows)) if rows else None,
    )


def _rr_band(rr: float) -> str:
    if rr < 1:
        return "< 1"
    if rr < 2:
        return "1 – 2"
    if rr < 3:
        return "2 – 3"
    return "≥ 3"


def _group(rows, keyfn, order=None) -> list[dict]:
    groups: dict = {}
    for r in rows:
        groups.setdefault(keyfn(r), []).append(r)
    keys = order if order is not None else sorted(groups)
    return [dict(label=k, **agg(groups[k])) for k in keys if k in groups]


def build_stats(rows) -> dict:
    ema_ok = [r for r in rows if r.ema_ok]
    weeks = {}
    for r in rows:
        if r.status in ("win", "loss") and r.closed_at is not None:
            wk = week_start_utc(r.closed_at.replace(tzinfo=timezone.utc) if r.closed_at.tzinfo is None else r.closed_at)
            weeks.setdefault(wk, []).append(r)
    week_rows = [dict(label=(k + TSI).strftime("%d.%m"), unfiltered=agg(v), ema=agg([x for x in v if x.ema_ok]))
                 for k, v in sorted(weeks.items(), reverse=True)]

    def both(keyfn, order=None):
        a = {g["label"]: g for g in _group(rows, keyfn, order)}
        b = {g["label"]: g for g in _group(ema_ok, keyfn, order)}
        keys = order if order is not None else sorted(a)
        return [dict(label=k, unfiltered=a.get(k), ema=b.get(k)) for k in keys if k in a]

    return dict(
        total=agg(rows), total_ema=agg(ema_ok),
        ema_split=_group(rows, lambda r: "With 1D EMA20" if r.ema_ok else
                         ("No EMA data" if r.ema_dir == 0 else "Against 1D EMA20"),
                         ["With 1D EMA20", "Against 1D EMA20", "No EMA data"]),
        by_market=both(lambda r: MARKET_LABELS.get(r.market, r.market), list(MARKET_LABELS.values())),
        by_dir=both(lambda r: r.direction, ["LONG", "SHORT"]),
        by_rr=both(lambda r: _rr_band(r.rr), ["< 1", "1 – 2", "2 – 3", "≥ 3"]),
        by_origin=both(lambda r: "Backfill (before start)" if r.backfill else "Live",
                       ["Live", "Backfill (before start)"]),
        by_symbol=sorted(both(lambda r: r.symbol), key=lambda g: -(g["unfiltered"]["total_r"] or 0)),
        weeks=week_rows,
    )


def universe() -> list[str]:
    return list(chs_scanner.CHS_CRYPTO) + session_symbols()


def radar_rows(open_counts: dict) -> list[dict]:
    out = []
    for raw in universe():
        disp = to_display_symbol(raw)
        st = chs_scanner.RADAR.get(disp)
        row = dict(symbol=disp, market=market_of(raw), market_label=MARKET_LABELS.get(market_of(raw), market_of(raw)),
                   has=st is not None, waiting=open_counts.get((disp, "waiting"), 0),
                   active=open_counts.get((disp, "active"), 0))
        if st:
            state = st["state"]
            row.update(trend={1: "LONG", -1: "SHORT"}.get(state.get("trend"), "—"),
                       last_bar=tsi(st["last_bar"]), last_close=st["last_close"], updated=tsi(st["updated"]),
                       bars=st["bars"])
            for d, name in ((1, "long"), (-1, "short")):
                s = state.get(d)
                if s is None:
                    row[name] = None
                    continue
                row[name] = dict(
                    stage=STAGE_LABELS.get(s["stage"], s["stage"]), stage_key=s["stage"], choch=tsi(s["choch_time"]),
                    choch_level=s["choch_level"], invalid=s["pre_choch_extreme"],
                    liq_level=s.get("liq_level"), liq_time=tsi(s.get("liq_time")) if s.get("liq_time") is not None else None,
                    tp=s.get("tp"), sl=s.get("sl"),
                )
        out.append(row)
    rank = {"fvg": 0, "reclaim": 1, "sweep": 2}

    def key(r):
        stages = [r[n]["stage_key"] for n in ("long", "short") if r.get(n)]
        best = min((rank.get(s, 3) for s in stages), default=4)
        return (0 if (r["waiting"] or r["active"]) else 1, best, r["symbol"])
    out.sort(key=key)
    return out


def parse_symbol(display: str) -> str:
    return from_display_symbol(display)[0]
