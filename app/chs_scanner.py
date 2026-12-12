"""CHS -- CHoCH + Sweep + FVG besleyicisi (06.12.2026, kullanici). OLCUM MODU: sinyal / Telegram / CRT etkisi yok.

Her 15m kapanisinda (market_data._processor_loop -> `schedule`) evren sembolunun KAPANMIS 15m serisi
(Charts'in disk/REST gecmisi + store; `charts.history_df`) app/chs_engine.py ile bastan hesaplanir:
  - yeni emir -> `chs_signals` satiri (1D EMA20 yonu emir aninda etiketlenir, filtre DEGIL)
  - kesinlesmemis her satir kendi seviyeleriyle FVG mumundan itibaren yeniden izlenir (`chs_engine.track`);
    sonuc kesinlesince satir donar
  - radar durumu bellekte (`RADAR`)
Hesap thread'de (event loop bloklanmaz), sembol basina ayni anda tek gorev. Hata yutulur, CRT akisi etkilenmez.
Evren: BTC/ETH + FX/metal/endeks/petrol (kullanici 06.12; altcoin yok).
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import select

from app import chs_engine as eng
from app.database import async_session
from app.exchange import is_session_symbol, market_of, to_display_symbol
from app.models import ChsSignal

log = logging.getLogger(__name__)

CHS_ENABLED = False   # 09.12 (kullanici): CHS kapatildi, market_data cagrisi da yorumda
CHS_CRYPTO = ("BTC-USDT", "ETH-USDT")
MAX_BARS = 3000                       # hesap penceresi (~31 gun 15m)
BAR = pd.Timedelta(minutes=15)

RADAR: dict[str, dict] = {}           # display_symbol -> durum
_RUNNING: set[str] = set()
_STARTED_AT = datetime.now(timezone.utc)
_LAST_RUN: dict[str, datetime] = {}
_LAST_BAR: dict[str, pd.Timestamp] = {}   # raw -> son hesaplanan kapanmis mum (surec ici)


def is_chs_symbol(raw: str) -> bool:
    return raw in CHS_CRYPTO or is_session_symbol(raw)


def _naive(ts) -> datetime | None:
    if ts is None:
        return None
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t.to_pydatetime()


def _utc(dt: datetime | None) -> pd.Timestamp | None:
    if dt is None:
        return None
    t = pd.Timestamp(dt)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def schedule(raw: str, store) -> None:
    """15m kapanisindan cagrilir; beklemez (arka plan gorevi)."""
    if not CHS_ENABLED or not is_chs_symbol(raw) or raw in _RUNNING:
        return
    _RUNNING.add(raw)
    task = asyncio.create_task(_run(raw, store))
    task.add_done_callback(lambda _t: _RUNNING.discard(raw))


def _closed_15m(df: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    df = df[df.index + BAR <= now]
    return df.tail(MAX_BARS)


def _daily(store, raw: str) -> pd.DataFrame:
    try:
        d1 = store.get_df(raw, "1d")
        return d1[["open", "high", "low", "close"]].astype(float) if d1 is not None and not d1.empty else d1
    except Exception:
        return pd.DataFrame()


def _compute(df: pd.DataFrame, d1: pd.DataFrame, open_rows: list[dict]) -> tuple[list[dict], dict, dict]:
    """Thread'de: emirleri bul + EMA etiketi; acik satirlari izle. (yeni_emirler, durum, {id: takip})."""
    orders, state = eng.detect(df)
    for o in orders:
        o["ema_dir"] = eng.ema_dir(d1, o["fvg_time"] + BAR)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    idx = df.index
    tracked: dict = {}
    for r in open_rows:
        ft = _utc(r["fvg_time"])
        pos = idx.searchsorted(ft)
        if pos >= len(idx) or idx[pos] != ft:
            continue                       # FVG mumu pencere disinda: dokunma
        tracked[r["key"]] = eng.track(h, l, pos + 1, r["entry"], r["sl"], r["tp"], r["d"])
    for o in orders:
        tracked[_key(o["direction"], o["choch_time"], o["sweep_time"])] = eng.track(
            h, l, o["fvg_i"] + 1, o["entry"], o["sl"], o["tp"], o["direction"])
    return orders, state, tracked


def _key(d: int, choch_time, sweep_time) -> tuple:
    return (d, _naive(choch_time), _naive(sweep_time))


async def _run(raw: str, store) -> None:
    from app import charts
    try:
        try:
            from app.market_data import market_data
            boot = market_data.status().get("bootstrap_done_at") is not None
        except Exception:
            boot = True
        now = pd.Timestamp.now(tz="UTC")
        df = _closed_15m(await charts.history_df(store, raw, "15m", boot), now)
        if df is None or len(df) < 50:
            return
        d1 = _daily(store, raw)
        display = to_display_symbol(raw)
        market = market_of(raw)
        async with async_session() as db:
            rows = list((await db.execute(select(ChsSignal).where(ChsSignal.symbol == display))).scalars().all())
            by_key = {_key(1 if r.direction == "LONG" else -1, r.choch_time, r.sweep_time): r for r in rows}
            open_rows = [dict(key=k, fvg_time=r.fvg_time, entry=r.entry, sl=r.sl, tp=r.tp,
                              d=1 if r.direction == "LONG" else -1)
                         for k, r in by_key.items() if r.status not in eng.FINAL_STATUSES]
            orders, state, tracked = await asyncio.to_thread(_compute, df, d1, open_rows)
            nowdt = datetime.now(timezone.utc)
            idx = df.index
            prev_last = _LAST_BAR.get(raw)
            for o in orders:
                k = _key(o["direction"], o["choch_time"], o["sweep_time"])
                if k in by_key:
                    continue
                # Pencere kaydikca baslangictaki trend durumu degisir ve ESKI zamanli "yeni" emir dogabilir:
                # surecin ilk hesabindan sonra yalniz son hesaptan sonra olusan FVG'ler eklenir.
                if prev_last is not None and o["fvg_time"] <= prev_last:
                    continue
                ed = int(o["ema_dir"])
                row = ChsSignal(
                    symbol=display, raw_symbol=raw, market=market,
                    direction="LONG" if o["direction"] == 1 else "SHORT",
                    swing_time=_naive(o["swing_time"]), choch_time=_naive(o["choch_time"]),
                    choch_level=o["choch_level"], liq_time=_naive(o["liq_time"]), liq_level=o["liq_level"],
                    sweep_time=_naive(o["sweep_time"]), fvg_time=_naive(o["fvg_time"]),
                    fvg_low=o["fvg_low"], fvg_high=o["fvg_high"],
                    entry=o["entry"], sl=o["sl"], tp=o["tp"], rr=round(o["rr"], 3),
                    ema_dir=ed, ema_ok=bool(ed == o["direction"]), status="waiting",
                    backfill=bool(_utc(_naive(o["fvg_time"])) + BAR < pd.Timestamp(_STARTED_AT)),
                    created_at=nowdt, updated_at=nowdt,
                )
                db.add(row)
                by_key[k] = row
                log.info("CHS NEW %s %s entry=%s sl=%s tp=%s rr=%.2f ema=%s%s", display, row.direction,
                         row.entry, row.sl, row.tp, o["rr"], ed, " (backfill)" if row.backfill else "")
            for k, t in tracked.items():
                row = by_key.get(k)
                if row is None or row.status in eng.FINAL_STATUSES:
                    continue
                st = t["status"]
                filled_at = _naive(idx[t["fill_i"]]) if t["fill_i"] >= 0 else None
                closed_at = _naive(idx[t["exit_i"]] + BAR) if st in eng.FINAL_STATUSES and t["exit_i"] >= 0 else None
                if st != row.status or filled_at != row.filled_at:
                    if st != row.status:
                        log.info("CHS %s %s %s -> %s%s", display, row.direction, row.status, st,
                                 f" {t['r']:+.2f}R" if st in ("win", "loss") else "")
                    row.status = st
                    row.filled_at = filled_at
                    row.closed_at = closed_at
                    row.result_r = round(t["r"], 3) if st in ("win", "loss") else (0.0 if st in eng.FINAL_STATUSES else None)
                    row.updated_at = nowdt
            await db.commit()
        RADAR[display] = dict(symbol=display, market=market, state=state, last_close=float(df["close"].iloc[-1]),
                              last_bar=_naive(df.index[-1]), bars=len(df), updated=datetime.now(timezone.utc))
        _LAST_RUN[raw] = datetime.now(timezone.utc)
        _LAST_BAR[raw] = df.index[-1]
    except Exception:
        log.exception("CHS hesap hatasi %s", raw)
