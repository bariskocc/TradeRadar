"""CHS — CHoCH + Sweep + FVG (06.12.2026, kullanici). Saf hesap motoru; CRT'den bagimsiz.

Olcum modu: sinyal / Telegram yok, sonuc siteden izlenir (app/chs_scanner.py, /chs).
Kural `tmp/tmp_choch_sweep_bt.py` `run_model(reclaim=1)` + `nearB` kolu ile birebir (tmp/tmp_chs_check.py dogrular):

  1. Yapi: 5/5 pivot; kapanis kirilmamis son swing'in otesinde = kirilim, onceki trend tersse CHoCH.
  2. CHoCH'tan SONRA olusmus, teyitli en guncel ic dip (LONG) / tepe (SHORT) supurulur: fitil otesine, kapanis
     iceride. Otesinde kapanirsa 1 mum icinde geri kapanis da sweep sayilir (RECLAIM); gelmezse o seviye yanar,
     bir sonraki ic pivot beklenir.
  3. Sweep'ten sonra olusan ilk FVG'nin (sol mumu sweep mumundan once olmayan) yakin kenarina limit emir.
  4. Stop = sweep'ten FVG'ye kadar gorulen en uc fiyat; hedef = CHoCH mumundan sweep'e kadar en uc fiyat.
  5. Dolmadan CHoCH oncesi uc kirilirsa ya da (FVG'den once) hedef alinirsa setup biter; her asama 100 mum.
  6. Emir: 100 mum icinde dolmazsa sure doldu; dolmadan hedef = "missed"; dolum mumunda yalniz SL;
     ayni mumda SL + TP -> SL.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

SWING = 5
EXPIRY = 100
RECLAIM = 1
EMA_SPAN = 20

FINAL_STATUSES = ("win", "loss", "missed", "expired")


def pivots(h: np.ndarray, l: np.ndarray, n: int = SWING):
    """ph[i] / pl[i]: i. mumda teyit edilen pivot (i - n mumunun degeri), yoksa nan."""
    N = len(h)
    ph = np.full(N, np.nan)
    pl = np.full(N, np.nan)
    for i in range(2 * n, N):
        c = i - n
        if h[c] > h[c - n:c].max() and h[c] >= h[c + 1:i + 1].max():
            ph[i] = h[c]
        if l[c] < l[c - n:c].min() and l[c] <= l[c + 1:i + 1].min():
            pl[i] = l[c]
    return ph, pl


def detect(df: pd.DataFrame) -> tuple[list[dict], dict]:
    """KAPANMIS 15m mumlardan emirleri ve yonlerin son durumunu (radar) cikar.

    Donen emir: direction, zamanlar (mum ACILIS zamani, UTC), seviyeler, `fvg_i` (df icindeki indeks).
    Durum: {1|-1: None | dict(stage, ...)} + "trend".
    """
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    idx = df.index
    N = len(c)
    ph, pl = pivots(h, l, SWING)

    sh = sl_ = math.nan
    sh_bar = sl_bar = -1
    h_cross = l_cross = False
    trend = 0
    piv_hi: list[tuple[int, int, float]] = []   # (teyit_i, pivot_i, fiyat)
    piv_lo: list[tuple[int, int, float]] = []
    setups: dict[int, dict | None] = {1: None, -1: None}
    orders: list[dict] = []

    for i in range(N):
        if not math.isnan(ph[i]):
            sh, sh_bar, h_cross = ph[i], i - SWING, False
            piv_hi.append((i, i - SWING, ph[i]))
        if not math.isnan(pl[i]):
            sl_, sl_bar, l_cross = pl[i], i - SWING, False
            piv_lo.append((i, i - SWING, pl[i]))

        new = []
        if not math.isnan(sh) and not h_cross and c[i] > sh:
            h_cross = True
            if trend == -1:
                seg = l[sh_bar:i + 1]
                new.append((1, sh, float(seg.min()), sh_bar))
            trend = 1
        if not math.isnan(sl_) and not l_cross and c[i] < sl_:
            l_cross = True
            if trend == 1:
                seg = h[sl_bar:i + 1]
                new.append((-1, sl_, float(seg.max()), sl_bar))
            trend = -1
        for d, lvl, stop, sw_i in new:
            setups[d] = dict(d=d, choch_i=i, choch=lvl, stop=stop, sw_i=sw_i, stage="sweep", used=set(), t0=i,
                             pend=None)

        for d in (1, -1):
            s = setups[d]
            if s is None or i <= s["choch_i"]:
                continue
            if (l[i] <= s["stop"]) if d == 1 else (h[i] >= s["stop"]):
                setups[d] = None                       # CHoCH oncesi uc kirildi
                continue
            if s["stage"] == "sweep":
                if i - s["t0"] > EXPIRY:
                    setups[d] = None
                    continue
                piv = piv_lo if d == 1 else piv_hi
                cand = None
                for conf_i, p_i, p in reversed(piv):
                    if conf_i >= i:
                        continue
                    if p_i <= s["choch_i"]:
                        break
                    if p_i in s["used"]:
                        continue
                    cand = (p_i, p)
                    break
                pend = s["pend"]
                if pend is not None:
                    p_i, p, bi, ext = pend
                    ext = min(ext, l[i]) if d == 1 else max(ext, h[i])
                    if (c[i] > p) if d == 1 else (c[i] < p):
                        tgt = float(h[s["choch_i"]:i + 1].max()) if d == 1 else float(l[s["choch_i"]:i + 1].min())
                        s.update(stage="fvg", sweep_i=bi, liq=p, liq_i=p_i, tgt=tgt, sweep_ext=ext, t0=i, pend=None)
                        continue
                    if i - bi >= RECLAIM:
                        s["pend"] = None
                        s["used"].add(p_i)
                    else:
                        s["pend"] = (p_i, p, bi, ext)
                    continue
                if cand is not None:
                    p_i, p = cand
                    beyond = l[i] < p if d == 1 else h[i] > p
                    inside = c[i] > p if d == 1 else c[i] < p
                    if beyond and inside:
                        tgt = float(h[s["choch_i"]:i + 1].max()) if d == 1 else float(l[s["choch_i"]:i + 1].min())
                        s.update(stage="fvg", sweep_i=i, liq=p, liq_i=p_i, tgt=tgt,
                                 sweep_ext=(l[i] if d == 1 else h[i]), t0=i)
                    elif beyond and RECLAIM > 0:
                        s["pend"] = (p_i, p, i, l[i] if d == 1 else h[i])
                    elif beyond:
                        s["used"].add(p_i)
            elif s["stage"] == "fvg":
                s["sweep_ext"] = min(s["sweep_ext"], l[i]) if d == 1 else max(s["sweep_ext"], h[i])
                if (h[i] >= s["tgt"]) if d == 1 else (l[i] <= s["tgt"]):
                    setups[d] = None                   # FVG olusmadan hedef alindi
                    continue
                if i - s["t0"] > EXPIRY:
                    setups[d] = None
                    continue
                if i - 2 >= s["sweep_i"]:
                    if d == 1 and l[i] > h[i - 2]:
                        lo_, hi_ = h[i - 2], l[i]
                    elif d == -1 and h[i] < l[i - 2]:
                        lo_, hi_ = h[i], l[i - 2]
                    else:
                        continue
                    entry = hi_ if d == 1 else lo_
                    stop = s["sweep_ext"]
                    setups[d] = None
                    if (entry - stop) * d <= 0 or (s["tgt"] - entry) * d <= 0:
                        continue                       # gecersiz seviye (backtest "invalid")
                    orders.append(dict(
                        direction=d, fvg_i=i,
                        swing_time=idx[s["sw_i"]], choch_time=idx[s["choch_i"]], choch_level=float(s["choch"]),
                        pre_choch_extreme=float(s["stop"]),
                        liq_time=idx[s["liq_i"]], liq_level=float(s["liq"]),
                        sweep_time=idx[s["sweep_i"]], fvg_time=idx[i],
                        fvg_low=float(lo_), fvg_high=float(hi_),
                        entry=float(entry), sl=float(stop), tp=float(s["tgt"]),
                        rr=float((s["tgt"] - entry) * d / ((entry - stop) * d)),
                    ))

    state = {"trend": trend}
    for d in (1, -1):
        s = setups[d]
        if s is None:
            state[d] = None
            continue
        st = {"stage": s["stage"] if s["pend"] is None else "reclaim", "choch_time": idx[s["choch_i"]],
              "choch_level": float(s["choch"]), "pre_choch_extreme": float(s["stop"])}
        if s["stage"] == "sweep":
            piv = piv_lo if d == 1 else piv_hi
            liq = next(((p_i, p) for conf_i, p_i, p in reversed(piv)
                        if conf_i < N and p_i > s["choch_i"] and p_i not in s["used"]), None)
            if liq is not None:
                st["liq_time"], st["liq_level"] = idx[liq[0]], float(liq[1])
        else:
            st.update(sweep_time=idx[s["sweep_i"]], liq_level=float(s["liq"]), tp=float(s["tgt"]),
                      sl=float(s["sweep_ext"]))
        state[d] = st
    return orders, state


def track(h: np.ndarray, l: np.ndarray, start: int, entry: float, sl: float, tp: float, d: int) -> dict:
    """Limit emri `start` mumundan (FVG'den sonraki ilk mum) itibaren KAPANMIS mumlarla izle.

    status: waiting / active / win / loss / missed (dolmadan hedef) / expired (EXPIRY mumda dolmadi).
    `fill_i` / `exit_i` dizi indeksi (yoksa -1). Backtest `_fwd` ile ayni kurallar.
    """
    N = len(h)
    filled = -1
    for i in range(start, N):
        if filled < 0:
            if i - start > EXPIRY:
                return dict(status="expired", fill_i=-1, exit_i=i - 1, r=0.0)
            touch = l[i] <= entry if d == 1 else h[i] >= entry
            if touch:
                filled = i
                if (l[i] <= sl) if d == 1 else (h[i] >= sl):     # dolum mumunda yalniz SL
                    return dict(status="loss", fill_i=i, exit_i=i, r=-1.0)
                continue
            if (h[i] >= tp) if d == 1 else (l[i] <= tp):
                return dict(status="missed", fill_i=-1, exit_i=i, r=0.0)
        else:
            if (l[i] <= sl) if d == 1 else (h[i] >= sl):
                return dict(status="loss", fill_i=filled, exit_i=i, r=-1.0)
            if (h[i] >= tp) if d == 1 else (l[i] <= tp):
                return dict(status="win", fill_i=filled, exit_i=i, r=(tp - entry) * d / ((entry - sl) * d))
    if filled >= 0:
        return dict(status="active", fill_i=filled, exit_i=-1, r=0.0)
    return dict(status="waiting", fill_i=-1, exit_i=-1, r=0.0)


def ema_dir(d1: pd.DataFrame, asof: pd.Timestamp) -> int:
    """`asof` aninda KAPANMIS 1D mumlarla EMA20 yonu: +1 kapanis ustunde, -1 altinda, 0 veri yetersiz."""
    if d1 is None or d1.empty:
        return 0
    ends = d1.index + pd.Timedelta(hours=24)
    closed = d1[ends <= asof]
    if len(closed) < EMA_SPAN + 1:
        return 0
    ema = closed["close"].ewm(span=EMA_SPAN, adjust=False).mean().iloc[-1]
    return 1 if float(closed["close"].iloc[-1]) > float(ema) else -1
