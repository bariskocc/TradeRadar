"""Pairs sayfasi (29.11, kullanici istegi): motor sinyallerinin PARITE bazinda ozeti -- "BTC'de kac islem acildi,
kac TP / SL / BE, toplam R ne, LONG mu SHORT mu kazandiriyor" tek tabloda; pariteye tiklayinca kirilimlar + islem listesi.

Kurallar Dashboard / Calendar ile ayni: R = `rr_value` (kismi kar dahil, agirlikli), W / L / BE `main._trade_outcome`
(kismi karli BE kapanisi BE), win rate = W / (W + L) -- BE paydaya girmez. Donem filtresi islemin KAPANDIGI ana bakar
(`closed_at`). Acik (dolmus) ve bekleyen sinyaller ayri sayilir, R'ye girmez. Gizli stratejiler (1W, 4H kripto disi)
cagiran tarafindan `_visible_tf()` ile zaten disarida. Saf hesap; DB'yi cagiran okur.
"""
from __future__ import annotations

from datetime import timedelta

from app.signal_calendar import _day

TF_LABELS = {"4h": "4H-15M", "1d": "1D-1H", "1w": "1W-4H", "1h": "1H-5M"}
EXIT_LABELS = {"tp": "TP", "sl": "SL", "be": "BE", "trail": "Trail", "week_close": "Week close"}
MODEL_LABELS = {"cisd": "CISD", "mss": "MSS", "ifvg": "IFVG", "bpr": "BPR", "fvg": "FVG"}
_WAITING = ("waiting_entry", "pending_cisd")
_EPS = 1e-9


def _stats(trades, outcome_fn) -> dict:
    """Kapanmis islem listesinin ozet sayilari (bos liste de doner)."""
    rs = [float(s.rr_value or 0.0) for s in trades]
    outs = [outcome_fn(s) for s in trades]
    wins, losses, be = outs.count("win"), outs.count("loss"), outs.count("breakeven")
    gross_win = sum(r for r in rs if r > _EPS)
    gross_loss = -sum(r for r in rs if r < -_EPS)
    durs = [s.duration_hours for s in trades if s.duration_hours is not None]
    plans = [s.planned_rr for s in trades if s.planned_rr is not None]
    # En uzun ardisik kayip serisi (kapanis sirasiyla; BE seriyi bozmaz, kayip da saymaz).
    streak = best_streak = 0
    for s, o in sorted(zip(trades, outs), key=lambda x: x[0].closed_at or x[0].created_at):
        if o == "loss":
            streak += 1
            best_streak = max(best_streak, streak)
        elif o == "win":
            streak = 0
    n = len(trades)
    return {
        "n": n, "wins": wins, "losses": losses, "be": be,
        "win_rate": round(wins / (wins + losses) * 100, 1) if (wins + losses) else None,
        "total_r": round(sum(rs), 2) if n else None,
        "avg_r": round(sum(rs) / n, 2) if n else None,
        "best": round(max(rs), 2) if n else None,
        "worst": round(min(rs), 2) if n else None,
        # Profit factor = brut kazanc R / brut kayip R (kayip yoksa None, sayfa "∞" yazar).
        "pf": round(gross_win / gross_loss, 2) if gross_loss > _EPS else None,
        "avg_plan_rr": round(sum(plans) / len(plans), 2) if plans else None,
        "avg_hours": round(sum(durs) / len(durs), 1) if durs else None,
        "loss_streak": best_streak,
    }


def _group(trades, key_fn, label_fn, outcome_fn, order=None) -> list[dict]:
    groups: dict = {}
    for s in trades:
        groups.setdefault(key_fn(s), []).append(s)
    keys = list(groups)
    if order:
        keys.sort(key=lambda k: (order.index(k) if k in order else len(order), str(k)))
    else:
        keys.sort(key=lambda k: str(k))
    return [{"key": k, "label": label_fn(k), **_stats(groups[k], outcome_fn)} for k in keys]


def build_pairs(closed, open_signals, outcome_fn, fmt_symbol) -> dict:
    """closed: kapanmis sinyaller (result dolu), open_signals: aktif + bekleyen sinyaller.
    Donus: {"pairs": [...], "total": {...}} -- pairs toplam R'ye gore azalan (islemsiz parite en altta)."""
    by_sym: dict[str, dict] = {}

    def slot(s):
        return by_sym.setdefault(s.symbol, {
            "symbol": s.symbol, "label": fmt_symbol(s.symbol, s.market_type),
            "market": "Crypto" if (s.market_type or "crypto") == "crypto" else "FX",
            "closed": [], "active": 0, "waiting": 0,
        })

    for s in closed:
        slot(s)["closed"].append(s)
    for s in open_signals or ():
        p = slot(s)
        if s.status == "active":
            p["active"] += 1
        elif s.status in _WAITING:
            p["waiting"] += 1

    pairs = []
    for p in by_sym.values():
        trades = p.pop("closed")
        st = _stats(trades, outcome_fn)
        longs = [s for s in trades if s.direction == "LONG"]
        shorts = [s for s in trades if s.direction == "SHORT"]
        last = max((s.closed_at for s in trades if s.closed_at), default=None)
        pairs.append({
            **p, **st,
            "long_n": len(longs), "long_r": round(sum(float(s.rr_value or 0) for s in longs), 2) if longs else None,
            "short_n": len(shorts), "short_r": round(sum(float(s.rr_value or 0) for s in shorts), 2) if shorts else None,
            "tp": sum(1 for s in trades if s.exit_reason == "tp"),
            "sl": sum(1 for s in trades if s.exit_reason == "sl"),
            "tfs": sorted({TF_LABELS.get(s.timeframe or "4h", s.timeframe or "4h") for s in trades}),
            "last_closed": last,
        })
    pairs.sort(key=lambda p: (p["n"] == 0, -(p["total_r"] or 0.0), -p["n"], p["label"]))
    total = _stats(list(closed), outcome_fn)
    total["pairs"] = sum(1 for p in pairs if p["n"])
    total["active"] = sum(p["active"] for p in pairs)
    total["waiting"] = sum(p["waiting"] for p in pairs)
    total["pos_pairs"] = sum(1 for p in pairs if p["n"] and (p["total_r"] or 0) > _EPS)
    total["neg_pairs"] = sum(1 for p in pairs if p["n"] and (p["total_r"] or 0) < -_EPS)
    return {"pairs": pairs, "total": total}


def build_detail(trades, open_signals, outcome_fn, session_fn) -> dict:
    """Tek paritenin kirilimlari + islem listesi (kumulatif R ile, kapanis sirasiyla)."""
    trades = sorted(trades, key=lambda s: s.closed_at or s.created_at)

    def month_key(s):
        d = _day(s.closed_at)
        return d.strftime("%Y-%m") if d else "—"

    def sess_key(s):
        ss = session_fn(s.entry_filled_time)
        return ss["label"] if ss else "—"

    sess_order = ["Asia", "London", "NY AM", "NY Lunch", "NY PM", "No session", "—"]
    rows, cum = [], 0.0
    for s in trades:
        cum += float(s.rr_value or 0.0)
        o = outcome_fn(s)
        rows.append({
            "s": s, "outcome": {"win": "Win", "loss": "Loss", "breakeven": "BE"}.get(o, "—"),
            "tf": TF_LABELS.get(s.timeframe or "4h", s.timeframe or "4h"),
            "model": MODEL_LABELS.get(s.entry_model or "", s.entry_model or "—"),
            "exit": EXIT_LABELS.get(s.exit_reason or "", s.exit_reason or "—"),
            "cum": round(cum, 2),
        })
    # Kumulatif egrinin en derin dususu (R): tepe - dip.
    peak = dd = 0.0
    for r in rows:
        peak = max(peak, r["cum"])
        dd = max(dd, peak - r["cum"])
    return {
        "stats": _stats(trades, outcome_fn),
        "max_dd": round(dd, 2) if rows else None,
        "by_tf": _group(trades, lambda s: s.timeframe or "4h", lambda k: TF_LABELS.get(k, k), outcome_fn,
                        order=["4h", "1d", "1w", "1h"]),
        "by_dir": _group(trades, lambda s: s.direction, lambda k: k, outcome_fn, order=["LONG", "SHORT"]),
        "by_exit": _group(trades, lambda s: s.exit_reason or "—", lambda k: EXIT_LABELS.get(k, k), outcome_fn,
                          order=["tp", "be", "sl", "trail", "week_close"]),
        "by_model": _group(trades, lambda s: s.entry_model or "—", lambda k: MODEL_LABELS.get(k, k), outcome_fn,
                           order=["bpr", "ifvg", "cisd", "mss", "fvg"]),
        "by_session": _group(trades, sess_key, lambda k: k, outcome_fn, order=sess_order),
        "by_month": _group(trades, month_key, lambda k: k, outcome_fn),
        "rows": list(reversed(rows)),   # en yeni ustte; kumulatif R kapanis sirasiyla hesaplandi
        "open": sorted(open_signals or (), key=lambda s: s.created_at or s.closed_at, reverse=True),
    }


def period_start(days: str, now):
    """`days` = all | 7 | 30 | 90 -> kapanis alt siniri (UTC naive) ya da None."""
    if days in ("7", "30", "90"):
        return (now - timedelta(days=int(days))).replace(tzinfo=None)
    return None
