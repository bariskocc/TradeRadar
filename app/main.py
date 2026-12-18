import json
import logging
from contextlib import asynccontextmanager
from collections import Counter
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from urllib.parse import urlencode

from fastapi import FastAPI, Request, Form, Depends, Query, File, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select, func, desc, case, or_, and_, cast, Integer
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import ACCESS_TOKEN_EXPIRE_MINUTES, BASE_DIR
from app.logging_config import recent_issues, setup_logging
from app.database import init_db, get_db
from app.models import Signal, EventLog, SetupJournal, PaperTrade
from app.watchlist import build_watchlist
from app.score_table import build_score_table
from app import paper_trades as paper
from app import tv_import as tv
from app import news
from app.setup_journal import PRE_SETUP_STAGES
from app.session import NY as FX_NY, SESSION_HOUR as FX_SESSION_HOUR, trading_session
from app.telegram import is_configured as tg_is_configured
from app.auth import verify_credentials, create_access_token, get_current_user
from app.scanner import run_scan, SMT_QUALITY_BONUS, MAX_QUALITY_SCORE, smt_bonus_for
from app.market_data import market_data
from app.auto_trader import trader as auto_trader

# Uvicorn app'i import eder etmez logu kur; boyle her giris noktasinda (run.py,
# dogrudan `uvicorn app.main:app`) karar loglari gorunur.
setup_logging()

log = logging.getLogger(__name__)

TSI_OFFSET = timedelta(hours=3)


def _fmt_price(value):
    """Bilimsel notasyon olmadan fiyat formatla (4.03e-06 → 0,00000403)."""
    if value is None:
        return "-"
    d = Decimal(str(value))
    sign, digits, exponent = d.as_tuple()
    if exponent < -8:
        exponent = -8
    plain = format(d, 'f')
    if '.' in plain:
        plain = plain.rstrip('0').rstrip('.')
    return plain.replace('.', ',')


def _fmt_date_tsi(value):
    """UTC datetime → TSİ (UTC+3) formatla."""
    if value is None:
        return "-"
    tsi = value + TSI_OFFSET
    return tsi.strftime('%d.%m %H:%M')


def _fmt_ui_symbol(symbol: str | None, market_type: str | None = None) -> str:
    """UI'da sembol gorunumunu sadeleştir."""
    if not symbol:
        return "-"
    sym = str(symbol)
    market = (market_type or "").lower()
    if sym.endswith("USDT.P") and (market == "crypto" or market == ""):
        return sym[:-6]
    return sym


def _calc_rr_ratio(entry, sl, tp):
    """Potansiyel R:R oranı hesapla."""
    if entry is None or sl is None or tp is None:
        return None
    risk = abs(entry - sl)
    reward = abs(tp - entry)
    if risk == 0:
        return None
    return round(reward / risk, 2)


def _signal_planned_rr(signal) -> float | None:
    """Kayitli planned_rr; yoksa entry + orijinal SL + TP'den hesapla."""
    if getattr(signal, "planned_rr", None) is not None:
        return float(signal.planned_rr)
    sl = getattr(signal, "initial_stop_loss", None) or signal.stop_loss
    return _calc_rr_ratio(signal.entry_price, sl, signal.take_profit)


def _signal_realized_rr(signal) -> float | None:
    """Kapanmis islemde gerceklesen R; acik/waiting ise None."""
    if signal.result is None:
        return None
    if signal.rr_value is None:
        return None
    return float(signal.rr_value)

scan_state: dict = {"running": False, "last_run": None, "last_result": None}


# 22.11 (kullanici): 1W-4H stratejisi kapatildi (config.W1_ENABLED) -- butun sayfalardan (Dashboard, Signals, Open Signals,
# Radar, Calendar, Analytics, Journal, Eliminated, Potential, Score Table, Charts isaretleri) ve TOPLAM R'den cikar.
# Kayitlar DB'de duruyor. 1H (28.09 kapali) bu listede DEGIL: gecmis islemleri sayilmaya devam ediyor.
HIDDEN_TFS = ("1w", "4h")   # 12.12 (kullanici): 4H-15M de kapatildi (scanner.D4_CRYPTO_ENABLED) -- gecmis 4H islemleri her yerden gizli
# 29.11 (kullanici): 4H kripto disi (FX + metal + endeks + petrol) kapatildi (scanner.D4_NON_CRYPTO_ENABLED) -- gecmis sinyalleri
# de ayni sekilde her yerden ve TOPLAM R'den cikar. Journal olcmeye devam eder (Journal / Eliminated sayfalari gostermeye devam).
HIDDEN_TF_NON_CRYPTO = ("4h",)


def _visible_tf():
    """Sinyal sorgularina eklenen kosul: gizli strateji (1W) ve gizli strateji x kripto disi (4H FX) disi.
    timeframe NULL = eski 4H kayit; market_type NULL = kripto (kolon varsayilani)."""
    tf = func.coalesce(Signal.timeframe, "4h")
    return and_(
        tf.notin_(HIDDEN_TFS),
        or_(tf.notin_(HIDDEN_TF_NON_CRYPTO), func.coalesce(Signal.market_type, "crypto") == "crypto"),
    )


def _visible_signal(s) -> bool:
    """`_visible_tf`'nin Python karsiligi (bellekteki Signal nesnesi icin)."""
    tf = s.timeframe or "4h"
    if tf in HIDDEN_TFS:
        return False
    return tf not in HIDDEN_TF_NON_CRYPTO or (s.market_type or "crypto") == "crypto"


def _parse_tf(raw: str | None) -> str:
    v = (raw or "").strip().lower()
    if v in ("1d", "1h"):   # 29.11: S/D kapatildi -- ("sd", "sd1h", "sd15m") artik kabul edilmez
        return v
    return "1d"   # 12.12: 4H kapatildi, varsayilan 1D


def _tf_label(tf: str) -> str:
    # 29.11: S/D kapatildi
    # if tf == "sd":
    #     return "Supply/Demand 4H"
    # if tf == "sd1h":
    #     return "Supply/Demand 1H"
    # if tf == "sd15m":
    #     return "Supply/Demand 15m"
    if tf == "1d":
        return "1D-1H"
    if tf == "1h":
        return "1H-5M"
    if tf == "1w":
        return "1W-4H"
    return "4H-15M"


def _tf_filter(tf: str):
    if tf == "1d":
        return Signal.timeframe == "1d"
    if tf == "1h":
        return Signal.timeframe == "1h"
    if tf == "1w":
        return Signal.timeframe == "1w"
    return or_(Signal.timeframe == "4h", Signal.timeframe.is_(None))

# Radar state code -> display (label / color / sort rank)
RADAR_STATE_META = {
    "waiting":        {"label": "Signal opened (waiting)",   "color": "green",  "rank": 0},
    "c2_open":        {"label": "Waiting for C2 close",       "color": "blue",   "rank": 1},
    "no_cisd":        {"label": "Waiting for MSS",            "color": "blue",   "rank": 1},
    "low_rr":         {"label": "Low RR",                     "color": "yellow", "rank": 2},
    "tight_stop":     {"label": "Stop too tight (LTF range)", "color": "yellow", "rank": 3},
    "missed":         {"label": "Missed (TP before fill)",    "color": "yellow", "rank": 4},
    # 24.10: hedef tarafi alinmis ama fiyat once SL'ye gitmis (kullanici: "direkt stop oldugunu belirt").
    "stopped":        {"label": "Stopped",                    "color": "red",    "rank": 4},
    "missed_quality": {"label": "Missed (low score at entry)", "color": "yellow", "rank": 4},
    "invalidated":    {"label": "CRT 60% crossed",            "color": "yellow", "rank": 4},
    "past_sl":        {"label": "SL before fill",             "color": "yellow", "rank": 4},
    "stale":          {"label": "Retest too old (stale)",     "color": "yellow", "rank": 4},
    "week_gap":       {"label": "CISD before week close",     "color": "yellow", "rank": 4},
    "week_close":     {"label": "Cancelled (week close)",      "color": "yellow", "rank": 4},
    "same_bar_sl":    {"label": "SL before fill",             "color": "yellow", "rank": 4},
    # "same_color":   {"label": "CRT/purge same color",      "color": "red",    "rank": 4},
    "bias_mismatch":  {"label": "1D bias opposite",           "color": "orange", "rank": 5},
    "cluster_limit":  {"label": "Same-direction cluster limit", "color": "orange", "rank": 6},
    "same_setup":     {"label": "Same setup on another coin",  "color": "orange", "rank": 6},
    "liq_unswept":    {"label": "Nearby liquidity not swept",  "color": "yellow", "rank": 4},
    "liq_broken":     {"label": "CRT broken (close beyond C2)", "color": "gray",  "rank": 4},
    "has_open":       {"label": "Open signal exists",         "color": "purple", "rank": 7},
    "corr_open":      {"label": "Correlated pair open",       "color": "purple", "rank": 8},
    "duplicate":      {"label": "Setup already saved",        "color": "purple", "rank": 9},
    "deleted_before": {"label": "Deleted once (not reopened)", "color": "purple", "rank": 9},
    "market_off":     {"label": "Strategy closed (setup only)", "color": "dim", "rank": 9},
    "low_quality":    {"label": "Low quality (score < min)",  "color": "gray",   "rank": 10},
    "no_confirm":     {"label": "No key level / strong CISD", "color": "gray",   "rank": 10},
    # detect_crt_setup'in setup'a cevirmeden eledigi CRT (setup yoksa en guncel adayin nedeni).
    "c2_wrong_color": {"label": "CRT rejected: C2 wrong color",    "color": "dim", "rank": 11},
    "c1_weak":        {"label": "CRT rejected: C1 body too small", "color": "dim", "rank": 11},
    "c2_doji":        {"label": "CRT rejected: C2 is a doji", "color": "dim", "rank": 11},
    "c2_second_sweep": {"label": "CRT rejected: C2 swept other side first", "color": "dim", "rank": 11},
    "c2_breakout":    {"label": "CRT rejected: C2 closed outside", "color": "dim", "rank": 11},
    "c1_stale":       {"label": "CRT rejected: C1 extreme taken",  "color": "dim", "rank": 11},
    "range_atr":      {"label": "CRT rejected: C1 range vs ATR",   "color": "dim", "rank": 11},
    "sweep_small":    {"label": "CRT rejected: sweep too small",   "color": "dim", "rank": 11},
    "no_setup":       {"label": "No setup",                   "color": "dim",    "rank": 11},
    "no_data":        {"label": "Insufficient data",          "color": "dim",    "rank": 12},
    # 29.11: S/D kapatildi
    # # Supply / Demand sekmesi (03.11, olcum modu -- app/sd_scanner.py).
    # "sd_ready":       {"label": "Zone ready (all gates)",     "color": "green",  "rank": 0},
    # "sd_low_rr":      {"label": "Low RR",                     "color": "yellow", "rank": 2},
    # "sd_long_base":   {"label": "Base > 3 candles (15m)",     "color": "yellow", "rank": 2},
    # "sd_low_score":   {"label": "Score < 4 (15m)",            "color": "yellow", "rank": 2},
    # "sd_no_target":   {"label": "No target",                  "color": "yellow", "rank": 3},
    # "sd_far":         {"label": "Too far from price (> 3R)",  "color": "yellow", "rank": 3},
    # "sd_bias":        {"label": "1D bias opposite",           "color": "orange", "rank": 5},
    # "sd_dead":        {"label": "Zone dead",                  "color": "dim",    "rank": 11},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await market_data.start()
    await news.start()
    await auto_trader.start()   # 09.12: BingX otomatik islem -- AUTO_TRADE_ENABLED + anahtar yoksa baslamaz
    yield
    await auto_trader.stop()
    await news.stop()
    await market_data.stop()


app = FastAPI(title="TradeRadar", lifespan=lifespan)

app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "app" / "templates")
templates.env.filters["fmt_price"] = _fmt_price
templates.env.filters["fmt_date_tsi"] = _fmt_date_tsi
templates.env.globals["calc_rr_ratio"] = _calc_rr_ratio
templates.env.globals["signal_planned_rr"] = _signal_planned_rr
templates.env.globals["signal_realized_rr"] = _signal_realized_rr
templates.env.globals["fmt_ui_symbol"] = _fmt_ui_symbol
# Sol menu rozetleri (04.11): aksiyon bekleyen izleme maddesi sayisi, bellekten (app/watch_badges.py).
from app import watch_badges  # noqa: E402
templates.env.globals["watch_badges"] = watch_badges.get
# 22.11 (kullanici): S/D skoru CRT gibi "5/6" -- payda sd_engine.MAX_SCORE (22.11 duzeltmesinden beri 6)
# 29.11: S/D kapatildi
# from app.sd_engine import MAX_SCORE as _SD_MAX_SCORE  # noqa: E402
# templates.env.globals["sd_score_max"] = _SD_MAX_SCORE


@app.middleware("http")
async def _watch_badge_refresh(request: Request, call_next):
    """Her sayfa isteginde rozet sayilarini arka planda tazele (TTL 60 sn); sayfa beklemez."""
    if request.method == "GET" and not request.url.path.startswith(("/api/", "/static/")):
        watch_badges.schedule_refresh()
    return await call_next(request)


def _shown_smt(sig) -> str | None:
    """Arayuzde gosterilecek SMT paritesi: puan vermeyen SMT (29.10'dan beri 4H altcoin) eski kayitta da gosterilmez."""
    pair = getattr(sig, "smt_pair", None)
    if not pair:
        return None
    try:
        from app.scanner import smt_bonus_for
        if smt_bonus_for(getattr(sig, "timeframe", None) or "4h", getattr(sig, "symbol", None),
                         getattr(sig, "market_type", None)) <= 0:
            return None
    except Exception:
        pass
    return pair


templates.env.globals["shown_smt"] = _shown_smt


def _min_score_for(tf) -> int:
    """Stratejinin sinyal esigi (29.10: 4H 6, 1D 7, 1W 6) -- skor rengi bunu kullanir."""
    from app.scanner import STRATEGY_CFG, _min_score
    return _min_score(STRATEGY_CFG.get(tf or "4h"))


templates.env.globals["min_score_for"] = _min_score_for


def _score_max_for(tf, score=None) -> int:
    """Skor paydasi (29.11: 4H / 1D tavan 10 SMT dahil, 1W 10; eski tavan 11). Eski kayit tavani asiyorsa (11) payda skorun
    kendisi -- "11/10" yazmasin."""
    from app.scanner import STRATEGY_CFG, MAX_QUALITY_SCORE
    cap = int((STRATEGY_CFG.get(tf or "4h") or {}).get("max_score", MAX_QUALITY_SCORE))
    try:
        return max(cap, int(score)) if score is not None else cap
    except (TypeError, ValueError):
        return cap


templates.env.globals["score_max_for"] = _score_max_for


def _score_tone(score, smax) -> str:
    """Skor rengi (30.11, kullanici: "hepsi yesil, 6/10 turuncu olsun"): tavana orana gore kademe --
    tavan mor, >= %80 yesil, >= %70 sari, >= %60 turuncu, alti gri. 4H/1D/1W (tavan 10): 6 turuncu,
    7 sari, 8-9 yesil, 10 mor. Eski 11'lik kayitlar ayni oranla okunur. Siniflar `_score_macros.html`'de."""
    try:
        n, m = float(score), float(smax)
    except (TypeError, ValueError):
        return "gray"
    if m <= 0:
        return "gray"
    if n >= m:
        return "purple"
    r = n / m
    if r >= 0.8:
        return "green"
    if r >= 0.7:
        return "yellow"
    if r >= 0.6:
        return "orange"
    return "gray"


templates.env.globals["score_tone"] = _score_tone
templates.env.globals["fmt_money"] = paper.fmt_money
templates.env.globals["trade_session"] = trading_session


def _static_version(name: str = "css/app.css") -> str:
    """Statik dosyanin mtime damgasi -- sablonlarda `?v=` olarak kullanilir.

    Tailwind'i yeniden derlemek yetmiyordu: StaticFiles `cache-control` yazmadigi icin tarayici
    sezgisel onbellekle eski app.css'i gunlerce kullanabiliyor ve YENI siniflar uygulanmiyor
    (20.09: takvimde `grid-cols-7` gelmedigi icin hucreler tam genislikte alt alta dizildi --
    `display:grid` var, `grid-template-columns` yok). Damga degisince tarayici yeniden indirir.
    """
    try:
        return str(int((BASE_DIR / "app" / "static" / name).stat().st_mtime))
    except OSError:
        return "0"


templates.env.globals["static_v"] = _static_version


# ──────────────────── Auth Routes ────────────────────

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    user = get_current_user(request)
    if user:
        return RedirectResponse(url="/", status_code=303)
    return templates.TemplateResponse(request=request, name="login.html", context={"error": None})


@app.post("/login", response_class=HTMLResponse)
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    if not verify_credentials(username, password):
        return templates.TemplateResponse(request=request, name="login.html", context={"error": "Invalid username or password"})

    token = create_access_token(data={"sub": username})
    response = RedirectResponse(url="/", status_code=303)
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,   # 10.12: token ile ayni sure (30 gun)
        samesite="lax",
    )
    return response


@app.get("/logout")
async def logout():
    response = RedirectResponse(url="/login", status_code=303)
    response.delete_cookie("access_token")
    return response


# ──────────────────── Dashboard (Stats) ────────────────────


def _trade_outcome(s: Signal) -> str | None:
    """Arayuz sayimi: win / loss / breakeven.

    Kismi karli BE kapanisi DB'de result='win' yazilir (toplam R > 0); sayimda BE sayilir,
    yoksa W/L/BE ve win rate TP'ye gitmemis islemi kazanc gosterir.
    """
    if s.result is None:
        return None
    if s.exit_reason == "be":
        return "breakeven"
    return s.result


def _build_dashboard_stats(signals: list[Signal]) -> dict:
    closed = [s for s in signals if s.result is not None]
    active = [s for s in signals if s.status == "active"]
    wins = [s for s in closed if _trade_outcome(s) == "win"]
    losses = [s for s in closed if _trade_outcome(s) == "loss"]
    breakevens = [s for s in closed if _trade_outcome(s) == "breakeven"]

    total_signals = len(signals)
    total_closed = len(closed)
    win_count = len(wins)
    loss_count = len(losses)
    be_count = len(breakevens)
    # Win rate = W / (W + L), BE paydaya girmez (22.10, Paper Trades ile ayni kural).
    decided = win_count + loss_count
    win_rate = round((win_count / decided * 100), 1) if decided > 0 else None

    rr_values = [s.rr_value for s in closed if s.rr_value is not None]
    total_rr = round(sum(rr_values), 2) if rr_values else 0
    avg_rr = round(total_rr / len(rr_values), 2) if rr_values else 0

    durations = [s.duration_hours for s in closed if s.duration_hours is not None]
    avg_duration = round(sum(durations) / len(durations), 1) if durations else 0

    pair_rr: dict[str, float] = {}
    pair_wins: dict[str, list[int]] = {}
    pair_trades: Counter = Counter()
    for s in closed:
        pair_rr[s.symbol] = pair_rr.get(s.symbol, 0) + (s.rr_value or 0)
        pair_trades[s.symbol] += 1
        if s.symbol not in pair_wins:
            pair_wins[s.symbol] = [0, 0]
        o = _trade_outcome(s)
        if o == "win":
            pair_wins[s.symbol][0] += 1
        if o in ("win", "loss"):
            pair_wins[s.symbol][1] += 1

    profitable_pairs = {sym: total for sym, total in pair_rr.items() if total > 0}
    if profitable_pairs:
        most_profitable = max(profitable_pairs, key=profitable_pairs.get)
        most_profitable_rr = round(profitable_pairs[most_profitable], 2)
    else:
        most_profitable = "-"
        most_profitable_rr = 0
    most_traded = pair_trades.most_common(1)[0] if pair_trades else ("-", 0)

    best_wr_pair = "-"
    best_wr_pct = 0
    for sym, (w, t) in pair_wins.items():
        if t >= 3:
            wr = w / t * 100
            if wr > best_wr_pct:
                best_wr_pct = round(wr, 1)
                best_wr_pair = sym

    streak = 0
    max_streak = 0
    for s in sorted(closed, key=lambda x: x.created_at):
        if _trade_outcome(s) == "win":
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    week_rr: dict[str, float] = {}
    for s in closed:
        if s.created_at and s.rr_value is not None:
            week_key = s.created_at.strftime("%Y-W%W")
            week_rr[week_key] = week_rr.get(week_key, 0) + s.rr_value
    best_week = max(week_rr, key=week_rr.get) if week_rr else "-"
    best_week_rr = round(week_rr.get(best_week, 0), 2) if week_rr else 0

    top_edge_sym = "-"
    top_edge_rr = 0
    for sym, total_r in pair_rr.items():
        count = pair_trades[sym]
        if count >= 3:
            avg = total_r / count
            if avg > top_edge_rr:
                top_edge_rr = round(avg, 2)
                top_edge_sym = sym

    return {
        "total_signals": total_signals,
        "active_signals": len(active),
        "win_count": win_count,
        "loss_count": loss_count,
        "be_count": be_count,
        "win_rate": win_rate,
        "avg_rr": avg_rr,
        "total_rr": total_rr,
        "avg_duration": avg_duration,
        "most_profitable": most_profitable,
        "most_profitable_rr": most_profitable_rr,
        "most_traded": most_traded[0],
        "most_traded_count": most_traded[1],
        "best_wr_pair": best_wr_pair,
        "best_wr_pct": best_wr_pct,
        "max_streak": max_streak,
        "best_week": best_week,
        "best_week_rr": best_week_rr,
        "top_edge_sym": top_edge_sym,
        "top_edge_rr": top_edge_rr,
    }


# Tek ekran: saglik seridi (canli) + donem ozeti (haftalik/aylik) + strateji kartlari
# (tum zamanlar, Crypto/FX) + acik islemler / son kapananlar / potansiyel 1D / dikkat (canli).
# Canli parcalar /dashboard/live ile 30 sn'de bir yenilenir; istatistikler sayfa acilisinda.

_TSI = timezone(TSI_OFFSET)

# Kismi kar (%50'de yari + BE) vs sadece BE karsilastirmasi: bu kadar kismi karli islem birikince
# Dashboard "Dikkat" panosu olcumu hatirlatir (scripts/partial_vs_be.py). Karar kurali ve sinirlar:
# IZLEME.md -> "Kismi kar vs BE-only". Olcum yapilinca esigi yukselt ya da hatirlatmayi kaldir.
PARTIAL_REVIEW_MIN_TRADES = 150   # 03.10 (kullanici): 25 -> 100; 22.11: 100 -> 150 (kismi kar 4H/1D'de kapandi)
# 1H-5M 28.09'da kapandi (1W-4H geldi); gecmis 1H islemleri Signals sayfasinda duruyor.
_DASH_TFS = ("1d",)   # 22.11: 1W kapatildi; 12.12: 4H kapatildi (HIDDEN_TFS)
# "FX" = kripto disi tum seans sembolleri (fx/metal/endeks/petrol).
_DASH_MARKETS = (
    ("crypto", "Crypto", ("crypto",)),
    ("fx", "FX", ("fx", "index", "metal", "oil")),
)
# Arayuz Ingilizce (Dashboard + Paper Trades donem etiketi); ad eski kaldi.
_TR_MONTHS = ("January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December")
_LOW_SAMPLE_PERIOD = 10      # donem ozetinde "az ornek" rozeti
_LOW_SAMPLE_ALL = 20         # strateji kartinda "az ornek" rozeti
_WS_STALE_SEC = 120          # bu kadar suredir WS mesaji yoksa akis durmus sayilir
_EXIT_LABELS = {"tp": "TP", "sl": "SL", "be": "BE", "trail": "Trail", "week_close": "Week close"}


def _utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _signal_closed_at(s) -> datetime | None:
    """Kapanis ani (UTC aware); closed_at bos eski kayitta dolum (yoksa CISD) + sure."""
    if s.result is None:
        return None
    if getattr(s, "closed_at", None) is not None:
        return _utc(s.closed_at)
    ref = _utc(s.entry_filled_time or s.cisd_time)
    if ref is None or s.duration_hours is None:
        return None
    return ref + timedelta(hours=float(s.duration_hours))


def _fmt_span(td: timedelta) -> str:
    mins = max(0, int(td.total_seconds() // 60))
    days, rem = divmod(mins, 1440)
    hours, mins = divmod(rem, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {mins:02d}m"
    return f"{mins}m"


def _fmt_ago(seconds: float | None) -> str:
    if seconds is None:
        return "none"
    if seconds < 60:
        return f"{int(seconds)}s ago"
    return f"{_fmt_span(timedelta(seconds=seconds))} ago"


def _period_range(kind: str, offset: int, now: datetime | None = None) -> tuple[datetime, datetime, str]:
    """Donem [start, end) UTC + etiket. Hafta: Pazartesi 00:00 TSI; ay: takvim ayi (TSI)."""
    now_tsi = (now or datetime.now(timezone.utc)).astimezone(_TSI)
    if kind == "month":
        idx = now_tsi.year * 12 + (now_tsi.month - 1) + offset
        year, month0 = divmod(idx, 12)
        end_year, end_month0 = divmod(idx + 1, 12)
        start = datetime(year, month0 + 1, 1, tzinfo=_TSI)
        end = datetime(end_year, end_month0 + 1, 1, tzinfo=_TSI)
        label = f"{_TR_MONTHS[month0]} {year}"
    else:
        monday = (now_tsi - timedelta(days=now_tsi.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
        start = monday + timedelta(weeks=offset)
        end = start + timedelta(weeks=1)
        last = end - timedelta(days=1)
        if start.month == last.month:
            label = f"{start.day}–{last.day} {_TR_MONTHS[start.month - 1]} {last.year}"
        else:
            label = (f"{start.day} {_TR_MONTHS[start.month - 1]} – "
                     f"{last.day} {_TR_MONTHS[last.month - 1]} {last.year}")
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc), label


def _signal_period_at(s) -> datetime | None:
    """Donem anahtari: islemin KAPANDIGI an (22.10, kullanici karari; 29.09-22.10 arasi dolum ani).

    Kar kapanista gerceklesir: gunlerce suren 1D/1W islemi dolum haftasina yazilinca o hafta
    bittikten sonra degisiyor, gercekten kapandigi hafta ise eksik gorunuyordu (BTC 1D #164:
    16.10 dolum, 19.10 kismi kar, 21.10 TP). Kismi kar da kapanis haftasina sayilir.
    """
    return _signal_closed_at(s)


def _period_summary(closed: list[tuple[datetime, Signal]], start: datetime, end: datetime) -> dict:
    """Donemde KAPANAN islemlerin ozeti (acik islemler dahil degil)."""
    rows = sorted((c for c in closed if start <= c[0] < end), key=lambda c: c[0])
    sigs = [s for _, s in rows]
    rs = [float(s.rr_value or 0.0) for s in sigs]
    n = len(sigs)
    wins = sum(1 for s in sigs if _trade_outcome(s) == "win")
    losses = sum(1 for s in sigs if _trade_outcome(s) == "loss")
    total = round(sum(rs), 2)

    def _pick(s):
        return {
            "symbol": _fmt_ui_symbol(s.symbol, s.market_type),
            "tf_label": _tf_label(s.timeframe or "4h"),
            "r": round(float(s.rr_value or 0.0), 2),
        }

    def _group(pred):
        vals = [float(s.rr_value or 0.0) for s in sigs if pred(s)]
        return {"r": round(sum(vals), 2), "n": len(vals)}

    by_r = lambda s: float(s.rr_value or 0.0)  # noqa: E731
    return {
        "n": n,
        "total_r": total,
        "wins": wins,
        "losses": losses,
        "be": n - wins - losses,
        # BE paydaya girmez (22.10): win rate = W / (W + L).
        "win_rate": round(wins / (wins + losses) * 100) if wins + losses else None,
        "avg_r": round(total / n, 2) if n else None,
        "best": _pick(max(sigs, key=by_r)) if n else None,
        "worst": _pick(min(sigs, key=by_r)) if n > 1 else None,
        # 13.12: ozet yalniz _DASH_TFS islemlerinden (kapali 1H'in cipi artik cikmaz)
        "by_tf": [
            {"label": _tf_label(tf), **_group(lambda s, tf=tf: (s.timeframe or "4h") == tf)}
            for tf in _DASH_TFS
        ],
        "by_market": [
            {"label": label, **_group(lambda s, mk=mk: s.market_type in mk)}
            for _, label, mk in _DASH_MARKETS
        ],
        "low_sample": n < _LOW_SAMPLE_PERIOD,
    }


async def _period_activity(db: AsyncSession, start: datetime, end: datetime) -> dict:
    """Motor aktivitesi: donemde ilk gorulen setup'lar ve sinyale donusenler (Setup Journal), dolumlar."""
    s0, e0 = start.replace(tzinfo=None), end.replace(tzinfo=None)
    # Motorun CRT saymadigi adaylar (PRE_SETUP_STAGES) "setup gorundu" sayisina girmez.
    in_range = (
        SetupJournal.first_seen >= s0,
        SetupJournal.first_seen < e0,
        SetupJournal.best_stage.notin_(tuple(PRE_SETUP_STAGES)),
        SetupJournal.strategy.in_(_DASH_TFS),   # 13.12: yalniz acik strateji (1D) -- 1H / 1W / 4H / S/D sayilmaz
    )
    setups = (await db.execute(select(func.count()).select_from(SetupJournal).where(*in_range))).scalar() or 0
    signals = (await db.execute(
        select(func.count()).select_from(SetupJournal)
        .where(*in_range, SetupJournal.best_stage.in_(("waiting", "week_close")))
    )).scalar() or 0
    filled = (await db.execute(
        select(func.count()).select_from(Signal)
        .where(Signal.entry_filled_time >= s0, Signal.entry_filled_time < e0, Signal.timeframe.in_(_DASH_TFS))
    )).scalar() or 0
    since = _utc((await db.execute(select(func.min(SetupJournal.first_seen)))).scalar())
    return {
        "setups": setups,
        "signals": signals,
        "filled": filled,
        "journal_since": since.astimezone(_TSI).strftime("%d.%m.%Y") if since else None,
        # Journal donem basindan sonra basladiysa setup sayilari eksik.
        "partial": since is None or since > start,
    }


def _monthly_breakdown(tf: str, closed, now: datetime) -> list[dict]:
    """29.11 (kullanici): kartin "Monthly" bolumu -- strateji x market icin ay ay W / L / BE + R.

    Dashboard kurallariyla ayni: islem KAPANDIGI aya (TSI) sayilir, W/L/BE `_trade_outcome`, R = `rr_value`.
    `offset` = Calendar sayfasinin ay ofseti (0 = bu ay) -- hucre o ayin takvimine baglanir.
    """
    cur = now.astimezone(_TSI)
    months: dict[tuple[int, int], dict] = {}
    for ca, s in closed:
        if (s.timeframe or "4h") != tf:
            continue
        t = ca.astimezone(_TSI)
        key = (t.year, t.month)
        mk = "crypto" if (s.market_type or "crypto") == "crypto" else "fx"
        row = months.setdefault(key, {})
        cell = row.setdefault(mk, {"w": 0, "l": 0, "be": 0, "r": 0.0})
        out = _trade_outcome(s)
        cell["w" if out == "win" else "l" if out == "loss" else "be"] += 1
        cell["r"] += float(s.rr_value or 0.0)
    rows = []
    for (y, m) in sorted(months, reverse=True):
        cells = months[(y, m)]
        for c in cells.values():
            c["r"] = round(c["r"], 2)
            c["n"] = c["w"] + c["l"] + c["be"]
            c["wr"] = round(c["w"] / (c["w"] + c["l"]) * 100) if c["w"] + c["l"] else None
        rows.append({
            "label": f"{_TR_MONTHS[m - 1][:3]} {y}",
            "offset": (y - cur.year) * 12 + (m - cur.month),
            "crypto": cells.get("crypto"),
            "fx": cells.get("fx"),
        })
    return rows


def _equity_svg(rs: list[float], w: int = 320, h: int = 84, pad: int = 4) -> dict | None:
    """12.12 (kullanici): kumulatif R cizgisi -- sunucuda SVG noktalari (Chart.js yok, tema renkleri CSS'ten)."""
    if len(rs) < 2:
        return None
    eq, acc = [0.0], 0.0
    for r in rs:
        acc += r
        eq.append(acc)
    lo, hi = min(eq), max(eq)
    span = (hi - lo) or 1.0
    step = (w - 2 * pad) / (len(eq) - 1)

    def y(v):
        return round(pad + (hi - v) / span * (h - 2 * pad), 1)

    pts = " ".join(f"{round(pad + i * step, 1)},{y(v)}" for i, v in enumerate(eq))
    return {"w": w, "h": h, "points": pts, "zero_y": y(0.0), "last": round(eq[-1], 2),
            "area": f"{pad},{y(0.0)} {pts} {round(pad + (len(eq) - 1) * step, 1)},{y(0.0)}"}


def _risk_stats(trades: list[Signal]) -> dict:
    """12.12 (kullanici): kartin yanindaki "Risk & edge" kutusu. `trades` kapanis sirasinda (eskiden yeniye)."""
    rs = [float(s.rr_value) for s in trades if s.rr_value is not None]
    outs = [_trade_outcome(s) for s in trades]
    wins = [float(s.rr_value or 0) for s, o in zip(trades, outs) if o == "win"]
    losses = [float(s.rr_value or 0) for s, o in zip(trades, outs) if o == "loss"]
    gross_w = sum(r for r in rs if r > 0)
    gross_l = -sum(r for r in rs if r < 0)
    peak = acc = 0.0
    max_dd = 0.0
    for r in rs:
        acc += r
        peak = max(peak, acc)
        max_dd = max(max_dd, peak - acc)
    cur_dd = peak - acc
    # Seriler: BE seriyi bozmaz (ne kazanc ne kayip).
    wl = [o for o in outs if o in ("win", "loss")]
    cur_kind, cur_n = (wl[-1], 0) if wl else (None, 0)
    for o in reversed(wl):
        if o != cur_kind:
            break
        cur_n += 1
    longest_l = run = 0
    for o in wl:
        run = run + 1 if o == "loss" else 0
        longest_l = max(longest_l, run)
    plan = [float(s.planned_rr) for s in trades if s.planned_rr is not None]
    return {
        "n": len(rs),
        "profit_factor": round(gross_w / gross_l, 2) if gross_l > 0 else None,
        "max_dd": round(max_dd, 2),
        "cur_dd": round(cur_dd, 2),
        "streak": (f"{cur_n}{'W' if cur_kind == 'win' else 'L'}" if cur_kind else None),
        "streak_win": cur_kind == "win",
        "longest_loss": longest_l,
        "avg_win": round(sum(wins) / len(wins), 2) if wins else None,
        "avg_loss": round(sum(losses) / len(losses), 2) if losses else None,
        "avg_plan_rr": round(sum(plan) / len(plan), 2) if plan else None,
        "equity": _equity_svg(rs),
    }


def _strategy_cards(all_signals, closed, open_tf_counts, now: datetime) -> list[dict]:
    """Strateji basina tum zamanlar istatistigi: toplam + Crypto/FX + son 7 gun + ay ay kirilim."""
    cards = []
    for tf in _DASH_TFS:
        tf_sigs = [s for s in all_signals if (s.timeframe or "4h") == tf]
        total = _build_dashboard_stats(tf_sigs)
        markets = {
            key: _build_dashboard_stats([s for s in tf_sigs if s.market_type in mk])
            for key, _, mk in _DASH_MARKETS
        }
        week = [
            float(s.rr_value or 0.0) for ca, s in closed
            if (s.timeframe or "4h") == tf and ca >= now - timedelta(days=7)
        ]
        n_closed = total["win_count"] + total["loss_count"] + total["be_count"]
        cards.append({
            "tf": tf,
            "label": _tf_label(tf),
            "total": total,
            "crypto": markets["crypto"],
            "fx": markets["fx"],
            # 29.11: 4H kripto disi kapali -- kartta FX sutunu yok (sinyaller zaten _visible_tf ile disarida)
            "fx_off": tf in HIDDEN_TF_NON_CRYPTO,
            "months": _monthly_breakdown(tf, closed, now),
            "closed": n_closed,
            "last7_r": round(sum(week), 2) if week else None,
            "last7_n": len(week),
            "open_count": int(open_tf_counts.get(tf, 0)),
            "low_sample": n_closed < _LOW_SAMPLE_ALL,
            "risk": _risk_stats([s for ca, s in sorted(
                ((ca, s) for ca, s in closed if (s.timeframe or "4h") == tf), key=lambda x: (x[0], x[1].id or 0))]),
        })
    return cards


async def _fill_rate(db: AsyncSession, tf: str = "1d") -> dict | None:
    """12.12: Setup Journal'da sinyale donen (waiting / week_close) setuplarin kaci doldu -- Journal'in basladigi andan.
    Dolmadan silinen sinyal `signals`'tan gidiyor, payda bu yuzden Journal'dan."""
    since = (await db.execute(select(func.min(SetupJournal.first_seen)).where(SetupJournal.strategy == tf))).scalar()
    if since is None:
        return None
    became = (await db.execute(select(func.count()).select_from(SetupJournal).where(
        SetupJournal.strategy == tf, SetupJournal.best_stage.in_(("waiting", "week_close"))))).scalar() or 0
    filled = (await db.execute(select(func.count()).select_from(Signal).where(
        _tf_filter(tf), Signal.entry_filled_time.is_not(None), Signal.created_at >= since))).scalar() or 0
    if not became:
        return None
    return {"filled": filled, "became": became, "pct": round(min(100.0, filled / became * 100), 0)}


async def _potential_period(db: AsyncSession, start: datetime, end: datetime, kind: str) -> dict | None:
    """12.12 (kullanici): donemde POTANSIYEL bildirilen 1D setuplar -- Potential Signals sayfasinin ayni hesabi
    (`build_potential_signals`, sonuc TP once mi; TP dolup / dolmadan ayri)."""
    from app.potential_signals import build_potential_signals
    try:
        d_from = "" if kind == "all" else start.astimezone(_TSI).strftime("%Y-%m-%d")
        d_to = "" if kind == "all" else (end - timedelta(seconds=1)).astimezone(_TSI).strftime("%Y-%m-%d")
        data = await build_potential_signals(db, tf="1d", date_from=d_from, date_to=d_to, store=market_data.store)
    except Exception:
        log.exception("dashboard: potential ozeti okunamadi")
        return None
    res = data["results"]
    return {
        "total": data["counts"].get("all", 0),
        "signal": data["counts"].get("signal", 0),
        "tp": res.get("tp", 0), "tp_nofill": res.get("tp_nofill", 0),
        "sl": res.get("sl", 0), "be": res.get("be", 0) + res.get("be50", 0),
        "open": res.get("open", 0) + res.get("filled", 0),
        "qs": urlencode({"date_from": d_from, "date_to": d_to}),
    }


def _fx_week_state(now: datetime) -> dict:
    """Seans sembolleri haftasi: Cuma 17:00 NY kapanis, Pazar 17:00 NY acilis (app.session).

    Kapanis her sembolde ayni an. Acilis **spot FX'in** acilisidir: CME grubu
    (XAU/XAG/US100/US500/petrol) 18:00 NY'de, yani bir saat sonra acilir - serit
    FX evrenini gosterdigi icin tek geri sayim birakildi (bkz. session.session_hour).
    """
    ny = now.astimezone(FX_NY)
    wd, hour = ny.weekday(), ny.hour
    closed = (wd == 4 and hour >= FX_SESSION_HOUR) or wd == 5 or (wd == 6 and hour < FX_SESSION_HOUR)
    days = (6 - wd) % 7 if closed else (4 - wd) % 7
    target = (ny + timedelta(days=days)).replace(hour=FX_SESSION_HOUR, minute=0, second=0, microsecond=0)
    # Ayni ZoneInfo'lu iki aware datetime farki DST'yi yok sayar; UTC'de cikar.
    left = target.astimezone(timezone.utc) - now
    if closed:
        return {"open": False, "soon": False, "label": f"FX closed · opens in {_fmt_span(left)}"}
    return {"open": True, "soon": left < timedelta(hours=6), "label": f"FX week closes in {_fmt_span(left)}"}


async def _dashboard_live_context(db: AsyncSession) -> dict:
    """Saglik seridi + acik islemler + son kapananlar + dikkat listesi."""
    now = datetime.now(timezone.utc)
    st = market_data.status()
    issues = recent_issues(24.0)
    running, connected = bool(st.get("running")), bool(st.get("connected"))
    last_msg = st.get("last_message_dt")
    msg_age = (now - last_msg).total_seconds() if last_msg else None
    stale = running and connected and (msg_age is None or msg_age > _WS_STALE_SEC)
    booting = running and st.get("bootstrap_done_at") is None
    if not running:
        status, status_label = "down", "Bot not running"
    elif booting:
        status, status_label = "warn", "Loading data"
    elif not connected:
        status, status_label = "warn", "WS disconnected"
    elif stale:
        status, status_label = "warn", "Data feed stalled"
    elif issues["errors"]:
        status, status_label = "warn", "Errors logged"
    else:
        status, status_label = "ok", "Healthy"

    # 12.12 (kullanici): "tum zamanlar" yalniz 1D -- strateji karti ile ayni kume (eski 1H islemleri saymaz).
    totals = (await db.execute(
        select(func.count(), func.sum(Signal.rr_value)).where(Signal.result.isnot(None), _visible_tf(), _tf_filter("1d"))
    )).one()
    # W/L/BE: _trade_outcome ile ayni kural (kismi karli BE -> BE).
    outcome_n = {"win": 0, "loss": 0, "breakeven": 0}
    for res, ex, n in (await db.execute(
        select(Signal.result, Signal.exit_reason, func.count())
        .where(Signal.result.isnot(None), _visible_tf(), _tf_filter("1d")).group_by(Signal.result, Signal.exit_reason)
    )).all():
        key = "breakeven" if ex == "be" else res
        outcome_n[key] = outcome_n.get(key, 0) + int(n)
    started = st.get("started_at")
    health = {
        "status": status,
        "status_label": status_label,
        "uptime": _fmt_span(now - started) if started else "—",
        "connected": connected,
        "stale": stale,
        "last_msg_label": _fmt_ago(msg_age),
        "symbols": st.get("symbol_count", 0),
        "subs": st.get("subscription_count", 0),
        "ws_disconnects": st.get("ws_disconnects", 0),
        "warnings": issues["warnings"],
        "errors": issues["errors"],
        "telegram": tg_is_configured(),
        "fx": _fx_week_state(now),
        "totals_n": int(totals[0] or 0),
        "totals_r": round(float(totals[1] or 0.0), 2),
        "totals_w": outcome_n["win"],
        "totals_l": outcome_n["loss"],
        "totals_be": outcome_n["breakeven"],
    }

    open_ctx = await _open_signals_context(db, "all", "all")
    open_rows = open_ctx["rows"][:8]

    res = await db.execute(
        select(Signal).where(Signal.result.isnot(None), _visible_tf()).order_by(Signal.closed_at.desc()).limit(6)
    )
    recent_closed = []
    for s in res.scalars().all():
        ca = _signal_closed_at(s)
        recent_closed.append({
            "sig": s,
            "tf_label": _tf_label(s.timeframe or "4h"),
            "r": float(s.rr_value) if s.rr_value is not None else None,
            "how": _EXIT_LABELS.get(s.exit_reason or "", {"win": "Win", "loss": "Loss"}.get(s.result, "BE")),
            "closed_label": ca.astimezone(_TSI).strftime("%d.%m %H:%M") if ca else "-",
        })

    attention: list[dict] = []

    def _add(level: str, ts: datetime | None, text: str) -> None:
        ts = ts or now
        attention.append({
            "level": level, "ts": ts,
            "ts_label": ts.astimezone(_TSI).strftime("%d.%m %H:%M"),
            "text": text,
        })

    if not running:
        _add("error", None, "Bot not running — the server was not started or has stopped.")
    elif not connected:
        _add("error", None, "BingX WebSocket disconnected — no price feed, TP/SL tracking is delayed.")
    elif stale:
        _add("warn", last_msg, f"Last WebSocket data arrived {_fmt_ago(msg_age)}; the feed may have stalled.")
    last_drop = st.get("last_disconnect_at")
    if last_drop and now - last_drop < timedelta(hours=24):
        _add("warn", last_drop, f"WebSocket dropped ({st.get('last_disconnect_reason') or 'no reason given'}).")
    backfills = await db.execute(
        select(EventLog)
        .where(
            EventLog.event_type == "filled",
            EventLog.message.like("%gecmis retest%"),
            EventLog.created_at >= (now - timedelta(hours=48)).replace(tzinfo=None),
        )
        .order_by(EventLog.created_at.desc())
        .limit(5)
    )
    for e in backfills.scalars().all():
        _add("info", _utc(e.created_at),
             f"Past fill (BACKFILL): {_fmt_ui_symbol(e.symbol, e.market_type)} {e.direction or ''} — "
             "check that the fill and what followed are real.")
    for item in issues["items"][-6:]:
        _add("error" if item["level"] == "ERROR" else "warn", item["ts"], f"{item['logger']}: {item['msg']}")
    # Kismi kar vs sadece BE olcumu: esik dolunca KENDILIGINDEN hatirlat (kimse takvim tutmasin).
    # Olcum yapilip IZLEME.md'ye yazildiginda bu esik yukseltilir ya da blok kaldirilir.
    partial_done = await db.scalar(
        select(func.count(Signal.id)).where(
            Signal.status == "expired",
            Signal.rr_value.is_not(None),
            Signal.partial_size.is_not(None),
            Signal.partial_rr.is_not(None),
        )
    )
    # 22.11: kismi kar 4H/1D'de kapandi -- "alinsaydi" kolu da sayilir (TP yolunun %50'sini gormus kismi karsiz islem).
    partial_done = (partial_done or 0) + (await db.scalar(
        select(func.count(Signal.id)).where(
            Signal.closed_at.is_not(None),
            Signal.partial_size.is_(None),
            Signal.reached_50pct.is_(True),
            Signal.timeframe.in_(("1d",)),   # 12.12: 4H kapatildi
            Signal.entry_filled_time >= datetime(2026, 11, 22),
        )
    ) or 0)
    if (partial_done or 0) >= PARTIAL_REVIEW_MIN_TRADES:
        _add("info", None,
             f"Partial profit vs BE-only: {partial_done} trades collected — "
             "measure with `python scripts/partial_vs_be.py` and record the result in IZLEME.md.")
    # LONG/SHORT ayrismasi hatirlatmasi 28.09'da kaldirildi: madde kapandi (ayrisma ortadan kalkti),
    # olcum istenirse `python scripts/direction_stat.py`.
    attention.sort(key=lambda a: a["ts"], reverse=True)

    return {
        "health": health,
        "open_rows": open_rows,
        "open_more": max(0, len(open_ctx["rows"]) - len(open_rows)),
        "open_counts": open_ctx["counts"],
        "open_r": open_ctx["open_r"],
        "open_tf_counts": open_ctx["counts"]["tf"],
        "recent_closed": recent_closed,
        "attention": attention[:8],
    }


@app.get("/", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    db: AsyncSession = Depends(get_db),
    period: str = Query(default="week"),
    offset: int = Query(default=0),
):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)

    kind = period if period in ("month", "all") else "week"
    offset = max(-520, min(0, offset)) if kind != "all" else 0
    now = datetime.now(timezone.utc)
    if kind == "all":
        # Tum zamanlar (22.10): onceki donem yok, ok/geri sayim yok; aralik basligi stats_since'ten.
        start, end, label = datetime(2000, 1, 1, tzinfo=timezone.utc), now + timedelta(days=1), "All time"
    else:
        start, end, label = _period_range(kind, offset, now)
        prev_start, prev_end, _ = _period_range(kind, offset - 1, now)

    result = await db.execute(
        select(Signal).where(Signal.status.notin_(["waiting_entry", "pending_cisd"]), _visible_tf())
    )
    all_signals = result.scalars().all()
    # (kapanis ani, sinyal): donem ozeti ve kartlardaki "son 7 gun" isleme kapandigina gore bakar.
    closed = [
        (pa, s) for s in all_signals
        if s.rr_value is not None and _signal_closed_at(s) is not None
        and (pa := _signal_period_at(s)) is not None
    ]

    # 13.12 (kullanici): donem ozeti (All time dahil) yalniz acik stratejiler (_DASH_TFS = 1D) -- 28.09'da kapanan 1H'in
    # gecmis islemleri ozeti sisiriyordu; strateji karti ve saglik seridindeki "1D all time" ile ayni kume.
    closed_dash = [c for c in closed if (c[1].timeframe or "4h") in _DASH_TFS]
    summary = _period_summary(closed_dash, start, end)
    if kind == "all":
        summary["prev_total_r"] = summary["delta_r"] = None
    else:
        prev = _period_summary(closed_dash, prev_start, prev_end)
        summary["prev_total_r"] = prev["total_r"] if prev["n"] else None
        summary["delta_r"] = round(summary["total_r"] - prev["total_r"], 2) if prev["n"] else None

    # "Tum zamanlar" = DB'deki ilk sinyal kaydindan beri; baslikta yazsin ki aralik belirsiz kalmasin.
    first_created = _utc((await db.execute(select(func.min(Signal.created_at))
                                           .where(Signal.timeframe.in_(_DASH_TFS)))).scalar())

    live = await _dashboard_live_context(db)
    return templates.TemplateResponse(request=request, name="dashboard.html", context={
        "user": user,
        "stats_since": first_created.astimezone(_TSI).strftime("%d.%m.%Y") if first_created else None,
        "period": {"kind": kind, "offset": offset, "label": label},
        "summary": summary,
        "activity": await _period_activity(db, start, end),
        "potential": await _potential_period(db, start, end, kind),
        "strategies": _strategy_cards(all_signals, closed, live["open_tf_counts"], now),
        "fill_rate": await _fill_rate(db, "1d"),
        "auto": await _auto_trade_card(db),
        **live,
    })


async def _auto_trade_card(db: AsyncSession) -> dict | None:
    """12.12 (kullanici): Dashboard'da BingX otomatik islem ozeti (auto_trader.status ile ayni kaynak)."""
    try:
        st = await auto_trader.status(db)
    except Exception:
        log.exception("dashboard: auto trade ozeti okunamadi")
        return None
    rows = st["rows"]
    if st["paused"]:
        state, tone = "Paused", "warn"
    elif st.get("ip_blocked"):
        state, tone = "Waiting for IP", "warn"
    elif st["running"]:
        state, tone = "Running", "ok"
    elif st["enabled"]:
        state, tone = "Starting", "warn"
    else:
        state, tone = "Off", "off"
    return {
        "state": state, "tone": tone, "demo": st["demo"],
        "pause_reason": st["pause_reason"] or (f"IP {st.get('ip_blocked_ip') or '?'} not in BingX API whitelist (VPN?) — retrying every 5 min" if st.get("ip_blocked") else ""),
        "balance": st["balance"], "capital": st["capital"], "pnl": st["pnl_total"],
        "margin_used": st["margin_used"], "margin_cap": st["margin_cap"],
        "n_open": sum(1 for r in rows if r.status == "open"),
        "n_pending": sum(1 for r in rows if r.status == "pending"),
        "n_closed": st["n_closed"], "wins": st["wins"], "losses": st["losses"],
        "r_exchange": round(st["r_exchange"], 2), "r_engine": round(st["r_engine"], 2),
        "min_score": st["min_score"],
        "last": [r for r in rows if r.status in ("open", "pending", "closed")][:4],
    }


@app.get("/dashboard/live", response_class=HTMLResponse)
async def dashboard_live(request: Request, db: AsyncSession = Depends(get_db)):
    """Dashboard'un 30 sn'lik yenilemesi: saglik seridi + alt pano (HTML parcasi)."""
    user = get_current_user(request)
    if not user:
        return HTMLResponse(status_code=401, content="")
    ctx = await _dashboard_live_context(db)
    return templates.TemplateResponse(request=request, name="dashboard_live.html", context=ctx)


# ──────────────────── Signals ────────────────────

ITEMS_PER_PAGE = 20
LOGS_PER_PAGE = 50

SIGNAL_SEGMENT_MARKETS = {
    "crypto": ["crypto"],
    "global": ["fx", "index", "metal", "oil"],
}
SIGNAL_SEGMENT_LABELS = {
    "crypto": "Crypto Signals",
    "global": "FX Signals",
}


async def _render_signals_page(
    request: Request,
    db: AsyncSession,
    *,
    segment: str | None = None,
    signals_base_path: str = "/signals",
    tab: str = "all",
    symbol: str = "",
    direction: str = "",
    market_type: list[str] | None = None,
    status: str = "",
    result_filter: str = "",
    date_from: str = "",
    date_to: str = "",
    page: int = 1,
    tf: str = "all",
):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)

    # Tek sayfada uc strateji (TF sutunu); tf yalniz istege bagli filtre (14.09).
    tf = (tf or "all").strip().lower()
    tf = tf if tf in ("1d", "1h") else "all"   # 12.12: 4H kapatildi
    arrival_date_col = Signal.created_at

    # Arrival date varsayilani: bu haftanin Pazartesi'si (TSI). Parametre HIC yoksa uygulanir;
    # kullanici alani bosaltip gonderirse (date_from=) tarih filtresi yok.
    if "date_from" not in request.query_params:
        date_from = _period_range("week", 0)[0].astimezone(_TSI).strftime("%Y-%m-%d")

    raw_market_types = request.query_params.getlist("market_type") or (market_type or [])
    normalized_market_values: list[str] = []
    for value in raw_market_types:
        if not value:
            continue
        # Bazi istemcilerde coklu secim tek parametrede "crypto,fx" gelebilir.
        normalized_market_values.extend([v for v in value.split(",") if v])

    selected_markets = [m.strip().lower() for m in normalized_market_values if m and m.strip()]
    # 12.12 (kullanici): filtrede yalniz Crypto / FX -- FX = kripto disi hepsi (index / metal / oil dahil). Eski
    # index|metal|oil linkleri FX'e duser.
    selected_markets = sorted({"crypto" if m == "crypto" else "fx" for m in selected_markets
                               if m in ("crypto", "fx", "index", "metal", "oil")})
    if not selected_markets and segment:
        selected_markets = ["crypto"] if segment == "crypto" else ["fx"]
    db_markets = [x for m in selected_markets for x in (("crypto",) if m == "crypto" else ("fx", "index", "metal", "oil"))]

    def _tsi_day_start(value: str) -> datetime | None:
        # Tarih alanlari TSI gunu (tablodaki ARRIVAL da TSI gosteriliyor).
        try:
            return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=_TSI).astimezone(timezone.utc)
        except ValueError:
            return None

    # Sekme DISINDAKI tum filtreler: liste ve sekme sayaclari ayni kosullarla sayilir.
    conds = [_visible_tf()]
    if tf != "all":
        conds.append(_tf_filter(tf))
    if db_markets:
        conds.append(Signal.market_type.in_(db_markets))
    if symbol:
        conds.append(Signal.symbol.ilike(f"%{symbol}%"))
    if direction:
        conds.append(Signal.direction == direction.upper())
    if status:
        conds.append(Signal.status == status)
    if result_filter:
        conds.append(Signal.result == result_filter)
    dt_from = _tsi_day_start(date_from) if date_from else None
    if dt_from is not None:
        conds.append(arrival_date_col >= dt_from)
    dt_to = _tsi_day_start(date_to) if date_to else None
    if dt_to is not None:
        conds.append(arrival_date_col < dt_to + timedelta(days=1))

    tab_statuses = {
        "active": ["active"],
        "waiting": ["waiting_entry", "pending_cisd"],
        "closed": ["expired", "breakeven"],
    }
    query = select(Signal).where(*conds)
    if tab in tab_statuses:
        query = query.where(Signal.status.in_(tab_statuses[tab]))

    count_query = select(func.count()).select_from(query.subquery())
    count_result = await db.execute(count_query)
    total = count_result.scalar()
    total_pages = max(1, (total + ITEMS_PER_PAGE - 1) // ITEMS_PER_PAGE)

    # 12.12 (kullanici): varsayilan sira gelis zamani, en yeni en ustte (eskiden once durum: active > waiting > kapali).
    query = query.order_by(desc(arrival_date_col), desc(Signal.id))
    query = query.offset((page - 1) * ITEMS_PER_PAGE).limit(ITEMS_PER_PAGE)
    result = await db.execute(query)
    signals = result.scalars().all()

    tab_counts = {}
    for key, statuses in tab_statuses.items():
        cnt = await db.execute(select(func.count()).where(*conds, Signal.status.in_(statuses)))
        tab_counts[key] = int(cnt.scalar() or 0)
    active_count = tab_counts["active"]
    waiting_count = tab_counts["waiting"]
    closed_count = tab_counts["closed"]
    total_count = active_count + waiting_count + closed_count

    # Sekme / sayfa linkleri filtreleri tasir (tarih bos da olsa: "tum tarihler" secimi korunur).
    qs_items: list[tuple[str, str]] = []
    if tf != "all":
        qs_items.append(("tf", tf))
    for key, value in (("symbol", symbol), ("direction", direction), ("status", status), ("result", result_filter)):
        if value:
            qs_items.append((key, value))
    if request.query_params.getlist("market_type"):
        qs_items.extend(("market_type", m) for m in selected_markets)
    qs_items.extend((("date_from", date_from or ""), ("date_to", date_to or "")))
    filter_qs = urlencode(qs_items)

    page_title = SIGNAL_SEGMENT_LABELS.get(segment, "All Signals") if segment else "All Signals"
    active_page = f"signals_{segment}" if segment else "signals"

    return templates.TemplateResponse(request=request, name="signals.html", context={
        "user": user,
        "signals": signals,
        "page": page,
        "total_pages": total_pages,
        "total": total,
        "tab": tab,
        "active_count": active_count,
        "waiting_count": waiting_count,
        "closed_count": closed_count,
        "total_count": total_count,
        "segment": segment,
        "page_title": page_title,
        "active_page": active_page,
        "signals_base_path": signals_base_path,
        "tf": tf,
        "tf_labels": _OPEN_TF_LABELS,
        "filter_qs": filter_qs,
        "week_start": _period_range("week", 0)[0].astimezone(_TSI).strftime("%Y-%m-%d"),
        "filters": {
            "symbol": symbol,
            "direction": direction,
            "market_types": selected_markets,
            "status": status,
            "result": result_filter,
            "date_from": date_from,
            "date_to": date_to,
        },
    })


@app.get("/signals/crypto", response_class=HTMLResponse)
async def signals_crypto_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tab: str = Query(default="all"),
    symbol: str = Query(default=""),
    direction: str = Query(default=""),
    market_type: list[str] = Query(default=[]),
    status: str = Query(default=""),
    result_filter: str = Query(default="", alias="result"),
    date_from: str = Query(default=""),
    date_to: str = Query(default=""),
    page: int = Query(default=1, ge=1),
    tf: str = Query(default="all"),
):
    return await _render_signals_page(
        request,
        db,
        segment="crypto",
        signals_base_path="/signals/crypto",
        tab=tab,
        symbol=symbol,
        direction=direction,
        market_type=market_type,
        status=status,
        result_filter=result_filter,
        date_from=date_from,
        date_to=date_to,
        page=page,
        tf=tf,
    )


@app.get("/signals/global", response_class=HTMLResponse)
async def signals_global_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tab: str = Query(default="all"),
    symbol: str = Query(default=""),
    direction: str = Query(default=""),
    market_type: list[str] = Query(default=[]),
    status: str = Query(default=""),
    result_filter: str = Query(default="", alias="result"),
    date_from: str = Query(default=""),
    date_to: str = Query(default=""),
    page: int = Query(default=1, ge=1),
    tf: str = Query(default="all"),
):
    return await _render_signals_page(
        request,
        db,
        segment="global",
        signals_base_path="/signals/global",
        tab=tab,
        symbol=symbol,
        direction=direction,
        market_type=market_type,
        status=status,
        result_filter=result_filter,
        date_from=date_from,
        date_to=date_to,
        page=page,
        tf=tf,
    )


@app.get("/signals", response_class=HTMLResponse)
async def signals_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tab: str = Query(default="all"),
    symbol: str = Query(default=""),
    direction: str = Query(default=""),
    market_type: list[str] = Query(default=[]),
    status: str = Query(default=""),
    result_filter: str = Query(default="", alias="result"),
    date_from: str = Query(default=""),
    date_to: str = Query(default=""),
    page: int = Query(default=1, ge=1),
    tf: str = Query(default="all"),
):
    return await _render_signals_page(
        request,
        db,
        tab=tab,
        symbol=symbol,
        direction=direction,
        market_type=market_type,
        status=status,
        result_filter=result_filter,
        date_from=date_from,
        date_to=date_to,
        page=page,
        tf=tf,
    )


# ──────────────────── Open Signals ────────────────────
# Uc stratejinin aktif + bekleyen sinyalleri tek panoda. Signals sayfalari
# gecmisi (TF bazli, sayfali) gosterir; burasi "su an ne acik" sorusu icin.

_OPEN_STATUSES = ("active", "waiting_entry", "pending_cisd")
_OPEN_TF_LABELS = {"4h": "4H-15M", "1d": "1D-1H", "1w": "1W-4H", "1h": "1H-5M"}
_OPEN_LTF = {"4h": "15m", "1d": "1h", "1w": "4h", "1h": "5m"}
_OPEN_C2_HOURS = {"4h": 4, "1d": 24, "1w": 168, "1h": 1}


def _last_ltf_price(signal) -> float | None:
    """Stratejinin LTF'indeki son fiyat (forming mum dahil). WebSocket store'undan; REST yok."""
    from app.exchange import from_display_symbol

    try:
        bingx_symbol, _ = from_display_symbol(signal.symbol)
    except Exception:
        return None
    store = getattr(market_data, "store", None)
    if store is None:
        return None
    tf = signal.timeframe or "4h"
    for ltf in dict.fromkeys((_OPEN_LTF.get(tf, "15m"), "15m", "1h", "5m")):
        try:
            df = store.get_df(bingx_symbol, ltf)
        except Exception:
            continue
        if df is not None and not df.empty:
            return float(df.iloc[-1]["close"])
    return None


def _fmt_age(ts) -> str:
    if ts is None:
        return "-"
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    mins = max(0, int((datetime.now(timezone.utc) - ts).total_seconds() // 60))
    if mins < 60:
        return f"{mins}m"
    hours, mins = divmod(mins, 60)
    if hours < 24:
        return f"{hours}h {mins:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


async def _open_signals_context(db: AsyncSession, tab: str, tf: str) -> dict:
    tab = tab if tab in ("all", "active", "waiting") else "all"
    tf = tf if tf in ("all", "1d", "1h") else "all"   # 12.12: 4H kapatildi
    result = await db.execute(select(Signal).where(Signal.status.in_(_OPEN_STATUSES), _visible_tf()))
    open_signals = result.scalars().all()

    def _tf_of(s) -> str:
        return s.timeframe or "4h"

    def _tab_ok(s) -> bool:
        return tab == "all" or (s.status == "active") == (tab == "active")

    in_tf = [s for s in open_signals if tf == "all" or _tf_of(s) == tf]
    tf_counts = Counter(_tf_of(s) for s in open_signals if _tab_ok(s))
    tf_counts["all"] = sum(1 for s in open_signals if _tab_ok(s))
    counts = {
        "all": len(in_tf),
        "active": sum(1 for s in in_tf if s.status == "active"),
        "waiting_entry": sum(1 for s in in_tf if s.status == "waiting_entry"),
        "pending_cisd": sum(1 for s in in_tf if s.status == "pending_cisd"),
        "tf": tf_counts,
    }
    counts["waiting"] = counts["waiting_entry"] + counts["pending_cisd"]

    rows = []
    for s in in_tf:
        if not _tab_ok(s):
            continue
        entry = float(s.entry_price) if s.entry_price is not None else None
        sl0 = s.initial_stop_loss if s.initial_stop_loss is not None else s.stop_loss
        risk = abs(entry - float(sl0)) if entry is not None and sl0 is not None else 0.0
        price = _last_ltf_price(s)
        live_r = to_entry_r = None
        if price is not None and entry is not None and risk > 0:
            move = (price - entry) if s.direction == "LONG" else (entry - price)
            if s.status == "active":
                rest_r = move / risk
                # Kismi kar alinmissa motorla ayni agirlik: kesir x kismi R + kalan x anlik R.
                size = float(s.partial_size or 0.0)
                live_r = size * float(s.partial_rr or 0.0) + (1.0 - size) * rest_r if size > 0 else rest_r
            else:
                to_entry_r = abs(move) / risk
        banked_r = (
            round(float(s.partial_size) * float(s.partial_rr), 2)
            if s.partial_size and s.partial_rr is not None else None
        )
        # MFE: islem lehine gorulen EN IYI nokta. Live R ile ayni cetvelde olsun diye kismi kar
        # agirligi burada da uygulanir (yani "o an kasada ne olurdu"). mfe_price yalniz aktifken
        # guncelleniyor; bekleyen sinyalde anlamsiz.
        mfe_r = None
        if s.status == "active" and s.mfe_price is not None and entry is not None and risk > 0:
            mfe_move = (float(s.mfe_price) - entry) if s.direction == "LONG" else (entry - float(s.mfe_price))
            mfe_rest = mfe_move / risk
            size = float(s.partial_size or 0.0)
            mfe_r = size * float(s.partial_rr or 0.0) + (1.0 - size) * mfe_rest if size > 0 else mfe_rest
        sl_be = (
            s.status == "active" and entry is not None and s.stop_loss is not None
            and abs(float(s.stop_loss) - entry) <= abs(entry) * 1e-9
        )
        since = s.entry_filled_time if (s.status == "active" and s.entry_filled_time) else s.created_at
        # C2 durumu anlik: kayittaki c2_closed olusturma anindan kalir, aktif islemde bayatlar.
        purge = s.purge_time
        if purge is not None and purge.tzinfo is not None:
            purge = purge.astimezone(timezone.utc).replace(tzinfo=None)
        c2_close_at = purge + timedelta(hours=_OPEN_C2_HOURS.get(_tf_of(s), 4)) if purge is not None else None
        c2_open = c2_close_at is not None and c2_close_at > datetime.now(timezone.utc).replace(tzinfo=None)
        rows.append({
            "sig": s,
            "tf": _tf_of(s),
            "tf_label": _OPEN_TF_LABELS.get(_tf_of(s), _tf_of(s).upper()),
            "price": price,
            "live_r": live_r,
            "to_entry_r": to_entry_r,
            "banked_r": banked_r,
            "mfe_r": mfe_r,
            "sl_be": sl_be,
            "c2_close_at": c2_close_at,
            "c2_open": c2_open,
            "since": since,
            "age": _fmt_age(since),
        })

    # 12.12 (kullanici): gelis zamani (kayit), en yeni en ustte -- eskiden once aktifler, sonra bekleyenler.
    rows.sort(key=lambda r: (r["sig"].created_at or datetime.min, r["sig"].id or 0), reverse=True)

    live = [r["live_r"] for r in rows if r["sig"].status == "active" and r["live_r"] is not None]
    return {
        "tab": tab,
        "tf": tf,
        "counts": counts,
        "rows": rows,
        "open_r": round(sum(live), 2) if live else None,
        "banked_r": round(sum(r["banked_r"] for r in rows if r["banked_r"] is not None), 2),
        "news": news.web_context(),
    }


@app.get("/open-signals", response_class=HTMLResponse)
async def open_signals_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tab: str = Query(default="all"),
    tf: str = Query(default="all"),
):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    ctx = await _open_signals_context(db, tab, tf)
    return templates.TemplateResponse(request=request, name="open_signals.html", context={
        "user": user,
        "active_page": "open_signals",
        **ctx,
    })


@app.get("/open-signals/table", response_class=HTMLResponse)
async def open_signals_table(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tab: str = Query(default="all"),
    tf: str = Query(default="all"),
):
    """Sayfanin 30 sn'lik yenilemesi: yalnizca pano parcasi (HTML)."""
    user = get_current_user(request)
    if not user:
        return HTMLResponse(status_code=401, content="")
    ctx = await _open_signals_context(db, tab, tf)
    return templates.TemplateResponse(request=request, name="open_signals_table.html", context=ctx)


# ──────────────────── Setup Journal ────────────────────
# Motorun gordugu her setup (strateji+sembol+yon+C2): nereye kadar gitti, neden durdu,
# sonra fiyat ne yapti. Yazan: app/setup_journal.py.

# Ozet (ustteki tablo) asil is; satir listesi katlanmis durur ve sayfalanir. Eskiden pencere
# icindeki TUM satirlar (gunde ~400) belege yukleniyor, ozet Python'da sayiliyordu; artik ozet
# SQL'de gruplaniyor, satirlar yalniz acildiginda sayfa sayfa cekiliyor. Veri kaybi yok --
# degisen sadece gosterim.
_JOURNAL_PAGE_SIZE = 50


@app.get("/izleme", response_class=HTMLResponse)
async def watchlist_page(request: Request, db: AsyncSession = Depends(get_db)):
    """Izleme konulari: statu + tetige kalan + sonuc. Veri kaynagi app/watchlist.py,
    detay metinleri IZLEME.md'den okunur (bkz. modul basligi)."""
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    # Tamamlananlar her zaman en altta, katlanmis baslikta; ?done=1 o basligi acik getirir (28.09).
    data = await build_watchlist(db, show_done=request.query_params.get("done") == "1")
    watch_badges.set_from("crt", data["counts"])
    return templates.TemplateResponse(request=request, name="watchlist.html", context={
        "user": user,
        "active_page": "watchlist",
        "page_path": "/izleme", "page_title": "İzleme",
        "page_sub": "Canlıya alınmış ama etkisi ölçülen konular — tetikleyicisi, ne kadar kaldığı ve sonucu",
        **data,
    })


# 29.11 (kullanici): S/D stratejisi komple kapatildi -- route yorumda, eski link Dashboard'a duser (asagi).
# @app.get("/sd-izleme", response_class=HTMLResponse)
# async def sd_watchlist_page(request: Request, db: AsyncSession = Depends(get_db)):
    # """S/D izleme (03.11, kullanici: "ayri sayfa, karismasin"): yalniz `group="sd"` maddeleri, ayni sablon."""
    # user = get_current_user(request)
    # if not user:
        # return RedirectResponse(url="/login", status_code=303)
    # data = await build_watchlist(db, show_done=request.query_params.get("done") == "1", group="sd")
    # watch_badges.set_from("sd", data["counts"])
    # return templates.TemplateResponse(request=request, name="watchlist.html", context={
        # "user": user,
        # "active_page": "sd_watchlist",
        # "page_path": "/sd-izleme", "page_title": "S/D İzleme",
        # "page_sub": "Supply / Demand ölçüm maddeleri — ölçüm modu, sinyal yok; karar bu sayfadan",
        # **data,
    # })


@app.get("/eliminated", response_class=HTMLResponse)
async def eliminated_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tf: str = Query(default="1d"),   # 12.12: sayfa yalniz 1D (build_eliminated yok sayar)
    market: str = Query(default="all"),
    days: int = Query(default=30),
    gate: str = Query(default="all"),
    result: str = Query(default="all"),
    symbol: str = Query(default=""),
    page: int = Query(default=1),
    view: str = Query(default="all"),
):
    """Sinyale donusmeyen setuplar (22.10): hangi filtre eledi, sonra TP mi SL mi. Veri app/eliminated.py.
    `view=potential` (13.12, kullanici): yalniz potansiyel bildirilen setuplar -- kazanc kesen kapi var mi."""
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    if view == "potential":
        from app.eliminated import build_potential_gates
        pdata = await build_potential_gates(db, market=market, days=days, gate=gate, result=result,
                                            store=market_data.store)
        base_qs = urlencode({"view": "potential", "market": pdata["market"], "days": pdata["days"]})
        return templates.TemplateResponse(request=request, name="eliminated_potential.html", context={
            "user": user, "active_page": "eliminated", "base_qs": base_qs, "view": "potential", **pdata,
        })
    from app.eliminated import build_eliminated
    data = await build_eliminated(db, tf=tf, market=market, days=days, gate=gate, result=result,
                                  symbol=symbol, page=page)
    # Filtre linkleri: gate/result/page disindaki filtreleri tasir (tekrarlanan parametre Starlette'te ilkini alir).
    base_qs = urlencode({"tf": data["tf"], "market": data["market"], "days": data["days"], "symbol": data["symbol"]})
    return templates.TemplateResponse(request=request, name="eliminated.html", context={
        "user": user,
        "active_page": "eliminated",
        "base_qs": base_qs,
        "view": "all",
        **data,
    })


@app.get("/calendar", response_class=HTMLResponse)
async def calendar_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tf: str = Query(default="all"),
    market: str = Query(default="all"),
    offset: int = Query(default=0),
    day: str = Query(default=""),
):
    """Motor sinyallerinin aylik R takvimi (24.10). Paper Trades takviminin R karsiligi; hesap app/signal_calendar.py.
    Islem KAPANDIGI gune (TSI) sayilir, W/L/BE `_trade_outcome`. `day=YYYY-MM-DD` o gunun islemlerini listeler."""
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    from app.signal_calendar import build_month, _day
    tf = tf if tf in ("all", "1d") else "all"   # 12.12: 4H kapatildi
    market = market if market in ("all", "crypto", "fx") else "all"
    offset = max(-520, min(0, offset))
    start, end, label = _period_range("month", offset)
    naive = lambda dt: dt.replace(tzinfo=None)  # noqa: E731
    conds = [_visible_tf()]
    if tf != "all":
        conds.append(_tf_filter(tf))
    if market == "crypto":
        conds.append(Signal.market_type == "crypto")
    elif market == "fx":
        conds.append(Signal.market_type != "crypto")
    closed = list((await db.execute(select(Signal).where(
        Signal.result.is_not(None), Signal.closed_at >= naive(start), Signal.closed_at < naive(end), *conds,
    ).order_by(Signal.closed_at))).scalars().all())
    active = list((await db.execute(select(Signal).where(
        Signal.status == "active", Signal.entry_filled_time >= naive(start), Signal.entry_filled_time < naive(end), *conds,
    ))).scalars().all())
    cal = build_month(closed, active, start.astimezone(_TSI).date(), (end - timedelta(days=1)).astimezone(_TSI).date(),
                      _trade_outcome)
    day_rows = []
    if day:
        for s in closed:
            if str(_day(s.closed_at)) == day:
                o = _trade_outcome(s)
                day_rows.append({
                    "id": s.id, "symbol": _fmt_ui_symbol(s.symbol, s.market_type),
                    "tf": _OPEN_TF_LABELS.get(s.timeframe or "4h", "4H-15M"), "direction": s.direction,
                    "r": s.rr_value, "outcome": {"win": "Win", "loss": "Loss", "breakeven": "BE"}.get(o, "—"),
                    "exit": s.exit_reason or "—", "closed": _fmt_date_tsi(s.closed_at),
                })
    qs = urlencode({"tf": tf, "market": market})
    return templates.TemplateResponse(request=request, name="calendar.html", context={
        "user": user, "active_page": "calendar", "cal": cal, "label": label, "offset": offset,
        "tf": tf, "market": market, "qs": qs, "day": day, "day_rows": day_rows,
    })


@app.get("/pairs", response_class=HTMLResponse)
async def pairs_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tf: str = Query(default="all"),
    market: str = Query(default="all"),
    days: str = Query(default="all"),
    symbol: str = Query(default=""),
):
    """Parite bazinda ozet (29.11, kullanici). Hesap app/pair_summary.py; R / W-L-BE / win rate Dashboard kurali,
    donem filtresi kapanis anina (`closed_at`). `symbol=` o paritenin kirilimlari + islem listesi."""
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    from app import pair_summary as ps
    tf = tf if tf in ("all", "1d") else "all"   # 12.12: 4H kapatildi
    market = market if market in ("all", "crypto", "fx") else "all"
    days = days if days in ("all", "7", "30", "90") else "all"
    conds = [_visible_tf()]
    if tf != "all":
        conds.append(_tf_filter(tf))
    if market == "crypto":
        conds.append(Signal.market_type == "crypto")
    elif market == "fx":
        conds.append(Signal.market_type != "crypto")
    since = ps.period_start(days, datetime.now(timezone.utc))
    closed_conds = [Signal.result.is_not(None), *conds]
    if since is not None:
        closed_conds.append(Signal.closed_at >= since)
    closed = list((await db.execute(select(Signal).where(*closed_conds).order_by(Signal.closed_at))).scalars().all())
    open_sigs = list((await db.execute(select(Signal).where(
        Signal.status.in_(("active", "waiting_entry", "pending_cisd")), *conds,
    ))).scalars().all())
    data = ps.build_pairs(closed, open_sigs, _trade_outcome, _fmt_ui_symbol)
    detail = None
    if symbol:
        detail = ps.build_detail([s for s in closed if s.symbol == symbol],
                                 [s for s in open_sigs if s.symbol == symbol], _trade_outcome, trading_session)
        detail["label"] = next((p["label"] for p in data["pairs"] if p["symbol"] == symbol), _fmt_ui_symbol(symbol))
    qs = urlencode({"tf": tf, "market": market, "days": days})
    return templates.TemplateResponse(request=request, name="pairs.html", context={
        "user": user, "active_page": "pairs", "pairs": data["pairs"], "total": data["total"],
        "tf": tf, "market": market, "days": days, "symbol": symbol, "detail": detail, "qs": qs,
    })


@app.get("/auto-trade", response_class=HTMLResponse)
async def auto_trade_page(request: Request, db: AsyncSession = Depends(get_db),
                          msg: str | None = Query(default=None), ok: int = Query(default=1),
                          view: str = Query(default="overview"), days: int = Query(default=0),
                          all: int = Query(default=0)):
    """BingX otomatik islem (09.12, kullanici -- TODO 5q): durum, sanal bakiye, emirler (overview) ve Bot vs BingX
    karsilastirmasi (compare). Hesap app/auto_trader.py."""
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    view = view if view in ("overview", "compare") else "overview"
    days = days if days in (0, 7, 30, 90) else 0
    st = await auto_trader.status(db)
    cmp = await auto_trader.compare(db, days or None) if view == "compare" else None
    return templates.TemplateResponse(request=request, name="auto_trade.html", context={
        "user": user, "active_page": "auto_trade", "st": st, "msg": msg, "msg_ok": bool(ok),
        "view": view, "days": days, "cmp": cmp, "show_all": bool(all)})


@app.post("/auto-trade/{action}")
async def auto_trade_action(request: Request, action: str):
    """Baglanti testi (2 imzali okuma istegi) / durdur / devam. Ayarlar .env'den, sayfadan degismez."""
    if not get_current_user(request):
        return RedirectResponse(url="/login", status_code=303)
    msg, ok = "", 1
    if action == "test":
        res = await auto_trader.test_connection()
        ok = int(res["ok"])
        msg = (f"Connection OK — balance {res.get('balance')}, position mode {'hedge' if res.get('dual') else 'one-way'}"
               if res["ok"] else f"Connection failed: {res['msg']}")
    elif action == "pause":
        auto_trader.pause("paused from the page")
        msg = "Paused. Open positions keep their SL/TP on the exchange."
    elif action == "resume":
        auto_trader.resume()
        msg = "Resumed."
    return RedirectResponse(url="/auto-trade?" + urlencode({"msg": msg, "ok": ok}), status_code=303)


@app.get("/chs", response_class=HTMLResponse)
async def chs_closed_redirect():
    """09.12 (kullanici): CHS kapatildi -- eski /chs linkleri Dashboard'a. Eski route asagida yorumda."""
    return RedirectResponse(url="/", status_code=303)


# 09.12 (kullanici): CHS kapatildi -- route yorumda (geri acmak: yorumu kaldir, ustteki yonlendirmeyi sil).
# @app.get("/chs", response_class=HTMLResponse)
# async def chs_page(
#     request: Request,
#     db: AsyncSession = Depends(get_db),
#     view: str = Query(default="signals"),
#     tab: str = Query(default="all"),
#     market: str = Query(default="all"),
#     direction: str = Query(default="all"),
#     ema: str = Query(default="all"),
#     origin: str = Query(default="all"),
#     date_from: str | None = Query(default=None),
# ):
#     """CHS -- CHoCH + Sweep + FVG (06.12, kullanici): olcum modu, sinyal / Telegram yok. Veri app/chs_pages.py."""
#     user = get_current_user(request)
#     if not user:
#         return RedirectResponse(url="/login", status_code=303)
#     from app import chs_pages as cp
#     from app.models import ChsSignal
#     view = view if view in ("signals", "radar", "stats") else "signals"
#     tab = tab if tab in ("all", "open", "waiting", "active", "closed") else "all"
#     market = market if market in ("all", "crypto", "fx", "metal", "index", "oil") else "all"
#     direction = direction if direction in ("all", "LONG", "SHORT") else "all"
#     ema = ema if ema in ("all", "ok", "against") else "all"
#     origin = origin if origin in ("all", "live", "backfill") else "all"
#     conds = []
#     if market != "all":
#         conds.append(ChsSignal.market == market)
#     if direction != "all":
#         conds.append(ChsSignal.direction == direction)
#     if ema == "ok":
#         conds.append(ChsSignal.ema_ok.is_(True))
#     elif ema == "against":
#         conds.append(ChsSignal.ema_ok.is_(False))
#     if origin == "live":
#         conds.append(ChsSignal.backfill.is_(False))
#     elif origin == "backfill":
#         conds.append(ChsSignal.backfill.is_(True))
#     # Tarih: FVG (emir) zamani, TSİ gunu. Parametre hic yoksa bu haftanin Pazartesi'si (Signals sayfasi gibi), bos = hepsi.
#     if date_from is None:
#         since = cp.week_start_utc()
#         date_from = (since + cp.TSI).strftime("%Y-%m-%d")
#     elif date_from:
#         try:
#             since = datetime.strptime(date_from, "%Y-%m-%d") - cp.TSI
#         except ValueError:
#             since, date_from = None, ""
#     else:
#         since = None
#     if since is not None:
#         conds.append(ChsSignal.fvg_time >= since)
#     rows = list((await db.execute(select(ChsSignal).where(*conds).order_by(ChsSignal.fvg_time.desc()))).scalars().all())
#     store = getattr(market_data, "store", None)
#     ctx = {"user": user, "active_page": "chs", "chs_view": view, "tab": tab, "market": market, "direction": direction,
#            "ema": ema, "origin": origin, "date_from": date_from,
#            "filter_qs": urlencode({"market": market, "direction": direction, "ema": ema, "origin": origin,
#                                    "date_from": date_from or ""})}
#     if view == "signals":
#         tabs = {"all": rows, "open": [r for r in rows if r.status in ("waiting", "active")],
#                 "waiting": [r for r in rows if r.status == "waiting"],
#                 "active": [r for r in rows if r.status == "active"],
#                 "closed": [r for r in rows if r.status not in ("waiting", "active")]}
#         ctx.update(counts={k: len(v) for k, v in tabs.items()}, rows=cp.signal_rows(tabs[tab], store),
#                    summary=cp.agg(rows))
#     elif view == "stats":
#         ctx.update(stats=cp.build_stats(rows))
#     else:
#         open_rows = (await db.execute(select(ChsSignal.symbol, ChsSignal.status).where(
#             ChsSignal.status.in_(("waiting", "active"))))).all()
#         counts: dict = {}
#         for s, st in open_rows:
#             counts[(s, st)] = counts.get((s, st), 0) + 1
#         ctx.update(radar=cp.radar_rows(counts))
#     return templates.TemplateResponse(request=request, name="chs.html", context=ctx)


# 29.11 (kullanici): S/D stratejisi komple kapatildi -- route yorumda, eski link Dashboard'a duser (asagi).
# @app.get("/sd-signals", response_class=HTMLResponse)
# async def sd_signals_page(
    # request: Request,
    # db: AsyncSession = Depends(get_db),
    # tf: str = Query(default="all"),
    # status: str = Query(default="all"),
    # market: str = Query(default="all"),
    # direction: str = Query(default="all"),
    # date_from: str = Query(default=""),
    # date_to: str = Query(default=""),
    # page: int = Query(default=1),
    # result: str = Query(default="all"),
    # confirm: str = Query(default="all"),
# ):
    # """S/D Signals (03.11, kullanici): olcum modundaki S/D bolgelerinden butun kapilari gecenler, Open Signals diliyle
    # (Waiting / Filled / Closed, anlik fiyat + canli R). Veri app/sd_signals.py (Setup Journal `sd_ready` satirlari).
    # Varsayilan bu hafta (Pazartesi TSI, kapilari gectigi an); `date_from=` bos gelirse tarih filtresi yok."""
    # user = get_current_user(request)
    # if not user:
        # return RedirectResponse(url="/login", status_code=303)
    # from app.sd_signals import build_sd_signals, week_start_tsi
    # if "date_from" not in request.query_params:
        # date_from = week_start_tsi()
    # data = await build_sd_signals(db, tf=tf, status=status, market=market, direction=direction,
                                  # date_from=date_from, date_to=date_to, page=page, result=result, confirm=confirm)
    # base_qs = urlencode({"tf": data["tf"], "market": data["market"], "direction": data["direction"],
                         # "result": data["result"], "confirm": data["confirm"],
                         # "date_from": data["date_from"], "date_to": data["date_to"]})
    # return templates.TemplateResponse(request=request, name="sd_signals.html", context={
        # "user": user,
        # "active_page": "sd_signals",
        # "base_qs": base_qs,
        # "week_start": week_start_tsi(),
        # **data,
    # })


@app.get("/potential-signals", response_class=HTMLResponse)
async def potential_signals_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tf: str = Query(default="all"),
    date_from: str = Query(default=""),
    date_to: str = Query(default=""),
    status: str = Query(default="all"),
    direction: str = Query(default="all"),
    result: str = Query(default="all"),
    page: int = Query(default=1),
):
    """Kapida elenip POTANSIYEL bildirilen 1D/1W setuplar (24.10). Veri app/potential_signals.py.
    Varsayilan bu hafta (Pazartesi TSI); `date_from=` bos gelirse tarih filtresi yok (Signals sayfasiyla ayni)."""
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    from app.potential_signals import build_potential_signals, week_start_tsi
    if "date_from" not in request.query_params:
        date_from = week_start_tsi()
    market = request.query_params.getlist("market")   # 11.11: coklu secim (market=fx&market=metal)
    data = await build_potential_signals(db, tf=tf, date_from=date_from, date_to=date_to, status=status,
                                         market=market, direction=direction, result=result, page=page,
                                         store=getattr(market_data, "store", None))   # 11.11: eski satir sonucu mumdan
    base_qs = urlencode({"tf": data["tf"], "date_from": data["date_from"], "date_to": data["date_to"],
                         "market": data["markets"], "direction": data["direction"], "result": data["result"]},
                        doseq=True)
    return templates.TemplateResponse(request=request, name="potential_signals.html", context={
        "user": user,
        "active_page": "potential_signals",
        "base_qs": base_qs,
        "week_start": week_start_tsi(),
        **data,
    })


@app.get("/skor-tablosu", response_class=HTMLResponse)
async def score_table_page(request: Request, db: AsyncSession = Depends(get_db)):
    """Uc stratejinin skor tablosu + hard filtreleri, satir satir canli saglik kontrolu
    (Setup Journal'dan). Veri app/score_table.py -- skor degisince orayi da guncelle."""
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    data = await build_score_table(db, request.query_params.get("tf") or "1d",   # 12.12: 4H sekmesi kalkti
                                   segment=request.query_params.get("seg") or "all")
    return templates.TemplateResponse(request=request, name="score_table.html", context={
        "user": user,
        "active_page": "score_table",
        **data,
    })


@app.get("/setup-journal", response_class=HTMLResponse)
async def setup_journal_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tf: str = Query(default="all"),
    stage: str = Query(default="all"),
    symbol: str = Query(default=""),
    days: int = Query(default=7),
    page: int = Query(default=1),
    rows_open: int = Query(default=0),
    min_score: str = Query(default=""),
):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    ctx = await _journal_context(db, tf, stage, symbol, days, page, rows_open, min_score)
    return templates.TemplateResponse(request=request, name="setup_journal.html", context={
        "user": user,
        "active_page": "setup_journal",
        **ctx,
    })


async def _journal_context(db: AsyncSession, tf: str, stage: str, symbol: str, days: int, page: int, rows_open: int,
                           min_score: str) -> dict:
    """Setup Journal sayfasinin verisi; /setup-journal ve S/D hub'i (/sd?view=journal) ortak kullanir (03.11)."""
    from app import setup_journal as journal
    from app.models import SetupJournal

    tf = tf if tf in ("all", "1d", "1h") else "all"   # 29.11: S/D sekmeleri kapandi; 12.12: 4H kapatildi
    stage = stage if stage in journal.STAGE_LABELS else "all"
    days = days if days in (1, 3, 7, 30, 90) else 7
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
    filters = [SetupJournal.last_seen >= since]
    if tf != "all":
        filters.append(SetupJournal.strategy == tf)
    else:
        # Supply / Demand (03.11) CRT'yle karismasin: "All" = uc CRT stratejisi, S/D kendi sekmesinde.
        filters.append(SetupJournal.strategy.notin_(("sd", "sd1h", "sd15m") + HIDDEN_TFS))   # 22.11: 1W gizli
    if symbol:
        filters.append(SetupJournal.symbol.ilike(f"%{symbol}%"))
    # Min skor (04.10, kullanici istegi): DETAIL sutununda GORUNEN skor ("score N · ..."). `score`
    # kolonu 30.09 oncesi 82 satirda detail'den farkli (C1 kimligi hatasi), ekrandaki sayiya uyulur.
    # Skorsuz satir (detail "score" ile baslamiyor) filtre aciksa dusar. Ozet de bu filtreye uyar.
    min_score_i = int(min_score) if min_score.strip().isdigit() and int(min_score) <= 11 else None
    if min_score_i is not None:
        filters.append(and_(
            SetupJournal.detail.like("score %"),
            cast(func.substr(SetupJournal.detail, 7), Integer) >= min_score_i,
        ))

    # Ozet asama filtresinden ONCE ve SQL'de: hangi kapi kac kazanci engelledi / kac kaybi onledi.
    grouped = (await db.execute(
        select(
            SetupJournal.best_stage,
            SetupJournal.outcome,
            func.count(SetupJournal.id),
            func.sum(case((SetupJournal.outcome == "win", SetupJournal.rr), else_=0.0)),
        )
        .where(*filters)
        .group_by(SetupJournal.best_stage, SetupJournal.outcome)
    )).all()
    per_stage: dict[str, dict] = {}
    for best_stage, outcome, n, win_rr in grouped:
        acc = per_stage.setdefault(best_stage, {"oc": Counter(), "n": 0, "r_if": 0.0})
        acc["oc"][outcome or "-"] += n
        acc["n"] += n
        if outcome == "win":
            acc["r_if"] += float(win_rr or 0.0)
        elif outcome == "loss":
            acc["r_if"] -= n
    all_rows = [
        {"code": code, "label": label, "n": acc["n"], "oc": acc["oc"], "r_if": round(acc["r_if"], 2)}
        for code, label in journal.STAGES
        if (acc := per_stage.get(code))
    ]
    # Motorun CRT saymadigi adaylar (PRE_SETUP_STAGES) ozetten ve TOPLAM'dan ayri (28.09, kullanici
    # istegi): C2 araligin disinda kapanmis "setup"lar (-700R) ozeti bogup toplami anlamsiz kiliyordu.
    # Veri DB'de duruyor -- olcum betikleri onlari kontrol grubu olarak kullaniyor; ayri katlanmis bolumde.
    summary = [r for r in all_rows if r["code"] not in PRE_SETUP_STAGES]
    pre_summary = [r for r in all_rows if r["code"] in PRE_SETUP_STAGES]

    def _totals(rows_: list[dict]) -> dict:
        return {
            "setups": sum(r["n"] for r in rows_),
            "win": sum(r["oc"].get("win", 0) for r in rows_),
            "loss": sum(r["oc"].get("loss", 0) for r in rows_),
            "tp_before_entry": sum(r["oc"].get("tp_before_entry", 0) for r in rows_),
            "no_touch": sum(r["oc"].get("no_touch", 0) for r in rows_),
            "tracking": sum(r["oc"].get("pending", 0) + r["oc"].get("filled", 0) for r in rows_),
            "signal": sum(r["oc"].get("signal", 0) for r in rows_),
            "r_if": round(sum(r["r_if"] for r in rows_), 2),
        }

    totals = _totals(summary)
    pre_totals = _totals(pre_summary)

    # Satir listesi: katlanmis durur; yalniz acikken (veya kapi linkiyle gelindiginde) cekilir.
    if stage != "all":
        filters.append(SetupJournal.best_stage == stage)
    else:
        # Satir listesi de varsayilan olarak CRT saymadigi adaylari gostermez (kapi linkiyle gelinir).
        filters.append(SetupJournal.best_stage.notin_(tuple(PRE_SETUP_STAGES)))
    total = (await db.execute(select(func.count(SetupJournal.id)).where(*filters))).scalar() or 0
    total_pages = max(1, (total + _JOURNAL_PAGE_SIZE - 1) // _JOURNAL_PAGE_SIZE)
    page = min(max(1, page), total_pages)
    show_rows = bool(rows_open) or stage != "all"
    rows = []
    if show_rows:
        rows = (await db.execute(
            select(SetupJournal).where(*filters)
            .order_by(desc(SetupJournal.last_seen))
            .offset((page - 1) * _JOURNAL_PAGE_SIZE).limit(_JOURNAL_PAGE_SIZE)
        )).scalars().all()
    filter_qs = urlencode({"tf": tf, "stage": stage, "symbol": symbol, "days": days,
                           "min_score": "" if min_score_i is None else min_score_i, "rows_open": 1})
    return {
        "rows": rows,
        "show_rows": show_rows,
        "page": page,
        "total_pages": total_pages,
        "total": total,
        "filter_qs": filter_qs,
        "summary": summary,
        "totals": totals,
        "pre_summary": pre_summary,
        "pre_totals": pre_totals,
        "tf": tf,
        "stage": stage,
        "symbol": symbol,
        "days": days,
        "min_score": min_score_i,
        "stages": journal.STAGES,
        "stage_labels": journal.STAGE_LABELS,
        "outcome_labels": journal.OUTCOME_LABELS,
    }


@app.get("/sd", response_class=HTMLResponse)
@app.get("/sd-signals", response_class=HTMLResponse)
@app.get("/sd-izleme", response_class=HTMLResponse)
async def sd_closed_redirect():
    """29.11: S/D kapali -- eski S/D linkleri (yer imi) Dashboard'a."""
    return RedirectResponse(url="/", status_code=303)


# 29.11 (kullanici): S/D stratejisi komple kapatildi -- route yorumda, eski link Dashboard'a duser (asagi).
# @app.get("/sd", response_class=HTMLResponse)
# async def sd_hub_page(request: Request, db: AsyncSession = Depends(get_db)):
    # """S/D tek sayfa (03.11, kullanici): ?view=radar|journal|signals, ?tf=sd|sd1h|sd15m (signals: all). Ayni sablonlar,
    # `sd_hub=True` ile kendi basliklarini/CRT sekmelerini gizleyip `_sd_tabs.html`'i basar."""
    # user = get_current_user(request)
    # if not user:
        # return RedirectResponse(url="/login", status_code=303)
    # q = request.query_params
    # view = q.get("view") or "radar"
    # view = view if view in ("radar", "journal", "signals", "score") else "radar"
    # tf = q.get("tf") or "sd"
    # if view == "score":
        # # S/D Skor Tablosu (04.11, kullanici): app/sd_score_table.py, arayuz Turkce
        # from app.sd_score_table import build_sd_score_table
        # data = await build_sd_score_table(db, tf)
        # return templates.TemplateResponse(request=request, name="sd_score_table.html", context={
            # "user": user, "active_page": "sd", "sd_view": "score", **data,
        # })
    # if view == "signals":
        # tf = tf if tf in ("all", "sd", "sd1h", "sd15m") else "all"
        # from app.sd_signals import build_sd_signals, week_start_tsi
        # date_from = q.get("date_from") if "date_from" in q else week_start_tsi()
        # data = await build_sd_signals(db, tf=tf, status=q.get("status") or "all", market=q.get("market") or "all",
                                      # direction=q.get("direction") or "all", date_from=date_from or "",
                                      # date_to=q.get("date_to") or "", page=int(q.get("page") or 1),
                                      # result=q.get("result") or "all", confirm=q.get("confirm") or "all")
        # base_qs = urlencode({"tf": data["tf"], "market": data["market"], "direction": data["direction"],
                             # "result": data["result"], "confirm": data["confirm"],
                             # "date_from": data["date_from"], "date_to": data["date_to"]})
        # return templates.TemplateResponse(request=request, name="sd_signals.html", context={
            # "user": user, "active_page": "sd", "sd_hub": True, "sd_view": "signals", "base_qs": base_qs,
            # "week_start": week_start_tsi(), **data,
        # })
    # tf = tf if tf in ("sd", "sd1h", "sd15m") else "sd"
    # if view == "journal":
        # ctx = await _journal_context(db, tf, q.get("stage") or "all", q.get("symbol") or "",
                                     # int(q.get("days") or 7), int(q.get("page") or 1), int(q.get("rows_open") or 0),
                                     # q.get("min_score") or "")
        # return templates.TemplateResponse(request=request, name="setup_journal.html", context={
            # "user": user, "active_page": "sd", "sd_hub": True, "sd_view": "journal", **ctx,
        # })
    # return templates.TemplateResponse(request=request, name="radar.html", context={
        # "user": user, "active_page": "sd", "sd_hub": True, "sd_view": "radar",
        # "tf": tf, "tf_label": _tf_label(tf), **_radar_filters(request),
    # })


# ──────────────────── Analytics Page ────────────────────

@app.get("/analytics", response_class=HTMLResponse)
async def analytics_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    tf: str = Query(default="1d"),   # 12.12: 4H kapatildi
):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)

    tf = _parse_tf(tf)
    result = await db.execute(
        select(Signal).where(_tf_filter(tf), _visible_tf()).order_by(Signal.created_at)   # 29.11: 4H FX gizli
    )
    all_signals = result.scalars().all()

    closed = [s for s in all_signals if s.result is not None and s.rr_value is not None]
    # Equity islemin KAPANDIGI ana gore (R o an gerceklesir); haftalik R asagida dolum haftasina gore.
    _epoch = datetime.min.replace(tzinfo=timezone.utc)
    closed.sort(key=lambda s: _signal_closed_at(s) or _utc(s.created_at) or _epoch)

    equity_data = []
    cumulative = 0.0
    for s in closed:
        cumulative += s.rr_value
        ca = _signal_closed_at(s) or _utc(s.created_at)
        equity_data.append({
            "date": ca.astimezone(_TSI).strftime("%Y-%m-%d") if ca else "",
            "rr": round(cumulative, 2),
        })

    results_count = {"win": 0, "loss": 0, "breakeven": 0}
    for s in closed:
        o = _trade_outcome(s)
        results_count[o] = results_count.get(o, 0) + 1

    direction_count = {"LONG": 0, "SHORT": 0}
    for s in closed:
        direction_count[s.direction] = direction_count.get(s.direction, 0) + 1

    market_count: dict[str, int] = {}
    for s in closed:
        market_count[s.market_type] = market_count.get(s.market_type, 0) + 1

    # Haftalik R kapanis haftasina gore (Dashboard donem ozetiyle ayni kural, 22.10); equity de kapanisa gore.
    weekly_rr: dict[str, float] = {}
    for s in sorted(closed, key=lambda s: _signal_period_at(s) or _utc(s.created_at) or _epoch):
        ca = _signal_period_at(s) or _utc(s.created_at)
        if ca:
            week_key = ca.astimezone(_TSI).strftime("%Y-W%W")
            weekly_rr[week_key] = round(weekly_rr.get(week_key, 0) + s.rr_value, 2)

    weekly_labels = list(weekly_rr.keys())[-12:]
    weekly_values = [weekly_rr[k] for k in weekly_labels]

    symbol_perf: dict[str, dict] = {}
    for s in closed:
        if s.symbol not in symbol_perf:
            symbol_perf[s.symbol] = {"total_rr": 0, "count": 0, "wins": 0}
        symbol_perf[s.symbol]["total_rr"] += s.rr_value
        symbol_perf[s.symbol]["count"] += 1
        if _trade_outcome(s) == "win":
            symbol_perf[s.symbol]["wins"] += 1

    top_symbols = sorted(symbol_perf.items(), key=lambda x: x[1]["total_rr"], reverse=True)[:10]
    top_sym_labels = [s[0] for s in top_symbols]
    top_sym_values = [round(s[1]["total_rr"], 2) for s in top_symbols]

    return templates.TemplateResponse(request=request, name="analytics.html", context={
        "user": user,
        "equity_data": equity_data,
        "results_count": results_count,
        "direction_count": direction_count,
        "market_count": market_count,
        "weekly_labels": weekly_labels,
        "weekly_values": weekly_values,
        "top_sym_labels": top_sym_labels,
        "top_sym_values": top_sym_values,
        "total_closed": len(closed),
        "tf": tf,
        "tf_label": _tf_label(tf),
    })


# ──────────────────── Scan Logs Page ────────────────────



@app.get("/logs", response_class=HTMLResponse)
async def logs_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
    page: int = Query(default=1, ge=1),
):
    # Engine Report sekmesi 28.09'da kapatildi (saglik/BACKFILL Dashboard'da, kapi elemeleri
    # /setup-journal'da); ayni rapor terminalde: python scripts/logstat.py. Eski ?view=report
    # linki Events'e duser.
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)

    count_result = await db.execute(select(func.count()).select_from(EventLog))
    total = count_result.scalar() or 0
    total_pages = max(1, (total + LOGS_PER_PAGE - 1) // LOGS_PER_PAGE)

    logs_result = await db.execute(
        select(EventLog)
        .order_by(desc(EventLog.created_at))
        .offset((page - 1) * LOGS_PER_PAGE)
        .limit(LOGS_PER_PAGE)
    )
    logs = logs_result.scalars().all()

    return templates.TemplateResponse(request=request, name="logs.html", context={
        "user": user,
        "logs": logs,
        "page": page,
        "total_pages": total_pages,
        "total": total,
        "view": "events",
    })


# ──────────────────── Charts (coklu grafik) ────────────────────

@app.get("/charts", response_class=HTMLResponse)
async def charts_page(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    from app.exchange import SYMBOLS_BY_MARKET, to_display_symbol

    groups = [
        ("Crypto", [to_display_symbol(s) for s in SYMBOLS_BY_MARKET.get("crypto", [])]),
        ("FX", [to_display_symbol(s) for m, syms in SYMBOLS_BY_MARKET.items() if m != "crypto" for s in syms]),
    ]
    return templates.TemplateResponse(request=request, name="charts.html", context={
        "user": user,
        "active_page": "charts",
        "symbol_groups": [(g, [(sym, _fmt_ui_symbol(sym)) for sym in syms]) for g, syms in groups],
    })


@app.get("/api/charts/candles")
async def api_chart_candles(request: Request):
    """Gecmis (disk/tek REST) + canli store; ayrinti app/charts.py."""
    user = get_current_user(request)
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    from app import charts

    symbol = (request.query_params.get("symbol") or "BTCUSDT.P").strip()
    tf = request.query_params.get("tf") or "4h"
    if tf not in charts.CHART_TFS:
        return JSONResponse(status_code=400, content={"error": f"tf: {', '.join(charts.CHART_TFS)}"})
    since = request.query_params.get("since")
    try:
        since_i = int(since) if since else None
    except ValueError:
        since_i = None
    done = market_data.status().get("bootstrap_done_at") is not None
    return await charts.get_candles(market_data.store, symbol, tf, done, since=since_i)


@app.get("/api/charts/signals")
async def api_chart_signals(request: Request, db: AsyncSession = Depends(get_db)):
    """Sembolun acik sinyalleri + son 180 gunde kapananlar (grafik katmani)."""
    user = get_current_user(request)
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    from app.charts import ts_tsi

    symbol = (request.query_params.get("symbol") or "").strip()
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=180)
    rows = (await db.execute(
        select(Signal).where(
            Signal.symbol == symbol, _visible_tf(),
            or_(Signal.status.in_(_OPEN_STATUSES), Signal.closed_at >= since),
        ).order_by(desc(Signal.id)).limit(200)
    )).scalars().all()
    out = []
    for s in rows:
        if s.entry_price is None:
            continue
        is_open = s.status in _OPEN_STATUSES
        out.append({
            "id": s.id,
            "tf": s.timeframe,
            "tf_label": (_OPEN_TF_LABELS.get(s.timeframe) or s.timeframe or "").split("-")[0],
            "direction": s.direction,
            "status": s.status,
            "open": is_open,
            "entry": s.entry_price,
            "sl": s.initial_stop_loss if s.initial_stop_loss is not None else s.stop_loss,
            "sl_now": s.stop_loss,
            "tp": s.take_profit,
            "start": ts_tsi(s.entry_filled_time or s.cisd_time or s.created_at),
            "filled": ts_tsi(s.entry_filled_time),
            "closed": ts_tsi(s.closed_at),
            "rr": s.rr_value,
            "outcome": _trade_outcome(s) if not is_open else None,
        })
    return {"symbol": symbol, "signals": out}


# ──────────────────── Radar (Canli Izleme) ────────────────────

@app.get("/radar", response_class=HTMLResponse)
async def radar_page(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    from app.scanner import _market_enabled
    tf = _parse_tf(request.query_params.get("tf"))
    return templates.TemplateResponse(request=request, name="radar.html", context={
        "user": user,
        "active_page": "radar",
        "tf": tf,
        "tf_label": _tf_label(tf),
        "market_off": not _market_enabled(tf, "fx"),   # 01.12: 4H'te kripto disi kapali
        **_radar_filters(request),
    })


def _radar_filters(request: Request) -> dict:
    """Radar filtreleri (01.11, kullanici): market (all|crypto|fx — kripto disi hepsi FX),
    yon (all|long|short), yalniz setup'lar (no_setup / no_data gizli)."""
    q = request.query_params
    market = (q.get("market") or "").lower()
    direction = (q.get("dir") or "").lower()
    return {
        "market": market if market in ("crypto", "fx") else "all",
        "direction": direction if direction in ("long", "short") else "all",
        "setups_only": q.get("setups") == "1",
    }


@app.get("/api/radar")
async def api_radar(request: Request):
    user = get_current_user(request)
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    from collections import Counter as _Counter

    from app.scanner import _market_enabled, _min_rr_for_market, get_radar_snapshot

    tf = _parse_tf(request.query_params.get("tf"))
    flt = _radar_filters(request)
    snap = get_radar_snapshot(strategy=tf)
    # 29.11: S/D kapatildi
    # if tf.startswith("sd"):
    #     from app.sd_signals import _fmt_p          # 03.11 (kullanici): S/D sayfalarinda fiyat 2 ondalik (>= 10)
    #     _px = lambda v: _fmt_p(v) if v is not None else None
    # else:
    _px = lambda v: _fmt_price(v) if v is not None else None
    ws = market_data.status()

    symbols = []
    for e in snap["symbols"]:
        # Filtre ozet kartlarina da uysun diye sayimdan once uygulanir.
        is_crypto = (e.get("market") or "").lower() == "crypto"
        if flt["market"] == "crypto" and not is_crypto:
            continue
        if flt["market"] == "fx" and is_crypto:
            continue
        if flt["direction"] != "all" and (e.get("direction") or "").lower() != flt["direction"]:
            continue
        if flt["setups_only"] and e["state"] in ("no_setup", "no_data"):
            continue
        # 01.12 (kullanici): kapali market radarda gosterilmez (29.11'den beri 4H kripto disi sinyal acmiyor).
        if not _market_enabled(tf, e.get("market")):
            continue
        # 01.12 (kullanici): min RR'nin altindaki setupta RR yazilmaz, satir listenin sonuna (skorsuzlarin ustune) iner.
        rr_low = e.get("rr") is not None and float(e["rr"]) < _min_rr_for_market(e.get("market"))
        meta = dict(RADAR_STATE_META.get(e["state"], {"label": e["state"], "color": "gray", "rank": 9}))
        if e["state"] == "bias_mismatch":
            meta["label"] = "1D bias opposite (structure/ICT)"
        symbols.append({
            "symbol": _fmt_ui_symbol(e["symbol"], e.get("market")),
            "market": (e.get("market") or "").upper(),
            "state": e["state"],
            "label": meta["label"],
            "color": meta["color"],
            "rank": meta["rank"],
            "direction": e.get("direction"),
            "score": e.get("score"),
            "bias": e.get("bias"),
            "weekly_bias": e.get("weekly_bias"),
            "rr": None if rr_low else e.get("rr"),
            "rr_low": rr_low,
            "entry": _px(e.get("entry")),
            "sl": _px(e.get("sl")),
            "tp": _px(e.get("tp")),
            "smt": _fmt_ui_symbol(e.get("smt"), "crypto") if e.get("smt") else None,
            "pd": e.get("pd"),
            "c2_closed": e.get("c2_closed"),
            "ifvg": e.get("ifvg"),
            "bpr": e.get("bpr"),
            "model": e.get("model"),
            # "same_color": bool(e.get("same_color")),  # eski bilgi alani; UI'da gosterilmiyor
            # Setup'i tanimlayan mumlarin acilis zamani (TSI, "16.09 15:00"): purge = C2,
            # crt = C1. Radar'da "bu setup hangi muma ait" sorusu ancak boyle cevaplanıyordu.
            "purge_time": _fmt_date_tsi(e["purge_time"]) if e.get("purge_time") else None,
            "crt_bar_time": _fmt_date_tsi(e["crt_bar_time"]) if e.get("crt_bar_time") else None,
            "updated_at": _fmt_date_tsi(e["updated_at"]) if e.get("updated_at") else None,
            # S/D sekmesinin sutunlari (29.11: S/D kapatildi)
            # "sd": e.get("sd"),
        })
    # 01.10 (kullanici): yuksek skor en ustte; skoru olmayan (no_setup / no_data) en altta.
    # Esit skorda eski sira (durum onceligi, sonra sembol).
    # 01.12: RR < min RR olanlarin RR'si bos. 02.12 (kullanici: "skor siralamasi bozulmus"): skor once,
    # RR'si dusuk satir yalniz ESIT skorda alta iner (skor 7 low-RR, skor 3 satirin altina dusmesin).
    symbols.sort(key=lambda x: (x["score"] is None, -(x["score"] or 0), x["rr_low"], x["rank"], x["symbol"]))

    cnt = _Counter(s["state"] for s in symbols)
    # 29.11: S/D kapatildi
    # if tf.startswith("sd"):
    #     # S/D sekmesi: canli bolge (olu haric) = setup, kapiyi gecen = "waiting" karsiligi.
    #     live = sum(n for k, n in cnt.items() if k.startswith("sd_") and k != "sd_dead")
    #     summary = {
    #         "total": len(symbols), "waiting": cnt.get("sd_ready", 0),
    #         "potential": live - cnt.get("sd_ready", 0), "setups": live,
    #         "idle": cnt.get("no_setup", 0) + cnt.get("no_data", 0),
    #     }
    if True:   # 29.11: eski `else` dali (CRT ozeti), girinti korunsun diye
        summary = {
            "total": len(symbols),
            "waiting": cnt.get("waiting", 0),
            "potential": (
                cnt.get("no_cisd", 0) + cnt.get("c2_open", 0) + cnt.get("low_rr", 0) + cnt.get("missed", 0)
                + cnt.get("invalidated", 0)  # + cnt.get("same_color", 0)  # eski hard filter
                + cnt.get("tight_stop", 0) + cnt.get("bias_mismatch", 0)
                + cnt.get("cluster_limit", 0) + cnt.get("same_setup", 0) + cnt.get("liq_unswept", 0) + cnt.get("liq_broken", 0)
                + cnt.get("stale", 0) + cnt.get("same_bar_sl", 0) + cnt.get("week_gap", 0)
                + cnt.get("past_sl", 0) + cnt.get("missed_quality", 0) + cnt.get("no_confirm", 0)
            ),
            "setups": sum(cnt.get(k, 0) for k in (
                "waiting", "c2_open", "no_cisd", "low_rr", "missed", "stopped", "invalidated",
                # "same_color",  # eski hard filter
                "tight_stop", "bias_mismatch", "cluster_limit", "same_setup", "liq_unswept", "liq_broken", "low_quality",
                "has_open", "duplicate", "deleted_before", "corr_open", "stale", "same_bar_sl", "week_gap",
                "past_sl", "missed_quality", "no_confirm",
            )),
            "idle": cnt.get("no_setup", 0) + cnt.get("no_data", 0),
        }

    return JSONResponse(content={
        "ws": {
            "connected": bool(ws.get("connected")),
            "running": bool(ws.get("running")),
            "last_message_at": ws.get("last_message_at"),
            "symbol_count": ws.get("symbol_count"),
            "subscription_count": ws.get("subscription_count"),
            "subscription_breakdown": ws.get("subscription_breakdown"),
        },
        "last_update": _fmt_date_tsi(snap["last_update"]) if snap["last_update"] else None,
        "summary": summary,
        "symbols": symbols,
    })


# ──────────────────── Scanner Page ────────────────────

@app.get("/scanner", response_class=HTMLResponse)
async def scanner_page(request: Request):
    """Scanner sayfasi 28.09'da kapatildi: WS durumu, Telegram testi ve sembol sayisi Dashboard
    saglik seridinde, sembol bazli durum Radar'da. Eski yer imleri Dashboard'a gider.
    Manuel tarama API'si (/api/scan) duruyor."""
    return RedirectResponse(url="/", status_code=303)


# ──────────────────── Scanner API ────────────────────

@app.post("/api/scan")
async def trigger_scan(request: Request, db: AsyncSession = Depends(get_db)):
    user = get_current_user(request)
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    if scan_state["running"]:
        return JSONResponse(status_code=409, content={"error": "Scan already running"})

    scan_state["running"] = True
    try:
        body = {}
        try:
            body = await request.json()
        except Exception:
            body = {}
        raw_tf = (body or {}).get("tf") or request.query_params.get("tf")
        scan_tf = "all" if raw_tf in (None, "", "all", "both") else _parse_tf(raw_tf)
        scan_result = await run_scan(db, timeframe=scan_tf, source="manual", store=market_data.store)
        scan_state["last_run"] = datetime.now(timezone.utc).isoformat()
        scan_state["last_result"] = (
            f"{len(scan_result['new_setups'])} setup, "
            f"{len(scan_result['activated'])} active, "
            f"{len(scan_result['closed'])} closed, "
            f"{len(scan_result['breakeven'])} breakeven"
        )
        return JSONResponse(content={
            "success": True,
            "new_setups": len(scan_result["new_setups"]),
            "activated": len(scan_result["activated"]),
            "closed": len(scan_result["closed"]),
            "breakeven": len(scan_result["breakeven"]),
            "setups": [
                {
                    "symbol": _fmt_ui_symbol(s.symbol, getattr(s, "market_type", None)),
                    "direction": s.direction,
                    "purge_type": s.purge_type,
                }
                for s in scan_result["new_setups"]
            ],
            "active_signals": [
                {
                    "symbol": _fmt_ui_symbol(s.symbol, s.market_type),
                    "direction": s.direction,
                    "entry": s.entry_price, "sl": s.stop_loss, "tp": s.take_profit,
                }
                for s in scan_result["activated"]
            ],
            "breakeven_symbols": [_fmt_ui_symbol(sym, "crypto") for sym in scan_result["breakeven"]],
        })
    except Exception as e:
        log.exception("Scan failed")
        scan_state["last_result"] = f"Error: {e}"
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        scan_state["running"] = False


@app.get("/api/scan-status")
async def get_scan_status(request: Request):
    user = get_current_user(request)
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    return JSONResponse(content=scan_state)


@app.post("/api/recalc-scores")
async def recalc_scores(request: Request, db: AsyncSession = Depends(get_db)):
    """Mevcut sinyallerin kalite skorlarını yeniden hesapla."""
    user = get_current_user(request)
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    import httpx
    import pandas as pd

    from app.config import BINGX_REST_BASE, BOOTSTRAP_LIMITS
    from app.crt_engine import _calc_live_setup_bias, check_smt_divergence, detect_pd_arrays
    from app.exchange import (
        correlated_symbol,
        fetch_ohlcv,
        from_display_symbol,
        to_display_symbol,
    )

    signals_q = await db.execute(select(Signal))
    all_sigs = signals_q.scalars().all()
    if not all_sigs:
        return JSONResponse(content={"updated": 0})

    updated = 0
    async with httpx.AsyncClient(base_url=BINGX_REST_BASE, timeout=15.0) as client:
        for sig in all_sigs:
            try:
                bingx_symbol, _market = from_display_symbol(sig.symbol)

                from app.scanner import STRATEGY_CFG, STRATEGY_4H
                # Kapali strateji (1H) baska stratejinin ayariyla skorlanmasin; 1W'nin HTF'si REST'te
                # yok (haftalik mum 1D'den sentez) -- ikisi de atlanir.
                if (sig.timeframe or STRATEGY_4H) not in STRATEGY_CFG or sig.timeframe == "1w":
                    continue
                cfg = STRATEGY_CFG[sig.timeframe or STRATEGY_4H]
                htf = cfg["htf"]
                ltf = cfg["ltf"]
                smt_hours = float(cfg["smt_window_hours"])
                df_4h = await fetch_ohlcv(bingx_symbol, htf, limit=60, client=client)
                if df_4h is None or len(df_4h) < 16:
                    continue
                df_4h = df_4h.sort_index()

                htf_bias = sig.htf_bias or "NEUTRAL"

                # Skoru olusturma anindaki mantikla ayni tut: setup'in CRT mumunu
                # crt_bar_time uzerinden bul ve canli skorlayiciyi uygula.
                if sig.crt_bar_time is None:
                    continue
                crt_ts = pd.Timestamp(sig.crt_bar_time)
                crt_ts = crt_ts.tz_localize("UTC") if crt_ts.tzinfo is None else crt_ts.tz_convert("UTC")
                if crt_ts not in df_4h.index:
                    continue
                crt_idx = df_4h.index.get_loc(crt_ts)
                if crt_idx + 1 >= len(df_4h):
                    continue

                # Purge indeksi (C1'den 1-2 mum sonra olabilir) purge_time'dan bulunur.
                purge_idx = None
                if sig.purge_time is not None:
                    pt = pd.Timestamp(sig.purge_time)
                    pt = pt.tz_localize("UTC") if pt.tzinfo is None else pt.tz_convert("UTC")
                    if pt in df_4h.index:
                        purge_idx = df_4h.index.get_loc(pt)

                # PD array tespiti (purge C2) -> kademeli skor (major + FVG|OB)
                df_1d = await fetch_ohlcv(bingx_symbol, "1d", limit=BOOTSTRAP_LIMITS.get("1d", 60), client=client)
                if df_1d is not None:
                    df_1d = df_1d.sort_index()
                pd_labels = detect_pd_arrays(df_4h, df_1d, crt_idx, sig.direction, purge_idx=purge_idx)

                df_ltf = await fetch_ohlcv(
                    bingx_symbol, ltf, limit=BOOTSTRAP_LIMITS.get(ltf, 200), client=client,
                )
                bias, score, parts, _feats = _calc_live_setup_bias(
                    df_4h, crt_idx, sig.direction, htf_bias,
                    pd_labels=pd_labels, purge_idx=purge_idx, df_1d=df_1d,
                    df_ltf=df_ltf, timeframe=sig.timeframe or STRATEGY_4H, with_parts=True,
                )
                # 29.10 4H yeni tablo: CISD mumu guclu kalemi (sinyalin kendi onay mumundan), tavan icinde (29.11: 10).
                from app.crt_engine import CISD_STRONG_DISP, SCORE_V2_TFS, base_score_cap
                from app.scanner import _cisd_features, _min_score
                if (sig.timeframe or STRATEGY_4H) in SCORE_V2_TFS:
                    disp = _cisd_features(sig, df_ltf, sig.direction).get("cisd_disp")
                    if isinstance(disp, (int, float)) and disp >= CISD_STRONG_DISP:
                        score = max(0, min(base_score_cap(sig.timeframe or STRATEGY_4H), int(parts.get("raw") or 0) + 1))

                # SMT bonusu (detection ile ayni mantik): korele parite 15M
                # divergence varsa +SMT_QUALITY_BONUS (max 10). purge_time'a gore sabitlenir.
                corr = correlated_symbol(bingx_symbol)
                smt_pair = None
                if corr is not None and sig.purge_time is not None:
                    df_15m = df_ltf
                    corr_15m = await fetch_ohlcv(corr, ltf, limit=BOOTSTRAP_LIMITS.get(ltf, 200), client=client)
                    bonus = smt_bonus_for(sig.timeframe or "4h", sig.symbol, sig.market_type)
                    if bonus > 0 and check_smt_divergence(   # 29.10: puansiz SMT (4H altcoin) yazilmaz
                        df_15m, corr_15m, sig.direction, sig.purge_time, window_hours=smt_hours,
                    ):
                        smt_pair = to_display_symbol(corr)
                        score = min(int(cfg.get("max_score", MAX_QUALITY_SCORE)), int(score) + bonus)
                        if score >= _min_score(cfg):
                            bias = "BULLISH" if sig.direction == "LONG" else "BEARISH"
                        elif score <= 3:
                            bias = "BEARISH" if sig.direction == "LONG" else "BULLISH"

                sig.bias = bias
                sig.bias_score = score
                sig.smt_pair = smt_pair
                from app.crt_engine import key_level_labels
                if (sig.timeframe or STRATEGY_4H) in SCORE_V2_TFS:   # 29.10: 4H'te puani veren key level temasi
                    sig.pd_array = ",".join(key_level_labels(_feats, pd_labels)) or None
                else:
                    sig.pd_array = ",".join(pd_labels) if pd_labels else None
                if purge_idx is not None:
                    sig.c2_closed = bool(purge_idx < (len(df_4h) - 1))
                updated += 1
            except Exception:
                continue

        await db.commit()

    return JSONResponse(content={"updated": updated})


# ──────────────────── Telegram API ────────────────────

@app.post("/api/telegram-test")
async def telegram_test(request: Request):
    user = get_current_user(request)
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    from app.telegram import is_configured, send_test_message  # noqa: E402

    if not is_configured():
        return JSONResponse(content={
            "success": False,
            "error": "Telegram token or chat ID is not configured. Check your .env file.",
        })

    ok = await send_test_message()
    return JSONResponse(content={
        "success": ok,
        "error": None if ok else "Message could not be sent. Check your token and chat ID.",
    })


# ──────────────────── Paper Trades (deneme islem gunlugu) ────────────────────
# Elle tutulan islem kaydi: motorun karnesi Signal'da, burasi INSAN kararini olcer.
# Mantik app/paper_trades.py'de; burada yalniz route + sablon baglami.

_PAPER_VIEWS = ("overview", "trades", "calendar", "import")
_PAPER_TABS = ("all", "open", "closed")
_PAPER_MARKET_KEYS = {key for key, _ in paper.MARKET_OPTIONS}


def _paper_filters(request: Request) -> dict:
    q = request.query_params
    f = {key: (q.get(key) or "").strip()
         for key in ("symbol", "direction",
                     "date_from", "date_to", "date_basis")}

    def _multi(name: str, allowed) -> list[str]:
        # Coklu secim: parametre tekrarlanabilir ya da virgullu gelebilir; sira korunur, tekrar atilir.
        vals: list[str] = []
        for value in q.getlist(name):
            vals.extend(v for v in value.split(",") if v in allowed and v not in vals)
        return vals

    f["markets"] = _multi("market_type", _PAPER_MARKET_KEYS)
    f["results"] = _multi("result", paper.RESULT_KEYS)
    f["sessions"] = _multi("session", paper.SESSION_KEYS)
    # Varsayilan giris tarihi: bu haftanin Pazartesi'si (TSI) -- Signals sayfasiyla ayni sozlesme.
    # Parametre HIC yoksa uygulanir; kullanici alani bosaltip gonderirse tarih filtresi kalkar.
    if "date_from" not in q:
        f["date_from"] = _period_range("week", 0)[0].astimezone(_TSI).strftime("%Y-%m-%d")
    return f


def _paper_qs(f: dict, view: str, tab: str, kind: str, offset: int) -> tuple[str, str]:
    """(qs, filter_qs). qs = her sey (form gonderimi / satir islemleri geri donerken);
    filter_qs = YALNIZ filtreler -- sekme ve donem linkleri view/tab/period'i kendileri yazar
    (tekrarlanan parametrede Starlette ilkini aldigi icin ikisini birlestirmek kirilgan)."""
    items: list[tuple[str, str]] = [
        (key, f[key]) for key in ("symbol", "direction") if f.get(key)
    ]
    items.extend(("market_type", mk) for mk in f["markets"])
    items.extend(("result", r) for r in f["results"])
    items.extend(("session", s) for s in f["sessions"])
    items.extend((("date_from", f.get("date_from") or ""), ("date_to", f.get("date_to") or "")))
    if f.get("date_basis") == "closed":
        items.append(("date_basis", "closed"))
    head = [("view", view), ("tab", tab), ("period", kind), ("offset", str(offset))]
    return urlencode(head + items), urlencode(items)


async def _paper_context(
    request: Request, db: AsyncSession, *, errors: list[str] | None = None, full: bool = True,
) -> dict:
    """Sayfa baglami. `full=False` yalnizca tablo parcasi icin: 30 sn'de bir yenilenen
    istek panolari (donem ozeti / takvim) hesaplamaz."""
    q = request.query_params
    view = (q.get("view") or "overview").lower()
    view = view if view in _PAPER_VIEWS else "overview"
    tab = (q.get("tab") or "all").lower()
    tab = tab if tab in _PAPER_TABS else "all"
    # Takvim her zaman aylik; donem secicisi o sekmede gizlenir. "all" = tum zamanlar (22.10, overview).
    if view == "calendar":
        kind = "month"
    else:
        kind = q.get("period") if q.get("period") in ("month", "all") else "week"
    try:
        offset = max(-520, min(0, int(q.get("offset") or 0))) if kind != "all" else 0
    except ValueError:
        offset = 0
    try:
        page = max(1, int(q.get("page") or 1))
    except ValueError:
        page = 1

    f = _paper_filters(request)
    qs, filter_qs = _paper_qs(f, view, tab, kind, offset)

    now = datetime.now(timezone.utc)
    since = None
    if kind == "all":
        # Tum zamanlar: onceki donem yok, ok yok; alt satir ilk kapanan islemin tarihi.
        start, end, label = datetime(2000, 1, 1, tzinfo=timezone.utc), now + timedelta(days=1), "Tüm zamanlar"
        first = _utc((await db.execute(
            select(func.min(PaperTrade.closed_at)).where(PaperTrade.status == "closed"))).scalar())
        since = first.astimezone(_TSI).strftime("%d.%m.%Y") if first else None
    else:
        start, end, label = _period_range(kind, offset, now)
        prev_start, prev_end, _ = _period_range(kind, offset - 1, now)
    naive = lambda dt: dt.replace(tzinfo=None)  # noqa: E731  (DB'nin her yeri naive UTC)

    listing = await paper.list_page(db, f, tab, page)
    # Her sekme yalniz kendi panosunu hesaplar (tablo parcasi hicbirini).
    panels: dict = {"summary": {}, "calendar": None}
    if full and view == "calendar":
        panels["calendar"] = paper.calendar_month(
            await paper.closed_trades(db, naive(start), naive(end)),
            start.astimezone(_TSI).date(),
            (end - timedelta(days=1)).astimezone(_TSI).date(),
            await paper.open_trades_between(db, naive(start), naive(end)))
    elif full and view == "overview":
        summary = paper.period_summary(await paper.closed_trades(db, naive(start), naive(end)))
        if kind == "all":
            summary["delta_pnl"] = None
        else:
            prev = paper.period_summary(await paper.closed_trades(db, naive(prev_start), naive(prev_end)))
            summary["delta_pnl"] = (round((summary["total_pnl"] or 0.0) - (prev["total_pnl"] or 0.0), 2)
                                    if prev["n"] else None)
        panels["summary"] = summary

    # "Tabloyu bu doneme getir": ozet donem seciciye, tablo kendi tarih filtresine bagli.
    table_link = "/paper-trades?" + urlencode([
        ("view", "trades"), ("tab", tab), ("period", kind), ("offset", str(offset)),
        ("date_basis", "closed"),
        ("date_from", "" if kind == "all" else start.astimezone(_TSI).strftime("%Y-%m-%d")),
        ("date_to", "" if kind == "all" else (end - timedelta(days=1)).astimezone(_TSI).strftime("%Y-%m-%d")),
    ])

    return {
        "user": get_current_user(request),
        "active_page": "paper_trades",
        "view": view,
        "errors": errors or [],
        "markets": paper.MARKET_OPTIONS,
        "status_options": paper.STATUS_OPTIONS,
        "session_options": paper.SESSION_OPTIONS,
        "result_options": paper.RESULT_OPTIONS,
        "period": {"kind": kind, "offset": offset, "label": label, "table_link": table_link, "since": since},
        **panels,
        "listing": listing,
        "rows": listing["rows"],
        "total": listing["total"],
        "page": listing["page"],
        "total_pages": listing["total_pages"],
        "tab": tab,
        "filters": f,
        "qs": qs,
        "filter_qs": filter_qs,
        "week_start": _period_range("week", 0)[0].astimezone(_TSI).strftime("%Y-%m-%d"),
        "imported": q.get("imported"),
        "import_result": None,
    }


async def _paper_form_data(request: Request) -> dict:
    raw = await request.form()
    return {key: raw.get(key) for key in raw.keys()}


def _paper_redirect(data: dict) -> RedirectResponse:
    qs = (data.get("qs") or "").strip()
    return RedirectResponse(url=f"/paper-trades?{qs}" if qs else "/paper-trades", status_code=303)


@app.get("/paper-trades", response_class=HTMLResponse)
async def paper_trades_page(request: Request, db: AsyncSession = Depends(get_db)):
    if not get_current_user(request):
        return RedirectResponse(url="/login", status_code=303)
    ctx = await _paper_context(request, db)
    return templates.TemplateResponse(request=request, name="paper_trades.html", context=ctx)


@app.get("/paper-trades/table", response_class=HTMLResponse)
async def paper_trades_table(request: Request, db: AsyncSession = Depends(get_db)):
    """Tablonun 30 sn'lik yenilemesi (acik islemlerde canli fiyat + canli R)."""
    if not get_current_user(request):
        return HTMLResponse(status_code=401, content="")
    ctx = await _paper_context(request, db, full=False)
    return templates.TemplateResponse(request=request, name="paper_trades_table.html", context=ctx)


@app.post("/paper-trades/{trade_id}/status")
async def paper_trade_status(trade_id: int, request: Request, db: AsyncSession = Depends(get_db)):
    """Satirdaki DURUM kutusu (30.09): Acik / Win / Loss / Breakeven. Kurallar `paper.set_status`."""
    if not get_current_user(request):
        return RedirectResponse(url="/login", status_code=303)
    data = await _paper_form_data(request)
    trade = await db.get(PaperTrade, trade_id)
    if trade is not None:
        errors = paper.set_status(trade, data.get("status") or "")
        if errors:
            await db.rollback()
            ctx = await _paper_context(request, db, errors=errors)
            return templates.TemplateResponse(request=request, name="paper_trades.html", context=ctx)
        await db.commit()
    return _paper_redirect(data)


@app.post("/paper-trades/{trade_id}/delete")
async def paper_trade_delete(trade_id: int, request: Request, db: AsyncSession = Depends(get_db)):
    if not get_current_user(request):
        return RedirectResponse(url="/login", status_code=303)
    trade = await db.get(PaperTrade, trade_id)
    if trade is not None:
        await db.delete(trade)
        await db.commit()
    return _paper_redirect(await _paper_form_data(request))


# ──────────────────── TradingView içe aktarma ────────────────────
# Tek CSV (islem gecmisi) okunur, ONIZLEME gosterilir; yazma ayri bir onaydan gecer. Dogrudan
# yazmiyoruz cunku sembol eslesmeyebilir ve ayni dosya iki kez yuklenebilir. Emir dosyasi
# (SL/TP) 25.09'dan beri okunmuyor: sayfa yalniz para + win/loss gosteriyor.


def _decode_upload(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _import_payload(rows: list[dict]) -> str:
    """Onizleme satirlarini gizli alanda tasiyacak JSON (datetime -> ISO)."""
    def _clean(row: dict) -> dict:
        out = {}
        for key, value in row.items():
            out[key] = value.isoformat() if isinstance(value, datetime) else value
        return out
    return json.dumps([_clean(r) for r in rows], ensure_ascii=False)


def _payload_dt(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


@app.post("/paper-trades/import/preview", response_class=HTMLResponse)
async def paper_import_preview(
    request: Request,
    db: AsyncSession = Depends(get_db),
    trades_file: UploadFile = File(...),
):
    if not get_current_user(request):
        return RedirectResponse(url="/login", status_code=303)

    errors: list[str] = []
    rows: list[dict] = []
    warnings: list[str] = []
    try:
        rows, warnings = tv.parse_trades(_decode_upload(await trades_file.read()))
    except ValueError as exc:
        errors.append(str(exc))
    except Exception as exc:                                  # noqa: BLE001
        log.exception("paper import: dosya okunamadi")
        errors.append(f"Dosya okunamadı: {exc}")

    if rows:
        # Mukerrer koruma: ayni emir no daha once aktarildiysa satir kilitli gelir.
        seen = set((await db.execute(
            select(PaperTrade.ext_id).where(PaperTrade.ext_id.in_([r["ext_id"] for r in rows]))
        )).scalars().all())
        for row in rows:
            row["exists"] = row["ext_id"] in seen

    ctx = await _paper_context(request, db)
    ctx.update({
        "view": "import",
        "import_result": {
            "rows": rows,
            "warnings": warnings,
            "new_n": sum(1 for r in rows if not r["exists"]),
            "exists_n": sum(1 for r in rows if r["exists"]),
            "payload": _import_payload(rows),
        },
        "errors": errors,
    })
    return templates.TemplateResponse(request=request, name="paper_trades.html", context=ctx)


@app.post("/paper-trades/import/commit")
async def paper_import_commit(request: Request, db: AsyncSession = Depends(get_db)):
    if not get_current_user(request):
        return RedirectResponse(url="/login", status_code=303)
    data = await _paper_form_data(request)
    try:
        rows = json.loads(data.get("payload") or "[]")
    except json.JSONDecodeError:
        rows = []
    picked = {v for v in (await request.form()).getlist("pick") if v}
    seen = set((await db.execute(
        select(PaperTrade.ext_id).where(PaperTrade.ext_id.in_([r.get("ext_id") for r in rows]))
    )).scalars().all()) if rows else set()

    created = 0
    for row in rows:
        ext_id = row.get("ext_id")
        if ext_id in seen or (picked and ext_id not in picked):
            continue
        trade = PaperTrade(
            symbol=row.get("symbol"), market_type=row.get("market_type"),
            direction=row.get("direction"), strategy="other",
            source="manual",
            entry_price=row.get("entry"),
            entered_at=_payload_dt(row.get("entered_at")) or paper.now_utc(),
            partial_price=row.get("partial_price"), partial_fraction=row.get("partial_fraction"),
            exit_price=row.get("exit"), closed_at=_payload_dt(row.get("closed_at")),
            exit_reason="manual" if row.get("exit") is not None else None,
            status=row.get("status") or "open",
            currency=row.get("currency") or paper.DEFAULT_CURRENCY,
            qty=row.get("qty"), notional=row.get("notional"), fees=row.get("fees"),
            pnl_amount=row.get("pnl"), return_pct=row.get("return_pct"),
            ext_source="tv", ext_id=ext_id,
            note=f"TradingView içe aktarma · trade #{row.get('trade_no')}",
        )
        if trade.status == "closed":
            trade.result = paper.result_for(trade)
            if trade.entered_at and trade.closed_at:
                trade.duration_hours = round(
                    max(0.0, (trade.closed_at - trade.entered_at).total_seconds() / 3600.0), 2)
        db.add(trade)
        created += 1
    if created:
        await db.commit()
    return RedirectResponse(
        url=f"/paper-trades?view=trades&tab=all&date_from=&imported={created}", status_code=303)
