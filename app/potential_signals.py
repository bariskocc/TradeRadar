"""Potential Signals sayfasi (24.10, kullanici istegi): kapida elenip Telegram'a "POTANSIYEL" olarak bildirilen 1D/1W
setuplar (`scanner._notify_gated_potential`, tablo `potential_notices`). Varsayilan bu hafta (Pazartesi 00:00 TSI);
iptal olan satir silinmez, DURUM sutununda "Cancelled" yazar.

Kaynaklar (ayni anahtar: strateji + sembol + yon + purge_time):
- `potential_notices`: bildirim zinciri (durum, kapi, iptal nedeni, bildirim anindaki seviyeler -- 24.10'dan beri).
- `setup_journal`: sonuc -- kullanici kurali, TP once mi SL once mi (giris dolmadan TP de TP). Seviyesi olmayan eski
  bildirimde seviyeler de buradan.
- `signals`: zincir sinyale dondu ise o sinyalin bugunku durumu (bekliyor / aktif / kapandi).
Motor kararina dokunmaz; yalniz okur.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import BiasJournal, PotentialNotice, SetupJournal, Signal

log = logging.getLogger(__name__)

TSI = timezone(timedelta(hours=3))
PAGE_SIZE = 50
# 28.11 (kullanici): R:R < 2 bildirim sayfada gosterilmez (mevcut < 2 satirlar DB'den silindi). RR'si bilinmeyen
# (CRT asamasi, seviyesiz eski satir) gorunur.
MIN_RR = 2.0
MAX_RR = 5.0   # 28.11 (kullanici): 5R ustu gercekci degil (once 10; OILBRENT 1D #17 32.13R) -- sayfada yok, mevcutlar silindi
# 28.11: eski zincir satirinda mumdan cikan bu sonuclar kesin -- DB'ye yazilir (`potential_notices.result`).
FROZEN_RESULTS = frozenset({"tp", "tp_nofill", "sl", "be50", "be", "expired"})

# Motorun setup'i neden almadigi (kapi). scanner._GATED_NOTIFY_GATES ile ayni anahtarlar.
GATE_LABELS = {
    "bias_mismatch": "1D bias opposite",
    "low_quality": "Score below threshold",
    "score7_gate": "Score-7 gate (structural entry / key level)",
    "cluster_limit": "Same-direction cluster limit",
    "has_open": "Open signal on this symbol",
    "corr_open": "Correlated pair has an open signal",
    "duplicate": "Setup already saved",
    "same_setup": "Same setup already traded on another coin",
    "deleted_before": "Deleted before (sticky)",
    "no_cisd": "Waiting for CISD",
    "low_rr": "R:R below 2",
    "target_taken": "Target already taken",
    "missed_quality": "Score low when price touched entry",
}
# 28.11 (kullanici): WHY NOT TAKEN sutunu Turkce (yalniz bu sutun; STATUS nedenleri GATE_LABELS / CANCEL_LABELS'ten).
GATE_LABELS_TR = {
    "bias_mismatch": "1D bias ters yönde",
    "low_quality": "Skor eşiğin altında",
    "score7_gate": "Sınır skor kapısı (yapısal giriş / key level yok)",
    "cluster_limit": "Aynı yönde küme limiti dolu",
    "has_open": "Bu sembolde açık sinyal var",
    "corr_open": "Korele paritede açık sinyal var",
    "duplicate": "Setup zaten kayıtlı",
    "same_setup": "Aynı setup başka coinde işlemde",
    "deleted_before": "Daha önce silindi (aynı CRT bir daha açılmaz)",
    "no_cisd": "CISD bekleniyor",
    "low_rr": "R:R 2'nin altında",
    "target_taken": "Hedef zaten alınmış",
    "past_sl": "Fiyat SL'yi geçmiş",
    "missed_quality": "Girişe değdiğinde skor düşüktü (C2 açıkken)",
}
CANCEL_LABELS = {
    "crt_gone": "CRT structure broke",
    "crt_replaced": "Replaced by a newer CRT",
    "expired": "No CISD in time",
    "target_taken": "Target already taken", "past_tp": "Target already taken", "near_tp": "Target almost taken",
    "past_sl": "Price passed SL", "stale": "Stale retest", "week_gap": "Weekend gap", "invalidated": "CRT 60% crossed",
    "missed_quality": "Score low at retest", "same_setup_swap": "Replaced by a better same setup", "same_setup": "Same setup limit full at fill",
    "cluster_limit": "Cluster limit full at fill", "corr_open": "Correlated pair in trade at fill", "liq_unswept": "Liquidity not swept", "liq_broken": "CRT broken (close beyond C2)",
    "tight_stop": "Stop too tight",
}
# Durum anahtari -> (etiket, renk). Renk siniflari sablonun basinda acik yazili (Tailwind tarar).
STATUS_META = {
    "watch_open": ("Watching · C2 open", "yellow"),
    "watch_closed": ("Watching · C2 closed", "yellow"),
    "signal_waiting": ("Signal · waiting entry", "blue"),
    "signal_active": ("Signal · active", "blue"),
    "signal_closed": ("Signal · closed", "green"),
    "signal_cancelled": ("Cancelled (signal deleted)", "red"),
    "cancelled": ("Cancelled", "red"),
    # 11.11 yeni zincir (scanner._potential_chain_step)
    "pot_crt": ("CRT · waiting CISD", "yellow"),
    "pot_wait": ("Waiting entry", "yellow"),
    "pot_fill": ("Entry touched", "blue"),
    "pot_done": ("Finished", "green"),
    "pot_lowq": ("Low quality", "gray"),
}
STATUS_FILTERS = (("all", "All"), ("watch", "Watching"), ("signal", "Became signal"), ("cancelled", "Cancelled"))
# 11.11: motorun %50 kismi kar + BE kurali -- kismi kar alinip kalan girise dondu.
RESULT_META = {
    "tp": ("TP", "green"),
    "tp_nofill": ("TP (no fill)", "green"),
    "be50": ("50% + BE", "yellow"),
    "be": ("BE 0R", "gray"),   # 22.11: 1D kismi kar kapali -- %50'de BE, girise donus
    "sl": ("SL", "red"),
    "expired": ("Expired", "gray"),
    "filled": ("Filled · open", "blue"),
    "open": ("Open", "gray"),
    # 28.11 (kullanici, GBPCHF 1D #193): CRT asamasinda (WAITING gitmeden) iptal olan zincir -- islem hic olmadi.
    "no_trade": ("No trade", "gray"),
}
# Filtre secenekleri (01.11, kullanici istegi). Kripto disi hepsi FX (Radar ile ayni).
# 11.11 (kullanici): market filtresi coklu secim -- bos secim = hepsi. Eski tek deger (all / crypto / fx) da okunur.
# 12.12 (kullanici): yalniz Crypto / FX -- FX = kripto disi hepsi (metal / endeks / petrol dahil); eski metal|index|oil
# linkleri FX'e duser.
MARKET_FILTERS = (("crypto", "Crypto"), ("fx", "FX"))


def _market_key(symbol: str) -> str:
    return "crypto" if _is_crypto(symbol) else "fx"


def norm_markets(market) -> list[str]:
    """Sorgu degeri (tek str ya da liste) -> gecerli market listesi; 'all' / bos = []. Sira MARKET_FILTERS'a gore."""
    vals = [market] if isinstance(market, str) else list(market or [])
    keep = {("crypto" if v == "crypto" else "fx") for v in vals if v in ("crypto", "fx", "metal", "index", "oil")}
    return [k for k, _ in MARKET_FILTERS if k in keep]
DIRECTION_FILTERS = (("all", "All"), ("long", "LONG"), ("short", "SHORT"))
# 11.11 (kullanici): filtrede TP ve Open ayrilmaz -- "TP" = TP + TP (no fill), "Open" = dolmus acik + dolmamis acik.
# 13.12 (kullanici): "No trade" satirlari sayfada yok -> filtre secenegi de kalkti.
RESULT_FILTERS = (("all", "All"), ("tp", "TP"), ("be50", "50% + BE"), ("be", "BE 0R"), ("sl", "SL"), ("open", "Open"), ("expired", "Expired"))
_TRADE_RESULTS = frozenset({"tp", "sl", "be", "be50", "filled"})   # dolmus islem (korele kurali bunlara bakar)


def _naive(v):
    return v.replace(tzinfo=None) if v is not None else None


def _corr_display(symbol: str) -> str | None:
    """Gercek sinyalin `corr_open` kapisiyla ayni eslestirme (scanner._pot_corr_display)."""
    try:
        from app.exchange import correlated_symbol, from_display_symbol, to_display_symbol
        cs = correlated_symbol(from_display_symbol(symbol)[0])
        return to_display_symbol(cs) if cs else None
    except Exception:
        return None


def _journal_fill(j) -> tuple:
    """Eski satirin (dolum zamani kaydi yok) dolum / bitis zamani: Journal `entries.chosen` (yaklasik -- Journal seviyesi)."""
    if j is None or not j["entries"]:
        return None, None
    try:
        import json
        ch = (json.loads(j["entries"]) or {}).get("chosen") or {}
        f = datetime.fromisoformat(ch["t"]) if ch.get("t") else None
        e = ch.get("at") or j["outcome_at"]
        e = datetime.fromisoformat(str(e)[:19]) if e else None
        return f, e
    except Exception:
        return None, None


def _drop_correlated(rows: list, real: dict) -> list:
    """13.12 (kullanici: "korele paritede mevcut islem varsa, gercek sistemimizdeki gibi 2. islem hic mevcut olmamali"):
    dolum aninda korele parite islemdeyse (gercek 1D sinyal ya da sayfada kalan baska potansiyel) potansiyel satir duser.
    Ilk dolan kazanir (esitlikte once bildirilen). Gercek sinyal satiri hic dusmez. `real`: sembol -> [(dolum, bitis)]."""
    def busy(spans, f):
        return any(s <= f and (e is None or e > f) for s, e in spans)

    kept: dict = {}
    drop = set()
    order = sorted((r for r in rows if r.get("_fill") is not None), key=lambda r: (r["_fill"], r["_created"] or r["_fill"], r["id"]))
    for r in order:
        corr = _corr_display(r["symbol"])
        is_sig = r["status"].startswith("signal") and r["status"] != "signal_cancelled"
        if not is_sig and corr is not None and (busy(kept.get(corr, ()), r["_fill"]) or busy(real.get(corr, ()), r["_fill"])):
            drop.add(r["id"])
            continue
        kept.setdefault(r["symbol"], []).append((r["_fill"], r["_exit"]))
    return [r for r in rows if r["id"] not in drop]
_RESULT_GROUP = {"tp": {"tp", "tp_nofill"}, "open": {"open", "filled"}}


def _result_match(res: str, flt: str) -> bool:
    return flt == "all" or res in _RESULT_GROUP.get(flt, {flt})


def _is_crypto(symbol: str) -> bool:
    return (symbol or "").upper().endswith("USDT.P")


def week_start_tsi(now: datetime | None = None) -> str:
    """Bu haftanin Pazartesi'si (TSI) -- Signals sayfasiyla ayni varsayilan."""
    n = (now or datetime.now(timezone.utc)).astimezone(TSI)
    return (n - timedelta(days=n.weekday())).strftime("%Y-%m-%d")


def _tsi_day(value: str, end: bool = False) -> datetime | None:
    try:
        d = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=TSI)
    except (TypeError, ValueError):
        return None
    if end:
        d += timedelta(days=1)
    return d.astimezone(timezone.utc).replace(tzinfo=None)


def _key(strategy, symbol, direction, purge_time) -> tuple:
    return (strategy, symbol, direction, str(purge_time)[:19] if purge_time is not None else None)


def _fmt_tsi(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, str):
        try:
            v = datetime.fromisoformat(v[:19])
        except ValueError:
            return v
    if v.tzinfo is None:
        v = v.replace(tzinfo=timezone.utc)
    return v.astimezone(TSI).strftime("%d.%m %H:%M")


def _result(row, notice=None) -> str:
    """Setup Journal sonucu, TP once mi SL once mi (sinyale donmus setupta golge k=1 -- score_outcome ile ayni).

    11.11 (kullanici): motorun %50 kismi kar + BE kurali -- golge k=1 kismi kari tetikleyip (`pa`) kalan yariyi girişte
    kapattiysa (`cur` = be) sonuc "50% + BE"; eskiden duz TP/SL oldugu icin SL (ya da TP) yaziliyordu."""
    if row is None:
        return "open"
    import json
    from app.score_outcome import outcome_of
    o, _rr = outcome_of(row)
    # 11.11 (XAGUSD 1D 10.11): Journal 1D/1W seviyeleri C2 kapanisinda / sinyalde yeniden donuyor, eski seviyelerin
    # sonucu `pre_c2`'de kalir. Bildirim o eski seviyelerle gittiyse sonuc oradan (yoksa kazanan satir "Open" gorunuyordu).
    try:
        pre = json.loads(row["pre_c2"]) if row["pre_c2"] else None
    except Exception:
        pre = None
    if (pre and notice is not None and notice.entry is not None and pre.get("entry") is not None
            and abs(float(pre["entry"]) - float(notice.entry)) < 1e-9
            and (notice.sl is None or abs(float(pre.get("sl") or 0) - float(notice.sl)) < 1e-9)):
        po = pre.get("o") or pre.get("outcome")
        if po in ("win", "loss", "tp_before_entry", "filled"):
            o = po
            return {"win": "tp", "loss": "sl", "tp_before_entry": "tp_nofill", "filled": "filled"}[o]
    try:
        sh = (json.loads(row["shadow"]) if row["shadow"] else {}).get("1") or {}
    except Exception:
        sh = {}
    if sh.get("pa") and sh.get("cur") == "be" and o in ("win", "loss"):
        return "be50"
    if o == "win":
        return "tp"
    if o == "tp_before_entry":
        return "tp_nofill"
    if o == "loss":
        return "sl"
    if o == "filled":
        return "filled"
    if o in ("open", "no_touch"):
        # 28.11 (kullanici: eski iptal satiri hala "Open"): Journal'da bunlar NIHAI -- ufukta TP/SL yok (open) ya da giris
        # yok (no_touch). Sayfada "Open" yaziyordu; dogrusu suresi doldu.
        return "expired"
    return "open"


def _replay_notice(n, store, j=None) -> tuple[str, float | None] | None:
    """11.11 (GBPNZD 1D 11.11: sayfa SL diyordu, fiyat bildirimdeki SL'ye hic gitmemisti): ESKI zincir satirinin sonucu
    BILDIRIMDEKI seviyelerle, store'daki kapanmis LTF mumlarindan -- yeni zincirle ayni kural (`scanner.pot_step_bar`:
    %50'de yarisi + kalan BE, dolum mumunda yalniz SL). Journal'in seviyeleri bildirimdekinden farkli olabiliyor
    (1D C2 acikken donan kosan SL). Store yoksa / bildirim anini kapsamiyorsa None -> Journal'a dusulur.

    11.11 (XAUUSD 1D #13): bildirim seviyesi 24.10'dan once kaydedilmiyordu -> o satirlarda Journal'in seviyeleri (`j`).
    Ve TP, C2 acilisindan bildirim anina kadar ZATEN alindiysa sonuc "TP (girise donmeden)" -- kullanici kurali TP once mi;
    eski zincir "hedef alindi" kapisindaki setuplari da bildiriyordu (XAUUSD: C2 16.09 22:00'de TP, bildirim 18.09, o
    anda fiyat SL'nin ustundeydi -> oynatma "SL" yaziyordu)."""
    def _jv(k):
        try:
            return j[k] if j is not None else None
        except (KeyError, IndexError):
            return None
    entry = n.entry if n.entry is not None else _jv("entry")
    sl = n.sl if n.sl is not None else _jv("sl")
    tp = n.tp if n.tp is not None else _jv("tp")
    rr = n.rr if n.rr is not None else _jv("rr")
    if store is None or entry is None or sl is None or tp is None or n.created_at is None:
        return None
    try:
        from types import SimpleNamespace
        from app.exchange import from_display_symbol
        from app.scanner import POT_HORIZON, POT_LTF, pot_bars, pot_step_bar
        raw, _ = from_display_symbol(n.symbol)
        ltf_name = "4h" if n.strategy == "1w" else "1h"
        df = store.get_df(raw, ltf_name)
        if df is None or len(df) < 2:
            return None
        ltf, horizon = POT_LTF.get(n.strategy, timedelta(hours=1)), POT_HORIZON.get(n.strategy, timedelta(hours=120))
        start = n.created_at.replace(tzinfo=None) if n.created_at.tzinfo is None else             n.created_at.astimezone(timezone.utc).replace(tzinfo=None)
        if n.entry is None:
            # Seviyeler Journal'dan: oynatma o seviyelerin dondugu andan (eski zincir anahtari yeni CRT'ye TASIYABILIYORDU --
            # #31 US100 bildirim 25.09, C1 21.10; bildirim anindan oynatmak baska CRT'nin seviyesini eski mumlarla sinardi)
            la = _jv("levels_at") or _jv("first_seen")
            try:
                la_dt = datetime.fromisoformat(str(la)[:19]) if la is not None else None
            except ValueError:
                la_dt = None
            if la_dt is not None and la_dt > start:
                start = la_dt
        first = df.index[0].to_pydatetime().replace(tzinfo=None)
        if first > start:
            return None   # store bildirim anini kapsamiyor
        if n.purge_time is not None and n.crt_bar_time is not None:
            # Supurmeden bildirime: TP zaten alindi mi. Pencere C2'nin C1 ucunu (setup tarafi) ILK delen mumdan SONRA baslar --
            # #56 BTC LONG: C2 ilk saatte C1 tepesine (TP) degmis, C1 dibini sonra supurmustu; supurmeden onceki temas TP degil.
            def _naive(x):
                return x.replace(tzinfo=None) if x.tzinfo is None else x.astimezone(timezone.utc).replace(tzinfo=None)
            c1s, c2 = _naive(n.crt_bar_time), _naive(n.purge_time)
            c1_len = timedelta(days=7) if n.strategy == "1w" else timedelta(days=1)
            c1_bars = pot_bars(df, c1s, ltf, until=min(c1s + c1_len, c2))
            if c1_bars:
                short = n.direction == "SHORT"
                c1_ext = max(h for _t, h, _l in c1_bars) if short else min(l_ for _t, _h, l_ in c1_bars)
                swept = False
                for _bts, hi_, lo_ in pot_bars(df, c2, ltf, until=start):
                    if not swept:
                        swept = (hi_ > c1_ext) if short else (lo_ < c1_ext)
                        continue   # supurme mumunda TP sayilmaz (mum ici sira bilinmez)
                    if (lo_ <= tp) if short else (hi_ >= tp):
                        return "tp_nofill", None
        t = SimpleNamespace(state="wait", strategy=n.strategy, direction=n.direction, entry=entry, sl=sl, tp=tp, rr=rr,
                            filled_at=None, partial_at=None, result=None, result_r=None, result_at=None)
        last_close = None
        for bts, hi_, lo_ in pot_bars(df, start, ltf, until=start + horizon):   # 11.11: yalniz pencere (hiz)
            close_at = (bts + ltf).replace(tzinfo=None)
            pot_step_bar(t, bts, hi_, lo_, ltf)
            last_close = close_at
            if t.state == "done":
                return t.result, t.result_r
        if last_close is not None and last_close >= start + horizon - ltf:
            return "expired", None
        return ("filled", None) if t.state == "fill" else ("open", None)
    except Exception as exc:
        log.debug("potential_signals: replay failed for %s: %s", getattr(n, "symbol", "?"), exc)
        return None


def _result_r(res: str, rr) -> float | None:
    """28.11 (kullanici: sonucta kac R kazanildigi gorunsun): zincir / oynatma R yazmadiysa sonuctan -- TP (dolmadan TP
    dahil, kullanici kurali TP once mi) tam RR, 50% + BE 0.25 x RR, BE 0, SL -1. Acik / suresi dolan: yok."""
    if res == "sl":
        return -1.0
    if res == "be":
        return 0.0
    if rr is None:
        return None
    if res in ("tp", "tp_nofill"):
        return round(float(rr), 2)
    if res == "be50":
        return round(0.25 * float(rr), 2)
    return None


def _signal_result(sig) -> tuple[str, float | None] | None:
    """28.11: zincir gercek sinyale donduyse sonuc SINYALIN gerceklesen sonucu (OILWTI 1D 27.11: sinyal dolup TP oldu,
    zincir dolumu WAITING'den once kaldigi icin "TP (no fill)" yaziyordu). Acik / bekleyen sinyalde None."""
    st = (getattr(sig, "status", None) or "").lower()
    if st in ("waiting_entry", "pending_cisd"):
        return None
    r = sig.rr_value
    if st == "active":
        return "filled", None
    ex = (sig.exit_reason or "").lower()
    if ex == "be" or st == "breakeven":
        return ("be50" if sig.partial_size else "be"), r
    if r is None:
        return None
    if ex == "tp" or r > 0:
        return "tp", r
    return ("sl" if r < 0 else "be"), r


def _chain_result(n) -> str | None:
    """Yeni zincirin kendi sonucu (mesajdaki seviyeler, scanner._track_potential_bar).
    28.11: CRT asamasinda iptal = "No trade" (eskiden "Open" yaziyordu -- iptal edilmis zincir acik kalmis gibi)."""
    if n.result:
        return n.result
    if n.state == "crt" and n.cancelled:
        return "no_trade"
    if n.state == "fill":
        return "filled"
    if n.state in ("wait", "crt"):
        return "open"
    return None


def _signal_status(sig) -> str:
    st = (getattr(sig, "status", None) or "").lower()
    if st == "waiting_entry" or st == "pending_cisd":
        return "signal_waiting"
    if st == "active":
        return "signal_active"
    return "signal_closed"


async def build_potential_signals(
    db: AsyncSession, *, tf: str = "all", date_from: str = "", date_to: str = "", status: str = "all",
    market="all", direction: str = "all", result: str = "all", page: int = 1, store=None, all_rows: bool = False,
) -> dict:
    tf = tf if tf in ("all", "1d") else "all"   # 22.11: 1W kapatildi -- sayfada yok (zincirleri arka planda sonuclanir)
    status = status if status in dict(STATUS_FILTERS) else "all"
    markets = norm_markets(market)
    direction = direction if direction in dict(DIRECTION_FILTERS) else "all"
    result = result if result in dict(RESULT_FILTERS) else "all"
    q = select(PotentialNotice).where(PotentialNotice.strategy != "1w")
    # 28.11 (kullanici): korele paritesi potansiyel islemdeyken dusen zincir sayfaya yazilmaz (scanner.POT_CORR_REASON)
    q = q.where((PotentialNotice.cancel_reason.is_(None)) | (PotentialNotice.cancel_reason != "corr_potential"))
    if tf != "all":
        q = q.where(PotentialNotice.strategy == tf)
    dfrom, dto = _tsi_day(date_from), _tsi_day(date_to, end=True)
    if dfrom is not None:
        q = q.where(PotentialNotice.created_at >= dfrom)
    if dto is not None:
        q = q.where(PotentialNotice.created_at < dto)
    q = q.order_by(PotentialNotice.created_at.desc())
    error = None
    try:
        notices = (await db.execute(q)).scalars().all()
    except Exception as exc:   # sayfa akisi bozulmasin
        log.warning("potential_signals: okunamadi: %s", exc)
        notices, error = [], str(exc)

    # Journal + Signal satirlari: sembol bazinda tek sorgu, eslestirme Python'da (purge_time bicimi tablolar arasi farkli).
    syms = sorted({n.symbol for n in notices})
    jmap: dict = {}
    smap: dict = {}
    real_spans: dict = {}
    if syms:
        try:
            t = SetupJournal.__table__
            for r in (await db.execute(select(t).where(t.c.symbol.in_(syms)))).mappings().all():
                jmap[_key(r["strategy"], r["symbol"], r["direction"], r["purge_time"])] = r
            for s in (await db.execute(select(Signal).where(Signal.symbol.in_(syms)))).scalars().all():
                smap[_key(s.timeframe or "4h", s.symbol, s.direction, s.purge_time)] = s
            # 13.12: korele kurali icin gercek sinyallerin islem pencereleri (korele sembol sayfada olmayabilir)
            for sym, tf_, f_, c_ in (await db.execute(select(Signal.symbol, Signal.timeframe, Signal.entry_filled_time,
                                                              Signal.closed_at).where(Signal.entry_filled_time.isnot(None)))).all():
                real_spans.setdefault((tf_ or "4h", sym), []).append((_naive(f_), _naive(c_)))
        except Exception as exc:
            log.warning("potential_signals: journal/signal okunamadi: %s", exc)

    # 1D bias: BILDIRIM ANINDAKI deger -- bildirimden once kapanmis son gunun `bias_journal.combined`'i (29.11, kullanici).
    # Journal `htf_bias` son degerlendirmeye ait (bayat), bu yuzden yalniz karne satiri yoksa yedek.
    bmap: dict = {}
    if syms:
        try:
            for sym, day, comb in (await db.execute(
                    select(BiasJournal.symbol, BiasJournal.day, BiasJournal.combined)
                    .where(BiasJournal.symbol.in_(syms), BiasJournal.combined.isnot(None))
                    .order_by(BiasJournal.day))).all():
                bmap.setdefault(sym, []).append((day.replace(tzinfo=None), comb))
        except Exception as exc:
            log.warning("potential_signals: bias karnesi okunamadi: %s", exc)

    def _bias_at(sym, at):
        if at is None:
            return None
        at = at.replace(tzinfo=None)
        best = None
        for day, comb in bmap.get(sym, ()):
            if day + timedelta(hours=24) <= at:
                best = comb
            else:
                break
        return best

    rows = []
    frozen = 0
    for n in notices:
        k = _key(n.strategy, n.symbol, n.direction, n.purge_time)
        j, sig = jmap.get(k), smap.get(k)
        new_chain = n.state in ("crt", "wait", "fill", "done", "lowq")
        if sig is not None:
            # 28.11 (USDJPY 1D #64): ayni CRT'nin gercek sinyali varsa satir o sinyaldir -- zincirin sonradan "iptal"
            # olmasi (eski zincir sinyal kapandiktan sonra crt_replaced yazdi) "Cancelled + TP" gibi celiski gosteriyordu.
            st, why = _signal_status(sig), ""
        elif n.state == "signal":
            # 28.11: sinyali silinen zincir (eski zincirin outbox'u `cancelled` da yazar) "Cancelled" + bos neden
            # gorunuyordu (AUDJPY #85, NZDJPY #93, NZDCAD #99, ETH #136) -- bu dal `cancelled`'dan once.
            st = "signal_cancelled"
            why = (j["deleted_reason"] if j is not None and j["deleted_reason"] else "")
            why = CANCEL_LABELS.get(why, GATE_LABELS.get(why, why))
        elif n.cancelled:
            st = "cancelled"
            why = CANCEL_LABELS.get(n.cancel_reason or "", n.cancel_reason or "")
            if not why and j is not None and j["deleted_reason"]:
                # 28.11: eski zincirde neden yazilmadan kapanan satir (outbox) -- Journal'in silme nedeni
                why = CANCEL_LABELS.get(j["deleted_reason"], GATE_LABELS.get(j["deleted_reason"], j["deleted_reason"]))
            # 11.11: ayni C2'nin TERS yonlu satiri varsa "yeni CRT" degil -- C2 C1'in obur ucunu (bu setup'in TP'si) aldi,
            # motor ayni mumu ters yonde okudu (XAGUSD 1D 10.11). Eski zincir bunu crt_replaced diye iptal ediyordu.
            opp = "LONG" if n.direction == "SHORT" else "SHORT"
            if n.cancel_reason == "crt_replaced" and _key(n.strategy, n.symbol, opp, n.purge_time) in jmap:
                why = "Target reached (C2 swept the other C1 end)"
        elif new_chain:
            st, why = "pot_" + n.state, ""
        else:
            st = "watch_closed" if (n.state or "").startswith("closed") else "watch_open"
            why = ""
        label, color = STATUS_META[st]
        res, res_r = (_chain_result(n) if new_chain and n.state != "lowq" else None), n.result_r
        sres = _signal_result(sig) if sig is not None else None
        if sres is not None:
            res, res_r = sres
        old_row = not new_chain and sig is None
        if res is None and old_row and n.result:
            res, res_r = n.result, n.result_r   # 28.11: sabitlenmis sonuc (asagi)
        if res is None:
            rp = _replay_notice(n, store, j)
            if rp is not None and old_row and rp[0] in FROZEN_RESULTS:
                # 28.11 (kullanici): eski satirin sonucu mumdan KESINLESINCE yazilir, bir daha hesaplanmaz -- hafta sonu
                # FX mumu store'da yok, oynatma None donup Journal'a dusuyordu (ayni satir Pazartesi farkli sonuc).
                n.result, n.result_r = rp
                frozen += 1
            res, res_r = rp if rp is not None else (_result(j, n), None)
        # CISD: zincirin kaydi (11.11+), sinyalinki, yoksa Journal'in ilk CISD kirilimi (retrace.brk); CRT asamasinda bos
        cisd = n.cisd_time or (getattr(sig, "cisd_time", None) if sig is not None else None)
        if cisd is None and j is not None and j["retrace"] and n.state != "crt":
            try:
                import json
                b = (json.loads(j["retrace"]) or {}).get("brk") or {}
                cisd = datetime.fromisoformat(b["cisd"]) if b.get("cisd") else None
            except Exception:
                cisd = None
        rlabel, rcolor = RESULT_META[res]
        entry = n.entry if n.entry is not None else (j["entry"] if j is not None else None)
        sl = n.sl if n.sl is not None else (j["sl"] if j is not None else None)
        tp = n.tp if n.tp is not None else (j["tp"] if j is not None else None)
        rr = n.rr if n.rr is not None else (j["rr"] if j is not None else None)
        if sig is not None:
            # 28.11 (EURCAD 1D #144): gercek sinyal satiri sinyalin seviyeleriyle (zincir CRT asamasinda bittiyse seviyesi
            # yoktu, sonuc SL ama Entry/SL/TP bos gorunuyordu). SL = ilk stop (BE'de stop_loss girise cekilir).
            entry, tp = sig.entry_price, sig.take_profit
            sl = sig.initial_stop_loss if sig.initial_stop_loss is not None else sig.stop_loss
            rr = sig.planned_rr if sig.planned_rr is not None else rr
        elif n.state == "crt":
            # 28.11 (GBPCHF 1D #193): CRT asamasinda zincirin seviyesi yok (CISD gelmedi). Journal'in seviyesi zincir
            # bittikten SONRA (C2 kapanisinda) donmus olabiliyor -- sayfada RR 4.87 + kapi "R:R below 2" yan yana duruyordu.
            entry = sl = rr = None
            tp = n.tp
            if n.gate == "low_rr":
                continue   # 28.11: R:R < 2 sayfada yok (CRT anindaki on izleme RR'si < 2)
        if rr is not None and (float(rr) < MIN_RR or float(rr) > MAX_RR):
            continue   # 28.11: R:R < 2 ya da > 5 sayfada yok
        if res_r is None:
            res_r = _result_r(res, rr)
        score = n.score if n.score is not None else (j["score"] if j is not None else None)
        # 13.12: korele kurali icin dolum / bitis zamani (gercek sinyal > zincirin kaydi > Journal yaklasigi)
        fill_at = exit_at = None
        if res in _TRADE_RESULTS:
            if sig is not None:
                fill_at, exit_at = _naive(sig.entry_filled_time), _naive(sig.closed_at)
            elif n.filled_at is not None:
                fill_at, exit_at = _naive(n.filled_at), (_naive(n.result_at) if n.result else None)
            else:
                fill_at, exit_at = _journal_fill(j)
        rows.append(dict(
            _fill=fill_at, _exit=exit_at, _created=_naive(n.created_at),
            id=n.id, strategy=n.strategy, tf_label={"1d": "1D-1H", "1w": "1W-4H"}.get(n.strategy, n.strategy.upper()),
            symbol=n.symbol, direction=n.direction, score=int(score) if score is not None else None,
            bias=(_bias_at(n.symbol, n.created_at) or (j["htf_bias"] if j is not None else None)),
            entry=entry, sl=sl, tp=tp, rr=rr, model=(n.model or (j["model"] if j is not None else None) or "").upper(),
            # 28.11 (USDJPY #64, GBPNZD #196): "Open signal on this symbol" o acik sinyalin KENDISIYDI (sinyal bildirimden
            # once acilmisti) -- kapi yok sayilir.
            gate=("—" if (n.gate == "has_open" and sig is not None and sig.created_at is not None and n.created_at is not None
                          and sig.created_at.replace(tzinfo=None) <= n.created_at.replace(tzinfo=None))
                  else GATE_LABELS_TR.get(n.gate or "", GATE_LABELS.get(n.gate or "", n.gate or "—"))),
            gate_code=n.gate,   # 29.11: etiket degisirse sayaclar (watchlist._pot1d_near) kodla eslesir
            first_delete=(j["deleted_reason"] if j is not None else None),   # 13.12: deleted_before kapisinda ilk silinme nedeni
            status=st, status_label=label, status_color=color, status_why=why,
            result=res, result_label=rlabel, result_color=rcolor,
            notified=_fmt_tsi(n.created_at), updated=_fmt_tsi(n.updated_at),
            cisd=_fmt_tsi(cisd) if cisd is not None else "",
            result_r=res_r,
            c1=_fmt_tsi(n.crt_bar_time), c2=_fmt_tsi(n.purge_time),
            telegram=bool(n.tg_message_id),
        ))

    if frozen:
        try:
            await db.commit()
            log.info("potential_signals: %d eski satirin sonucu sabitlendi", frozen)
        except Exception as exc:
            await db.rollback()
            log.warning("potential_signals: sonuc sabitlenemedi: %s", exc)

    # 13.12 (kullanici): "No trade" (CRT asamasinda, seviye olusmadan biten zincir) sayfada yok -- islem hic olmadi.
    rows = [r for r in rows if r["result"] != "no_trade"]
    rows = _drop_correlated(rows, {sym: v for (tf_, sym), v in real_spans.items() if tf_ == "1d"})

    def _group(st: str) -> str:
        return "cancelled" if st in ("cancelled", "signal_cancelled") else ("signal" if st.startswith("signal") else "watch")

    # Market / yon her seye uyar; durum sekmesi sayaclari sonuc filtresine, sonuc ozeti durum sekmesine uyar.
    if markets:
        rows = [r for r in rows if _market_key(r["symbol"]) in markets]
    if direction != "all":
        rows = [r for r in rows if (r["direction"] or "").lower() == direction]
    by_result = [r for r in rows if _result_match(r["result"], result)]
    by_status = rows if status == "all" else [r for r in rows if _group(r["status"]) == status]
    counts = {"all": len(by_result)}
    for key, _ in STATUS_FILTERS[1:]:
        counts[key] = sum(1 for r in by_result if _group(r["status"]) == key)
    results = {k: sum(1 for r in by_status if r["result"] == k) for k in RESULT_META}
    shown_r = [r["result_r"] for r in by_status if _result_match(r["result"], result) and r["result_r"] is not None]
    total_r = round(sum(shown_r), 2)
    shown = [r for r in by_status if _result_match(r["result"], result)]
    # 12.12 (kullanici): en yeni bildirim ustte (sorgu sirasi, created_at azalan) -- 01.11-12.12 skor azalan siradaydi.
    pages = max(1, (len(shown) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(max(1, page), pages)
    return dict(
        # 13.12: all_rows -> sayfalama yok (Eliminated "Potansiyel sinyaller" sekmesi tek hesapla butun satirlari okur)
        rows=shown if all_rows else shown[(page - 1) * PAGE_SIZE: page * PAGE_SIZE], total=len(shown), page=page, pages=pages,
        counts=counts, results=results, total_r=total_r, total_r_n=len(shown_r), tf=tf, status=status, date_from=date_from, date_to=date_to,
        markets=markets, direction=direction, result=result, status_filters=STATUS_FILTERS,
        market_filters=MARKET_FILTERS, direction_filters=DIRECTION_FILTERS, result_filters=RESULT_FILTERS, error=error,
    )
