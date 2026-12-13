"""Elenen setuplar sayfasi (22.10, kullanici istegi) -- `/eliminated`.

Soru: motorun gordugu ama AKTIF SINYALE DONUSMEYEN butun setuplar (CRT saymadigi adaylar dahil) sonra ne yapti --
hangi filtre kac setup eledi, elenenler TP'ye mi SL'ye mi gitti, filtre koruyor mu kazanc mi kesiyor. Veri
Setup Journal (`setup_journal`); Journal sayfasi ayni veriyi gosteriyor ama okunmuyordu (kullanici: "journal'dan
bu verileri okumak cok zor").

Kapsam: `outcome != 'signal'` (sinyale donusen satirin izlemesi durur; waiting'e ulasip dolmadan silinen setup
izlemeye geri doner -> burada "Signal deleted before fill"). Sonuc DUZ TP/SL: Journal seviyeleri ilk goruldugu
haliyle donar, kismi kar + BE yok. Motor kararina dokunmaz; yalniz okur.

HUKUM (29.11, kullanici kurali 24.10 "TP once mi SL once mi"): sonuc = TP once (win + tp_before_entry) / SL once (loss),
giris dolumu fark etmez; dolum bazli R ikinci sirada. Karar dilimi RR >= 2 (islem acilabilir setup -- RR kapisi bircok
filtreden SONRA calistigi icin RR < 2 satirlar zaten acilmazdi; 1D same_setup "+12.8R" boyle sahteydi). Kiyas: ayni
filtrelerde BUTUN kapilari gecmis setuplar (sinyal -- dolsun dolmasin -- + market_off), sinyalde golge k=1
(`score_outcome.outcome_of`). Kural Skor Tablosu'yla ayni: WR farki >= 5 puan + tek yonlu iki oran p < 0.10.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import SetupJournal, Signal
from app.score_outcome import P_MAX, WR_BAND, outcome_of, wr_test
from app.setup_journal import PRE_SETUP_STAGES, STAGES

PAGE_SIZE = 50
DAYS_CHOICES = (7, 30, 90, 0)          # 0 = tum zamanlar
MIN_RESOLVED = 10                      # hukum icin en az cozulmus (TP once + SL once) setup -- karar diliminde, iki tarafta
MIN_RR = 2.0                           # karar dilimi: islem acilabilir setup (_min_rr_for_market)
TP_FIRST = ("win", "tp_before_entry")  # 24.10 kullanici kurali: TP once = dolsun dolmasin
# Fiyat giristen once TP'ye gittigi icin elenen filtreler: "TP once" tanim geregi -> hukum yok.
TP_BY_DEFINITION = frozenset({"target_taken", "past_tp", "near_tp"})
# Butun kapilari gecmis setuplar (kiyas kumesi); bu asamalardaki filtre kendisi haric kiyaslanir.
BASE_STAGES = ("waiting", "week_close", "market_off")

# Sayfada gosterilen filtre adi + NOT sutunu (22.10, kullanici: "tablo Turkce olsun, not alani olsun").
# (kod, ad, not) -- not: filtrenin ne yaptigi, tek cumle.
_GATES = [
    ("sweep_small", "Süpürme çok küçük", "C2, C1 ucunu eşiğin altında deldi (28.09'dan beri eşik yok, eski kayıtlar)"),
    ("range_atr", "C1 boyu ATR bandı dışında", "C1 mumu ortalama mum boyuna göre çok küçük ya da çok büyük"),
    ("c1_stale", "C1 ucu önceden alınmış", "C1'in ucu C2'den önce başka bir mumla zaten süpürülmüştü"),
    ("c2_breakout", "C2, C1 dışında kapandı", "C2 süpürdüğü ucun ötesinde kapandı — dönüş olmadı"),
    ("c2_wrong_color", "C2 yanlış renk", "C2 ters renkte kapandı (LONG'da kırmızı, SHORT'ta yeşil) — 4H'te kesin filtre"),
    ("c1_weak", "C1 gövdesi küçük", "C1 gövdesi aralığının %30'undan küçük (yalnız 4H) — 01.12'de kapandı, eski kayıtlar"),
    ("c2_doji", "C2 doji", "C2 gövdesi aralığının %10'undan küçük — kararsız mum (yalnız 4H, 02.11)"),
    ("c2_second_sweep", "C2 önce öbür ucu süpürdü", "C2 iki ucu da süpürdü; yön ilk süpürülen uçtan, bu yön sonra süpürülen (24.10)"),
    ("not_selected", "Başka CRT adayı seçildi", "Aynı anda birden çok CRT vardı, motor diğerini seçti — seçim anında hedefi zaten alınmış adaylar (motor onları bu yüzden bırakır) karar dilimine girmez (12.12)"),
    ("bias_mismatch", "1D bias ters", "Günlük bias işlem yönünün tersine"),
    ("target_taken", "Hedef önceden alınmış", "TP seviyesi setup oluşmadan fiyatça alınmıştı"),
    ("low_quality", "Skor eşiğin altında", "Kalite skoru eşiğin altında (4H/1D 7, 1W 6)"),
    ("no_cisd", "CISD / MSS yok", "Giriş seviyesi (CISD ya da MSS) bulunamadı"),
    ("low_rr", "RR 2'nin altında", "Risk/ödül oranı 2'den küçük"),
    ("score7", "Skor-7 kapısı", "Skor tam eşikte; ek şartlar (yapısal giriş, key level, kapalı C2) tutmadı"),
    ("tight_stop", "Stop çok dar", "Stop mesafesi küçük zaman diliminin mum boyundan kısa"),
    ("past_tp", "Fiyat TP'yi geçti", "Emir dolmadan fiyat TP'ye gitti"),
    ("near_tp", "Fiyat TP'ye %80 yaklaştı", "Emir dolmadan fiyat giriş → TP yolunun %80'ini gördü (28.10; fiyat akışı farkı)"),
    ("past_sl", "Fiyat SL'yi geçti", "Emir dolmadan fiyat SL'nin ötesine geçti"),
    ("invalidated", "CRT %60 geçildi", "Fiyat CRT'nin %60'ını geçti (kural 10.09'da kapandı, eski kayıtlar)"),
    ("missed_quality", "Retestte skor eşik altı (1D < 6)", "Fiyat girişe döndüğünde skor eşiğin altına düşmüştü"),
    ("stale", "Retest çok eski", "Giriş, emir açılmadan çok önce test edilmişti (bayat emir)"),
    ("week_gap", "CISD hafta kapanışından önce", "Seanslı sembolde CISD hafta sonundan önceydi, Pazartesi diriltilmedi"),
    ("cluster_limit", "Kripto küme limiti", "Aynı yönde çok sayıda kripto işlemi vardı"),
    ("liq_broken", "Likidite beklerken CRT bozuldu", "Likidite kapısındaki setupta C2'den sonra bir HTF mumu C2 ucunun (süpürmenin) ötesinde kapandı — setup bitti (29.11, ARB #258)"),
    ("liq_unswept", "Yakın asıl likidite alınmadı", "C2 ucunun hemen ötesindeki (≤ 0.1 ATR) alınmamış HTF swing / eşit dip-tepe süpürülmeden giriş yok (28.10); süpürülmediyse elendi"),
    ("liq_unswept_ltf", "Yakın LTF likiditesi alınmadı", "C2 ucunun ≤ 0.25 ATR ötesindeki alınmamış büyük LTF swing'i (13.11) — 01.12'de kapandı (1D, sonra 4H), eski kayıtlar"),
    ("no_confirm", "Teyit yok", "Key level teması da güçlü CISD de yok — skor yalnız C2 rengi, bias, fitil, IFVG'den (4H kripto, 02.11)"),
    ("same_setup", "Aynı setup başka coinde", "Aynı C1/C2 mumundan aynı yönde başka kripto sembollerde kota (1D 3) doluydu, bu setup onları geçemedi (28.10; 12.12 skor sırası)"),
    ("corr_open", "Korele paritede açık işlem", "Bağlantılı paritede zaten açık işlem vardı"),
    ("has_open", "Sembolde açık sinyal", "Aynı sembol ve stratejide açık sinyal vardı"),
    ("duplicate", "Zaten kayıtlı", "Aynı setup daha önce kaydedilmişti"),
    ("deleted_before", "Bir kez silinmiş", "Aynı CRT'nin sinyali bir kez silinmişti, yeniden açılmadı"),
    ("market_off", "4H kripto dışı kapalı", "Bütün kapıları geçti ama 4H'te kripto dışı sinyal açılmıyor (29.11) — yalnız ölçüm"),
    ("c2_open", "C2 kapanmadan bozuldu", "C2 kapanışı beklenirken setup geçerliliğini yitirdi"),
    ("waiting", "Sinyal dolmadan silindi", "Sinyal açıldı ama emir dolmadan silindi (nedeni listede)"),
    ("week_close", "Hafta kapanışında iptal", "Cuma kapanışında dolmamış setup iptal edildi"),
]
GATE_LABELS = {c: lbl for c, lbl, _ in _GATES}
# 01.12 (kullanici): kapatilan filtreler -- eski satirlari sayfada kalir ama hukum almaz ("Kapandı"), tablonun en altinda
# ayri grupta. `liq_unswept_ltf` Journal asamasi degil: `liq_unswept` satirlarindan HTF likiditesi yakin olmayanlar
# (eleme LTF seviyesinden; `_ltf_liq_cond`).
CLOSED_GATES = {"c1_weak": "01.12", "liq_unswept_ltf": "01.12"}
GATE_NOTES = {c: note for c, _, note in _GATES}
# Silinme nedeni (`deleted_reason`) -- kapi kodu degilse buradan; yoksa GATE_LABELS.
DELETE_LABELS = {"crt_gone": "CRT geçersizleşti", "crt_replaced": "başka CRT geldi",
                 "score7_gate": "Skor-7 kapısı", "manual": "elle",
                 "same_setup_swap": "aynı setupta daha iyi coin yerini aldı (02.12)"}
# Motorun kapilari hangi asamada: CRT tespiti (PRE_SETUP) / setup kapilari / sinyal sonrasi.
GROUP_PRE = "CRT tespiti"
GROUP_GATE = "Setup kapıları"
GROUP_POST = "Sinyal sonrası"
GROUP_CLOSED = "Kapatılan filtreler (eski kayıtlar)"
_POST_STAGES = {"waiting", "week_close"}

RESULT_META = {   # outcome -> (etiket, renk sinifi)
    "win": ("TP", "bg-accent-green/15 text-accent-green"),
    "loss": ("SL", "bg-accent-red/15 text-accent-red"),
    "tp_before_entry": ("TP (girişsiz)", "bg-accent-yellow/15 text-accent-yellow"),
    "ambiguous": ("Aynı mum", "bg-dark-600 text-gray-300"),
    "no_touch": ("Dolmadı", "bg-dark-600 text-gray-400"),
    "open": ("Süre doldu", "bg-dark-600 text-gray-400"),
    "pending": ("İzleniyor", "bg-accent-blue/15 text-accent-blue"),
    "filled": ("İzleniyor (doldu)", "bg-accent-blue/15 text-accent-blue"),
    None: ("Seviye yok", "bg-dark-600 text-gray-500"),
}
RESULT_FILTERS = {  # ?result= -> outcome kumesi
    "tpfirst": TP_FIRST,
    "tp": ("win",),
    "sl": ("loss",),
    "tbe": ("tp_before_entry",),
    "tracking": ("pending", "filled"),
    "other": ("ambiguous", "no_touch", "open"),
}

VERDICT_META = {
    "protect": ("Koruyor", "text-accent-green", "elenenler kapıları geçenlerden daha az TP önce görüyor — filtre kaybı önlüyor"),
    "cut": ("Kazanç kesiyor", "text-accent-red", "elenenler kapıları geçenlerden daha sık TP önce görüyor"),
    "neutral": ("Ayırmıyor", "text-gray-400", f"elenenlerle kapıları geçenler arasında fark {WR_BAND:.0f} puandan az"),
    "unclear": ("Belirsiz", "text-accent-yellow", f"fark {WR_BAND:.0f} puanı geçiyor ama şansla ayrılamıyor (p ≥ {P_MAX})"),
    "few": ("Az veri", "text-gray-500", f"karar diliminde (RR ≥ 2) çözülmüş setup {MIN_RESOLVED}'dan az"),
    "na": ("Tanım gereği", "text-gray-500", "fiyat girişten önce TP'ye gittiği için elendi — TP önce ölçüsü anlamsız"),
    "closed": ("Kapandı", "text-gray-500", "filtre kapatıldı — artık eleme yapmıyor; satırlar kapanmadan önceki elemeler"),
}


def _ns_taken_cond():
    """12.12 (kullanici): `not_selected` adayi secim aninda hedefi zaten alinmis oldugu icin mi dustu? Motor adaylari once
    "hedefi duran" kademesiyle siralar; hedefi alinmis aday kapanmis C2'siyle bile kaybeder ve Journal'da "TP once" gorunur
    (tanim geregi -- sayfa onu "Kazanc kesiyor" diye basiyordu). Bayrak `features.ns_target_consumed` (12.12+); bayraksiz eski
    satirda yaklasik: TP sonucu, kayit anindaki (ya da daha onceki) mumda. Bu satirlar karar dilimine girmez. SQL ifadesi."""
    t = SetupJournal
    flag = func.json_extract(t.features, "$.ns_target_consumed")
    return and_(t.best_stage == "not_selected",
                or_(flag == 1, and_(flag.is_(None), t.outcome.in_(TP_FIRST), t.outcome_at.isnot(None),
                                    t.levels_at.isnot(None), t.outcome_at <= t.levels_at)))


def _ltf_liq_cond():
    """`liq_unswept` satiri LTF seviyesinden mi elendi (01.12'de kapanan kural): HTF likiditesi yakin degil -- olcum
    `features.liq_beyond_atr` yok ya da > LIQ_NEAR_MAX_ATR. SQL ifadesi."""
    from app.scanner import LIQ_NEAR_MAX_ATR
    h = func.json_extract(SetupJournal.features, "$.liq_beyond_atr")
    return or_(h.is_(None), h > LIQ_NEAR_MAX_ATR)


def _row_stage(row: SetupJournal) -> str:
    """Sayfadaki filtre kodu: `liq_unswept` LTF kaynakliysa `liq_unswept_ltf` (_ltf_liq_cond'un Python hali)."""
    if row.best_stage != "liq_unswept":
        return row.best_stage
    from app.scanner import LIQ_NEAR_MAX_ATR
    h = _js(row.features).get("liq_beyond_atr")
    return "liq_unswept_ltf" if h is None or float(h) > LIQ_NEAR_MAX_ATR else "liq_unswept"


def _stage_codes() -> list[str]:
    """Journal asamalari motor sirasiyla + `liq_unswept_ltf` (liq_unswept'in hemen ardinda)."""
    out = []
    for code, _label in STAGES:
        out.append(code)
        if code == "liq_unswept":
            out.append("liq_unswept_ltf")
    return out


def _gate_group(code: str) -> str:
    if code in CLOSED_GATES:
        return GROUP_CLOSED
    if code in PRE_SETUP_STAGES:
        return GROUP_PRE
    return GROUP_POST if code in _POST_STAGES else GROUP_GATE


def _st(w: int, l: int) -> dict:
    res = w + l
    return {"res": res, "w": w, "l": l, "wr": (w / res * 100) if res else None}


def verdict(w: int, l: int, bw: int, bl: int, code: str = "") -> str:
    """Filtrenin hukmu (29.11): karar dilimindeki (RR >= 2) elenenlerin TP once orani (w / (w + l)) kapilari gecmis
    setuplarinkine (bw / (bw + bl)) gore. Dusukse filtre koruyor, yuksekse kazanc kesiyor."""
    if code in CLOSED_GATES:
        return "closed"
    if code in TP_BY_DEFINITION:
        return "na"
    if w + l < MIN_RESOLVED or bw + bl < MIN_RESOLVED:
        return "few"
    d, p_hi, p_lo = wr_test(_st(w, l), _st(bw, bl))
    if d >= WR_BAND and p_hi < P_MAX:
        return "cut"
    if d <= -WR_BAND and p_lo < P_MAX:
        return "protect"
    if abs(d) < WR_BAND:
        return "neutral"
    return "unclear"


def _js(v) -> dict:
    if not v:
        return {}
    if isinstance(v, dict):
        return v
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return {}


def _pct(x) -> Optional[str]:
    return None if x is None else f"%{float(x) * 100:.0f}"


def why_text(row: SetupJournal) -> str:
    """Elemenin nedeni, filtreye ozgu olcumle (ör. C2 rengi elemesinde C2 govde orani)."""
    f = _js(row.features_at_levels) or _js(row.features)
    code = row.best_stage
    parts: list[str] = []
    if code == "c2_wrong_color":
        b = _pct(f.get("c2_body_frac"))
        parts.append(f"C2 {'kırmızı' if row.direction == 'LONG' else 'yeşil'} kapandı" + (f", gövde oranı {b}" if b else ""))
    elif code == "c1_weak":
        b = _pct(f.get("c1_body_frac"))
        parts.append(f"C1 gövde oranı {b} (en az %30)" if b else "C1 gövdesi küçük")
    elif code == "c2_doji":
        b = _pct(f.get("c2_body_frac"))
        parts.append(f"C2 gövde oranı {b} (doji, en az %10)" if b else "C2 doji")
    elif code == "c2_second_sweep":
        parts.append("C2 önce C1 " + ("tepesini" if row.direction == "LONG" else "dibini")
                     + " süpürdü — setup ters yönde, bu uç onun hedefi")
    elif code == "c2_breakout":
        parts.append("C2, süpürdüğü C1 ucunun ötesinde kapandı")
    elif code == "range_atr" and f.get("range_atr") is not None:
        parts.append(f"C1 boyu {float(f['range_atr']):.2f}× ATR")
    elif code == "sweep_small" and f.get("sweep_pct") is not None:
        parts.append(f"süpürme %{float(f['sweep_pct']):.3f}")
    elif code == "bias_mismatch":
        parts.append(f"1D bias {row.htf_bias or '?'}, işlem {row.direction}")
    elif code == "low_rr" and row.rr is not None:
        parts.append(f"RR {row.rr:.2f} < 2")
    elif code in ("low_quality", "score7", "missed_quality") and row.score is not None:
        parts.append(f"skor {row.score:.0f}")
    elif code == "no_confirm":
        d = f.get("cisd_disp")
        parts.append("key level teması yok, CISD " + (f"{float(d):.2f}× ort. mum (< 1)" if d is not None else "zayıf"))
    elif code == "liq_unswept":
        fx = _js(row.features)
        h, l_ = fx.get("liq_beyond_atr"), fx.get("ltf_liq_atr")
        if _row_stage(row) == "liq_unswept_ltf":
            parts.append("LTF swing'i " + (f"{float(l_):.2f} ATR ötede" if l_ is not None else "yakında") + " alınmamıştı")
        elif h is not None:
            parts.append(f"HTF likidite {float(h):.2f} ATR ötede alınmamıştı")
    elif code == "tight_stop" and f.get("stop_range_mult") is not None:
        parts.append(f"stop {float(f['stop_range_mult']):.2f}× LTF mum boyu")
    elif row.deleted_reason:
        reason = DELETE_LABELS.get(row.deleted_reason) or GATE_LABELS.get(row.deleted_reason, row.deleted_reason)
        parts.append(f"silindi: {reason}")
    rec = f.get("reclaim_pct")
    if rec is not None and code not in ("c2_breakout",) and float(rec) < 25:
        parts.append(f"zayıf C2 geri dönüşü %{float(rec):.0f}")
    return " · ".join(parts)


def row_r(row: SetupJournal) -> Optional[float]:
    if row.outcome == "win" and row.rr is not None:
        return round(float(row.rr), 2)
    if row.outcome == "loss":
        return -1.0
    return None


def row_hours(row: SetupJournal) -> Optional[float]:
    """Sonuca kac saatte gidildi: TP/SL'de girisin dolumundan, girissiz TP'de seviyelerin donmasindan."""
    if row.outcome_at is None:
        return None
    start = row.entry_touched_at if row.outcome in ("win", "loss") else row.levels_at
    if start is None:
        return None
    return round((row.outcome_at - start).total_seconds() / 3600, 1)


def _base_filters(tf: str, market: str, days: int, symbol: str, eliminated: bool = True) -> list:
    t = SetupJournal
    flt = [or_(t.outcome.is_(None), t.outcome != "signal")] if eliminated else []
    if tf != "all":
        flt.append(t.strategy == tf)
    else:
        # S/D (03.11) kendi sekmesinde okunur, CRT ozetine karismaz; 1W 22.11'de kapatildi (main.HIDDEN_TFS)
        flt.append(t.strategy.notin_(("sd", "sd1h", "sd15m", "1w", "4h")))   # 12.12: 4H kapatildi
    if market == "crypto":
        flt.append(t.market_type == "crypto")
    elif market == "fx":
        flt.append(t.market_type != "crypto")
    if days:
        flt.append(t.purge_time >= datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days))
    if symbol:
        flt.append(t.symbol.ilike(f"%{symbol}%"))
    return flt


async def _signal_reference(db: AsyncSession, tf: str, market: str, days: int) -> dict:
    """Ayni donemde gercekten acilan sinyaller (kapanis zamanina gore): W/L/BE + gercek R -- kiyas icin."""
    flt = [Signal.closed_at.is_not(None), Signal.result.is_not(None),
           # 22.11: 1W, 12.12: 4H kapatildi (main.HIDDEN_TFS ile ayni kural; timeframe NULL = eski 4H)
           func.coalesce(Signal.timeframe, "4h").notin_(("1w", "4h"))]
    if tf != "all":
        flt.append(Signal.timeframe == tf)
    if market == "crypto":
        flt.append(Signal.market_type == "crypto")
    elif market == "fx":
        flt.append(Signal.market_type != "crypto")
    if days:
        flt.append(Signal.closed_at >= datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days))
    rows = (await db.execute(select(Signal.result, Signal.exit_reason, Signal.rr_value).where(*flt))).all()
    w = l = be = 0
    r = 0.0
    for res, ex, rv in rows:
        if ex == "be":
            be += 1          # kismi karli BE DB'de result='win' -- main._trade_outcome kurali
        elif res == "win":
            w += 1
        elif res == "loss":
            l += 1
        else:
            be += 1
        r += float(rv or 0.0)
    n = w + l + be
    return {"n": n, "w": w, "l": l, "be": be, "r": round(r, 2),
            "wr": round(w / (w + l) * 100, 1) if w + l else None}


async def _baseline(db: AsyncSession, tf: str, market: str, days: int, symbol: str) -> list[tuple[str, str]]:
    """Kiyas kumesi (29.11): ayni filtrelerde BUTUN kapilari gecmis setuplar -- sinyale donusen (dolsun dolmasin,
    dolmadan silinen `waiting` dahil) + `market_off`. Karar dilimi RR >= 2. Doner: [(best_stage, sonuc)];
    sinyalde sonuc golge k=1'den (`outcome_of`)."""
    t = SetupJournal
    flt = _base_filters(tf, market, days, symbol, eliminated=False)
    flt.append(or_(t.outcome == "signal", t.best_stage.in_(BASE_STAGES)))
    rows = (await db.execute(select(t.best_stage, t.outcome, t.shadow, t.entries, t.rr).where(*flt))).all()
    out = []
    for st, o, sh, ent, rr in rows:
        o2, rr2 = outcome_of({"outcome": o, "shadow": sh, "entries": ent, "rr": rr})
        if (rr2 or 0.0) >= MIN_RR:
            out.append((st, o2))
    return out


def _base_counts(items: list[tuple[str, str]], skip: str = "") -> tuple[int, int]:
    w = sum(1 for st, o in items if st != skip and o in TP_FIRST)
    l_ = sum(1 for st, o in items if st != skip and o == "loss")
    return w, l_


async def build_eliminated(db: AsyncSession, *, tf: str = "1d", market: str = "all", days: int = 30,
                           gate: str = "all", result: str = "all", symbol: str = "", page: int = 1) -> dict:
    # 12.12 (kullanici): sayfa YALNIZ 1D -- 4H / 1W kapali; "Hepsi" eski 1H satirlarini da katiyordu. `tf` parametresi
    # yok sayilir (eski linkler 1D'ye duser); ic yardimcilar (_baseline, watchlist) strateji almaya devam eder.
    tf = "1d"
    market = market if market in ("all", "crypto", "fx") else "all"
    days = days if days in DAYS_CHOICES else 30
    gate = gate if gate in GATE_LABELS else "all"
    result = result if result in RESULT_FILTERS else "all"
    symbol = (symbol or "").strip()
    t = SetupJournal
    base = _base_filters(tf, market, days, symbol)

    # 1) Filtre tablosu: SQL'de gruplanir (tum zamanlar ~11k satir).
    win_r = func.sum(case((t.outcome == "win", t.rr), else_=0.0))
    # Karar dilimi: RR >= 2 -- RR kapisinin kendisinde (low_rr) RR elemenin nedeni, dilim butun satirlar.
    # CASE: NULL karsilastirmasi (`NOT NULL`) satiri sessizce dusurmesin.
    in_slice = and_(or_(t.best_stage == "low_rr", t.rr >= MIN_RR), case((_ns_taken_cond(), 0), else_=1) == 1)

    def _n(cond):
        return func.sum(case((cond, 1), else_=0))

    # 01.12: LTF kaynakli likidite elemeleri (kapanan kural) ayri satir -- `liq_unswept_ltf`.
    stage = case((and_(t.best_stage == "liq_unswept", _ltf_liq_cond()), "liq_unswept_ltf"), else_=t.best_stage)
    grouped = (await db.execute(select(
        stage, func.count(t.id), _n(t.outcome == "win"), _n(t.outcome == "loss"),
        _n(t.outcome == "tp_before_entry"), _n(t.outcome.in_(("pending", "filled"))),
        _n(or_(t.outcome.is_(None), t.outcome.in_(("no_touch", "open", "ambiguous")))), win_r,
        _n(and_(in_slice, t.outcome.in_(TP_FIRST))), _n(and_(in_slice, t.outcome == "loss")),
    ).where(*base).group_by(stage))).all()
    per = {g[0]: g for g in grouped}
    base_items = await _baseline(db, tf, market, days, symbol)
    bw_all, bl_all = _base_counts(base_items)
    gates = []
    for code in _stage_codes():
        g = per.get(code)
        if not g:
            continue
        _, n, tp, sl, tbe, trk, other, wr_sum, w2, l2 = g
        tp, sl, tbe, w2, l2 = int(tp or 0), int(sl or 0), int(tbe or 0), int(w2 or 0), int(l2 or 0)
        tpf = tp + tbe
        r = float(wr_sum or 0.0) - sl
        bw, bl = _base_counts(base_items, skip=code) if code in BASE_STAGES else (bw_all, bl_all)
        v = verdict(w2, l2, bw, bl, code)
        wr2 = round(w2 / (w2 + l2) * 100, 1) if w2 + l2 else None
        bwr = (bw / (bw + bl) * 100) if bw + bl else None
        gates.append({
            "code": code, "label": GATE_LABELS.get(code, code), "note": GATE_NOTES.get(code, ""), "group": _gate_group(code),
            "n": int(n), "tpf": tpf, "tp": tp, "sl": sl, "tbe": tbe, "tracking": int(trk or 0), "other": int(other or 0),
            "wr": round(tpf / (tpf + sl) * 100, 1) if tpf + sl else None,
            "w2": w2, "l2": l2, "wr2": wr2,
            "diff": round(wr2 - bwr, 1) if wr2 is not None and bwr is not None and code not in TP_BY_DEFINITION else None,
            # dolum bazli (ikincil): TP = +RR (dolup TP), SL = -1R; girissiz TP sayilmaz
            "r": round(r, 1), "r_per": round(r / (tp + sl), 2) if tp + sl else None,
            "verdict": v, "verdict_label": VERDICT_META[v][0], "verdict_class": VERDICT_META[v][1],
        })
    # 22.10 (kullanici): "Cutting winners" en ustte kendi bolumunde; kalan gruplarda hukum sirasi, esitlikte motor sirasi.
    order = {"protect": 0, "unclear": 1, "neutral": 2, "few": 3, "na": 4, "closed": 5}
    groups = []
    cut = [g for g in gates if g["verdict"] == "cut"]
    if cut:
        groups.append({"name": "Kazanç kesenler", "cut": True, "gates": cut})
    for name in (GROUP_PRE, GROUP_GATE, GROUP_POST, GROUP_CLOSED):
        rows_ = sorted((g for g in gates if g["group"] == name and g["verdict"] != "cut"),
                       key=lambda g: order[g["verdict"]])
        if rows_:
            groups.append({"name": name, "cut": False, "gates": rows_})

    def _sum(rows_, k):
        return sum(g[k] for g in rows_)

    def _agg(rows_) -> dict:
        tpf, sl_, tp_ = _sum(rows_, "tpf"), _sum(rows_, "sl"), _sum(rows_, "tp")
        w2, l2 = _sum(rows_, "w2"), _sum(rows_, "l2")
        r_ = _sum(rows_, "r")
        return {"n": _sum(rows_, "n"), "tpf": tpf, "tp": tp_, "sl": sl_, "tbe": _sum(rows_, "tbe"),
                "tracking": _sum(rows_, "tracking"), "other": _sum(rows_, "other"),
                "wr": round(tpf / (tpf + sl_) * 100, 1) if tpf + sl_ else None,
                "w2": w2, "l2": l2, "wr2": round(w2 / (w2 + l2) * 100, 1) if w2 + l2 else None,
                "r": round(r_, 1), "r_per": round(r_ / (tp_ + sl_), 2) if tp_ + sl_ else None}

    totals = _agg(gates)
    # CRT sayilan / sayilmayan ayri satir: "en bastaki" filtreler toplamin cogunu olusturuyor.
    split = []
    for name, cond in (("Motorun CRT saydığı setuplar", lambda g: g["code"] not in PRE_SETUP_STAGES),
                       ("CRT tespitinde elenen adaylar", lambda g: g["code"] in PRE_SETUP_STAGES)):
        split.append({"name": name, **_agg([g for g in gates if cond(g)])})
    baseline = {"w": bw_all, "l": bl_all, "res": bw_all + bl_all,
                "wr": round(bw_all / (bw_all + bl_all) * 100, 1) if bw_all + bl_all else None}

    # 2) Setup listesi
    flt = list(base)
    if gate == "liq_unswept_ltf":
        flt.append(and_(t.best_stage == "liq_unswept", _ltf_liq_cond()))
    elif gate == "liq_unswept":
        flt.append(and_(t.best_stage == "liq_unswept", ~_ltf_liq_cond()))
    elif gate != "all":
        flt.append(t.best_stage == gate)
    if result != "all":
        flt.append(t.outcome.in_(RESULT_FILTERS[result]))
    total = await db.scalar(select(func.count(t.id)).where(*flt)) or 0
    total_pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(max(1, page), total_pages)
    recs = (await db.execute(select(t).where(*flt).order_by(t.purge_time.desc(), t.id.desc())
                             .offset((page - 1) * PAGE_SIZE).limit(PAGE_SIZE))).scalars().all()
    rows = []
    for x in recs:
        label, cls = RESULT_META.get(x.outcome, RESULT_META[None])
        rows.append({
            "id": x.id, "symbol": x.symbol, "market_type": x.market_type, "tf": (x.strategy or "").upper(),
            "direction": x.direction, "c1": x.crt_bar_time, "c2": x.purge_time,
            "gate": GATE_LABELS.get(_row_stage(x), x.best_stage), "gate_code": _row_stage(x),
            "pre": x.best_stage in PRE_SETUP_STAGES, "why": why_text(x),
            "score": x.score, "rr": x.rr, "bias": x.htf_bias, "model": x.model,
            "entry": x.entry, "sl": x.sl, "tp": x.tp,
            "result": label, "result_class": cls, "r": row_r(x), "hours": row_hours(x),
            "outcome_at": x.outcome_at,
        })

    return {
        "tf": tf, "market": market, "days": days, "gate": gate, "result": result, "symbol": symbol,
        "rows": rows, "rows_open": gate != "all" or result != "all" or page > 1, "page": page, "total": total, "total_pages": total_pages,
        "groups": groups, "totals": totals, "split": split, "baseline": baseline,
        "reference": await _signal_reference(db, tf, market, days),
        "gate_labels": GATE_LABELS, "days_choices": DAYS_CHOICES,
        "verdict_meta": VERDICT_META, "min_resolved": MIN_RESOLVED, "wr_band": WR_BAND, "p_max": P_MAX,
    }


# ---------------------------------------------------------------------------------------------------------------------
# 13.12 (kullanici): "Potansiyel sinyaller" sekmesi -- yalniz POTANSIYEL bildirilen 1D setuplar (potential_notices),
# hangi kapi eledi, sonra TP mi SL mi. Satirlar + sonuclar Potential Signals sayfasinin AYNI hesabindan
# (`potential_signals.build_potential_signals`: zincirin kendi takibi / bildirim seviyeleriyle mum oynatma); gizlenen
# satirlar (No trade, korele ikinci islem, RR < 2 ya da > 5) burada da yok. Sinyale donen zincir elenmis degildir --
# kapi tablosuna girmez, referans satiri olarak durur. Hukum ana sekmeyle ayni kural: TP once orani kapilari gecmis
# Journal setuplarina (RR >= 2, ayni donem / piyasa) karsi; BE (%50 + BE / BE 0R) TP once / SL once sayilmaz.
POT_NO_GATE = "none"
POT_NO_GATE_LABEL = "Kapı yok (CRT / düşük kalite zinciri)"
POT_RESULT_FILTERS = {   # ?result= -> potansiyel sonuc kumesi
    "tpfirst": ("tp", "tp_nofill"), "tp": ("tp",), "tbe": ("tp_nofill",), "sl": ("sl",),
    "be": ("be50", "be"), "open": ("filled", "open"), "expired": ("expired",),
}


# 13.12 (kullanici): "Bir kez silinmis" kapisi ilk silinme nedenine gore ikiye bolunur. Ilk silinmesi "TP yolunun %80'i"
# olanlar fiyat zaten TP'ye kosmus setuplar -- TP'leri cogunlukla dolmadan, hukum "Tanim geregi" (near_tp gibi).
POT_DEL_NTP = "deleted_before_ntp"
POT_DEL_OTHER = "deleted_before_other"
POT_SPLIT_LABELS = {
    POT_DEL_NTP: "Bir kez silinmiş — ilk silinme: TP yolunun %80'i",
    POT_DEL_OTHER: "Bir kez silinmiş — diğer nedenler",
}
_POT_RETURNED = ("tp", "be50", "be", "sl", "filled")   # potansiyelin girisi doldu (sonra ne olduysa)


def _pot_gate_key(r: dict) -> str:
    if r.get("gate") in (None, "", "—"):
        return POT_NO_GATE
    code = r.get("gate_code") or POT_NO_GATE
    if code == "deleted_before":
        return POT_DEL_NTP if r.get("first_delete") == "near_tp" else POT_DEL_OTHER
    return code


def _pot_return_note(g: list[dict]) -> dict:
    """%80 iptalinden sonra fiyat girise dondu mu: potansiyelin girisi doldu (TP / BE / SL / acik) vs dolmadi."""
    c = lambda *ks: sum(1 for r in g if r.get("result") in ks)  # noqa: E731
    return {"back": c(*_POT_RETURNED), "back_tp": c("tp"), "back_be": c("be50", "be"), "back_sl": c("sl"),
            "back_open": c("filled"), "noback": len(g) - c(*_POT_RETURNED), "noback_tp": c("tp_nofill"),
            "noback_exp": c("expired"), "noback_open": c("open")}


def _pot_r(r: dict) -> float:
    """Dolum bazli R (watchlist._pot1d_r ile ayni): dolmadan TP 0, SL -1, digerleri zincirin R'si."""
    res = r.get("result")
    if res == "sl":
        return -1.0
    if res == "tp_nofill":
        return 0.0
    if r.get("result_r") is not None:
        return float(r["result_r"])
    rr = float(r.get("rr") or 0)
    return {"tp": rr, "be50": 0.25 * rr}.get(res, 0.0)


def _pot_agg(g: list[dict]) -> dict:
    c = lambda *ks: sum(1 for r in g if r.get("result") in ks)  # noqa: E731
    tp, tpn, be, sl = c("tp"), c("tp_nofill"), c("be50", "be"), c("sl")
    op, exp = c("filled", "open"), c("expired")
    filled = tp + be + sl
    rsum = sum(_pot_r(r) for r in g if r.get("result") in ("tp", "be50", "be", "sl"))
    w = tp + tpn
    return {"n": len(g), "tp": tp, "tbe": tpn, "tpf": w, "be": be, "sl": sl, "open": op, "expired": exp,
            "wr": round(w / (w + sl) * 100, 1) if w + sl else None,
            "r": round(rsum, 1), "r_per": round(rsum / filled, 2) if filled else None, "filled": filled}


async def build_potential_gates(db: AsyncSession, *, market: str = "all", days: int = 30, gate: str = "all",
                                result: str = "all", store=None) -> dict:
    from app import potential_signals as P
    market = market if market in ("all", "crypto", "fx") else "all"
    days = days if days in DAYS_CHOICES else 30
    result = result if result in POT_RESULT_FILTERS else "all"
    d = await P.build_potential_signals(db, tf="1d", date_from="", market=market, store=store, all_rows=True)
    rows = d["rows"]
    if days:
        since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
        rows = [r for r in rows if r.get("_created") is not None and r["_created"] >= since]
    signal = [r for r in rows if str(r.get("status") or "").startswith("signal")]
    pot = [r for r in rows if not str(r.get("status") or "").startswith("signal")]

    base_items = await _baseline(db, "1d", market, days, "")
    bw, bl = _base_counts(base_items)
    bwr = (bw / (bw + bl) * 100) if bw + bl else None
    by_gate: dict[str, list] = {}
    for r in pot:
        by_gate.setdefault(_pot_gate_key(r), []).append(r)
    labels = {POT_NO_GATE: POT_NO_GATE_LABEL}
    gates = []
    for code, g in by_gate.items():
        a = _pot_agg(g)
        label = POT_NO_GATE_LABEL if code == POT_NO_GATE else POT_SPLIT_LABELS.get(code) or (g[0].get("gate") or code)
        labels[code] = label
        vcode = "near_tp" if code == POT_DEL_NTP else code   # tanim geregi TP
        v = verdict(a["tpf"], a["sl"], bw, bl, vcode)
        if code in POT_SPLIT_LABELS:
            for r in g:   # listede de ilk silinme nedeni gorunsun
                r["gate"] = label + ("" if code == POT_DEL_NTP or not r.get("first_delete")
                                     else f" ({GATE_LABELS.get(r['first_delete'], r['first_delete'])})")
        gates.append({**a, "code": code, "label": label,
                      "ret": _pot_return_note(g) if code == POT_DEL_NTP else None,
                      "diff": round(a["wr"] - bwr, 1) if a["wr"] is not None and bwr is not None and vcode not in TP_BY_DEFINITION else None,
                      "verdict": v, "verdict_label": VERDICT_META[v][0], "verdict_class": VERDICT_META[v][1]})
    order = {"cut": 0, "unclear": 1, "protect": 2, "neutral": 3, "few": 4, "na": 5, "closed": 6}
    gates.sort(key=lambda g: (order[g["verdict"]], -g["n"]))

    gate = gate if gate in labels else "all"
    lst = pot if gate == "all" else by_gate.get(gate, [])
    if result != "all":
        lst = [r for r in lst if r.get("result") in POT_RESULT_FILTERS[result]]
    return {
        "market": market, "days": days, "gate": gate, "result": result,
        "gates": gates, "cut": [g for g in gates if g["verdict"] == "cut"],
        "totals": _pot_agg(pot), "signal": _pot_agg(signal),
        "baseline": {"w": bw, "l": bl, "res": bw + bl, "wr": round(bwr, 1) if bwr is not None else None},
        "rows": lst, "rows_open": gate != "all" or result != "all", "gate_labels": labels,
        "days_choices": DAYS_CHOICES, "verdict_meta": VERDICT_META, "min_resolved": MIN_RESOLVED,
        "wr_band": WR_BAND, "p_max": P_MAX, "error": d.get("error"),
    }
