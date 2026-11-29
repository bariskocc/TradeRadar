"""Setup Journal: her setup'in motor kapilarindaki yolu ve elendikten sonra fiyatin ne yaptigi.

Neden: eleme/silme nedenleri yalnizca log satiriydi ve hangi stratejiye ait oldugu yazmiyordu;
"sinyal neden gelmedi" sorusu her seferinde logdan elle eslestiriliyordu. Radar bellekte ve
restart'ta siliniyor.

Kayit anahtari: strateji + sembol + yon + purge (C2) zamani -> setup basina TEK satir.

Akis:
- `scanner._set_radar` setup iceren her durumda `note(...)` cagirir: bellekteki kayit guncellenir.
  DB'ye her degerlendirmede yazilmaz; `flush(session)` degisenleri tek commit'te yazar
  (on_candle_closed / on_price_update / run_scan / reconcile / hafta kapanisi sonunda).
- Silinen pending/waiting: `note_deleted(sig, reason)`.
- Sonuc izleme: sinyale donusmemis ve seviyeli kayit icin kapanan her LTF mumunda `track_bar(...)`:
  fiyat once entry'ye mi, TP'ye mi, SL'ye mi degdi? Seviyeler ILK goruldugu haliyle dondurulur
  (setup sonradan yeniden seviyelenirse izleme kaymasin). Ufuk strateji bazli (HORIZON).
- Restart: `ensure_loaded(session, store)` son KEEP gunun kayitlarini yukler ve izlenen kayitlari
  store'daki kapanmis LTF mumlariyla telafi eder.

Bu modulun hicbir hatasi islem akisini bozmamali: disariya acilan her fonksiyon hatayi yutar ve loglar.
"""
from __future__ import annotations

import json
import logging

from app.config import SD_5M_ENABLED
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.crt_engine import MIN_IFVG_GAP_RANGE_FRAC, cisd_fvg_candidates
from app.models import SetupJournal

log = logging.getLogger(__name__)

# Motor kapilari, geriden ileriye. Kayit ulastigi EN ILERI asamayi tutar.
STAGES: list[tuple[str, str]] = [
    # detect_crt_setup'in setup'a CEVIRMEDEN eledigi CRT adaylari (14.09) -- en geri kapilar.
    # Yalniz kapanmis C2 ve gercekten delinmis C1 ucu; bkz. crt_engine.detect_crt_setup(rejected=).
    ("sweep_small", "CRT: sweep below threshold"),
    ("range_atr", "CRT: C1 range outside ATR band"),
    ("c1_stale", "CRT: C1 extreme taken earlier"),
    ("c2_breakout", "CRT: C2 closed outside C1"),
    ("c2_wrong_color", "CRT: C2 wrong color"),
    ("c1_weak", "CRT: C1 body too small"),
    ("c2_doji", "CRT: C2 is a doji"),
    ("c2_second_sweep", "CRT: C2 swept the other side first"),
    ("not_selected", "CRT: another candidate chosen"),
    ("bias_mismatch", "1D bias opposite"),
    ("target_taken", "Target already taken"),
    ("low_quality", "Score < 7"),
    ("liq_unswept", "Nearby liquidity not swept yet"),
    ("liq_broken", "CRT broken while waiting for liquidity (29.11)"),
    ("no_cisd", "No entry levels / MSS"),
    ("low_rr", "RR < 2"),
    ("score7", "Score-7 gate"),
    ("no_confirm", "No key level / strong CISD"),
    ("tight_stop", "Stop too tight"),
    ("past_tp", "TP before entry"),
    ("near_tp", "Ran 80% to TP before entry"),
    ("past_sl", "SL before fill"),
    ("invalidated", "CRT 60% crossed"),
    ("missed_quality", "Score < 7 at retest"),
    ("stale", "Retest too old"),
    ("week_gap", "CISD before week close"),
    ("cluster_limit", "Cluster limit"),
    ("same_setup", "Same setup traded on another coin"),
    ("corr_open", "Correlated pair open"),
    ("has_open", "Open signal exists"),
    ("duplicate", "Already saved"),
    ("deleted_before", "Deleted once — not reopened"),
    ("market_off", "Strategy closed for this market (4H non-crypto, 29.11)"),
    ("c2_open", "Waiting for C2 close"),
    ("waiting", "Signal opened"),
    ("week_close", "Cancelled at week close"),
    # Supply / Demand (`sd`, 03.11, olcum modu -- app/sd_scanner.py). Sira = kapi derinligi.
    ("sd_dead", "S/D: zone dead (broken / 2+ touches)"),
    ("sd_bias", "S/D: 1D bias opposite"),
    ("sd_no_target", "S/D: no target (zone / swing)"),
    ("sd_far", "S/D: zone too far (> 3R from price)"),
    ("sd_low_rr", "S/D: RR < 2"),
    # 22.11 (kullanici): 15m filtreleri -- seviyeli izlenir (olcum), Signals'a girmez
    ("sd_long_base", "S/D 15m: base longer than 3 candles"),
    ("sd_low_score", "S/D 15m: score < 4"),
    # 05.11: cikis govdesi 0.8-1 ATR (kural disi, kapilari gecti) -- olcum, Signals'a girmez
    ("sd_near", "S/D: near-miss zone (leg-out body 0.8–1 ATR)"),
    # 10.11 (NZDUSD 4H 05.11 tepesi): cikis mumu govdesi < 0.8 ATR ama 3 mumda >= 2 ATR uzama (yavas cikis) -- olcum, Signals'a girmez
    ("sd_slow", "S/D: slow leg-out zone (no ≥ 0.8 ATR candle, 3-bar ≥ 2 ATR)"),
    ("sd_ready", "S/D: zone ready (all gates)"),
]
STAGE_LABELS = dict(STAGES)
SD_LEVEL_STAGES = ("sd_ready", "sd_near", "sd_slow", "sd_long_base", "sd_low_score")     # S/D: seviye verilen asamalar (kapilari gecti; near / slow olcum kollari)
PRE_SETUP_STAGES = frozenset(("sweep_small", "range_atr", "c1_stale", "c2_breakout", "c2_wrong_color", "c1_weak",
                              "c2_doji", "c2_second_sweep", "not_selected"))
_RANK = {code: i for i, (code, _) in enumerate(STAGES)}
SIGNAL_STAGE = "waiting"

OUTCOME_LABELS = {
    "pending": "Tracking (no entry yet)",
    "filled": "Tracking (entry touched)",
    "tp_before_entry": "TP before entry",
    "win": "Entry then TP",
    "loss": "Entry then SL",
    "no_touch": "No entry in horizon",
    "open": "Entry, no TP/SL in horizon",
    "ambiguous": "Same bar (order unknown)",
    "signal": "Became a signal",
    "week_close": "Closed at week end (FX)",
}
TRACKING = ("pending", "filled")
# 1W (28.09): 9 gun -- C2'nin kalani + C3 haftasi; KEEP'in (10 gun, restart'ta yuklenen pencere)
# altinda kalsin ki izleme restart'ta kopmasin.
HORIZON = {"4h": timedelta(hours=48), "1d": timedelta(hours=120), "1h": timedelta(hours=12),
           "1w": timedelta(days=9),
           # S/D (03.11): bolge gunlerce bekler; KEEP'in altinda kalsin (restart'ta yuklenen pencere).
           "sd": timedelta(days=9), "sd1h": timedelta(days=4), "sd15m": timedelta(days=1)}
# sd1h (03.11): 5m akisi acikken 5m ile izlenir (restart telafisi de 5m serisinden), yoksa 15m.
LTF_OF = {"4h": "15m", "1d": "1h", "1h": "5m", "1w": "4h", "sd": "15m", "sd1h": "5m" if SD_5M_ENABLED else "15m",
          "sd15m": "5m" if SD_5M_ENABLED else "15m"}
KEEP = timedelta(days=10)
# Yalnizca last_seen ilerlediyse bu kadar bekleyip yaz (her 15 dk'da her satiri yazmamak icin).
_TOUCH_EVERY = timedelta(minutes=30)

# Golge izleme (14.09): "stop daha yakin olsaydi?" sorusu icin geriye donuk replay yerine canli
# veri (once 1H, ayni gun 4H/1D). Seviyeleri olan her setup, SL = entry + k x (SL - entry) ile
# ayrica izlenir; k=1 bugunku kural (sinyale donusen setup'ta ana izleme durdugu icin temel cizgi
# burada tutulur). Duz TP/SL: 4H/1D'deki kismi kar + BE yok. Degerlendirme ve karar kurali:
# IZLEME.md "Dar stop — golge izleme".
SHADOW_SL = {"4h": (1.0, 0.75, 0.5), "1d": (1.0, 0.75, 0.5), "1h": (1.0, 0.75, 0.5),
             "1w": (1.0, 0.75, 0.5),
             # S/D (05.11): ana stop 1.5 ATR taban; k=0.667 ~ 1.0 ATR, k=1.333 ~ 2.0 ATR; bolge stopu (distal + tampon) "c1"
             # varyantinda (scanner `c1=plan.sl_zone` verir -- CRT'deki C1 ucu stop mekanizmasinin aynisi, acik SL seviyesi)
             "sd": (1.0, 0.667, 1.333), "sd1h": (1.0, 0.667, 1.333), "sd15m": (1.0, 0.667, 1.333)}
# JSON'a yazilirken/okunurken datetime'a cevrilecek alanlar. Golgede "e" dolum ani; entry
# varyantlarinda "e" ENTRY FIYATI olduğu icin dolum ani ayri alanda ("t") tutulur.
_SHADOW_TS = ("e", "at", "until", "pa")
_ENTRY_TS = ("t", "at", "until")

# Kismi kar + BE karsi-olgusu (24.09, kullanici istegi): "%50'ye gelen islemlerin kaci sonunda TP,
# kaci SL? Kismi kar + BE'yi kapatsak mi?" Canli sinyalde BE islemi kapattigi icin sonrasi
# gorulmuyor; k=1 golgesi ise duz TP/SL oldugu icin devam ediyor. Ayni golgeye motorun kuralini
# da isletiriz (yalniz k=1 varyantinda, 4H/1D'deki kural: TP yolunun %50'si):
#   pa  -> %50 seviyesine degilen mum (dolum mumu sayilmaz, TP/SL goren mum sayilmaz -- motorla ayni)
#   cur -> motorun kuraliyla kalan yari: "tp" (girise donmeden TP) | "be" (once girise dondu)
#          | "amb" (ayni mumda ikisi). Duz sonuc `o`'da ayrica durur -> ikisi ayni satirdan okunur.
#   pt  -> olcum temiz mi: yalniz dolum ONCESINDEN beri izlenen golge True (yoksa %50 kacirilmis olabilir)
# Karar kurali: IZLEME.md "Kısmi kâr + BE kapatılsın mı?".
PARTIAL_ARM_FRAC = 0.5

# C1 varyanti (17.09): sabit kesir degil, setup'in KENDI C1 ucu (LONG'da C1 low, SHORT'ta C1 high).
# Soru: "SL purge ucu yerine C1 ucu olsa?" TP zaten karsi C1 ucu oldugu icin bu, islemi saf range
# trade'ine cevirir; k setup basina degisir (olculen medyan ~0.64). Her zaman izlenmez:
#   wrong_side  -> entry C1'in disinda kalmis (CISD/MSS seviyesi purge bolgesinde), stop gecersiz
#   not_tighter -> C1 ucu purge ucundan uzak; daraltma degil, genisletme olurdu
# Bu iki durumda varyant "invalid" olarak yazilir (izlenmez) -- kuralin ne siklikta uygulanamadigi
# da olcumun parcasi. Asiri dar C1 stopu (dar stop kapisinin elecegi) izlenir ama `mult` ile
# isaretlenir: k x stop_range_mult < 1.0 ise motor bu setup'i zaten "tight_stop" diye elerdi.
# Degerlendirme ve karar kurali: IZLEME.md "C1 ucu stop — golge izleme".
SHADOW_C1 = "c1"

# Entry modeli karsilastirmasi (18.09). AYNI setupta butun aday entry'ler ayri izlenir:
# SL (purge ucu) ve TP (karsi C1 ucu) SABIT, yalniz entry degisir. Boylece "hangi model daha
# iyi" sorusu secilim etkisinden arinir -- bugunku olcum farkli setuplari kiyasliyordu
# (IFVG yalniz CISD adayi kotuyken seciliyor, cunku bolgenin EN KOTU RR'li noktasiyla yarisiyor).
# Varyantlar scanner tarafindan hesaplanip `note(entries=...)` ile dondurulur:
#   cisd / mss                -> iki yapisal aday (motor yalnizca kazanani tutuyordu)
#   ifvg_near / mid / far     -> IFVG bolgesinin ust-orta-alt noktasi (LONG'da near = ust)
#   bpr_near / mid / far      -> BPR (iki FVG kesisimi) bolgesinin ayni uc noktasi (21.09)
#   bfvg_near / mid / far     -> BPR bacagi: kesisimi olusturan AYNI YONLU FVG'nin KENDISI
#                                (22.09; kesisim bacagin icinde oldugu icin yakin kenari daha
#                                sig -> dolum yuksek, RR dusuk. Yalniz BPR'li setupta dolar.)
#   dfvg_near / mid / far     -> purge -> onay arasinda birakilan FVG (seviye dondugu an bakilir)
#   cfvg_near / mid / far     -> CISD kirilim FVG'si (22.09, kullanici istegi): onayi yapan
#                                hamlenin arkada biraktigi bosluk. IFVG'ye de MSS'e de bakmaz.
#                                dfvg'den farki: pencere onay mumu MERKEZLI ve seviye GEC eklenir
#                                (asagi bkz. `_cfvg_step`) -- dfvg bu FVG'yi yapisal olarak
#                                goremiyordu, cunku 3 mumluk desen onay mumundan sonra tamamlanir.
#   chosen                    -> motorun fiilen sectigi entry (temel cizgi)
# Entry SL-TP arasinda degilse varyant "invalid" yazilir (izlenmez) -- ne siklikta
# uygulanamadigi da olcumun parcasi. Karar kurali: IZLEME.md "Entry modeli karsilastirmasi".
ENTRY_VARIANTS = ("chosen", "cisd", "mss",
                  "ifvg_near", "ifvg_mid", "ifvg_far",
                  "bpr_near", "bpr_mid", "bpr_far",
                  "bfvg_near", "bfvg_mid", "bfvg_far",
                  "dfvg_near", "dfvg_mid", "dfvg_far",
                  # S/D (04.11, kullanici: "giris bolgenin %50'si olsun mu?"): ayni bolge, SL/TP ayni, giris proximal (chosen) /
                  # bolge ortasi / distal kenar -- `app/sd_scanner` verir, CRT satirlarinda yok.
                  "zone_mid", "zone_far",
                  # 07.11 (kullanici, doji base): giris base'in karsi fitilinde ("fitil-fitil" bolge; proximal'den disarida)
                  "zone_wick",
                  # 09.11: bolge siniri fitil-fitil oldu (chosen = karsi fitil); eski govde kenari girisi olcum
                  "zone_body",
                  "cfvg_near", "cfvg_mid", "cfvg_far")

# CISD kirilim FVG'si: onay mumu merkezli pencere (orta mum: onay-1 .. onay+2). Adaylardan
# ILKI (kirilim origin'ine en yakin = derin = RR yuksek) kullanilir; kac aday cikti `n`de durur.
CFVG_BARS_BEFORE = 1
CFVG_BARS_AFTER = 2
# Bekleyen tespit durumu `entries` sozlugunde bu ANAHTARDA tutulur (varyant degil; alt cizgi
# oneki `entry_cands`teki `_ref` ile ayni gelenek). Varyant donguleri bu anahtari atlar.
CFVG_STATE = "_cfvg"
# CISD / MSS kapanisla kirilim tohumu (29.09): scanner `_break_seed` -> `retrace["brk"]`. Varyant degildir.
BREAK_SEED = "_brk"
# Motorun dolum aramasinin basladigi an (29.11): CISD onay mumu / bolgenin olustugu mum. 1D'de C2 kapanisinda yeniden
# dondurulen satirda C2 penceresi bu andan geriye oynatilir (`_replay_c2_window`). Varyant degildir.
FILL_FROM_SEED = "_ff"
# Geri oynatma yalniz 1D'de (29.11, kullanici: "1W ile ilgili kodlar kapali olmali" -- strateji 22.11'de kapandi).
C2_REPLAY_STRATEGIES = frozenset({"1d"})
# CISD retest SONRASI IFVG (rfvg, 03.10, kullanici istegi): CISD seviyesi retest edildikten sonra LTF'de
# YENI bir FVG olusup ters kapanisla invert olursa (LONG: dusus FVG'si, kapanis ustunde) o bolgenin
# ust/orta/alt noktasina limit emri. Soru: "retest sonrasi IFVG ikinci bir konfirme mi -- bu girisler
# TP'ye CISD girisinden daha cok mu gidiyor?" Ayni setupta `cisd` varyantiyla eslenir (SL/TP ortak).
# Retest = `cisd` varyantinin dolum mumu; FVG'nin sol mumu retest mumundan once olamaz; ILK invert
# olan bolge alinir. Izleme inversion mumundan SONRA baslar (bolge o mumun kapanisinda bilinir).
# Bolge bulunmadan biterse varyant "invalid" + why: no_retest (CISD hic retest edilmedi) /
# cisd_win | cisd_loss | cisd_ambiguous (CISD islemi once sonuclandi) / no_fvg (ufuk) -- modelin ne
# siklikta olusmadigi da olcumun parcasi. Motor KULLANMAZ. Rapor `scripts/retest_ifvg_stat.py`.
RFVG_STATE = "_rfvg"
RFVG_VARIANTS = ("rfvg_near", "rfvg_mid", "rfvg_far")
# "sdc": S/D LTF onay, "tpz": S/D karsi-bolge hedefi (app/sd_confirm.py), "_wc": S/D hafta kapanisi (son kapanis + kapanis fiyati)
_STATE_KEYS = (CFVG_STATE, RFVG_STATE, "sdc", "tpz", "_wc")

_CACHE: dict[tuple, dict] = {}
_DIRTY: set[tuple] = set()
_STATE = {"loaded": False}


def _shadow_init(rec: dict) -> dict | None:
    fractions = SHADOW_SL.get(rec.get("strategy"))
    e, sl, tp = rec.get("entry"), rec.get("sl"), rec.get("tp")
    if not fractions or None in (e, sl, tp) or e == sl:
        return None
    risk = abs(e - sl)
    out = {
        f"{k:g}": {"k": k, "sl": e + k * (sl - e), "rr": round(abs(tp - e) / (k * risk), 4),
                   "o": "pending", "e": None, "at": None, "until": None}
        for k in fractions
    }
    c1 = _shadow_c1(rec, e, sl, tp, risk)
    if c1 is not None:
        out[SHADOW_C1] = c1
    # S/D (05.11, KAS 4H): stop, otesindeki alinmamis tepe/dibin otesinde olsa (sd_engine.STOP_LIQ_ATR) -- olcum
    liq = (rec.get("features") or {}).get("sl_liq_stop") if rec.get("strategy") in SD_FILL_REQUIRED_STRATEGIES else None
    if liq is not None and ((float(liq) < sl) if rec.get("direction") == "LONG" else (float(liq) > sl)):
        d = abs(e - float(liq))
        out["liq"] = {"k": round(d / risk, 4), "sl": float(liq), "rr": round(abs(tp - e) / d, 4),
                      "o": "pending", "e": None, "at": None, "until": None}
    old = _shadow_sd_old(rec, e) if rec.get("strategy") in SD_FILL_REQUIRED_STRATEGIES else None
    if old is not None:
        out["old"] = old
    st_ = _shadow_sd_struct(rec, e) if rec.get("strategy") in SD_FILL_REQUIRED_STRATEGIES else None
    if st_ is not None:
        out["struct"] = st_
    return out


def _shadow_sd_struct(rec: dict, e: float, features: dict | None = None) -> dict | None:
    """S/D 07.11 (kullanici): TP tavanli (`target_kind` cap, sd_engine.MAX_RR) satirda yapisal hedefe (swing / karsi bolge,
    `features.tp_struct`) gercekten gidildi mi -- ayni giris + SL, kendi TP'si (`k` yok, "old" gibi). Tavan yoksa kol yok."""
    f = features if features is not None else (rec.get("features") or {})
    ts_, sl, tp = f.get("tp_struct"), rec.get("sl"), rec.get("tp")
    if f.get("target_kind") != "cap" or ts_ is None or sl is None or tp is None or e == sl:
        return None
    long = rec.get("direction") == "LONG"
    if not ((float(ts_) > float(tp)) if long else (float(ts_) < float(tp))):
        return None
    return {"k": None, "sl": float(sl), "tp": float(ts_), "rr": round(abs(float(ts_) - e) / abs(e - float(sl)), 4),
            "o": "pending", "e": None, "at": None, "until": None}


def _sd_struct_retarget(rec: dict, features: dict) -> bool:
    """Dolmamis S/D satirinda TP yenilenince (SD_TP_UPDATE_STRATEGIES) "struct" kolu da o anki yapisal hedefe kurulur / kalkar."""
    sh = rec.get("shadow")
    if sh is None or rec.get("entry") is None:
        return False
    cur = sh.get("struct")
    if cur is not None and cur.get("o") != "pending":
        return False
    new = _shadow_sd_struct(rec, float(rec["entry"]), features)
    if new is None:
        if cur is None:
            return False
        sh.pop("struct", None)
        return True
    if cur is not None and abs(cur["tp"] - new["tp"]) <= 1e-9 * max(1.0, abs(new["tp"])) and abs(cur["sl"] - new["sl"]) <= 1e-12:
        return False
    sh["struct"] = new
    return True


def _shadow_sd_old(rec: dict, e: float) -> dict | None:
    """S/D 06.11 oncesi plan (golge "old"; sd_engine.OLD_MIN_RISK_ATR stop + ilk RR >= 2 engel): kendi SL'i VE kendi TP'si.
    `k` yok (TP guncellemesinde k-tabanli RR yenilemesine girmez; TP'si `features.tp_old` ile ayri yenilenir). Eski kuralda
    hedef yoksa ya da RR < 2 ise islem acilmazdi -> invalid."""
    f = rec.get("features") or {}
    if "sl_old" not in f:
        return None
    sl_o, tp_o, rr_o = f.get("sl_old"), f.get("tp_old"), f.get("rr_old")
    base = {"k": None, "sl": sl_o, "tp": tp_o, "rr": rr_o, "o": "pending", "e": None, "at": None, "until": None}
    if sl_o is None or tp_o is None or rr_o is None or float(rr_o) < 2.0:
        base.update(o="invalid", why="old_no_trade")
        return base
    base.update(sl=float(sl_o), tp=float(tp_o), rr=round(abs(float(tp_o) - e) / abs(e - float(sl_o)), 4))
    return base


def _sd_old_retarget(rec: dict, features: dict) -> bool:
    """Dolmamis S/D satirinda "old" kolunun TP'si eski kuralin o anki hedefine (features.tp_old) yenilenir -- ana TP gibi
    (SD_TP_UPDATE_STRATEGIES). Eski stopla giris ayni kaldigi surece; hedef kaybolursa ya da RR < 2 olursa dokunmaz."""
    v = (rec.get("shadow") or {}).get("old")
    tp_o, sl_o, e = features.get("tp_old"), features.get("sl_old"), rec.get("entry")
    if not v or v.get("o") != "pending" or tp_o is None or sl_o is None or e is None or v.get("sl") is None:
        return False
    if abs(float(sl_o) - float(v["sl"])) > 1e-9 * max(1.0, abs(float(sl_o))) or abs(float(tp_o) - float(v["tp"])) <= 1e-9 * max(1.0, abs(float(tp_o))):
        return False
    rr = abs(float(tp_o) - float(e)) / abs(float(e) - float(sl_o))
    if rr < 2.0:
        return False
    v["tp"], v["rr"] = float(tp_o), round(rr, 4)
    return True


def _shadow_c1(rec: dict, e: float, sl: float, tp: float, risk: float) -> dict | None:
    """C1 ucu stop varyanti: sabit kesir yerine setup'in kendi C1 seviyesi (yukaridaki nota bkz.)."""
    c1 = rec.get("c1")
    if c1 is None or not risk:
        return None
    c1 = float(c1)
    base = {"k": None, "sl": c1, "rr": None, "o": "invalid", "e": None, "at": None, "until": None}
    long = rec.get("direction") == "LONG"
    if (c1 >= e) if long else (c1 <= e):
        base["why"] = "wrong_side"     # entry C1'in disinda: C1 stop entry'nin yanlis tarafinda
        return base
    if (c1 <= sl) if long else (c1 >= sl):
        base["why"] = "not_tighter"    # C1 ucu purge ucundan uzak: daraltmiyor
        return base
    k = abs(e - c1) / risk
    base.update(k=round(k, 4), rr=round(abs(tp - e) / abs(e - c1), 4), o="pending")
    mult = ((rec.get("features_at_levels") or rec.get("features") or {}) or {}).get("stop_range_mult")
    if mult:
        # Dar stop kapisinin bu varyanttaki karsiligi: motor 1.0'in altini "tight_stop" diye eler.
        base["mult"] = round(k * float(mult), 4)
    return base


def _entries_init(rec: dict) -> dict | None:
    """Aday entry'leri dondur: her biri kendi RR'siyle, SL/TP ortak."""
    cands = dict(rec.get("entry_cands") or {})
    ref = cands.pop("_ref", None)          # seviye dondugu andaki fiyat: df_ltf son satiri -- canli akista FORMING mum (kapanis degil)
    sl, tp = rec.get("sl"), rec.get("tp")
    if not cands or sl is None or tp is None:
        return None
    seed = cands.pop(CFVG_STATE, None)     # CISD kirilim FVG'si: seviye henuz olusmamis olabilir
    cands.pop(BREAK_SEED, None)            # retrace'e gider (`_retrace_init`)
    cands.pop(FILL_FROM_SEED, None)        # C2 penceresi geri oynatmasi (`note` -> `_replay_c2_window`)
    out: dict = {}
    for name in ENTRY_VARIANTS:
        e = cands.get(name)
        if e is None:
            continue
        out[name] = _entry_variant(rec, e, ref)
    state = _cfvg_init(rec, seed, ref)
    if state is not None:
        out[CFVG_STATE] = state
        _cfvg_scan(rec, out)               # FVG seviyeler dondugunde zaten tamamsa hemen ekle
    cv = out.get("cisd")
    if cv is not None and cv.get("o") != "invalid":
        out[RFVG_STATE] = {"o": "state", "done": False, "rt": None, "b": [],
                           "avg": (seed or {}).get("avg"), "imm": bool(cv.get("imm"))}
    return out or None


_LTF_DELTA = {"4h": timedelta(minutes=15), "1d": timedelta(hours=1), "1h": timedelta(minutes=5),
              "1w": timedelta(hours=4), "sd": timedelta(minutes=15),
              "sd1h": timedelta(minutes=5) if SD_5M_ENABLED else timedelta(minutes=15),
              "sd15m": timedelta(minutes=5) if SD_5M_ENABLED else timedelta(minutes=15)}


def _bar_before_levels(rec: dict, bar_ts) -> bool:
    """Mum (acilis `bar_ts`) seviyeler donmadan ONCE mi? -> takip onu saymaz.

    26.09'a kadar kural `bar_ts < levels_at` idi: levels_at mum acilisindan birkac saniye sonra
    oldugu icin sinyal aninda OLUSAN ilk mum hep atlaniyordu, oysa motor o mumda dolum yapabiliyor
    (AVAX 4H #84, XMR #103) ve sinyal sonrasi olagan retest cogu zaman o mumda. `first_bar`
    satirlarinda yalniz donmadan once KAPANMIS mum atlanir (scanner._bar_closed_before ile ayni).
    Eski satirlar eski kuralla surer: suren olcumlerin tanimi ortadan degismesin.
    """
    la = rec["levels_at"]
    if rec.get("first_bar"):
        return bar_ts + _LTF_DELTA.get(rec.get("strategy"), timedelta(minutes=15)) <= la
    return bar_ts < la


def _horizon(rec: dict) -> timedelta:
    return HORIZON.get(rec.get("strategy"), timedelta(hours=48))


def _entry_variant(rec: dict, e: float, ref=None) -> dict:
    """Tek bir aday entry: RR'si hesaplanir, SL/TP disindaysa izlenmez ("invalid")."""
    sl, tp = rec["sl"], rec["tp"]
    long = rec.get("direction") == "LONG"
    e = float(e)
    v = {"e": e, "rr": None, "o": "invalid", "t": None, "at": None, "until": None}
    if not ((sl < e < tp) if long else (tp < e < sl)):
        v["why"] = "out_of_range"      # entry SL-TP disinda: limit emri anlamsiz
        return v
    v["rr"] = round(abs(tp - e) / abs(e - sl), 4)
    v["o"] = "pending"
    # Fiyat seviyeyi ZATEN gecmisse limit emri aninda dolardi -- "fiyat geri geldi mi"
    # sorusunun cevabi degildir ve sig varyantlari haksiz yere avantajli gosterir.
    # Izlemeye devam edilir (islem gerceklesirdi) ama isaretlenir; rapor ayirir.
    if ref is not None and ((e >= float(ref)) if long else (e <= float(ref))):
        v["imm"] = True
    return v


# --- CISD kirilim FVG'si (cfvg): gec eklenen varyant ------------------------------------
# Diger butun varyantlar seviyeler DONDUGU AN biliniyor; bu biri bilinemez: onayi yapan hamlenin
# biraktigi FVG 3 mumluk bir desendir ve orta mumu genelde ONAY MUMUDUR -- yani bosluk, seviyeler
# donduktan BIR MUM SONRA belli olur. Bu yuzden tespit `track_bar`a gelen kapanan mumlarla
# artimli yapilir (high/low yetiyor) ve varyant hazir olunca `entries`e EKLENIR. SL/TP/ufuk
# donmus degerlerdir; degisen yalnizca entry ve izlemenin BASLANGICI (`det`).
def _cfvg_iso(ts) -> str | None:
    """Tampondaki zamanlar tek bicimde (naive UTC ISO): karsilastirma metin uzerinden yapiliyor."""
    if ts is None:
        return None
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts)
        except Exception:
            return None
    ts = _naive_utc(ts)
    return ts.isoformat() if ts is not None else None


def _cfvg_init(rec: dict, seed: dict | None, ref) -> dict | None:
    """Scanner'in verdigi tohum (onay zamani + son kapali mumlar) ile bekleyen tespit durumu."""
    confirm = _cfvg_iso((seed or {}).get("confirm"))
    if not confirm:
        return None
    bars = []
    for row in (seed.get("bars") or []):
        try:
            iso = _cfvg_iso(row[0])
            if iso is None:
                continue
            bars.append([iso, float(row[1]), float(row[2])])
        except Exception:
            continue
    bars.sort(key=lambda r: r[0])
    return {"c": confirm, "b": bars, "avg": seed.get("avg"),
            "ref": float(ref) if ref is not None else None, "n": 0, "done": False,
            "o": "state"}          # varyant dongulerinin atlamasi icin (bkz. CFVG_STATE)


def _cfvg_window_done(state: dict) -> bool:
    """Onay mumu + CFVG_BARS_AFTER penceresinin son FVG'si de kapandi mi?"""
    bars, confirm = state.get("b") or [], state.get("c")
    k = None
    for i, row in enumerate(bars):
        if row[0] <= confirm:
            k = i
    if k is None:
        return False
    return len(bars) - 1 >= k + CFVG_BARS_AFTER + 1


def _cfvg_scan(rec: dict, ents: dict | None = None) -> bool:
    """Tamponu tara: FVG olustuysa varyantlari ekle, pencere bittiyse kapat. Degisti mi?

    `ents` kurulum aninda verilir (`rec["entries"]` henuz atanmamis olur).
    """
    if ents is None:
        ents = rec.get("entries")
    state = (ents or {}).get(CFVG_STATE)
    if not ents or not state or state.get("done"):
        return False
    cands = cisd_fvg_candidates(
        [(row[0], row[1], row[2]) for row in state.get("b") or []],
        rec.get("direction") or "",
        confirm_ts=state.get("c"),
        bars_before=CFVG_BARS_BEFORE,
        bars_after=CFVG_BARS_AFTER,
    )
    changed = False
    if len(cands) != state.get("n"):
        state["n"] = len(cands)        # esik/coklu-FVG sorusu icin: kac aday cikti
        changed = True
    long = rec.get("direction") == "LONG"
    if cands and "cfvg_near" not in ents:
        z_lo, z_hi, formed = cands[0]  # ILKI: kirilim origin'ine en yakin (derin, RR yuksek)
        # FVG'nin olustugu mum izlemeye DAHIL DEGIL: yakin kenar tanim geregi o mumun
        # low'u (LONG) oldugu icin oradan "dolum" retest degil, formasyonun kendisidir.
        until = _naive_utc(datetime.fromisoformat(formed))
        # Seviyeler dondugunde FVG zaten varsa referans fiyat anlamli; sonra olustuysa
        # fiyat boslugun kenarindadir, `imm` sorusu dogmaz.
        ref = state.get("ref") if until <= rec["levels_at"] else None
        for name, e in (("cfvg_near", z_hi if long else z_lo),
                        ("cfvg_mid", round((z_lo + z_hi) / 2, 8)),
                        ("cfvg_far", z_lo if long else z_hi)):
            v = _entry_variant(rec, e, ref)
            v["until"] = until
            v["det"] = formed
            if state.get("avg"):
                v["gf"] = round((z_hi - z_lo) / float(state["avg"]), 4)
            ents[name] = v
        changed = True
    if _cfvg_window_done(state):
        _cfvg_close(state, ents)
        changed = True
    return changed


def _cfvg_close(state: dict, ents: dict, why: str = "no_fvg") -> None:
    """Pencereyi kapat; FVG cikmadiysa modelin UYGULANAMADIGINI yaz (bkz. C1 golge varyanti)."""
    state["done"] = True
    if "cfvg_near" in ents:
        return
    for name in ("cfvg_near", "cfvg_mid", "cfvg_far"):
        ents[name] = {"e": None, "rr": None, "o": "invalid", "t": None, "at": None,
                      "until": None, "why": why}


def _cfvg_step(rec: dict, bar_ts, high: float, low: float) -> bool:
    """Kapanan LTF mumunu tampona ekle ve tara."""
    state = (rec.get("entries") or {}).get(CFVG_STATE)
    if not state or state.get("done"):
        return False
    iso = _cfvg_iso(bar_ts)
    if iso is None:
        return False
    bars = state.setdefault("b", [])
    if bars and iso <= bars[-1][0]:
        return False                   # ayni/eski mum (reconcile, telafi) -- tampon bozulmasin
    bars.append([iso, float(high), float(low)])
    _cfvg_scan(rec)
    if not state.get("done") and _naive_utc(bar_ts) >= rec["levels_at"] + _horizon(rec):
        # Mum akisi kesildi (seans kapanisi, sembol dustu): pencere ufukta zorla kapanir,
        # yoksa kayit "izleniyor" gorunup bellekte kalirdi.
        _cfvg_close(state, rec["entries"], why="no_bars")
    return True


# --- CISD retest sonrasi IFVG (rfvg): gec eklenen varyant ---------------------------------
def _rfvg_close(state: dict, ents: dict, why: str) -> None:
    state["done"] = True
    if "rfvg_near" in ents:
        return
    for name in RFVG_VARIANTS:
        ents[name] = {"e": None, "rr": None, "o": "invalid", "t": None, "at": None,
                      "until": None, "why": why}


def _rfvg_scan(rec: dict, state: dict) -> tuple | None:
    """Tamponda retest sonrasi olusup invert olmus ILK bolge: (z_lo, z_hi, inversion iso, bosluk) | None."""
    bars = state.get("b") or []
    long = rec.get("direction") == "LONG"
    avg = state.get("avg")
    if not avg and len(bars) >= 5:
        tail = bars[-20:]
        avg = sum(r[1] - r[2] for r in tail) / len(tail)
    min_gap = MIN_IFVG_GAP_RANGE_FRAC * float(avg) if avg else 0.0
    best = None
    for i in range(1, len(bars) - 1):
        a, c = bars[i - 1], bars[i + 1]
        if long:                       # LONG: dusus FVG'si (bear) -> kapanis ustunde invert
            z_lo, z_hi = c[1], a[2]
        else:                          # SHORT: yukselis FVG'si (bull) -> kapanis altinda invert
            z_lo, z_hi = a[1], c[2]
        if z_hi <= z_lo or (min_gap > 0 and z_hi - z_lo < min_gap):
            continue
        for k in range(i + 2, len(bars)):
            cl = bars[k][3]
            if cl is None:
                continue
            if (cl > z_hi) if long else (cl < z_lo):
                if best is None or bars[k][0] < best[2]:
                    best = (z_lo, z_hi, bars[k][0], z_hi - z_lo)
                break
    return best


def _rfvg_step(rec: dict, bar_ts, high: float, low: float, close: float | None) -> bool:
    """Kapanan mumu isle: retest'i bekle, sonra tampona ekle ve invert olmus ilk bolgeyi ara."""
    ents = rec.get("entries") or {}
    state = ents.get(RFVG_STATE)
    if not state or state.get("done"):
        return False
    cv = ents.get("cisd") or {}
    iso = _cfvg_iso(bar_ts)
    if iso is None:
        return False
    if state.get("rt") is None:
        if cv.get("t") is not None:
            state["rt"] = _cfvg_iso(cv["t"])
        elif cv.get("o") not in TRACKING or _naive_utc(bar_ts) >= rec["levels_at"] + _horizon(rec):
            _rfvg_close(state, ents, "no_retest")
            return True
        else:
            return False
    bars = state.setdefault("b", [])
    if iso < state["rt"] or (bars and iso <= bars[-1][0]):
        return False                   # retest oncesi / ayni-eski mum (telafi)
    bars.append([iso, float(high), float(low), float(close) if close is not None else None])
    found = _rfvg_scan(rec, state)
    if found is not None:
        z_lo, z_hi, inv_iso, gap = found
        long = rec.get("direction") == "LONG"
        until = _naive_utc(datetime.fromisoformat(inv_iso))
        for name, e in (("rfvg_near", z_hi if long else z_lo),
                        ("rfvg_mid", round((z_lo + z_hi) / 2, 8)),
                        ("rfvg_far", z_lo if long else z_hi)):
            v = _entry_variant(rec, e, None)
            v["until"] = until         # inversion mumu dahil degil: bolge o mumun kapanisinda bilinir
            v["det"] = inv_iso
            v["rt"] = state["rt"]
            if state.get("avg"):
                v["gf"] = round(gap / float(state["avg"]), 4)
            ents[name] = v
        state["done"] = True
        return True
    if cv.get("o") in ("win", "loss", "ambiguous"):
        _rfvg_close(state, ents, "cisd_" + cv["o"])   # CISD islemi bolge cikmadan sonuclandi
    elif _naive_utc(bar_ts) >= rec["levels_at"] + _horizon(rec):
        _rfvg_close(state, ents, "no_fvg")
    return True


def _retrace_init(rec: dict) -> dict | None:
    """Geri cekilme olcegi: 0.0 = seviye dondugu andaki fiyat (ref), 1.0 = SL.

    Aday entry'ler de bu olcege tasinir (`d_of`) -- "IFVG ust kenari genelde d=0.35'te" gibi
    okunabilsin ve sonradan akla gelen seviyeler de ayni egriden cevap alsin.
    """
    cands = rec.get("entry_cands") or {}
    ref, sl = cands.get("_ref"), rec.get("sl")
    if ref is None or sl is None:
        return None
    ref, sl = float(ref), float(sl)
    span = (ref - sl) if rec.get("direction") == "LONG" else (sl - ref)
    if span <= 0:
        return None                      # fiyat zaten SL'nin otesinde: olcek tanimsiz
    d_of = {}
    for name in ENTRY_VARIANTS:
        e = cands.get(name)
        if e is None:
            continue
        d_of[name] = round(
            ((ref - float(e)) if rec.get("direction") == "LONG" else (float(e) - ref)) / span, 4)
    out = {"ref": round(ref, 8), "span": round(span, 8), "d_max": 0.0, "d_tp": 0.0,
           "d_tp_bar": None, "tp_first": None, "d_of": d_of, "done": False, "until": None}
    brk = cands.get(BREAK_SEED)
    if isinstance(brk, dict):
        # CISD / MSS seviyesinin purge'den sonra KAPANISLA ilk kirildigi mum (acilis, naive UTC ISO).
        # Donana kadarki kisim scanner'dan, sonrasi `_apply_retrace` kapanislarindan (29.09).
        out["brk"] = dict(brk)
    return out


def _retrace_active(rec: dict, bar_ts=None) -> bool:
    r = rec.get("retrace")
    if not r or r.get("done") or rec.get("levels_at") is None:
        return False
    if bar_ts is not None:
        if _bar_before_levels(rec, bar_ts):
            return False
        if r.get("until") is not None and bar_ts <= r["until"]:
            return False
    return True


def _apply_retrace(rec: dict, bar_ts, high: float, low: float, close: float | None = None) -> None:
    """Mum basina derinlik guncellemesi; TP/SL ile sonuclanir."""
    r = rec["retrace"]
    long = rec["direction"] == "LONG"
    brk = r.get("brk")
    if brk and close is not None:
        for key, lvl in (("cisd", brk.get("cl")), ("mss", brk.get("ml"))):
            if brk.get(key) is None and lvl is not None and (close > lvl if long else close < lvl):
                brk[key] = bar_ts.isoformat()
    sl, tp, ref, span = rec["sl"], rec["tp"], r["ref"], r["span"]
    r["until"] = bar_ts
    ext = low if long else high                       # aleyhte ucta ne kadar geri gelindi
    d_bar = ((ref - ext) if long else (ext - ref)) / span
    d_bar = max(0.0, d_bar)
    if d_bar > r["d_max"]:
        r["d_max"] = round(d_bar, 4)
    hit_tp = high >= tp if long else low <= tp
    hit_sl = low <= sl if long else high >= sl
    if hit_tp and hit_sl:
        # Ayni mumda ikisi birden: sira bilinmiyor, sonuc yazilmaz (rapor disarida birakir).
        r["done"], r["amb"] = True, True
        return
    if hit_tp:
        # TP mumunun dibi d_tp'ye KATILMAZ: mum ici sira bilinmedigi icin o derinlikteki bir
        # emrin TP'den once dolup dolmadigi belirsiz. Duyarlilik icin ayri alanda saklanir.
        r["d_tp_bar"] = round(d_bar, 4)
        r["tp_first"], r["done"] = True, True
        return
    if d_bar > r["d_tp"]:
        r["d_tp"] = round(d_bar, 4)
    if hit_sl:
        r["tp_first"], r["done"] = False, True
        return
    horizon = HORIZON.get(rec["strategy"], timedelta(hours=48))
    if bar_ts >= rec["levels_at"] + horizon:
        r["done"] = True                              # tp_first None: sonuclanmadi


# ──────────────────── Dolum oncesi kosu (18.09) ────────────────────
# Soru: emir dolmadan ONCE fiyat TP yolunun ne kadarini yurumustu, ve bu oran
# sonucla ilgili mi? Hipotez (ENA 4H #71, 17.09): hareket emir girilmeden once
# olursa geri donen fiyat entry'yi doldurur ama kalan yol tukendigi icin SL'e
# gider. `target_taken` kapisi bunu YAKALAMAZ -- o kapi tam TP'nin tuketilmesine
# bakar; %50-%100 arasinda duran hareket kapidan gecer.
#
# Olcek: 0.0 = entry, 1.0 = TP. Kaydedilen `f_max` dolum mumundan ONCEKI mumlarin
# en iyisi; dolum mumunun kendi kar yonu AYRI alanda (`f_bar`), cunku mum ici sira
# bilinmiyor -- o hareket dolumdan once mi sonra mi belirsiz (scanner'in
# `on_fill_bar` disiplininin aynisi).
#
# ⚠️ Journal seviyeleri ILK gorulen halleriyle dondurur; motor entry'yi sonradan
# tasidiysa `f_max` o ilk seviyelere gore olculur. Istatistik icin tanim tutarli,
# ama tek bir gercek islemin sayisini birebir vermez.

def _prefill_init(rec: dict) -> dict | None:
    e, tp = rec.get("entry"), rec.get("tp")
    if e is None or tp is None:
        return None
    e, tp = float(e), float(tp)
    path = (tp - e) if rec.get("direction") == "LONG" else (e - tp)
    if path <= 0:
        return None
    return {"path": round(path, 8), "f_max": 0.0, "f_bar": None, "bars": 0,
            "hit": None, "done": False, "until": None}


def _prefill_active(rec: dict, bar_ts=None) -> bool:
    """Sinyale donusen setupta da surer: outcome 'signal' olunca durmamali."""
    p = rec.get("prefill")
    if not p or p.get("done") or rec.get("levels_at") is None:
        return False
    if bar_ts is not None:
        if _bar_before_levels(rec, bar_ts):
            return False
        if p.get("until") is not None and bar_ts <= p["until"]:
            return False
    return True


def _apply_prefill(rec: dict, bar_ts, high: float, low: float) -> None:
    p = rec["prefill"]
    long = rec["direction"] == "LONG"
    e, path = float(rec["entry"]), p["path"]
    p["until"] = bar_ts
    ext = high if long else low                      # kar yonundeki uc
    f_bar = max(0.0, ((ext - e) if long else (e - ext)) / path)
    hit_e = low <= e if long else high >= e
    if hit_e:
        # Dolum mumu f_max'a KATILMAZ (mum ici sira bilinmiyor); ayri alanda saklanir.
        p["f_bar"] = round(f_bar, 4)
        p["hit"] = bar_ts
        p["done"] = True
        return
    if f_bar > p["f_max"]:
        p["f_max"] = round(f_bar, 4)
    p["bars"] += 1
    horizon = HORIZON.get(rec["strategy"], timedelta(hours=48))
    if bar_ts >= rec["levels_at"] + horizon:
        p["done"] = True                             # hit None: emir hic dolmadi


def _prefill_dump(p: dict | None) -> str | None:
    if not p:
        return None
    out = dict(p)
    for k in ("until", "hit"):
        if out.get(k) is not None:
            out[k] = out[k].isoformat()
    return json.dumps(out, separators=(",", ":"))


def _prefill_load(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        d = json.loads(raw)
        for k in ("until", "hit"):
            if d.get(k):
                d[k] = datetime.fromisoformat(d[k])
        return d
    except Exception:
        return None


def _entries_active(rec: dict, bar_ts=None) -> bool:
    ents = rec.get("entries")
    if not ents or rec.get("levels_at") is None:
        return False
    if bar_ts is not None and _bar_before_levels(rec, bar_ts):
        return False
    state = ents.get(CFVG_STATE)
    if state is not None and not state.get("done") and (
        bar_ts is None or bar_ts <= rec["levels_at"] + _horizon(rec)
    ):
        return True            # CISD kirilim FVG'si henuz olusmadi: mum tamponu dolmaya devam
    rstate = ents.get(RFVG_STATE)
    if rstate is not None and not rstate.get("done") and (
        bar_ts is None or bar_ts <= rec["levels_at"] + _horizon(rec)
    ):
        return True            # CISD retest sonrasi IFVG bekleniyor
    return any(
        v.get("o") in TRACKING and (bar_ts is None or v.get("until") is None or bar_ts > v["until"])
        for name, v in ents.items() if name not in _STATE_KEYS
    )


def _apply_entries(rec: dict, bar_ts, high: float, low: float, close: float | None = None) -> None:
    """_apply_bar'in ayni kurallari, her ENTRY varyanti icin ayri (SL/TP ortak).

    Sorunun ta kendisi: "bu seviyeye limit emri koysaydik dolar miydi, sonra ne olurdu?"
    """
    long = rec["direction"] == "LONG"
    sl, tp = rec["sl"], rec["tp"]
    hit_tp = high >= tp if long else low <= tp
    hit_sl = low <= sl if long else high >= sl
    horizon = HORIZON.get(rec["strategy"], timedelta(hours=48))
    for name, v in list(rec["entries"].items()):
        if name in _STATE_KEYS:
            continue
        if v.get("o") not in TRACKING or (v.get("until") is not None and bar_ts <= v["until"]):
            continue
        e = v["e"]
        hit_e = low <= e if long else high >= e
        v["until"] = bar_ts
        if v["o"] == "pending":
            if hit_tp and not hit_e:
                v["o"], v["at"] = "tp_before_entry", bar_ts
            elif hit_e:
                v["t"] = bar_ts                      # emir doldu
                if hit_tp:
                    v["o"], v["at"] = "ambiguous", bar_ts
                elif hit_sl:
                    v["o"], v["at"] = "loss", bar_ts
                else:
                    v["o"] = "filled"
        elif v["o"] == "filled":
            if hit_tp and hit_sl:
                v["o"], v["at"] = "ambiguous", bar_ts
            elif hit_tp:
                v["o"], v["at"] = "win", bar_ts
            elif hit_sl:
                v["o"], v["at"] = "loss", bar_ts
        if v["o"] in TRACKING and bar_ts >= rec["levels_at"] + horizon:
            v["o"], v["at"] = ("no_touch" if v["o"] == "pending" else "open"), bar_ts
    # CISD kirilim FVG'si en sonda: bu mumda olustuysa varyantlar EKLENIR ama ayni muma
    # uygulanmaz (yakin kenar tanim geregi bu mumun ucu; dolum degil formasyon olurdu).
    _cfvg_step(rec, bar_ts, high, low)
    # CISD retest sonrasi IFVG: `cisd` varyanti bu mumda guncellendikten SONRA (retest mumu bu mum olabilir).
    _rfvg_step(rec, bar_ts, high, low, close)


def _variants_dump(data: dict | None, ts_fields: tuple) -> str | None:
    if not data:
        return None
    out = {
        name: {f: (v[f].isoformat() if f in ts_fields and v.get(f) is not None else v.get(f)) for f in v}
        for name, v in data.items()
    }
    return json.dumps(out, separators=(",", ":"))


def _variants_load(raw: str | None, ts_fields: tuple) -> dict | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
        for v in data.values():
            for f in ts_fields:
                if v.get(f):
                    v[f] = datetime.fromisoformat(v[f])
        return data
    except Exception:
        return None


def _shadow_dump(shadow: dict | None) -> str | None:
    return _variants_dump(shadow, _SHADOW_TS)


def _retrace_dump(r: dict | None) -> str | None:
    if not r:
        return None
    out = dict(r)
    if out.get("until") is not None:
        out["until"] = out["until"].isoformat()
    return json.dumps(out, separators=(",", ":"))


def _retrace_load(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        d = json.loads(raw)
        if d.get("until"):
            d["until"] = datetime.fromisoformat(d["until"])
        return d
    except Exception:
        return None


def _entries_dump(entries: dict | None) -> str | None:
    return _variants_dump(entries, _ENTRY_TS)


def _entries_load(raw: str | None) -> dict | None:
    return _variants_load(raw, _ENTRY_TS)


def _shadow_load(raw: str | None) -> dict | None:
    return _variants_load(raw, _SHADOW_TS)


def _parts_dump(parts: dict | None) -> str | None:
    """Skor kirilimini JSON'a cevir (kalemleri int tut, dosya kucuk kalsin)."""
    if not parts:
        return None
    try:
        return json.dumps({k: int(v) for k, v in parts.items()}, separators=(",", ":"))
    except Exception:
        return None


def _json_dump(data: dict | None) -> str | None:
    """Olcum sozlugunu JSON'a cevir (float oranlar oldugu gibi kalir)."""
    if not data:
        return None
    try:
        return json.dumps(data, separators=(",", ":"))
    except Exception:
        return None


def _parts_load(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _shadow_active(rec: dict, bar_ts=None) -> bool:
    shadow = rec.get("shadow")
    if not shadow or rec.get("levels_at") is None:
        return False
    if bar_ts is not None and _bar_before_levels(rec, bar_ts):
        return False
    return any(
        v["o"] in TRACKING and (bar_ts is None or v.get("until") is None or bar_ts > v["until"])
        for v in shadow.values()
    )


def _apply_shadow(rec: dict, bar_ts, high: float, low: float) -> None:
    """_apply_bar'in ayni kurallari, her SL varyanti icin ayri."""
    long = rec["direction"] == "LONG"
    e, tp = rec["entry"], rec["tp"]
    hit_e = low <= e if long else high >= e
    hit_tp = high >= tp if long else low <= tp
    horizon = HORIZON.get(rec["strategy"], timedelta(hours=48))
    for v in rec["shadow"].values():
        if v["o"] not in TRACKING or (v.get("until") is not None and bar_ts <= v["until"]):
            continue
        if v.get("tp") is not None:                  # kendi TP'si olan kol (S/D "old", "struct")
            hit_tp = high >= v["tp"] if long else low <= v["tp"]
        else:
            hit_tp = high >= tp if long else low <= tp
        hit_sl = low <= v["sl"] if long else high >= v["sl"]
        v["until"] = bar_ts
        prev = v["o"]
        if v.get("k") == 1.0 and "pt" not in v:
            v["pt"] = prev == "pending"
        if v["o"] == "pending":
            if hit_tp and not hit_e:
                if rec.get("strategy") not in SD_FILL_REQUIRED_STRATEGIES:
                    v["o"], v["at"] = "tp_before_entry", bar_ts
            elif hit_e:
                v["e"] = bar_ts
                if hit_tp:
                    v["o"], v["at"] = "ambiguous", bar_ts
                elif hit_sl:
                    v["o"], v["at"] = "loss", bar_ts
                else:
                    v["o"] = "filled"
        elif v["o"] == "filled":
            if hit_tp and hit_sl:
                v["o"], v["at"] = "ambiguous", bar_ts
            elif hit_tp:
                v["o"], v["at"] = "win", bar_ts
            elif hit_sl:
                v["o"], v["at"] = "loss", bar_ts
        if v.get("pt") and prev == "filled":
            _apply_partial_arm(v, long, e, tp, hit_e, hit_tp, bar_ts, high, low)
        if v["o"] in TRACKING and bar_ts >= rec["levels_at"] + horizon:
            v["o"], v["at"] = ("no_touch" if v["o"] == "pending" else "open"), bar_ts


def _apply_partial_arm(v: dict, long: bool, e: float, tp: float, hit_e: bool, hit_tp: bool,
                       bar_ts, high: float, low: float) -> None:
    """k=1 golgesine motorun %50 kismi kar + BE kuralini isletir (yukaridaki nota bkz.).

    Sira `manage_symbol_on_price` ile ayni: once TP/SL, ancak ikisi de yoksa %50 tetigi; BE
    tetigin gectigi mumdan SONRAKI mumlarda gecerli (o mumun karsi fitili sayilmaz).
    """
    if v.get("pa") is None:
        if v["o"] != "filled":
            return                                  # bu mumda duz sonuc cikti: tetik yok, iki kural ayni
        lvl = e + PARTIAL_ARM_FRAC * (tp - e)
        if (high >= lvl) if long else (low <= lvl):
            v["pa"] = bar_ts
        return
    if v.get("cur") is not None:
        return
    if hit_tp and hit_e:
        v["cur"] = "amb"
    elif hit_tp:
        v["cur"] = "tp"
    elif hit_e:
        v["cur"] = "be"


# C2 kapanisinda yeniden dondurma (27.09). Motor bu stratejilerde C2 kapanmadan dolum yapmaz
# (`STRATEGY_CFG[...]["require_c2_closed"]`), ama Journal setup'i ilk gordugu an -- radar
# `c2_open` asamasinda da -- seviyeliyordu: SL o an KOSAN purge ucu, TP/skor da kesinlesmemis.
# 4H satirlarinin ~yarisi boyle donmustu ve olcumlerden disarida kaliyordu (IZLEME.md "4H
# seviyeleri C2 kapanisinda yeniden dondurulur"). 1D/1H C2 acikken gercekten islem actigi icin
# oradaki C2-acik seviye sinyalin kendisidir, dokunulmaz. Esitligi tmp/tmp_c2_refreeze_check.py denetler.
C2_REFREEZE_STRATEGIES = frozenset({"4h"})
# 03.10 (kullanici onayi): 1D/1W C2 acikken islem acabildigi icin 4H kurali dogrudan uygulanamaz; iki an:
#   - setup SINYALE donerse seviyeler sinyalinkiyle yeniden dondurulur (C2-acik donmus ya da farkliysa) --
#     XAUUSD 1D #151: Journal SL'i 0.95R yakindaydi, golge SL dedi, canli islem kazandi;
#   - sinyal olmadan C2 kapanirsa 4H gibi C2 kapanisinda (purge ucu kesinlesti).
# 25.09+ 1D setuplarinin %88'i seviyeyi C2 acikken donduruyordu (kosan SL -> sonuc SL yonune yanli).
FINAL_REFREEZE_STRATEGIES = frozenset({"1d", "1w"})
# S/D (03.11, kullanici: XAUUSD hedefi): bekleyen (dolmamis) bolgenin TP'si her HTF kapanisinda "fiyatin otesindeki en yakin
# engel"e guncellenir; giris/SL donuk kalir, dolumda TP de donar. Golge RR'leri ve dolum oncesi kosu yolu TP ile birlikte yenilenir.
SD_TP_UPDATE_STRATEGIES = frozenset({"sd", "sd1h", "sd15m"})
# S/D sonucu DOLUM ister (03.11, kullanici: "entry'e gelmeden TP olduysa win sayilmaz" -- CRT'deki 24.10 kuralindan FARKLI):
# fiyat girise dokunmadan TP'ye giderse satir kapanmaz, bolge beklemeye devam eder (TP bir sonraki HTF kapanisinda yenilenir);
# sonuc yalniz win / loss (dolumdan sonra) ya da ufukta no_touch.
SD_FILL_REQUIRED_STRATEGIES = SD_TP_UPDATE_STRATEGIES
_RESET_KEYS = ("entry", "sl", "tp", "rr", "levels_at", "outcome", "outcome_at",
               "entry_touched_at", "tracked_until", "shadow", "entries", "entry_cands",
               "retrace", "prefill", "parts_at_levels", "features_at_levels", "first_bar", "parts_final")


def analysis_parts(row) -> tuple[dict | None, dict]:
    """Rapor betikleri icin: setup'in ANALIZDE kullanilacak skor kirilimi ve olcumleri -- (parts, features).

    03.10: `parts_at_levels` seviyelerle birlikte ilk gorulmede donar. 4H'te C2 kapanisinda yeniden dondurulur (27.09),
    yani dogru an. 1D/1W'de C2 acikken donar ve skor sonra yukselip sinyal o zaman acilir (GBPJPY 1D #136: donmus 0,
    sinyal 7; 25.09+ dort canli 1D sinyalin hicbiri donmus skorla >= 7 degildi). Bu yuzden 1D/1W'de once
    `parts_final` (sinyal / C2 kapanisi anindaki kopya), yoksa `score_parts` (son skor -- 03.10 oncesi satirlar,
    yaklasik). `row`: sqlite3.Row ya da dict (Journal kolonlari). Sonuc izleme yine donmus seviyelerle -- skor ile
    sonuc farkli anlara ait olabilir, 1D'de bu bilerek kabul edilen sinir.
    """
    def get(k):
        try:
            return row[k]
        except (KeyError, IndexError):
            return None

    pal, fal = _parts_load(get("parts_at_levels")), _parts_load(get("features_at_levels"))
    feats = _parts_load(get("features")) or {}
    if get("strategy") == "4h":
        return pal, (fal or feats)
    pf = _parts_load(get("parts_final"))
    if pf and isinstance(pf.get("parts"), dict):
        return pf["parts"], {**feats, **(pf.get("features") or {})}
    return (_parts_load(get("score_parts")) or pal), ({**(fal or {}), **feats})


def _iso(ts) -> str | None:
    return ts.isoformat() if isinstance(ts, datetime) else ts


def _levels_c2_open(rec: dict) -> bool:
    """Seviyeler C2 acikken mi donmus? Bellekte dondurma anindaki bayrak, restart sonrasi
    `parts_at_levels.c2_closed` (4H'te C2 kapaliysa 1, aciksa 0)."""
    if "_lv_c2_open" in rec:
        return bool(rec["_lv_c2_open"])
    return (rec.get("parts_at_levels") or {}).get("c2_closed") == 0


def _refreeze_at_c2_close(rec: dict, stage: str, now, why: str = "c2_close") -> None:
    """Eski (C2 acik) seviyeleri `pre_c2`'ye yedekle, seviyeleri/takipleri/best_stage'i sifirla.

    Ardindan `note` ayni cagrida seviyeleri C2 kapanisindaki haliyle dondurur (seviye tasiyorsa;
    tasimiyorsa -- or. bias kapisi seviyeden once eler -- sonraki seviyeli degerlendirmede).
    best_stage da C2 kapanisindaki kapidan yeniden baslar: C2 acikken gecilen kapilar kosan
    seviyelerle olculdu, motor onlari C2 kapaninca yeniden sorar.
    """
    outcome = rec.get("outcome")
    if rec.get("pre_c2") is not None:
        # 1D/1W: once C2 kapanisinda, sonra sinyalde yeniden donduruldu -- ilk yedek (C2-acik kol) korunur.
        rec["pre_c2"]["signal_at"] = _iso(now)
        for k in _RESET_KEYS:
            rec[k] = None
        rec.pop("_lv_c2_open", None)
        rec.pop("_lv_stage", None)
        rec["best_stage"], rec["best_stage_at"] = stage, now
        return
    rec["pre_c2"] = {
        "at": _iso(now),
        "why": why,          # 03.10: "c2_close" | "signal" (1D/1W sinyalde yeniden dondurma) | "liq_sweep" (28.10, 4H)
        "entry": rec.get("entry"), "sl": rec.get("sl"), "tp": rec.get("tp"), "rr": rec.get("rr"),
        "levels_at": _iso(rec.get("levels_at")),
        # Seviyeler hangi asamada dondu? "c2_open" = CISD onayli + butun kapilar gecmis (radar
        # `c2_open`): "C2 acikken CISD onayliysa dolum olsun mu?" sorusunun temiz karsi-olgusu.
        # Restart oncesi donmus satirda bilinmez (None).
        "stage_at_levels": rec.get("_lv_stage"),
        "best_stage": rec.get("best_stage"), "best_stage_at": _iso(rec.get("best_stage_at")),
        "outcome": outcome, "outcome_at": _iso(rec.get("outcome_at")),
        "entry_touched_at": _iso(rec.get("entry_touched_at")),
        # C2-acik islemin DEVAMI (27.09): C2 icinde dolduysa ("filled") C2 kapanisindan sonra da
        # ayni seviyelerle TP/SL/ufka kadar izlenir (`_apply_pre_c2`); dolmadiysa C2 penceresinde
        # dolum yok demektir ("no_c2_fill"). Duz TP/SL, kismi kar/BE yok.
        "o": "filled" if outcome == "filled" else ("no_c2_fill" if outcome == "pending" else outcome),
        "until": _iso(rec.get("tracked_until")),
    }
    for k in _RESET_KEYS:
        rec[k] = None
    rec.pop("_lv_c2_open", None)
    rec.pop("_lv_stage", None)
    rec["best_stage"], rec["best_stage_at"] = stage, now


def _replay_c2_window(rec: dict, replay_from) -> None:
    """1D: C2 kapanisinda yeniden dondurulen seviyelerle C2 penceresini geriye oynat (29.11; 1W'de yok, C2_REPLAY_STRATEGIES).

    Vaka OILBRENT 1D #28708: fiyat son girise C2 icinde (CISD'den sonra) dokunup TP'ye gitti, Journal takibi donma anindan
    basladigi icin "TP before entry" yazdi (kripto denetimi: 75 "TP before entry"in 15'i aslinda dolup TP olmustu). Oynatilan
    mumlar: motorun dolum aramasinin basladigi an (`replay_from`, CISD onayi / bolgenin olustugu mum) SONRASI acilan ve donmadan
    ONCE kapanan LTF mumlari -- `_bar_before_levels`'in atladigi aralik. Donma aninda olusan mum canli akista sayilir (first_bar).
    Ana sonuc, golge stoplar ve giris varyantlari oynatilir; retrace / prefill oynatilmaz (tanimlari donma anindaki fiyattan).
    Sonuc `pre_c2["rp"]`: from, n (mum), fill (dolum mumu). Hata yutulur.
    """
    pre = rec.get("pre_c2") or {}
    rp = pre.setdefault("rp", {"from": _iso(replay_from), "n": 0})
    store, resolver = _STATE.get("store"), _STATE.get("resolver")
    if store is None or resolver is None:
        rp["why"] = "no_store"
        return
    try:
        df = store.get_df(resolver(rec["symbol"]), LTF_OF.get(rec["strategy"], "1h"))
        if df is None or df.empty:
            rp["why"] = "no_bars"
            return
        delta = _LTF_DELTA.get(rec["strategy"], timedelta(hours=1))
        la = rec["levels_at"]
        n = 0
        for ts, h, lo, cl in zip(df.index, df["high"], df["low"], df["close"]):
            bt = _naive_utc(ts)
            if bt <= replay_from or bt + delta > la:
                continue
            h, lo, cl = float(h), float(lo), float(cl)
            if rec.get("outcome") in TRACKING:
                _apply_bar(rec, bt, h, lo)
            if rec.get("shadow"):
                _apply_shadow(rec, bt, h, lo)
            if rec.get("entries"):
                _apply_entries(rec, bt, h, lo, cl)
            n += 1
        rp["n"] = n
        if rec.get("entry_touched_at") is not None:
            rp["fill"] = _iso(rec["entry_touched_at"])
            log.info("JOURNAL C2 REPLAY %s %s %s: C2 icinde dolum %s (%d mum, sonuc %s)", rec["strategy"], rec["symbol"],
                     rec["direction"], rec["entry_touched_at"], n, rec.get("outcome"))
    except Exception:
        rp["why"] = "error"
        log.exception("setup_journal C2 replay failed for %s %s", rec.get("strategy"), rec.get("symbol"))


def _differs(rec: dict, entry, sl, tp) -> bool:
    """Donmus seviye verilenden farkli mi (goreli 1e-7 -- yuvarlama gurultusu degil, gercek fark)."""
    for k, v in (("entry", entry), ("sl", sl), ("tp", tp)):
        old = rec.get(k)
        if old is None or abs(float(old) - float(v)) > 1e-7 * max(1.0, abs(float(v))):
            return True
    return False


def levels_final(row) -> bool:
    """Rapor betikleri icin: satirin seviyeleri KESIN mi (sonuc ona gore izlendi mi)?

    4H: `parts_at_levels.c2_closed == 1` (27.09'dan beri C2 kapanisinda yeniden donduruluyor). 1D/1W (03.10): `pre_c2`
    dolu (sinyalde ya da C2 kapanisinda yeniden donduruldu) ya da seviyeler C2 kapandiktan sonra dondu
    (levels_at >= purge_time + bar). Digerleri C2 acikken donmus -- SL kosan purge ucu, sonuc SL yonune yanli.
    """
    def get(k):
        try:
            return row[k]
        except (KeyError, IndexError):
            return None

    st = get("strategy")
    if st == "4h":
        return ((_parts_load(get("parts_at_levels")) or {}).get("c2_closed")) == 1
    if get("pre_c2"):
        return True
    la, pt = _ts(get("levels_at")), _ts(get("purge_time"))
    if la is None or pt is None:
        return False
    bar = {"1d": timedelta(days=1), "1w": timedelta(days=7), "1h": timedelta(hours=1)}.get(st, timedelta(hours=4))
    return la >= pt + bar


def _reset_for_new_c1(rec: dict) -> None:
    """Satir baska C1'in gercek sinyaline devredilir (30.09): eski C1'in seviye/sonuc/olcumleri silinir,
    asama ve kimlik (crt_bar_time) cagiran `note`'ta yeni C1'den yazilir."""
    for k in _RESET_KEYS:
        rec[k] = None
    for k in ("pre_c2", "score_parts", "features", "deleted_reason", "deleted_at", "best_stage", "best_stage_at"):
        rec[k] = None
    rec.pop("_lv_c2_open", None)
    rec.pop("_lv_stage", None)


def _ts(v):
    if v is None or isinstance(v, datetime):
        return v
    try:
        return datetime.fromisoformat(v)
    except Exception:
        return None


def _pre_c2_active(rec: dict, bar_ts=None) -> bool:
    p = rec.get("pre_c2")
    if not p or p.get("o") != "filled" or p.get("entry") is None:
        return False
    if bar_ts is None:
        return True
    until = _ts(p.get("until"))
    return until is None or bar_ts > until


def _apply_pre_c2(rec: dict, bar_ts, high: float, low: float) -> None:
    """C2 icinde dolmus (karsi-olgu) islemi C2 kapanisindan sonra da izle -- `_apply_bar`in
    `filled` dali. Ufuk eski seviyelerin donma anindan (ayni cetvel)."""
    p = rec["pre_c2"]
    long = rec["direction"] == "LONG"
    hit_tp = high >= p["tp"] if long else low <= p["tp"]
    hit_sl = low <= p["sl"] if long else high >= p["sl"]
    p["until"] = _iso(bar_ts)
    if hit_tp and hit_sl:
        p["o"], p["o_at"] = "ambiguous", _iso(bar_ts)
    elif hit_tp:
        p["o"], p["o_at"] = "win", _iso(bar_ts)
    elif hit_sl:
        p["o"], p["o_at"] = "loss", _iso(bar_ts)
    else:
        lv = _ts(p.get("levels_at"))
        if lv is not None and bar_ts >= lv + HORIZON.get(rec["strategy"], timedelta(hours=48)):
            p["o"], p["o_at"] = "open", _iso(bar_ts)


_COLUMNS = (
    "market_type", "crt_bar_time", "first_seen", "last_seen", "last_stage", "best_stage", "best_stage_at",
    "detail", "score", "htf_bias", "weekly_bias", "c2_closed", "model", "entry", "sl", "tp", "rr", "levels_at",
    "deleted_reason", "deleted_at", "outcome", "outcome_at", "entry_touched_at", "tracked_until",
    "first_bar",
)


def _naive_utc(ts):
    if ts is None:
        return None
    if hasattr(ts, "to_pydatetime"):
        ts = ts.to_pydatetime()
    if ts.tzinfo is not None:
        ts = ts.astimezone(timezone.utc).replace(tzinfo=None)
    return ts


def _now(now=None):
    return _naive_utc(now) if now is not None else datetime.now(timezone.utc).replace(tzinfo=None)


def _key(strategy, symbol, direction, purge_time) -> tuple:
    return (strategy or "4h", symbol, direction, _naive_utc(purge_time))


def stage_rank(stage: str | None) -> int:
    return _RANK.get(stage or "", -1)


def _detail(score, rr, bias, weekly, c2_closed) -> str | None:
    parts = []
    if score is not None:
        parts.append(f"score {int(score)}")
    if rr is not None:
        parts.append(f"RR {float(rr):.2f}")
    if bias:
        parts.append(f"1D {bias}")
    if weekly:
        parts.append(f"1W {weekly}")
    if c2_closed is False:
        parts.append("C2 open")
    return " · ".join(parts) or None


def note(
    strategy: str,
    symbol: str,
    market: str | None,
    stage: str,
    *,
    direction: str | None = None,
    purge_time=None,
    crt_bar_time=None,
    score=None,
    bias: str | None = None,
    weekly_bias: str | None = None,
    rr=None,
    entry=None,
    sl=None,
    tp=None,
    c2_closed: bool | None = None,
    model: str | None = None,
    parts: dict | None = None,
    features: dict | None = None,
    c1=None,
    entries: dict | None = None,
    now=None,
) -> None:
    """Bir degerlendirmenin sonucunu kayda isle (yalnizca bellek).

    `c1`: setup'in yakin C1 ucu (LONG'da key_level_low, SHORT'ta key_level_high) -- yalniz
    golge izlemenin C1 varyanti icin; motor karari kullanmaz, DB'de ayri kolonu yok
    (shadow JSON'undaki varyantin `sl`'i olarak durur).
    """
    try:
        if direction is None or purge_time is None or stage not in _RANK:
            return
        now = _now(now)
        key = _key(strategy, symbol, direction, purge_time)
        rec = _CACHE.get(key)
        changed = False
        replay_from = None
        if rec is None:
            rec = {"id": None, "strategy": key[0], "symbol": symbol, "direction": direction,
                   "purge_time": key[3], "first_seen": now, "best_stage": stage, "best_stage_at": now,
                   "outcome": None, "_flushed_seen": None}
            _CACHE[key] = rec
            changed = True
        rec["last_seen"] = now
        if (
            stage not in PRE_SETUP_STAGES
            and rec.get("best_stage") in PRE_SETUP_STAGES
            and rec.get("levels_at") is not None
        ):
            # Ayni anahtar (yon + C2) once elenen aday olarak -- belki farkli C1 ile -- kaydedildi;
            # artik motorun setup'i: izleme onun seviyeleriyle yeniden baslar.
            for k in _RESET_KEYS:
                rec[k] = None
            rec.pop("_lv_c2_open", None)
            changed = True
        # 30.09: anahtar C1'i icermez (strateji+sembol+yon+C2). Ayni C2'ye BASKA bir C1 adayi eslenince
        # (onceki C1'in stopu yendi / baska aday secildi) eskiden crt_bar_time, skor, kirilim, features ve
        # asamalar yeni C1'den eziliyordu -- seviyeler ve sonuc ise eski C1'e aitti (LTC 4H #146: donmus
        # C1 29.09 16:00, satirda 20:00; son iki gunde 443 satirin 11'i). Kural: seviyeler dondukten sonra
        # satir o C1'indir; baska C1'in notu yok sayilir. Istisna: baska C1 GERCEK sinyale donduyse
        # (`waiting`) satir onu izler -- motorun islemi daha degerli. Seviyeler donmadan C1 degisirse
        # onceki C1'in olcumleri tasinmaz.
        new_c1 = _naive_utc(crt_bar_time) if crt_bar_time is not None else None
        own_c1 = rec.get("crt_bar_time")
        if new_c1 is not None and own_c1 is not None and new_c1 != own_c1:
            if rec.get("levels_at") is None:
                rec["score_parts"] = None
                rec["features"] = None
                changed = True
            elif stage == SIGNAL_STAGE and rec.get("outcome") != "signal":
                _reset_for_new_c1(rec)
                changed = True
            else:
                seen = rec.get("_flushed_seen")
                if changed or seen is None or now - seen >= _TOUCH_EVERY:
                    _DIRTY.add(key)
                return
        if (
            key[0] in C2_REFREEZE_STRATEGIES
            and c2_closed is True
            and rec.get("levels_at") is not None
            and rec.get("pre_c2") is None
            and _levels_c2_open(rec)
        ):
            _refreeze_at_c2_close(rec, stage, now)
            changed = True
        elif (
            key[0] in C2_REFREEZE_STRATEGIES
            and stage == SIGNAL_STAGE and rec.get("outcome") != "signal"
            and rec.get("levels_at") is not None and rec.get("sl") is not None
            and entry is not None and sl is not None and tp is not None
            and abs(float(rec["sl"]) - float(sl)) > 1e-7 * max(1.0, abs(float(sl)))
        ):
            # 28.10 (scanner LIQ_SWEEP_*): yakin likidite C2'den sonra supurulunce sinyal YENI uctan acilir (SL
            # farkli). Journal donmus C2-ucu SL'iyle izlemeye devam etseydi gercek islemi stop olmus sayardi
            # (LINK 4H #181 vakasi). Normal 4H sinyalinde SL = C2 ucu = donmus SL, bu dal calismaz.
            _refreeze_at_c2_close(rec, stage, now, why="liq_sweep")
            changed = True
        elif key[0] in FINAL_REFREEZE_STRATEGIES and rec.get("levels_at") is not None:
            # 03.10: 1D/1W seviyeleri kesinlestir (bkz. FINAL_REFREEZE_STRATEGIES).
            sig_now = stage == SIGNAL_STAGE and rec.get("outcome") != "signal"
            if sig_now and entry is not None and sl is not None and tp is not None and (
                (rec.get("pre_c2") is None and _levels_c2_open(rec))
                or _differs(rec, entry, sl, tp)
            ):
                _refreeze_at_c2_close(rec, stage, now, why="signal")
                changed = True
            elif (c2_closed is True and rec.get("pre_c2") is None and _levels_c2_open(rec)
                  and stage != SIGNAL_STAGE and rec.get("outcome") != "signal"
                  and entry is not None and sl is not None and tp is not None):
                # 28.11 (kullanici; CADJPY 1D #94): seviyeler C2 kapanisinda AYNIYSA takip SIFIRLANMAZ -- eskiden
                # sifirlaniyordu, C2 icinde cozulmus sonuc (TP) siliniyor ve ayni seviyelerle ikinci bir dolum sonradan
                # SL yaziyordu (aynı seviyeli 1D satirlarinin 14'unde TP<->SL degisti). Seviyeler kesin sayilir: pre_c2
                # isaret olarak yazilir (`levels_final`), kol izlenmez (o = "same"). Seviyesiz degerlendirmede beklenir.
                if _differs(rec, entry, sl, tp):
                    _refreeze_at_c2_close(rec, stage, now, why="c2_close")
                else:
                    rec["pre_c2"] = {"at": _iso(now), "why": "c2_same", "entry": rec.get("entry"), "sl": rec.get("sl"),
                                     "tp": rec.get("tp"), "rr": rec.get("rr"), "levels_at": _iso(rec.get("levels_at")),
                                     "o": "same"}
                changed = True
        if market:
            rec["market_type"] = market
        if crt_bar_time is not None:
            rec["crt_bar_time"] = _naive_utc(crt_bar_time)
        if rec.get("last_stage") != stage:
            rec["last_stage"] = stage
            changed = True
        if stage_rank(stage) > stage_rank(rec.get("best_stage")):
            rec["best_stage"], rec["best_stage_at"] = stage, now
            changed = True
        for k, v in (("score", score), ("htf_bias", bias), ("weekly_bias", weekly_bias),
                     ("c2_closed", c2_closed), ("model", model)):
            if v is not None and rec.get(k) != v:
                rec[k] = v
                changed = True
        # Skor kirilimi (olcum): en guncel hali tutulur -- C2 kapanisi / SMT skoru degistirebilir.
        if parts and rec.get("score_parts") != parts:
            rec["score_parts"] = dict(parts)
            changed = True
        if features:
            # Olcumler birikimli: motor tarafi (wick/IFVG/ATR) ile seviye tarafi (dar stop)
            # ayri cagrilardan gelebiliyor; gelen deger eskisini ezer, eksikler korunur.
            merged = dict(rec.get("features") or {})
            merged.update({k: v for k, v in features.items() if v is not None})
            if merged != rec.get("features"):
                rec["features"] = merged
                changed = True
        if (
            key[0] in SD_TP_UPDATE_STRATEGIES and tp is not None and rec.get("levels_at") is not None
            and stage in SD_LEVEL_STAGES   # yalniz kapilari gecen plan (RR >= 2, hedef fiyatin otesinde); low_rr hedefi TP yapmaz
            and rec.get("outcome") == "pending" and rec.get("entry_touched_at") is None
            and rec.get("tp") is not None and abs(float(tp) - float(rec["tp"])) > 1e-9 * max(1.0, abs(float(tp)))
            and entry is not None and sl is not None
            and abs(float(entry) - float(rec["entry"])) < 1e-9 * max(1.0, abs(float(entry)))
            and abs(float(sl) - float(rec["sl"])) < 1e-9 * max(1.0, abs(float(sl)))
        ):
            rec["tp"] = float(tp)
            rec["rr"] = float(rr) if rr is not None else rec.get("rr")
            risk = abs(float(rec["entry"]) - float(rec["sl"]))
            for v in (rec.get("shadow") or {}).values():
                if v.get("k") and risk:
                    v["rr"] = round(abs(float(tp) - float(rec["entry"])) / (float(v["k"]) * risk), 4)
            if rec.get("prefill"):
                path = (float(tp) - float(rec["entry"])) if rec["direction"] == "LONG" else (float(rec["entry"]) - float(tp))
                if path > 0:
                    rec["prefill"]["path"] = round(path, 8)
            changed = True
        if (key[0] in SD_TP_UPDATE_STRATEGIES and features and stage in SD_LEVEL_STAGES
                and rec.get("outcome") == "pending" and rec.get("entry_touched_at") is None and _sd_old_retarget(rec, features)):
            changed = True
        if (key[0] in SD_TP_UPDATE_STRATEGIES and features and stage in SD_LEVEL_STAGES
                and rec.get("outcome") == "pending" and rec.get("entry_touched_at") is None and _sd_struct_retarget(rec, features)):
            changed = True
        if entry is not None and sl is not None and tp is not None and rec.get("levels_at") is None:
            # Ilk gorulen seviyeler dondurulur: sonuc izleme bunlarla yapilir.
            rec.update(entry=float(entry), sl=float(sl), tp=float(tp),
                       rr=float(rr) if rr is not None else None, levels_at=now,
                       c1=float(c1) if c1 is not None else None,
                       entry_cands=dict(entries) if entries else None)
            rec["first_bar"] = True      # 26.09: ilk mum da sayilir (bkz. _bar_before_levels)
            rec["_lv_c2_open"] = c2_closed is False
            rec["_lv_stage"] = stage
            rec["shadow"] = _shadow_init(rec)
            rec["entries"] = _entries_init(rec)
            rec["retrace"] = _retrace_init(rec)
            rec["prefill"] = _prefill_init(rec)
            # Skor ve olcumler de AYNI AN dondurulur: sonuc bu seviyelerden izlendigi icin,
            # sonradan degisen skor (C2 kapanisi, SMT) ile sonucu eslestirmek yaniltici olur.
            rec["parts_at_levels"] = dict(rec.get("score_parts") or {}) or None
            rec["features_at_levels"] = dict(rec.get("features") or {}) or None
            pre = rec.get("pre_c2") or {}
            if (key[0] in C2_REPLAY_STRATEGIES and pre.get("why") == "c2_close" and "rp" not in pre
                    and stage != SIGNAL_STAGE):
                replay_from = _naive_utc((entries or {}).get(FILL_FROM_SEED))
                pre["rp"] = {"from": _iso(replay_from), "n": 0}
                if replay_from is None:
                    pre["rp"]["why"] = "no_seed"     # CISD onayi yok (elenen aday / seviyesi onizlemeden)
            changed = True
        # 03.10: skorun SINYAL (oncelikli) ya da C2 KAPANISI anindaki kopyasi -- `parts_at_levels` ilk gorulmede
        # donuyor; 1D/1W'de o an genelde C2 acik ve skor sonra yukseliyor (GBPJPY 1D #136: donmus 0, sinyal 7;
        # 25.09+ 4 canli 1D sinyalin hicbiri donmus skorla >= 7 degildi). Motor karari degismez, yalniz olcum.
        snap = None
        if stage == SIGNAL_STAGE:
            if (rec.get("parts_final") or {}).get("why") != "signal":
                snap = "signal"
        elif c2_closed is True and rec.get("parts_final") is None and rec.get("levels_at") is not None:
            snap = "c2_close"
        if snap and rec.get("score_parts"):
            rec["parts_final"] = {
                "why": snap, "at": _iso(now), "stage": stage,
                "parts": dict(rec["score_parts"]), "features": dict(rec.get("features") or {}),
                "rr": float(rr) if rr is not None else rec.get("rr"),
            }
            changed = True
        detail = _detail(score, rr, bias, weekly_bias, c2_closed)
        # Skor/RR tasimayan bir degerlendirme (or. seviyesi bir kez hesaplanan elenen aday)
        # onceki skorlu detayi ezmesin.
        if detail and rec.get("detail") != detail and (score is not None or rr is not None or not rec.get("detail")):
            rec["detail"] = detail
            changed = True
        if stage == SIGNAL_STAGE and rec.get("outcome") != "signal":
            rec["outcome"] = "signal"
            changed = True
        elif rec.get("levels_at") is not None and rec.get("outcome") is None:
            rec["outcome"] = "pending"
            changed = True
        if replay_from is not None and rec.get("outcome") == "pending":
            _replay_c2_window(rec, replay_from)
        seen = rec.get("_flushed_seen")
        if changed or seen is None or now - seen >= _TOUCH_EVERY:
            _DIRTY.add(key)
    except Exception:
        log.exception("setup_journal.note failed for %s %s", strategy, symbol)


def note_deleted(sig, reason: str, now=None) -> None:
    """Silinen pending/waiting sinyali kayda isle."""
    try:
        if sig is None or getattr(sig, "purge_time", None) is None:
            return
        now = _now(now)
        strategy = getattr(sig, "timeframe", None) or "4h"
        key = _key(strategy, sig.symbol, sig.direction, sig.purge_time)
        if key not in _CACHE:
            stage = SIGNAL_STAGE if sig.status in ("waiting_entry", "active") else "c2_open"
            note(strategy, sig.symbol, sig.market_type, stage, direction=sig.direction, purge_time=sig.purge_time,
                 crt_bar_time=sig.crt_bar_time, score=sig.bias_score, bias=sig.htf_bias,
                 weekly_bias=sig.weekly_bias, rr=sig.planned_rr, entry=sig.entry_price, sl=sig.stop_loss,
                 tp=sig.take_profit, c2_closed=sig.c2_closed, model=sig.entry_model,
                 c1=(sig.key_level_low if sig.direction == "LONG" else sig.key_level_high), now=now)
        rec = _CACHE.get(key)
        if rec is None:
            return
        # Satir baska C1'e aitse (30.09, bkz. note) silme o C1'in izlemesini diriltmesin.
        sig_c1 = _naive_utc(sig.crt_bar_time) if getattr(sig, "crt_bar_time", None) is not None else None
        if sig_c1 is not None and rec.get("crt_bar_time") not in (None, sig_c1) and rec.get("levels_at") is not None:
            return
        rec["deleted_reason"], rec["deleted_at"] = reason, now
        _resume_tracking(rec, now)
        _DIRTY.add(key)
    except Exception:
        log.exception("setup_journal.note_deleted failed for %s", getattr(sig, "symbol", "?"))


def _resume_tracking(rec: dict, now) -> None:
    """Silinen `waiting` setup'in SONRASINI olcmeye devam et (19.09, kullanici sorusu).

    `waiting`e ulasan setupta `note` outcome'u "signal" yapip izlemeyi durduruyordu; setup
    sonradan silinince (`missed_quality`, `low_rr`, `stale`, `crt_gone`...) izleme geri
    acilmiyor ve o kapinin maliyeti olculemiyordu -- diger butun kapilarda tutulan defter
    (entry'ye deldi mi -> TP mi SL mi) yalniz burada eksikti. Ilk olcum: 6 vakanin 4'u RR >= 2.

    Silme ani limit emrinin kalktigi andir. Aktif sinyal silinmez (bkz. scanner._note_deleted
    cagri noktalari; hafta kapanisinda `sig.status != "active"` suzgeci var), yani emir hic
    dolmamistir -> izleme "pending"den devam eder ve dolum bilgisi sifirlanir.
    Ufuk DEGISMEZ (`levels_at` + HORIZON) ki sonuc diger kapilarla ayni cetvelde okunsun.
    Ayri bir outcome degerine gerek yok: bu satirlar `best_stage='waiting'` + dolu
    `deleted_reason` ile ayirt edilir (sinyale donusup yasayanlarda `deleted_reason` NULL).
    """
    if rec.get("outcome") != "signal" or rec.get("levels_at") is None or now is None:
        return
    rec["outcome"], rec["outcome_at"], rec["entry_touched_at"] = "pending", None, None
    # Silme anindan ONCE acilmis mum sayilmaz: mum ici sira bilinmedigi icin emrin hala canli
    # oldugu bolumu yeni olcume katmak yanlis olur (scanner'daki `on_fill_bar` disiplini).
    rec["tracked_until"] = now


def has_record(strategy: str, symbol: str, direction: str, purge_time) -> bool:
    """Bu anahtar bellekte var mi (S/D ilk gorus geri doldurmasi icin)."""
    return _key(strategy, symbol, direction, purge_time) in _CACHE


def has_levels(strategy: str, symbol: str, direction: str, purge_time) -> bool:
    """Bu anahtarin (bellekte) dondurulmus seviyeleri var mi? Elenen aday icin tekrar hesaplamamak."""
    try:
        rec = _CACHE.get(_key(strategy, symbol, direction, purge_time))
        return bool(rec and rec.get("levels_at") is not None)
    except Exception:
        return False


def _final(rec: dict, outcome: str, ts) -> None:
    rec["outcome"], rec["outcome_at"] = outcome, ts


def _apply_bar(rec: dict, bar_ts, high: float, low: float) -> None:
    long = rec["direction"] == "LONG"
    e, sl, tp = rec["entry"], rec["sl"], rec["tp"]
    hit_e = low <= e if long else high >= e
    hit_tp = high >= tp if long else low <= tp
    hit_sl = low <= sl if long else high >= sl
    rec["tracked_until"] = bar_ts
    if rec["outcome"] == "pending":
        if hit_tp and not hit_e:
            if rec.get("strategy") not in SD_FILL_REQUIRED_STRATEGIES:
                _final(rec, "tp_before_entry", bar_ts)
        elif hit_e:
            rec["entry_touched_at"] = bar_ts
            if hit_tp:
                # Ayni mumda entry ve TP: TP once mi (dolmazdi) sonra mi (kazanc) bilinmez.
                _final(rec, "ambiguous", bar_ts)
            elif hit_sl:
                # SL entry'nin otesinde; fiyat entry tarafindan geldigi icin once entry dolar, sonra SL.
                _final(rec, "loss", bar_ts)
            else:
                rec["outcome"] = "filled"
    elif rec["outcome"] == "filled":
        if hit_tp and hit_sl:
            _final(rec, "ambiguous", bar_ts)
        elif hit_tp:
            _final(rec, "win", bar_ts)
        elif hit_sl:
            _final(rec, "loss", bar_ts)
    horizon = HORIZON.get(rec["strategy"], timedelta(hours=48))
    if rec["outcome"] in TRACKING and bar_ts >= rec["levels_at"] + horizon:
        _final(rec, "no_touch" if rec["outcome"] == "pending" else "open", bar_ts)


# --- S/D hafta kapanisi (05.11, kullanici: "hafta bitmeden kripto harici islemler kapansin") -----------------------------
# Motorun Cuma 17:00 NY kurali (scanner.close_session_positions) S/D olcumune de: dolmus kollar haftanin son fiyatiyla kapanir
# (outcome `week_close`, fiyat entries["_wc"]["px"]). Dolmamis bolge beklemeye devam eder (bolge gunlerce gecerli bir HTF yapisi).
# Iki yol: canli Cuma kapanisi (market_data -> sd_scanner.week_close) ve izleme sirasinda hafta kapanisini asan mum (restart /
# ilk gorus geri doldurmasi) -- ikisi de `sd_week_close`.
def _is_session_display(symbol: str) -> bool:
    hit = _SESSION_DISPLAY.get(symbol)
    if hit is None:
        try:
            from app.exchange import from_display_symbol, is_session_symbol
            hit = bool(is_session_symbol(from_display_symbol(symbol)[0]))
        except Exception:
            hit = False
        _SESSION_DISPLAY[symbol] = hit
    return hit


_SESSION_DISPLAY: dict[str, bool] = {}


def sd_week_close(rec: dict, px: float, ts) -> bool:
    """Dolmus S/D kollarini (ana satir, giris varyantlari, golge stoplar, LTF onay kolu, karsi-bolge hedefi) `px`'ten kapat."""
    if rec.get("levels_at") is None or px is None:
        return False
    ts = _naive_utc(ts)
    ents = rec.get("entries")
    if ents is None:
        ents = rec["entries"] = {}
    wc = ents.setdefault("_wc", {"lc": None, "until": None, "px": None, "at": None})
    if wc.get("at") is not None and wc["at"] >= ts:
        return False
    changed = False
    if rec.get("outcome") == "filled":
        _final(rec, "week_close", ts)
        changed = True
    for name, v in ents.items():
        if name in _STATE_KEYS or not isinstance(v, dict):
            continue
        if v.get("o") == "filled":
            v["o"], v["at"], v["px"] = "week_close", ts, float(px)
            changed = True
    for v in (rec.get("shadow") or {}).values():
        if v.get("o") == "filled":
            v["o"], v["at"], v["px"] = "week_close", ts, float(px)
            changed = True
    sdc = ents.get("sdc")
    if sdc and sdc.get("o") in ("filled", "rr_wait"):
        # rr_wait (06.11): RR >= 2 aday yoktu, islem yok -- dolmus adaylar kapanir, kol low_rr
        sdc["o"], sdc["at"] = ("week_close", ts) if sdc["o"] == "filled" else ("low_rr", ts)
        if sdc["o"] == "week_close":
            sdc["px"] = float(px)
        for vv in (sdc.get("vars") or {}).values():
            if vv.get("o") == "filled":
                vv["o"], vv["at"] = "week_close", ts.isoformat()
        changed = True
    for vv in ((sdc or {}).get("sh") or {}).values():      # golge kollar (06.11): bolge stopu / BE
        if vv.get("o") == "filled":
            vv["o"], vv["at"], vv["px"] = "week_close", ts.isoformat(), float(px)
            changed = True
    tpz = ents.get("tpz")
    if tpz and tpz.get("o") == "pending":
        tpz["o"], tpz["at"], tpz["px"] = "week_close", ts, float(px)
        changed = True
    wc["px"], wc["at"] = float(px), ts
    return changed


def _sd_week_gap(rec: dict, bar_ts, close: float | None) -> bool:
    """Bu mum ile onceki izlenen mum arasinda Cuma kapanisi var mi? Varsa onceki mumun kapanisiyla kapat; sonra son kapanisi tut."""
    from app.session import last_week_close
    ents = rec.get("entries")
    if ents is None:
        ents = rec["entries"] = {}
    wc = ents.setdefault("_wc", {"lc": None, "until": None, "px": None, "at": None})
    changed = False
    prev = wc.get("until")
    if prev is not None and wc.get("lc") is not None and bar_ts > prev:
        close_at = _naive_utc(last_week_close(bar_ts))
        if close_at is not None and prev < close_at <= bar_ts and (wc.get("at") is None or wc["at"] < close_at):
            changed = sd_week_close(rec, wc["lc"], close_at) or changed
    if close is not None and (prev is None or bar_ts > prev):
        wc["lc"], wc["until"] = float(close), bar_ts
        changed = True
    return changed


def _is_tracking(rec: dict, bar_ts) -> bool:
    if rec.get("outcome") not in TRACKING or rec.get("levels_at") is None:
        return False
    if _bar_before_levels(rec, bar_ts):
        return False
    return rec.get("tracked_until") is None or bar_ts > rec["tracked_until"]


def track_bar(strategy: str, symbol: str, bar_ts, high: float, low: float, close: float | None = None) -> None:
    """Kapanan LTF mumunu, o sembol+stratejinin izlenen kayitlarina uygula."""
    try:
        bar_ts = _naive_utc(bar_ts)
        for key, rec in _CACHE.items():
            if key[0] != strategy or key[1] != symbol:
                continue
            touched = False
            if (strategy in SD_FILL_REQUIRED_STRATEGIES and rec.get("levels_at") is not None
                    and not _bar_before_levels(rec, bar_ts) and _is_session_display(symbol)):
                touched = _sd_week_gap(rec, bar_ts, float(close) if close is not None else None)
            if _is_tracking(rec, bar_ts):
                _apply_bar(rec, bar_ts, float(high), float(low))
                touched = True
            if _shadow_active(rec, bar_ts):
                _apply_shadow(rec, bar_ts, float(high), float(low))
                touched = True
            if _entries_active(rec, bar_ts):
                _apply_entries(rec, bar_ts, float(high), float(low),
                               float(close) if close is not None else None)
                touched = True
            if _retrace_active(rec, bar_ts):
                _apply_retrace(rec, bar_ts, float(high), float(low),
                               float(close) if close is not None else None)
                touched = True
            if _prefill_active(rec, bar_ts):
                _apply_prefill(rec, bar_ts, float(high), float(low))
                touched = True
            if _pre_c2_active(rec, bar_ts):
                _apply_pre_c2(rec, bar_ts, float(high), float(low))
                touched = True
            if strategy in SD_FILL_REQUIRED_STRATEGIES and rec.get("levels_at") is not None and not _bar_before_levels(rec, bar_ts):
                # S/D LTF onay + retest (05.11): dokunus ONCESI mumlar da tampona girer (bolgeye gelen dususun swing'i);
                # dokunustan sonra CHOCH, sonra FVG / IFVG / CISD / MSS adaylarinin retesti (app/sd_confirm.py).
                from app import sd_confirm
                if sd_confirm.step(rec, bar_ts, float(high), float(low),
                                   float(close) if close is not None else float(high), _horizon(rec)):
                    touched = True
            if strategy in SD_FILL_REQUIRED_STRATEGIES and rec.get("entry_touched_at") is not None:
                from app import sd_confirm
                # S/D karsi-bolge hedefi (05.11, kullanici: "TP bir sonraki S/D bolgesi olsa daha garanti"): ayni dolum, SL ayni.
                if sd_confirm.tpz_step(rec, bar_ts, float(high), float(low), _horizon(rec)):
                    touched = True
            if touched:
                _DIRTY.add(key)
    except Exception:
        log.exception("setup_journal.track_bar failed for %s %s", strategy, symbol)


def _merge_row(rec: dict, row: SetupJournal) -> None:
    """DB satiri ile (restart oncesi) bellekteki yeni kaydi birlestir."""
    rec["id"] = row.id
    if row.first_seen and (rec.get("first_seen") is None or row.first_seen < rec["first_seen"]):
        rec["first_seen"] = row.first_seen
    # C2 kapanisinda yeniden dondurma (27.09): bir taraf yeniden dondurulmus, digeri degilse
    # yeniden dondurulmus taraf dogrudur -- DB'deki C2-acik seviye/best_stage onu ezmesin.
    row_pre = _parts_load(getattr(row, "pre_c2", None))
    if rec.get("pre_c2") is not None and row_pre is None:
        stale_row = True
    elif (rec.get("pre_c2") or {}).get("signal_at") and not (row_pre or {}).get("signal_at"):
        # 03.10: 1D/1W once C2 kapanisinda, sonra sinyalde yeniden donduruldu -- DB'deki C2-kapanis seviyesi ezmesin.
        stale_row = True
    else:
        stale_row = False
        if row_pre is not None and rec.get("pre_c2") is None:
            rec["pre_c2"] = row_pre
            for k in _RESET_KEYS:
                rec[k] = None
            rec.pop("_lv_c2_open", None)
            rec["best_stage"], rec["best_stage_at"] = row.best_stage, row.best_stage_at
    if not stale_row and stage_rank(row.best_stage) > stage_rank(rec.get("best_stage")):
        rec["best_stage"], rec["best_stage_at"] = row.best_stage, row.best_stage_at
    if not stale_row and row.levels_at is not None and (
        rec.get("levels_at") is None or row.levels_at <= rec["levels_at"]
    ):
        for k in ("entry", "sl", "tp", "rr", "levels_at", "outcome", "outcome_at", "entry_touched_at",
                  "tracked_until", "first_bar"):
            rec[k] = getattr(row, k, None)
        rec["shadow"] = _shadow_load(row.shadow) or _shadow_init(rec)
        rec["entries"] = _entries_load(row.entries) or rec.get("entries")
        rec["retrace"] = _retrace_load(row.retrace) or rec.get("retrace")
        rec["prefill"] = _prefill_load(row.prefill) or rec.get("prefill")
    for k in ("deleted_reason", "deleted_at", "crt_bar_time", "market_type"):
        if rec.get(k) is None and getattr(row, k) is not None:
            rec[k] = getattr(row, k)
    for k, raw in (("score_parts", row.score_parts), ("features", row.features),
                   ("parts_at_levels", row.parts_at_levels),
                   ("features_at_levels", row.features_at_levels)):
        if k.endswith("_at_levels") and stale_row:
            continue
        if rec.get(k) is None:
            rec[k] = _parts_load(raw)
    if rec.get("parts_final") is None and getattr(row, "parts_final", None):
        rec["parts_final"] = _parts_load(row.parts_final)
    if rec.get("outcome") != "signal" and row.outcome == "signal":
        rec["outcome"] = "signal"
    # Silinmis satirda izleme geri acilir (`_resume_tracking`). Yukaridaki iki dal da DB'deki
    # eski "signal" damgasini geri yazabiliyor (seviye dali outcome'u oldugu gibi kopyalar),
    # bu da restart'ta izlemeyi sessizce ikinci kez durdururdu; silme bilgisi kopyalandiktan
    # SONRA yeniden uygulanir. Cozulmus satira dokunmaz (yalniz outcome == "signal" iken calisir).
    if rec.get("deleted_reason") is not None:
        _resume_tracking(rec, rec.get("deleted_at"))


async def ensure_loaded(session, store=None, symbol_resolver=None) -> None:
    """Ilk cagrida son KEEP gunun kayitlarini yukle, izlenenleri store mumlariyla telafi et."""
    if store is not None and symbol_resolver is not None:
        _STATE["store"], _STATE["resolver"] = store, symbol_resolver     # 29.11: C2 penceresi geri oynatmasi
    if _STATE["loaded"]:
        return
    _STATE["loaded"] = True
    try:
        since = _now() - KEEP
        rows = (await session.execute(select(SetupJournal).where(SetupJournal.last_seen >= since))).scalars().all()
        for row in rows:
            if row.strategy in SD_TP_UPDATE_STRATEGIES:
                continue    # 29.11 (kullanici): S/D kapatildi -- eski S/D satirlari yuklenmez, izlenmez (DB'de duruyor)
            key = _key(row.strategy, row.symbol, row.direction, row.purge_time)
            rec = _CACHE.get(key)
            if rec is None:
                rec = {c: getattr(row, c, None) for c in _COLUMNS}
                rec.update(id=row.id, strategy=row.strategy, symbol=row.symbol, direction=row.direction,
                           purge_time=row.purge_time, _flushed_seen=row.last_seen)
                rec["shadow"] = _shadow_load(row.shadow)
                rec["entries"] = _entries_load(row.entries)
                rec["retrace"] = _retrace_load(row.retrace)
                rec["prefill"] = _prefill_load(row.prefill)
                rec["score_parts"] = _parts_load(row.score_parts)
                rec["features"] = _parts_load(row.features)
                rec["parts_at_levels"] = _parts_load(row.parts_at_levels)
                rec["features_at_levels"] = _parts_load(row.features_at_levels)
                rec["pre_c2"] = _parts_load(getattr(row, "pre_c2", None))
                rec["parts_final"] = _parts_load(getattr(row, "parts_final", None))
                _CACHE[key] = rec
            else:
                _merge_row(rec, row)
                _DIRTY.add(key)
        caught = 0
        if store is not None and symbol_resolver is not None:
            for key, rec in _CACHE.items():
                if rec.get("levels_at") is None or (
                    rec.get("outcome") not in TRACKING
                    and not _shadow_active(rec) and not _entries_active(rec)
                    and not _retrace_active(rec) and not _prefill_active(rec)
                    and not _pre_c2_active(rec)
                ):
                    continue
                try:
                    bingx = symbol_resolver(rec["symbol"])
                    df = store.get_df(bingx, LTF_OF.get(rec["strategy"], "15m"))
                except Exception:
                    continue
                if df is None or len(df) < 2:
                    continue
                for ts, bar in df.iloc[:-1].iterrows():      # son satir forming
                    bar_ts = _naive_utc(ts)
                    hit = False
                    if _is_tracking(rec, bar_ts):
                        _apply_bar(rec, bar_ts, float(bar["high"]), float(bar["low"]))
                        hit = True
                    if _shadow_active(rec, bar_ts):
                        _apply_shadow(rec, bar_ts, float(bar["high"]), float(bar["low"]))
                        hit = True
                    if _entries_active(rec, bar_ts):
                        _apply_entries(rec, bar_ts, float(bar["high"]), float(bar["low"]), float(bar["close"]))
                        hit = True
                    if _retrace_active(rec, bar_ts):
                        _apply_retrace(rec, bar_ts, float(bar["high"]), float(bar["low"]), float(bar["close"]))
                        hit = True
                    if _prefill_active(rec, bar_ts):
                        _apply_prefill(rec, bar_ts, float(bar["high"]), float(bar["low"]))
                        hit = True
                    if _pre_c2_active(rec, bar_ts):
                        _apply_pre_c2(rec, bar_ts, float(bar["high"]), float(bar["low"]))
                        hit = True
                    if hit:
                        _DIRTY.add(key)
                        caught += 1
        log.info("Setup journal yuklendi: %d kayit, %d telafi mumu.", len(rows), caught)
    except Exception:
        log.exception("setup_journal.ensure_loaded failed")


async def flush(session) -> None:
    """Degisen kayitlari tek commit'te yaz."""
    if not _DIRTY:
        return
    keys = list(_DIRTY)
    _DIRTY.clear()
    try:
        for key in keys:
            rec = _CACHE.get(key)
            if rec is None:
                continue
            row = await session.get(SetupJournal, rec["id"]) if rec.get("id") else None
            if row is None:
                row = (await session.execute(select(SetupJournal).where(
                    SetupJournal.strategy == key[0], SetupJournal.symbol == key[1],
                    SetupJournal.direction == key[2], SetupJournal.purge_time == key[3],
                ))).scalars().first()
                if row is not None:
                    _merge_row(rec, row)
            if row is None:
                row = SetupJournal(strategy=key[0], symbol=key[1], direction=key[2], purge_time=key[3])
                session.add(row)
            for c in _COLUMNS:
                setattr(row, c, rec.get(c))
            row.shadow = _shadow_dump(rec.get("shadow"))
            row.entries = _entries_dump(rec.get("entries"))
            row.retrace = _retrace_dump(rec.get("retrace"))
            row.prefill = _prefill_dump(rec.get("prefill"))
            row.score_parts = _parts_dump(rec.get("score_parts"))
            row.features = _json_dump(rec.get("features"))
            row.parts_at_levels = _parts_dump(rec.get("parts_at_levels"))
            row.features_at_levels = _json_dump(rec.get("features_at_levels"))
            row.pre_c2 = _json_dump(rec.get("pre_c2"))
            row.parts_final = _json_dump(rec.get("parts_final"))
            rec["_flushed_seen"] = rec.get("last_seen")
        await session.commit()
        for key in keys:
            rec = _CACHE.get(key)
            if rec is not None and rec.get("id") is None:
                row = (await session.execute(select(SetupJournal.id).where(
                    SetupJournal.strategy == key[0], SetupJournal.symbol == key[1],
                    SetupJournal.direction == key[2], SetupJournal.purge_time == key[3],
                ))).scalar()
                rec["id"] = row
        _prune()
    except Exception:
        _DIRTY.update(keys)
        try:
            await session.rollback()
        except Exception:
            pass
        log.exception("setup_journal.flush failed (%d kayit tekrar denenecek)", len(keys))


def _prune() -> None:
    cutoff = _now() - KEEP
    for key in [k for k, r in _CACHE.items()
                if r.get("last_seen") and r["last_seen"] < cutoff and r.get("outcome") not in TRACKING
                and not _shadow_active(r) and not _prefill_active(r) and not _pre_c2_active(r)
                and k not in _DIRTY]:
        _CACHE.pop(key, None)
