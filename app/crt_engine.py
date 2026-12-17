"""CRT (Candle Range Theory) + 15M CISD konfirmasyon motoru.

Sinyal Yaşam Döngüsü:
1. 4H CRT pattern tespiti → purge HIGH veya LOW
2. 15M CISD (Change in State of Delivery) konfirmasyonu beklenir
   - LOW purge (LONG): 15M'de bullish market structure shift (higher high)
   - HIGH purge (SHORT): 15M'de bearish market structure shift (lower low)
3. CISD oluşunca → sinyal "active" olur, entry/TP/SL hesaplanır
4. İnvalidasyon: fiyat CRT mumunun %60 seviyesini geçerse → "expired"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from app import session as _fx_session   # 30.11: Pazartesi FX C2 penceresi (ltf_c2_start)

log = logging.getLogger(__name__)

MIN_RANGE_ATR_RATIO = 0.4
MAX_RANGE_ATR_RATIO = 3.0
# Purge esigi 28.09'da KALDIRILDI (0.0005 -> 0, kullanici karari): C1 ucunu ham olarak delen her
# C2 purge sayilir. Esik tum marketlerde ayni yuzdeydi; FX'te C1 araliginin ~%13'u ediyordu
# (USDJPY 4H 28.09: 2 pip supurme, esik 8 pip, setup TP). Journal'da esik altinda elenen adaylar
# diger adaylardan kotu degildi (kapi kosullariyla 18 setup +0.28 vs gecmisler +0.06 R/setup).
# `sweep_small` dali 0'da ulasilmaz kalir; esik geri gelirse calisir.
PURGE_THRESHOLD_PCT = 0.0
REVERSAL_BODY_PCT = 0.25
CRT_PURGE_SEARCH = 3  # C1'den sonra purge/C2 aramak icin bakilacak mum sayisi (1-3)
# C1 aday penceresi: son HTF bar (forming) haric geriye. 4H/1D: 4 aday.
# 1H: daha genis; 04:00 C1 + 07:00 C2 ogleden sonra da radarda kalsin.
CRT_C1_LOOKBACK = 5
CRT_C1_LOOKBACK_1H = 8
DOJI_BODY_RATIO_MAX = 0.10
# C2 rengi hard filtresi hangi HTF'lerde gecerli (25.09, kullanici karari): 1D'de
# kalkti, yanlis renk yalniz skorda (base 0) ceza olur. 4H/1H'te guclu yanlis renk
# C1'i elemeye devam eder.
C2_COLOR_HARD_FILTER_TFS = frozenset({"4h", "1h"})
# C1 govde filtresi (30.09, kullanici karari -- LTC 4H #146, C1 govdesi araligin %11'i): govdesi araligin
# C1_MIN_BODY_FRAC'indan kucuk C1 (doji / iki yani fitilli karasiz mum) CRT sayilmaz -> `c1_weak`. Journal
# (29.09+) 4H: govde < 0.30 -0.70 R/setup, >= 0.30 -0.25. Yalniz 4H: 1D/1W'de olcum yok denecek kadar az.
C1_MIN_BODY_FRAC = 0.30
# 01.12 (kullanici karari, "cok az sinyal"): 4H'te de KAPATILDI -- Journal 4H kripto purge >= 01.11, skor >= 6, RR >= 2,
# bias ters degil: c1_weak ~50 aday / 4.4 hafta, TP once %86 (iki yarida 21/25, 21/24) vs kapilari gecen %61; dolum
# bazli 5 TP / 7 SL (bugunku 4H sinyaller de duz). Olcum surer (features c1_body_frac). Geri acmak: {"4h"}.
C1_BODY_FILTER_TFS = frozenset()
# C2 doji filtresi (02.11, kullanici karari -- TRX 4H #190, C2 govdesi araligin %1.8'i): KAPANMIS C2 doji ise
# (govde <= DOJI_BODY_RATIO_MAX x C2 araligi) CRT sayilmaz -> `c2_doji`. Journal 4H kripto (RR >= 2, -4 cezasiz) TP once
# %42.5 (40) vs %58.6 (382), iki yarida ayni yonde; gercek 4H sinyaller 3 TP / 10 SL, -0.15 vs +0.02 R/islem.
# Kapanmamis C2'ye bakilmaz (govde fiyatla oynar); 4H zaten C2 kapanisini bekliyor.
C2_DOJI_FILTER_TFS = frozenset({"4h"})
# 1W-4H stratejisi (28.09, kullanici karari; 1H-5M'in yerine). HTF haftalik mum, 1D'den
# sentezlenir (`daily_to_weekly_bars`). Skor tablosu farkli (`_calc_live_setup_bias`):
#   - 1D bias kalemi (htf, +2/-2) yerine AYLIK bias (`compute_monthly_bias`); hard filtre degil.
#   - 1W uyumu (weekly, +1) yok -- HTF'nin kendisi.
#   - PD: PDH/PDL/PWH/PWL sayilmaz (haftalik C2 onceki haftanin ucunu tanim geregi supurur,
#     kalem bedava +1 olurdu); `pd_major` = PMH/PML, `pd_monthly` = 0, FVG/OB haftalik mumlarda.
#   - Tavan 8 (4H/1D'de 9), acilma esigi 6 (`MIN_QUALITY_SCORE_1W`, scanner).
#   - 24.10 (kullanici karari): hep 0 olan iki yuva +1 kalem oldu -- `weekly` = 1D bias uyumu,
#     `pd_monthly` = guclu C2 donusu (geri kapanis >= W1_STRONG_RECLAIM_PCT). Anahtarlar ayni (Journal semasi).
W1_TIMEFRAME = "1w"
W1_STRONG_RECLAIM_PCT = 50.0
# 11.11 (kullanici karari, XAGUSD 1D SHORT 10.11: C2 %94 geri kapandi, RR 5.19, TP -- skor 4): 1D'de de guclu C2 donusu +1.
# 1W'deki `pd_monthly` yuvasi yerine `reclaim` kaleminin icinde: -4 (< %25) / 0 / +1 (>= W1_STRONG_RECLAIM_PCT).
# Journal 1D (25.09+, levels_final, cezasiz, RR >= 2, TP once mi): >= %50 10 TP / 2 SL (%83), %25-50 17 / 25 (%40).
# Orneklem kucuk; aday beklenmeden kullanici karariyla skora girdi -- izleme "Skor kalemleri — 1D".
# 29.11 (kullanici karari, replay yok): 4H'te de +1 -- Journal 4H kripto 29.10+ RR >= 2, karar bandi (raw 5): >= %50 33 TP / 5 SL
# (%87) vs 17 / 27 (%39), iki yarida, her fitil kademesinde; esik 6'da +34 setup (29'u dolmadan TP, dolan 5: 1 TP / 4 SL).
STRONG_RECLAIM_TFS = frozenset({"1d", "4h"})
W1_C2_HOURS = 168.0
W1_SCORE_CAP = 8
_W1_TAUTOLOGICAL_PD = frozenset({"PDH", "PDL", "PWH", "PWL"})
# 1D (29.09): onceki gunun ucu C1'in kendisi (C2 bitisikse) ya da C1'le C2 arasindaki mum; ikisinde de C2 C1'in
# ucunu supururken PDH/PDL'ye tanim geregi dokunur -> skor almaz, key level listesine girmez.
_D1_TAUTOLOGICAL_PD = frozenset({"PDH", "PDL"})
# IFVG'nin mid'i C1 araliginda olmali mi (25.09 kapatildi, kullanici karari): purge
# fitilinin icindeki FVG'nin inversiyonu da gecerli IFVG. True eski davranis.
REQUIRE_IFVG_MID_IN_C1 = False
# IFVG'nin FVG'si C2 (purge) mumunun icinde olusmali mi (29.09, kullanici karari): 3'lu desenin
# SOL mumu C2 acilisindan once olamaz. C1'deki eski bosluklar süpürmeyle ilgisiz; asil IFVG
# purge'e inen bacagin biraktigi bosluktur (BNB 4H #135: C1'deki 761.61-762.60 secildi, C2'de
# dibe inerken olusan 759.75-760.15 atlandi). Kural INVERSIYONA degil OLUSUMA bakar. False =
# eski davranis (arama C1 acilisindan).
IFVG_FVG_FROM_C2 = True
# Waiting/pending iptal: purge tarafından CRT range'in bu kadarı (LTF close).
CRT_INVALIDATION_FRAC = 0.60
# Swing pivot hassasiyeti:
# 1 => birer mum sol/sag karsilastirma (daha hizli MSS yakalar)
# 2+ => daha katı pivot tanimi
SWING_PIVOT_BARS = 1
# 1D yapisal bias icin biraz daha katı pivot (5-mum: 2 sol + pivot + 2 sag)
DAILY_SWING_PIVOT_BARS = 2
# Yapisal bias kalici bir durumdur; kirilim bu kadar KAPALI gunden eskiyse
# "bayat" sayilir ve gunluk bias karari taze okumaya (ICT) birakilir.
# 7: olculen kirilim yasi ortancasi 5 gun (26 sembol, 09.09.2026).
STRUCTURE_STALE_DAYS = 7
# MSS kapanis margin: max(seviye*pct, ort.15M range*mult).
# XAU (~4090): %0.06 ≈ 2.45$, range%30 ≈ 2$ → tipik 2-3$ bandi.
CISD_STRONG_CLOSE_PCT = 0.0006
CISD_STRONG_CLOSE_RANGE_MULT = 0.30
CISD_MARGIN_LOOKBACK = 20
# Purge rejection wick: fitil / CRT range esigi (kalite skoru)
PURGE_WICK_SCORE_PCT = 0.10
# 4H yeni skor tablosu (29.10, kullanici karari -- IZLEME "4H yeni skor tablosu canlida -- tuttu mu?").
# Journal 4H kripto 1178 cozulmus setup, TP once mi SL once mi: esik 6'da sinyal %78 (RR >= 2 %67), eski tablo esik 7'de
# %69 (%57). Kalemler: C2 rengi dogru +2 / doji 0 · 1D bias +2 / -2 (NEUTRAL 0; reversal-at-PD yok -- key level'i ikinci
# kez sayiyordu, %57 vs htf 0 %55) · key level temasi +1 (`key_level_touch`) · purge fitili %10 +1 / %40 +2 · LTF IFVG +1
# · CISD mumu guclu +1 (scanner ekler, onay mumu gerekir) · zayif C2 -4. Kalkanlar: 1W uyumu (altcoinde ters), C2 kapali
# (4H'te herkese +1), PD major / PD aylik / FVG-OB (ayirmiyordu, OB ters) -- olcum olarak `v1_raw` / `w1_align` kalir.
# ⚠️ 4H'te `parts["c2_closed"]` PUAN DEGIL BAYRAKTIR (1 = C2 kapali), raw'a girmez -- kalem toplami raw'i 4H'te
# c2_closed HARIC verir (score_table `_score_health` bunu bilir).
# Tavan 9, esik 6 (`scanner.STRATEGY_CFG`), SMT ile 11. 1D / 1W eski tabloda.
# 11.11 (kullanici karari): 1D de yeni tabloda -- C2 kapali (+1) ve PD major / aylik / FVG-OB (3 x +1) kalkti, yerine key level
# temasi (+1; 1D FVG + PWH/PWL/PMH/PML + EQ/SSL) ve CISD mumu guclu (+1); esik 7 -> 6. 4H'ten farkli olarak 1D'de C2 doji +1,
# 1W uyumu +1 ve bias'in reversal-at-PD dali KALIR (Journal 1D'de dojinin yanlis renkten iyi, 1W uyumunun lehte olmasi).
# Karsi-olgu (Journal 1D 25.09+, RR >= 2, bias ters degil): sinyal 43 -> 59, TP once %69 -> %69 (IZLEME "1D yeni skor tablosu").
SCORE_V2_TFS = frozenset({"4h", "1d"})
# 29.11 (kullanici karari): yeni tabloda tavan 10, SMT DAHIL (4H SMT 0 + guclu C2 donusu +1 -> kalemler toplami 10; 1D kalemler
# 11, 10'da kesilir, SMT +2 tavani asamaz). Eski: SMT'siz 9 + SMT 2 = 11. 1W 8 + 2 = 10 aynen.
SCORE_CAP_V2 = 10
SCORE_CAP10_SINCE = datetime(2026, 11, 29, 11, 28)   # 29.11 restart'i 14:28 TSİ (UTC; Skor Tablosu HESAP penceresi buradan baslar)


def base_score_cap(tf: str | None) -> int:
    """SMT'siz kalem toplaminin tavani: yeni tablo (4H/1D) 10, 1W 8, digerleri 9."""
    t = (tf or "4h").lower()
    return SCORE_CAP_V2 if t in SCORE_V2_TFS else (W1_SCORE_CAP if t == W1_TIMEFRAME else 9)


SCORE_V2_SINCE = datetime(2026, 10, 29, 12, 0)   # 4H: restart sonrasi; oncesi eski tablo (rapor kumeleri buna gore keser)
SCORE_V2_SINCE_TF = {"4h": SCORE_V2_SINCE, "1d": datetime(2026, 11, 11, 20, 0)}   # 1D: 11.11 restart'i
PURGE_WICK_STRONG_PCT = 0.40     # fitil +2 esigi (Journal: < %10 %38 · %10-40 %53 · >= %40 %62)
# 29.10 (kullanici karari): fitil kademesi 1D'de de (yalniz bu kalem; 1D'nin geri kalani eski tabloda). Journal 1D 169 cozulmus:
# fitil >= %40 +29 WR puani (iki yarida +33 / +24, RR >= 2 +41); esik 7'de sinyal 17 %88 -> 25 %84, giren 8 (6 TP / 2 SL).
WICK_STRONG_TFS = frozenset({"4h", "1d"})
CISD_STRONG_DISP = 1.0           # CISD onay mumu govdesi / ort. LTF mum araligi (score_outcome.CISD_DISP_MIN ile ayni)
# C2'nin C1 araligina geri donusu: (C2 close) supurulen kenardan C1 range'inin
# yuzde kaci kadar iceri girdi. Supurup aralik dibinden kapatan bir C2, derin
# geri donen bir C2'den zayiftir; kod eskiden yalnizca "iceri kapandi mi"
# (yani %0 bile yeterli) bakiyordu. Esigin altinda skordan C2_RECLAIM_PENALTY
# dusulur -- HARD FILTRE DEGIL (ARB 09.09 %15 ile +3.16R yapti).
#
# 19.09: ceza 2 -> 4. 09.09'da "bu metrik kazananla kaybedeni ayirt etmiyor" diye not
# edilmisti; gercek setuplarla olculunce bu YANLISLANDI -- geri donus yuzdesi ile sonuc
# monoton iliskili cikti (olcum tablosu ve orneklem: IZLEME.md -> "C2 geri donus cezasi").
# Hard filtre yerine ceza buyutuldu -- SMT'li (+2) guclu setup hala absorbe edebilsin.
# Olcum ve karar kurali: IZLEME.md "5. C2 geri donus cezasi".
C2_RECLAIM_WEAK_PCT = 25.0
C2_RECLAIM_PENALTY = 4
# LTF IFVG asgari bosluk boyutu: gap >= bu oran * son 20 LTF mumunun ort. range'i.
# Amac: bir 5M mumunun kucuk bir kesridi kadar olan "bosluklari" (gurultu) eleyip
# yalnizca gercek displacement iceren FVG'leri kabul etmek. Ayarlanabilir.
MIN_IFVG_GAP_RANGE_FRAC = 0.15
# 10.12 (kullanici karari -- GBPCAD 1D #373: 1.9 pip'lik IFVG esigin 0.096 katiydi): skor KALEMI ("IFVG var mi", +1) icin
# strateji bazinda daha dusuk gurultu esigi. Giris secimi (scanner._zone_candidates) ve BPR 0.15'te kalir -- kucuk bolgenin
# kenarina emir konmaz. Journal 1D: esik 0.08 ayda ~10 setupa kalem ekliyor, ayni skor bandinda +36 puan TP once (n kucuk);
# IZLEME "1D: OB key level olsun mu, IFVG puan esigi dussun mu?".
IFVG_SCORE_GAP_FRAC = {"1d": 0.08}
_IFVG_RANGE_LOOKBACK = 20
# BPR (Balanced Price Range): invert olan ters yonlu FVG'ye ek olarak, inversiyonu yapan
# hamlenin biraktigi AYNI YONLU FVG de varsa ve ikisi KESISIYORSA ortak alan BPR'dir.
# Ikinci FVG'nin orta mumu inversiyon mumundan en fazla bu kadar sonra olabilir (LTF mumu).
_BPR_BARS_AFTER = 3
_PD_MAJOR_LABELS = frozenset({"PDH", "PDL", "PWH", "PWL"})
_PD_MONTHLY_LABELS = frozenset({"PMH", "PML"})
_PD_STRUCT_LABELS = frozenset({"FVG", "OB"})


@dataclass
class CRTSetup:
    """4H CRT pattern tespiti — henüz CISD konfirmasyonu yok."""
    symbol: str
    direction: str
    purge_type: str
    bias: str
    bias_score: int
    key_level_high: float
    key_level_low: float
    crt_bar_time: datetime
    purge_time: datetime
    invalidation_level: float     # CRT mumunun %60'i (purge tarafindan)
    purge_extreme: float          # purge noktasındaki en uç fiyat
    last_4h_high: float           # son 4H mumunun high'ı (SL icin)
    last_4h_low: float            # son 4H mumunun low'u (SL icin)
    market_type: str = "crypto"
    timeframe: str = "4h"
    smt_pair: Optional[str] = None  # SMT divergence bulunan korele parite (gosterim adi)
    pd_array: Optional[str] = None  # Purge (C2) mumunun dokundugu PD array etiketleri (or. 'PDH,FVG')
    c2_closed: bool = False  # Purge (C2) mumu KAPANMIS mi? (forming/kapanmamis ise False)
    color_opposite: bool = True  # CRT/purge farkli renk; hicbir kararda kullanilmiyor (baz skor yalniz C2 rengine bakar)
    target_consumed: bool = False  # C1 hedef tarafi sonradan supuruldu; sinyal yok, radar gosterir
    # Purge (SL) tarafi C2'den SONRA da alindi: fiyat purge_extreme'i gecti, yani bu setup'in
    # stopu fiilen yenmis. Hedef tarafinin aynasi (target_consumed) ve onun gibi aday secimini
    # etkiler (18.09): olu aday, canli aday varken slotu tutmaz. Tek adaysa yine donulur --
    # kapiyi scanner'in kendi past_sl kontrolu kapatir.
    stop_breached: bool = False
    c2_reclaim: Optional[float] = None  # C2 kapanisi C1 araliginin %kacina dondu
    # bias_score'un kalem kalem kirilimi (SCORE_PART_KEYS). Yalniz olcum icin: Setup
    # Journal'a yazilir, motor karari sadece bias_score'a bakar.
    score_parts: Optional[dict] = None
    # Kalemlerin arkasindaki surekli olcumler (SCORE_FEATURE_KEYS) -- yine yalniz olcum.
    score_features: Optional[dict] = None


@dataclass
class CISDConfirmation:
    """15M trade seviyeleri + (varsa) MSS kapanis onayi.

    cisd_time None ise seviyeler hesaplanmistir ama MSS kirilimi henuz yok.
    """
    entry_price: float
    stop_loss: float
    take_profit: float
    invalidation_level: float
    cisd_price: float  # MSS / market kirilim seviyesi
    cisd_time: Optional[datetime] = None  # MSS onay mumunun acilis zamani
    mss_ref_time: Optional[datetime] = None  # Kirilan swing mumunun acilis zamani
    entry_model: str = "cisd"  # cisd | mss | ifvg | bpr  (ifvg/bpr'yi scanner ezer)
    ifvg_low: Optional[float] = None
    ifvg_high: Optional[float] = None
    # BPR (iki FVG'nin kesisimi) varsa bolgesi; IFVG bolgesinin ICINDE kalir.
    bpr_low: Optional[float] = None
    bpr_high: Optional[float] = None
    # Kesisimi olusturan ayni yonlu FVG'nin KENDI sinirlari. YALNIZ OLCUM (22.09):
    # bacagin girise yakin kenari kesisiminkinin disinda kaldigi icin once dokunulur.
    bleg_low: Optional[float] = None
    bleg_high: Optional[float] = None
    # Iki adayin HAM seviyeleri. `_pick_wider_stop` yalnizca kazanani dondurdugu icin
    # kaybeden aday kayboluyordu; entry modeli karsilastirmasi (Setup Journal `entries`)
    # ayni setupta ikisini de izlemek zorunda. YALNIZ OLCUM -- motor karari bunlari kullanmaz.
    cisd_level: Optional[float] = None
    mss_level: Optional[float] = None
    # Giris bolgeden (ifvg/bpr) alindiysa bolgenin BILINDIGI son mumun acilisi (02.10): dolum ancak
    # bu mumdan SONRAKI mumda olabilir. Scanner yazar; cisd/mss girisinde None.
    zone_ready_time: Optional[datetime] = None

    @property
    def confirmed(self) -> bool:
        return self.cisd_time is not None


# NY 17:00 hizali seans kovalari (FX/metal/endeks/petrol) UTC'de onceki gunun
# 21:00/22:00'inda baslar. Gun/hafta/ay kovanin ISLEM GUNUNE gore belirlenmeli:
# 12 saat ileri kaydirmak bu kovalari islem gunlerine tasir, UTC gece yarisi
# mumlarini (kripto) ise ayni gunde birakir.
_SESSION_DAY_SHIFT = pd.Timedelta(hours=12)


def _trading_day_shift(index) -> pd.Timedelta:
    """Gunluk seri NY-hizali seans kovasi mi (UTC gece yarisi disinda baslayan bar)?"""
    idx = pd.DatetimeIndex(index)
    if len(idx) and bool(((idx.hour != 0) | (idx.minute != 0)).any()):
        return _SESSION_DAY_SHIFT
    return pd.Timedelta(0)


def _drop_forming_daily(df_daily: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Kapanmamis (olusan) gunluk mumu dus; bos/yetersiz ise oldugu gibi don.

    Karar zamanla verilir: son barin 24 saati `now` aninda bitmediyse olusan
    mumdur. Eskiden takvim tarihi karsilastiriliyordu; NY kovasi UTC'de onceki
    gun basladigi icin seans sembollerinde olusan mum gunun ~21 saati kapanmis
    sayiliyor, 1D bias yarim mumla hesaplaniyordu. UTC gece yarisi mumlarinda
    iki kural ayni sonucu verir.
    """
    if df_daily is None or df_daily.empty:
        return df_daily
    closed = df_daily.sort_index()
    now_utc = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize("UTC")
    last_ts = pd.Timestamp(closed.index[-1])
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    else:
        last_ts = last_ts.tz_convert("UTC")
    if last_ts + pd.Timedelta(days=1) > now_utc:
        closed = closed.iloc[:-1]
    return closed


def compute_ict_bias(df_daily: pd.DataFrame, *, drop_forming_day: bool = True) -> str:
    """Tek-bar ICT/purge karakteri (momentum/EMA YOK).

    Son KAPANAN bar vs bir onceki:
      1. close > prev high                         -> BULLISH (temiz break)
      2. close < prev low                          -> BEARISH
      3. high > prev high & close icerde           -> BEARISH (failed high)
      4. low  < prev low  & close icerde           -> BULLISH (failed low)
      5. Outside / inside bar                      -> NEUTRAL

    1D trade filtresinde ASIL bias DEGILDIR; skor onayinda ve 1W bilgi
    sutununda kullanilir. Yetersiz veride NEUTRAL.
    """
    if df_daily is None or df_daily.empty:
        return "NEUTRAL"
    closed = _drop_forming_daily(df_daily) if drop_forming_day else df_daily.sort_index()
    if len(closed) < 2:
        return "NEUTRAL"

    d1 = closed.iloc[-1]
    d2 = closed.iloc[-2]
    d1_close = float(d1["close"])
    d1_high = float(d1["high"])
    d1_low = float(d1["low"])
    d2_high = float(d2["high"])
    d2_low = float(d2["low"])

    if d1_close > d2_high:
        return "BULLISH"
    if d1_close < d2_low:
        return "BEARISH"

    swept_high = d1_high > d2_high
    swept_low = d1_low < d2_low
    if swept_high and not swept_low:
        return "BEARISH"
    if swept_low and not swept_high:
        return "BULLISH"
    if swept_high and swept_low:
        return "NEUTRAL"
    return "NEUTRAL"


def compute_daily_bias(df_daily: pd.DataFrame) -> str:
    """1D trade bias — Swing structure + ICT, yapisal bayatlik gozetilerek.

    - Yapisal kirilim TAZE ise (<= STRUCTURE_STALE_DAYS): structure VE ict ayni
      yon olmali, aksi halde NEUTRAL.
    - Yapisal kirilim BAYAT ise (veya hic yoksa): structure yon belirtmez,
      karar taze okumaya (ict) birakilir.

    Neden: yapisal bias kalici bir durumdur ve aylarca aralikta kalan bir
    enstrumanda haftalar oncesinin yonunu tasir. Eski hali (kosulsuz AND)
    boyle bir bayat yonun taze okumayi vetolamasina izin veriyordu — XAUUSD
    09.09.2026: structure 25.08'den beri BULLISH (14 gun), ict BEARISH
    (08.09 kapanisi 07.09 low'unun altinda) -> daily NEUTRAL kaliyordu.

    Olculen etki (26 sembol, 09.09.2026): yonlu bias 18/26 -> 20/26.
    Yalnizca bayatlik esigi koyup AND'i korumak (yani ict'ye dusmemek) 15/26'ya
    DUSURUYORDU; structure'i bayat ama ict ile hemfikir olan ETH/US100/USDCAD
    gibi dogru okumalari da oldurdugu icin tercih edilmedi.

    UI, Telegram, hard filter ve skor 1D kalemi bu degeri kullanir.
    """
    if df_daily is None or df_daily.empty:
        return "NEUTRAL"
    try:
        structure, age = htf_bias_with_age(df_daily)
    except Exception:
        structure, age = "NEUTRAL", None
    try:
        ict = compute_ict_bias(df_daily)
    except Exception:
        ict = "NEUTRAL"
    if structure == "NEUTRAL" or age is None or age > STRUCTURE_STALE_DAYS:
        return ict
    return structure if structure == ict else "NEUTRAL"


def compute_htf_bias(df_daily: pd.DataFrame, *, drop_forming_day: bool = True) -> str:
    """1D yapisal bias — son kapanisla kirilan swing high/low yonu.

    Yasi da gerekiyorsa `htf_bias_with_age` kullan.
    """
    return htf_bias_with_age(df_daily, drop_forming_day=drop_forming_day)[0]


def htf_bias_with_age(
    df_daily: pd.DataFrame, *, drop_forming_day: bool = True,
) -> tuple[str, Optional[int]]:
    """(yapisal bias, son kirilimdan bu yana gecen KAPALI gun sayisi).

    Momentum/EMA YOK. Forming gun dusulur (drop_forming_day=True).
      - close > son teyitli swing high -> BULLISH (son kirilim)
      - close < son teyitli swing low  -> BEARISH
      - kirilim yoksa onceki bias korunur (inside bar NEUTRAL'e dusmez)
      - hic kirilim yoksa / veri yetmezse -> (NEUTRAL, None)

    Bias KALICI bir durumdur: ters kirilim olana kadar eski yonu tasir. Yas bu
    yuzden onemli — aylarca aralikta kalan bir enstrumanda yon bayatlar.
    `compute_daily_bias` bayat yapiyi vetodan dusurmek icin bu yasi kullanir.
    """
    if df_daily is None or df_daily.empty:
        return "NEUTRAL", None
    closed = _drop_forming_daily(df_daily) if drop_forming_day else df_daily.sort_index()
    span = DAILY_SWING_PIVOT_BARS
    # pivot teyidi icin sagda `span` mum gerekir
    if closed is None or len(closed) < span * 2 + 3:
        return "NEUTRAL", None

    n = len(closed)
    highs: list[tuple[int, float]] = []
    lows: list[tuple[int, float]] = []
    for i in range(span, n - span):
        if _is_swing_high(closed, i, span):
            highs.append((i, float(closed.iloc[i]["high"])))
        if _is_swing_low(closed, i, span):
            lows.append((i, float(closed.iloc[i]["low"])))

    bias = "NEUTRAL"
    broke_at: Optional[int] = None
    for i in range(span * 2, n):
        close = float(closed.iloc[i]["close"])
        # Pivot j, j+span barindan itibaren teyitlidir
        conf_highs = [p for p in highs if p[0] + span <= i]
        conf_lows = [p for p in lows if p[0] + span <= i]

        broke_h = False
        broke_l = False
        sh_i = -1
        sl_i = -1
        if conf_highs:
            sh_i, sh = conf_highs[-1]
            broke_h = close > sh
        if conf_lows:
            sl_i, sl = conf_lows[-1]
            broke_l = close < sl

        if broke_h and broke_l:
            # Nadir: ayni barda iki seviye; daha yeni pivotun kirilimi kazanir
            bias = "BULLISH" if sh_i >= sl_i else "BEARISH"
            broke_at = i
        elif broke_h:
            bias = "BULLISH"
            broke_at = i
        elif broke_l:
            bias = "BEARISH"
            broke_at = i
        # else: bias degismez (inside / aralik ici kapanis)
    age = None if broke_at is None else (n - 1 - broke_at)
    return bias, age


def daily_to_weekly_ohlcv(df_1d: pd.DataFrame) -> pd.DataFrame:
    """1D OHLCV'yi ISO hafta (Pazartesi baslangic) bazinda haftalik mumlara cevir.

    Seans kovalari islem gunune kaydirilir (`_trading_day_shift`); aksi halde NY
    Pazartesi kovasi (Pazar 21:00 UTC) bir onceki haftaya dusuyordu.
    """
    if df_1d is None or df_1d.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    d = df_1d.sort_index().copy()
    if d.index.tz is None:
        d.index = d.index.tz_localize("UTC")
    else:
        d.index = d.index.tz_convert("UTC")
    d.index = d.index + _trading_day_shift(d.index)
    agg: dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }
    if "volume" in d.columns:
        agg["volume"] = "sum"
    weekly = d.resample("W-MON", label="left", closed="left").agg(agg).dropna(how="any")
    return weekly


def daily_to_weekly_bars(df_1d: pd.DataFrame) -> pd.DataFrame:
    """1W-4H stratejisinin HTF serisi: 1D -> haftalik mum, index = haftanin ILK 1D barinin zamani.

    `daily_to_weekly_ohlcv`'den farki yalniz index: o Pazartesi 00:00 UTC etiketi basar (bias
    ve PWH/PWL icin yeterli), burada ise haftanin GERCEK acilisi gerekir -- purge_time + C2
    suresi LTF'de C2 penceresini kesiyor ve seans sembollerinde hafta Pazar 21:00/22:00 UTC'de
    aciliyor; Pazartesi etiketi Pazar gecesinin 4H mumlarini C1 haftasina yazardi.
    Gruplama `daily_to_weekly_ohlcv` ile ayni (islem gunune kaydirilmis ISO hafta).
    """
    cols = ["open", "high", "low", "close", "volume"]
    if df_1d is None or df_1d.empty:
        return pd.DataFrame(columns=cols)
    d = df_1d.sort_index()
    idx = d.index
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    d = d.set_axis(idx)
    iso = (idx + _trading_day_shift(idx)).isocalendar()
    key = iso["year"].astype(int).values * 100 + iso["week"].astype(int).values
    agg: dict[str, str] = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in d.columns:
        agg["volume"] = "sum"
    g = d.assign(_wk=key, _t=idx).groupby("_wk", sort=True)
    out = g.agg({**agg, "_t": "first"})
    out = out.set_index("_t").sort_index()
    out.index.name = None
    return out


def daily_to_monthly_ohlcv(df_1d: pd.DataFrame) -> pd.DataFrame:
    """1D -> takvim ayi mumlari (seans kovalari islem gunune kaydirilir; index ay basi)."""
    if df_1d is None or df_1d.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    d = df_1d.sort_index().copy()
    d.index = d.index.tz_localize("UTC") if d.index.tz is None else d.index.tz_convert("UTC")
    d.index = d.index + _trading_day_shift(d.index)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    return d.resample("MS").agg(agg).dropna(how="any")


def compute_monthly_bias(df_1d: pd.DataFrame, now: pd.Timestamp | None = None) -> str:
    """Aylik bias -- 1W-4H skorunda 1D bias'in yerini alir (hizali +2 / karsi -2).

    `compute_weekly_bias`'in aylik karsiligi: olusan ay dusulur, son iki KAPALI aya
    `compute_ict_bias`. 1W'de hard filtre degil (kullanici karari 28.09).
    """
    monthly = daily_to_monthly_ohlcv(df_1d)
    if monthly.empty or len(monthly) < 2:
        return "NEUTRAL"
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    cur = now + _trading_day_shift(df_1d.index)
    cur_key = (int(cur.year), int(cur.month))
    closed = monthly[[(int(t.year), int(t.month)) != cur_key for t in monthly.index]]
    if len(closed) < 2:
        return "NEUTRAL"
    return compute_ict_bias(closed, drop_forming_day=False)


def compute_weekly_bias(df_1d: pd.DataFrame, now: pd.Timestamp | None = None) -> str:
    """Haftalik bias — ICT/purge; kalite skorunda uyumda +1 (hard filter degil).

    1D -> haftalik OHLCV; forming hafta dusulur; son iki kapali haftaya
    `compute_ict_bias` uygulanir. Momentum/EMA yok.
    """
    weekly = daily_to_weekly_ohlcv(df_1d)
    if weekly.empty or len(weekly) < 2:
        return "NEUTRAL"

    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    # Seans serisinde haftalar islem gunune kaydirildi; "su anki hafta" da oyle.
    cur_iso = (now + _trading_day_shift(df_1d.index)).isocalendar()
    cur_key = (int(cur_iso.year), int(cur_iso.week))

    def _week_key(ts) -> tuple[int, int]:
        iso = pd.Timestamp(ts).tz_convert("UTC").isocalendar()
        return (int(iso.year), int(iso.week))

    closed = weekly[[_week_key(ts) != cur_key for ts in weekly.index]]
    if len(closed) < 2:
        return "NEUTRAL"
    return compute_ict_bias(closed, drop_forming_day=False)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    return tr.rolling(window=period, min_periods=1).mean()


def _calc_bias(
    df: pd.DataFrame, idx: int, direction: str, htf_bias: str = "NEUTRAL"
) -> tuple[str, int]:
    """CRT sinyal kalite skoru hesapla (0-10).

    Kriterler:
    1. Baz puan (gecerli CRT pattern)       → 2 puan
    2. Reversal mum gucu (body/range)       → max 2 puan
    3. Wick rejection (fitil orani)         → max 1 puan
    4. Konfirmasyon mumu yonu               → max 1 puan
    5. HTF bias uyumu                       → max 2 puan
    6. Hacim (reversal mumunda yuksekse)    → max 2 puan
    """
    if idx + 2 >= len(df):
        return "NEUTRAL", 2

    crt_bar = df.iloc[idx]
    reversal_bar = df.iloc[idx + 1]
    confirm_bar = df.iloc[idx + 2]

    crt_range = crt_bar["high"] - crt_bar["low"]
    if crt_range <= 0:
        return "NEUTRAL", 2

    base_score = 2

    if direction == "SHORT":
        rev_body = reversal_bar["open"] - reversal_bar["close"]
    else:
        rev_body = reversal_bar["close"] - reversal_bar["open"]

    rev_ratio = max(rev_body, 0) / crt_range
    rev_score = 2 if rev_ratio > 0.4 else (1 if rev_ratio > 0.15 else 0)

    if direction == "SHORT":
        upper_wick = reversal_bar["high"] - max(reversal_bar["open"], reversal_bar["close"])
    else:
        upper_wick = min(reversal_bar["open"], reversal_bar["close"]) - reversal_bar["low"]
    wick_ratio = upper_wick / crt_range if crt_range > 0 else 0
    wick_score = 1 if wick_ratio > 0.15 else 0

    if direction == "SHORT":
        confirm_ok = confirm_bar["close"] < confirm_bar["open"]
    else:
        confirm_ok = confirm_bar["close"] > confirm_bar["open"]
    confirm_score = 1 if confirm_ok else 0

    htf_aligned = (
        (direction == "LONG" and htf_bias == "BULLISH")
        or (direction == "SHORT" and htf_bias == "BEARISH")
    )
    htf_contrary = (
        (direction == "LONG" and htf_bias == "BEARISH")
        or (direction == "SHORT" and htf_bias == "BULLISH")
    )
    htf_score = 2 if htf_aligned else (0 if htf_contrary else 1)

    lookback = min(idx, 5)
    recent = df.iloc[max(0, idx - lookback) : idx + 2]
    avg_vol = recent["volume"].mean() if len(recent) > 0 else 0
    rev_vol = reversal_bar["volume"]
    vol_ratio = rev_vol / avg_vol if avg_vol > 0 else 1.0
    vol_score = 2 if vol_ratio > 1.3 else (1 if vol_ratio > 0.9 else 0)

    raw = base_score + rev_score + wick_score + confirm_score + htf_score + vol_score
    score = max(0, min(10, raw))

    if score >= 7:
        bias = "BULLISH" if direction == "LONG" else "BEARISH"
    elif score <= 3:
        bias = "BEARISH" if direction == "LONG" else "BULLISH"
    else:
        bias = "NEUTRAL"

    return bias, score


# Kalite skorunun kalem kalem kirilimi (olcum icin; motor karari yalnizca "score"u kullanir).
# Setup Journal'a JSON olarak yazilir -> hangi +1/+2 gercekten kazandiriyor sorusu olculebilsin.
SCORE_PART_KEYS = (
    "base", "htf", "weekly", "c2_closed", "pd_major", "pd_monthly", "pd_struct",
    "wick", "ifvg", "reclaim", "smt",
    # 29.10: 4H yeni tablo (SCORE_V2_TFS) -- key level temasi + CISD mumu guclu; 1D / 1W'de daima 0
    "key_level", "cisd",
    # 14.12: 1D 1H RSI uyumsuzlugu (son swing <-> C2 ucu) +1 -- scanner._apply_rsi_item doldurur (RSI_ITEM_TFS)
    "rsi",
    "raw", "score",
)


# Kalemlerin arkasindaki SUREKLI olcumler + uygunluk bayraklari. Puan degil: skor tablosunun
# ESIKLERINI (wick %, IFVG bosluk, doji orani, ATR bandi, dar stop) sonradan birikmis veriyle
# sorgulamak icin saklanir. "0 puan" ile "bakilamadi" ayrimi da burada (*_checked / *_possible).
SCORE_FEATURE_KEYS = (
    "wick_frac", "c2_body_frac", "reclaim_pct", "ifvg_gap_frac", "c2_range_frac",
    "range_atr", "stop_range_mult", "stop_pct", "sweep_pct", "sweep_frac",
    "ifvg_checked", "bias_checked", "smt_possible",
    # 29.09: key level sayisi (EQ/SSL dahil) + purge otesindeki en yakin alinmamis likidite
    "key_level_n", "liq_beyond_atr", "liq_beyond_frac", "liq_beyond_kind",
    # 28.10: o likiditenin fiyati -- scanner'in "yakin asil likidite alinmadan girme" kapisi (LIQ_SWEEP_*) kullanir
    "liq_beyond_level",
    # 13.11: kapinin LTF asil likidite seviyesinin C2 ucuna uzakligi (x HTF ATR; scanner._liq_sweep_state yazar)
    "ltf_liq_atr",
    # 29.09: C1 sekli -- C2 ile ayni renk (1/0), govde orani, TP tarafindaki fitil / C1 range
    "c1_same_color", "c1_body_frac", "c1_tp_wick_frac",
    # 03.10: SMT'nin C1 ucuna bagli tanimlari (yalniz olcum, `smt_level_features`) + cift turu
    "smt_htf", "smt_lvl", "smt_main_sweep", "smt_corr_sweep", "smt_kind",
    # 21.10: CISD onay mumunun gucu (govde / ort. LTF mum; scanner._cisd_features) -- "Skor tablosu yeni adaylar"
    "cisd_disp",
    # 10.12: 1D OB key level temasi (key_level_touch ob=) + IFVG puan kaleminin bolgesi (1D esigi 0.08)
    "kl_ob", "ifvg_s_low", "ifvg_s_high",
    # 29.10 4H yeni tablo: key level temasinin turleri (4H FVG / 1D FVG / PD seviyesi / likidite) + eski tablonun ham
    # toplami (SMT ve CISD haric) ve 1W uyumu -- eski tabloyla ayni setuplarda kiyas icin (yalniz olcum)
    "kl_fvg4", "kl_fvg1d", "kl_pd", "kl_liq", "v1_raw", "w1_align",
    # 09.12: C1-C2 arasindaki olu seans (hafta sonu) BingX barlari C1 ucunu gecti mi (scanner._weekend_beyond_features)
    "wkend_n", "wkend_beyond_frac", "wkend_close_beyond",
    # 14.12: 1H RSI uyumsuzlugu (scanner._rsi_div_features) -- C1 ucu / son swing ile C2 ucu
    "rsi_c1", "rsi_c2", "rsi_div", "rsi_sw", "rsi_div_sw",
)


def _empty_score_parts() -> dict:
    """Skor hesaplanamadigi erken donuslerde (gecersiz C1/C2) notr kirilim."""
    parts = {k: 0 for k in SCORE_PART_KEYS}
    parts["raw"] = parts["score"] = 1
    return parts


def _pd_array_score(pd_labels: Optional[list[str]]) -> int:
    """Kademeli PD skoru (ham; SMT'siz tavan 9'da kesilir).

    - Major HTF (PDH/PDL/PWH/PWL): +1
    - Aylik (PMH/PML): +1 (major ile stack)
    - Yapisal (FVG veya OB): +1 (ikisi birden yine +1)
    - EQH/EQL: 0 (yalnizca gosterim)
    """
    if not pd_labels:
        return 0
    labels = {str(x).upper() for x in pd_labels}
    score = 0
    if labels & _PD_MAJOR_LABELS:
        score += 1
    if labels & _PD_MONTHLY_LABELS:
        score += 1
    if labels & _PD_STRUCT_LABELS:
        score += 1
    return score


def c2_reclaim_pct(
    crt_row: pd.Series, purge_row: pd.Series, direction: str,
) -> Optional[float]:
    """C2 kapanisi, C1 araliginin supurulen kenardan yuzde kacina dondu.

    LONG (LOW purge): (C2.close - C1.low) / C1.range
    SHORT (HIGH purge): (C1.high - C2.close) / C1.range
    %100'u asabilir (C2 C1'in tamamen karsi tarafina kapatmissa).
    """
    hi = float(crt_row["high"])
    lo = float(crt_row["low"])
    rng = hi - lo
    if rng <= 0:
        return None
    close = float(purge_row["close"])
    inside = (close - lo) if direction == "LONG" else (hi - close)
    return inside / rng * 100.0


def _purge_wick_ratio(
    crt_range: float,
    purge_row: pd.Series,
    direction: str,
) -> float:
    """Purge rejection fitilinin CRT range'ine orani (skor bundan turetilir; olcum icin ayri)."""
    if crt_range <= 0:
        return 0.0
    o = float(purge_row["open"])
    c = float(purge_row["close"])
    h = float(purge_row["high"])
    l = float(purge_row["low"])
    if direction == "SHORT":
        wick = h - max(o, c)
    else:
        wick = min(o, c) - l
    return max(0.0, wick / crt_range)


def _purge_wick_score(
    crt_range: float,
    purge_row: pd.Series,
    direction: str,
) -> int:
    """Purge rejection wick: fitil / CRT range >= PURGE_WICK_SCORE_PCT -> +1."""
    return 1 if _purge_wick_ratio(crt_range, purge_row, direction) >= PURGE_WICK_SCORE_PCT else 0


def _calc_live_setup_bias(
    df_4h: pd.DataFrame,
    crt_idx: int,
    direction: str,
    htf_bias: str = "NEUTRAL",
    pd_labels: Optional[list[str]] = None,
    purge_idx: Optional[int] = None,
    df_1d: Optional[pd.DataFrame] = None,
    *,
    pd_hit: bool = False,  # legacy; pd_labels yoksa bool(pd_hit) -> tek yapisal puan yok
    df_ltf: Optional[pd.DataFrame] = None,
    timeframe: str = "4h",
    with_parts: bool = False,
) -> tuple[str, int] | tuple[str, int, dict, dict]:
    """Canli CRT setup icin zengin kalite skoru.

    Kriterler:
      - Baz: dogru C2 rengi +2 / doji veya ayni renk +1
      - 1D hiza VEYA reversal-at-PD             : +2
      - Weekly bias uyumu                       : +1
      - C2 gecerli (1D'de forming C2 de +1)     : +1
      - PDH/PDL/PWH/PWL                         : +1
      - PMH/PML (major ile stack)               : +1
      - HTF FVG veya OB                         : +1
      - Purge rejection wick                    : +1
      - LTF IFVG (CRT ici invert, acik bolge)   : +1

    Ham toplam 13'e cikabilir; SMT'siz tavan 9. SMT +2 ile max 11 (premium).

    1W (`W1_TIMEFRAME`): 1D hiza yerine AYLIK bias (+2/-2), `weekly` = 1D bias uyumu (+1),
    `pd_monthly` = guclu C2 donusu (+1, 24.10), PD'de yalniz PMH/PML (`pd_major`) + haftalik
    FVG/OB; tavan 8, SMT ile 10.

    `with_parts=True` ise kalem kalem kirilim (SCORE_PART_KEYS) VE kalemlerin arkasindaki
    SUREKLI olcumler (SCORE_FEATURE_KEYS: wick orani, C2 gövde orani, geri donus %, IFVG bosluk
    orani + uygunluk bayraklari) doner. Sureklileri saklamanin sebebi: bir kalemin esigini
    (ör. PURGE_WICK_SCORE_PCT) yeni veri beklemeden, birikmis olcumle sorgulayabilmek.
    Amac olcum: hangi +1/+2 gercekten kazandiriyor? Toplam skor Journal'da vardi ama
    kirilim hicbir yere yazilmiyordu, bu yuzden kalem bazli hicbir sey olculemiyordu.
    Kirilim MOTOR KARARINI DEGISTIRMEZ -- yalnizca ayni hesabin raporudur.
    """
    if purge_idx is None:
        purge_idx = crt_idx + 1
    if purge_idx >= len(df_4h):
        return ("NEUTRAL", 1, _empty_score_parts(), {}) if with_parts else ("NEUTRAL", 1)
    crt = df_4h.iloc[crt_idx]
    rev = df_4h.iloc[purge_idx]
    crt_range = float(crt["high"] - crt["low"])
    if crt_range <= 0:
        return ("NEUTRAL", 1, _empty_score_parts(), {}) if with_parts else ("NEUTRAL", 1)

    c2_state = _candle_state(rev)
    correct_c2 = (
        (direction == "SHORT" and c2_state == "bearish")
        or (direction == "LONG" and c2_state == "bullish")
    )
    doji_c2 = c2_state == "doji"
    # Dogru renk +2, doji +1, yanlis renk 0 (25.09: 1D'de yanlis renk artik setup
    # olabiliyor; 4H/1H'te yalniz Journal'in elenen aday skorunu etkiler).
    base_score = 2 if correct_c2 else (1 if doji_c2 else 0)

    tf = (timeframe or "4h").lower()
    is_w1 = tf == W1_TIMEFRAME
    labels = list(pd_labels) if pd_labels is not None else ([] if not pd_hit else ["FVG"])
    label_set = {str(x).upper() for x in labels}
    if is_w1:
        # 1W: onceki gun/hafta seviyeleri tanim geregi supurulur -> sayilmaz; "major" = ay.
        label_set -= _W1_TAUTOLOGICAL_PD
        pd_major_score = 1 if label_set & _PD_MONTHLY_LABELS else 0
        pd_monthly_score = 0
        major_set = _PD_MONTHLY_LABELS
    else:
        pd_major_score = 1 if label_set & _PD_MAJOR_LABELS else 0
        pd_monthly_score = 1 if label_set & _PD_MONTHLY_LABELS else 0
        major_set = _PD_MAJOR_LABELS | _PD_MONTHLY_LABELS
    pd_struct_score = 1 if label_set & _PD_STRUCT_LABELS else 0
    pd_score = pd_major_score + pd_monthly_score + pd_struct_score

    try:
        # 1W'de "htf" kalemi aylik bias'tir (1D bias yok, kullanici karari 28.09).
        if df_1d is not None and not df_1d.empty:
            daily_bias = compute_monthly_bias(df_1d) if is_w1 else compute_daily_bias(df_1d)
        else:
            daily_bias = "NEUTRAL" if is_w1 else (htf_bias or "NEUTRAL")
    except Exception:
        daily_bias = "NEUTRAL" if is_w1 else (htf_bias or "NEUTRAL")
    htf_aligned = (
        (direction == "LONG" and daily_bias == "BULLISH")
        or (direction == "SHORT" and daily_bias == "BEARISH")
    )
    htf_contrary = (
        (direction == "LONG" and daily_bias == "BEARISH")
        or (direction == "SHORT" and daily_bias == "BULLISH")
    )
    has_major_pd = bool(label_set & major_set)
    reversal_at_pd = (
        (not htf_aligned)
        and (not htf_contrary)
        and has_major_pd
        and (correct_c2 or doji_c2)
    )
    v2 = tf in SCORE_V2_TFS
    if htf_aligned or (reversal_at_pd and not (v2 and tf == "4h")):   # 29.10: 4H'te reversal-at-PD yok; 1D'de kalir
        htf_score = 2
    elif htf_contrary:
        htf_score = -2
    else:
        htf_score = 0

    try:
        weekly_bias = (
            compute_weekly_bias(df_1d)
            if df_1d is not None and not df_1d.empty and not is_w1
            else "NEUTRAL"
        )
    except Exception:
        weekly_bias = "NEUTRAL"
    weekly_aligned = (
        (direction == "LONG" and weekly_bias == "BULLISH")
        or (direction == "SHORT" and weekly_bias == "BEARISH")
    )
    weekly_score = 1 if weekly_aligned else 0
    if is_w1:
        # 1W (24.10, kullanici karari): `weekly` yuvasi 1D BIAS UYUMU (+1) -- HTF haftalik oldugu icin
        # 1W uyumu hep 0'di. Journal (zamaninda gorulen 105 setup, TP once mi SL once mi): hizali %53,
        # degil %14; cezasizlarda %75 / %44. Hard filtre degil, ters bias ceza almaz.
        try:
            d1_bias = compute_daily_bias(df_1d) if df_1d is not None and not df_1d.empty else "NEUTRAL"
        except Exception:
            d1_bias = "NEUTRAL"
        weekly_score = 1 if (
            (direction == "LONG" and d1_bias == "BULLISH")
            or (direction == "SHORT" and d1_bias == "BEARISH")
        ) else 0

    # Yalniz kapali C2 +1 (tum TF). 25.09'a kadar 1D'de forming C2 de +1 aliyordu;
    # 1D C2 kapanisini beklemeyi biraktigi icin bedel skorda odenir (1H gibi).
    c2_closed_score = 1 if purge_idx < (len(df_4h) - 1) else 0

    wick_score = _purge_wick_score(crt_range, rev, direction)

    # Zayif geri donus cezasi: C2 supurup C1 araliginin dibinden kapattiysa
    # ters donus zayif sayilir. Ceza, tavan uygulanmadan ONCE raw'dan duser.
    reclaim = c2_reclaim_pct(crt, rev, direction)
    reclaim_score = (
        -C2_RECLAIM_PENALTY
        if reclaim is not None and reclaim < C2_RECLAIM_WEAK_PCT
        else 0
    )
    if is_w1:
        # 1W (24.10, kullanici karari): `pd_monthly` yuvasi GUCLU C2 DONUSU (+1) -- aylik seviye zaten
        # pd_major'da sayildigi icin hep 0'di. Zayif donus cezasinin aynasi: C2, C1 araliginin en az
        # W1_STRONG_RECLAIM_PCT'sine geri kapandi. Journal: %60 / %13; cezasizlarda %60 / %44.
        pd_monthly_score = 1 if (reclaim is not None and reclaim >= W1_STRONG_RECLAIM_PCT) else 0
        pd_score = pd_major_score + pd_monthly_score + pd_struct_score
    elif tf in STRONG_RECLAIM_TFS and reclaim is not None and reclaim >= W1_STRONG_RECLAIM_PCT:
        reclaim_score = 1   # 11.11: 1D guclu C2 donusu (ceza ile ayni kalem, ayni anda olamaz)

    ifvg_score = 0
    ifvg_zone = None
    ifvg_checked = df_ltf is not None and not df_ltf.empty
    if ifvg_checked:
        purge_ts = df_4h.index[purge_idx]
        c2_h = (
            W1_C2_HOURS if is_w1
            else 24.0 if tf == "1d" else (1.0 if tf == "1h" else 4.0)
        )
        ifvg_zone = detect_ltf_ifvg(
            df_ltf, direction, purge_ts,
            crt_low=float(crt["low"]),
            crt_high=float(crt["high"]),
            crt_bar_time=df_4h.index[crt_idx],
            c2_hours=c2_h,
            sweep_extreme=float(rev["low"]) if direction == "LONG" else float(rev["high"]),
            min_gap_frac=IFVG_SCORE_GAP_FRAC.get(tf),   # 10.12: 1D kalemi 0.08 (giris secimi 0.15)
        )
        if ifvg_zone is not None:
            ifvg_score = 1

    raw = (
        base_score + htf_score + weekly_score
        + c2_closed_score + pd_score + wick_score + ifvg_score
        + reclaim_score
    )
    key_level_score = 0
    v2_feats: dict = {}
    if (not v2 and tf in WICK_STRONG_TFS and wick_score
            and _purge_wick_ratio(crt_range, rev, direction) >= PURGE_WICK_STRONG_PCT):
        wick_score = 2      # 29.10: 1D fitil kademesi (4H'te asagidaki v2 dali yapar)
        raw += 1
    if v2:
        # 29.10 4H / 11.11 1D yeni tablo (SCORE_V2_TFS). Eski ham toplam olcum olarak kalir (reversal-at-PD dahil eski
        # kural; 1D'de eski fitil kademesi de).
        strong_wick = bool(wick_score) and _purge_wick_ratio(crt_range, rev, direction) >= PURGE_WICK_STRONG_PCT
        old_htf = 2 if (htf_aligned or reversal_at_pd) else htf_score
        # 29.11: 4H guclu C2 donusu +1 eski tabloda yoktu -> v1_raw'dan dusulur
        v1_raw = (raw - htf_score + old_htf + (1 if (tf == "1d" and strong_wick) else 0)
                  - (1 if (tf == "4h" and reclaim_score == 1) else 0))
        v2_feats = {"v1_raw": v1_raw, "w1_align": weekly_score}
        if tf == "1d":
            # 1D: HTF'in kendisi 1D -- FVG bolgeleri 1D mumlardan (bar 1 gun), sonuc "1D FVG" etiketine yazilir
            kl = key_level_touch(df_4h, crt_idx, purge_idx, direction, None, label_set, bar=pd.Timedelta(days=1),
                                 ob=tf in KL_OB_TFS)
            kl["fvg1d"], kl["fvg4"] = kl.get("fvg4", 0), 0
        else:
            kl = key_level_touch(df_4h, crt_idx, purge_idx, direction, df_1d, label_set)
        v2_feats.update({f"kl_{k}": v for k, v in kl.items() if k != "hit"})
        key_level_score = kl["hit"]
        if tf == "4h":
            base_score = 2 if correct_c2 else 0   # 4H: doji 0; 1D'de doji +1 kalir
            weekly_score = 0                      # 4H: 1W uyumu yok; 1D'de +1 kalir
        # c2_closed kirilimda BAYRAK olarak kalir (1 = C2 kapali) ama raw'a girmez: Journal'in donmus-C2 suzgecleri
        # (parts_at_levels.c2_closed -- levels_final, C2 kapanisinda yeniden dondurma, raporlar) onu okuyor.
        pd_major_score = pd_monthly_score = pd_struct_score = 0
        if strong_wick:
            wick_score = 2
        raw = (base_score + htf_score + weekly_score + key_level_score + wick_score + ifvg_score
               + reclaim_score)
    # SMT'siz tavan 9 (1W: 8; 29.11'den beri 4H/1D 10, SMT dahil -- base_score_cap); +SMT 2 ile max 11 / 10 (premium).
    score = max(0, min(base_score_cap(tf), raw))

    if score >= (6 if (is_w1 or v2) else 7):
        bias = "BULLISH" if direction == "LONG" else "BEARISH"
    elif score <= 3:
        bias = "BEARISH" if direction == "LONG" else "BULLISH"
    else:
        bias = "NEUTRAL"
    if not with_parts:
        return bias, score
    parts = {
        "base": base_score,
        "htf": htf_score,
        "weekly": weekly_score,
        "c2_closed": c2_closed_score,
        "pd_major": pd_major_score,
        "pd_monthly": pd_monthly_score,
        "pd_struct": pd_struct_score,
        "wick": wick_score,
        "ifvg": ifvg_score,
        "reclaim": reclaim_score,
        "smt": 0,          # scanner._apply_smt_bonus doldurur
        "key_level": key_level_score,
        "cisd": 0,         # 4H: scanner._apply_cisd_item doldurur (CISD onay mumu gerekir)
        "rsi": 0,          # 14.12 1D: scanner._apply_rsi_item doldurur (1H RSI uyumsuzlugu)
        "raw": raw,        # tavan uygulanmadan onceki toplam
        "score": score,    # tavanli (motorun kullandigi)
    }
    rev_range = float(rev["high"] - rev["low"])
    sweep = (
        float(rev["high"]) - float(crt["high"]) if direction == "SHORT"
        else float(crt["low"]) - float(rev["low"])
    )
    features = {
        # Kalemlerin arkasindaki ham olcumler: esikleri sonradan veriyle sorgulamak icin.
        "wick_frac": round(_purge_wick_ratio(crt_range, rev, direction), 4),
        "c2_body_frac": round(abs(float(rev["close"]) - float(rev["open"])) / rev_range, 4)
        if rev_range > 0 else None,
        "reclaim_pct": round(reclaim, 2) if reclaim is not None else None,
        "ifvg_gap_frac": ifvg_zone.gap_frac if ifvg_zone is not None else None,
        # 10.12: puani veren bolge (1D'de giris esiginin altinda olabilir) -- Signals/Open Signals IFVG rozeti
        "ifvg_s_low": ifvg_zone.low if ifvg_zone is not None else None,
        "ifvg_s_high": ifvg_zone.high if ifvg_zone is not None else None,
        "c2_range_frac": round(rev_range / crt_range, 4),
        # C2'nin C1 ucunu ne kadar astigi: fiyatin %'si ve C1 araliginin kesri. Purge esigi
        # 28.09'da kalkti (0.05%); esik altindaki setuplari ayirmak icin (sweep_pct < 0.05).
        "sweep_pct": round(sweep / float(crt["high"] if direction == "SHORT" else crt["low"]) * 100, 4),
        "sweep_frac": round(sweep / crt_range, 4),
        # "0 puan" ile "bakilamadi"yi ayirmak icin uygunluk bayraklari (bkz. score_parts).
        "ifvg_checked": int(ifvg_checked),
        "bias_checked": int(df_1d is not None and not df_1d.empty),
        # 17.12: bias NEUTRAL olsaydi reversal-at-PD +2 alir miydi (major PD + dogru renk / doji) -- dinamik bias olcumu
        "rev_pd_ok": int(bool(has_major_pd and (correct_c2 or doji_c2))),
        **v2_feats,
    }
    return bias, score, parts, features


def _candle_state(row: pd.Series) -> str:
    """Mum durumunu siniflandir: bullish / bearish / doji."""
    o = float(row["open"])
    c = float(row["close"])
    h = float(row["high"])
    l = float(row["low"])
    rng = h - l
    if rng <= 0:
        return "doji"

    body = abs(c - o)
    body_to_range = body / rng
    if body_to_range <= DOJI_BODY_RATIO_MAX:
        return "doji"
    if c > o:
        return "bullish"
    if c < o:
        return "bearish"
    return "doji"


def _is_bear_body(row: pd.Series) -> bool:
    return _candle_state(row) == "bearish"


def _closes_up(row: pd.Series) -> bool:
    """CISD blogu icin: mum yukari kapatti mi (govde boyutundan bagimsiz)."""
    return float(row["close"]) > float(row["open"])


def _closes_down(row: pd.Series) -> bool:
    """CISD blogu icin: mum asagi kapatti mi (govde boyutundan bagimsiz)."""
    return float(row["close"]) < float(row["open"])


def _is_bull_body(row: pd.Series) -> bool:
    return _candle_state(row) == "bullish"


SMT_LOOKBACK_15M = 40  # purge_time yoksa fallback: son ~10 saatlik 15m penceresi
SMT_PIVOT_K = 1        # swing pivot icin sag/sol mum sayisi (1 => klasik 3-mum pivot)


def _swing_indices(vals, k: int, kind: str) -> list[int]:
    """Yerel tepe ('high') / dip ('low') pivot indekslerini (zaman sirali) dondur.

    Pivot: bir mumun high'i (veya low'u) her iki yandaki k mumdan KESIN daha uc.
    """
    idxs: list[int] = []
    n = len(vals)
    for i in range(k, n - k):
        left = vals[i - k:i]
        right = vals[i + 1:i + k + 1]
        if kind == "high":
            if vals[i] > left.max() and vals[i] > right.max():
                idxs.append(i)
        else:
            if vals[i] < left.min() and vals[i] < right.min():
                idxs.append(i)
    return idxs


def _pivot_divergence(a: pd.DataFrame, b: pd.DataFrame, kind: str) -> bool:
    """a'nin SON swing pivotu, onceki EN UC pivotuna gore a ile b ZIT gidiyorsa divergence.

    a ve b ayni indekse sahip olmali (ayni zaman izgarasi). Pivotlar a uzerinde
    bulunur; b ayni iki zaman noktasinda karsilastirilir.

    Referans (i1) olarak "onceki pivot" DEGIL, onceki pivotlar icindeki EN UC olan
    secilir: tepe icin en YUKSEK onceki tepe, dip icin en DUSUK onceki dip. Boylece
    supurulmeye calisilan ASIL likidite seviyesi baz alinir; minor ara pivotlar
    (dususte olusan kucuk lower-high'lar gibi) SMT'yi maskelemez.
    """
    col = "high" if kind == "high" else "low"
    piv = _swing_indices(a[col].values, SMT_PIVOT_K, kind)
    if len(piv) < 2:
        return False
    i2 = piv[-1]              # en son swing (yeni tepe/dip)
    earlier = piv[:-1]
    if kind == "high":
        i1 = max(earlier, key=lambda k: a["high"].iloc[k])  # onceki EN YUKSEK tepe
        a_dir = a["high"].iloc[i2] > a["high"].iloc[i1]  # a higher high?
        b_dir = b["high"].iloc[i2] > b["high"].iloc[i1]  # b higher high?
    else:
        i1 = min(earlier, key=lambda k: a["low"].iloc[k])   # onceki EN DUSUK dip
        a_dir = a["low"].iloc[i2] < a["low"].iloc[i1]    # a lower low?
        b_dir = b["low"].iloc[i2] < b["low"].iloc[i1]    # b lower low?
    return bool(a_dir != b_dir)


def check_smt_divergence(
    df_main: Optional[pd.DataFrame],
    df_corr: Optional[pd.DataFrame],
    direction: str,
    purge_time: Optional[datetime] = None,
    window_hours: float = 4.0,
) -> bool:
    """Korele parite ile 15M SMT (Smart Money Technique) divergence tespiti.

    Pozitif korele iki enstruman normalde birlikte tepe/dip yapar. Iki sembolun
    SON IKI swing (pivot) noktasi arasinda biri yon degistirirken digeri
    degistirmiyorsa divergence vardir (kurumsal manipulasyon izi):

      - SHORT (HIGH purge): biri son iki tepesinde HIGHER HIGH yaparken digeri
        LOWER HIGH yapiyorsa -> bearish SMT.
      - LONG (LOW purge):   biri son iki dibinde LOWER LOW yaparken digeri
        HIGHER LOW yapiyorsa -> bullish SMT.

    SIMETRIK: divergence her iki grafikte de gorunur bir olaydir. Pivotlar HEM
    ana sembol HEM korele parite uzerinde ayri ayri bulunur; herhangi birinin son
    iki pivotunda ayrisma varsa SMT kabul edilir. Boylece hangi sembol 'ana'
    olursa olsun sonuc ayni cikar (biri 10:00'da tepe pivotu yaparken digeri o an
    dususte olabilir; bu durumda tepe yapan sembolun pivotlari divergence'i yakalar).

    Karsilastirma "yari-yari max/min" yerine ESLESEN swing noktalarinda yapilir
    (yoksa ikinci swing'in daha dusuk/yuksek oldugu goz ardi edilirdi).

    Pencere purge 4H mumuna cipalanir: [purge_time-4h, purge_time+4h]. Alt sinir
    purge oncesi CRT 4H mumunu da kapsar ki supurulen referans tepe/dip pencereye
    girsin; ust sinir purge 4H mumunun sonuna kadar uzanir (divergence tipik olarak
    purge/manipulasyon mumu icinde olusur).
    """
    if df_main is None or df_corr is None or df_main.empty or df_corr.empty:
        return False

    m = df_main.sort_index()
    c = df_corr.sort_index()
    common = m.index.intersection(c.index)
    if len(common) < 5:
        return False
    m = m.loc[common]
    c = c.loc[common]

    if purge_time is not None:
        pt = pd.Timestamp(purge_time)
        pt = pt.tz_localize("UTC") if pt.tzinfo is None else pt.tz_convert("UTC")
        lo = pt - pd.Timedelta(hours=window_hours)
        hi = pt + pd.Timedelta(hours=window_hours)
        mask = (m.index >= lo) & (m.index <= hi)
        m = m[mask]
        c = c[mask]
    else:
        m = m.tail(SMT_LOOKBACK_15M)
        c = c.tail(SMT_LOOKBACK_15M)

    if len(m) < 5:
        return False

    kind = "high" if direction == "SHORT" else "low"
    # Simetri: pivotlari hem ana sembolde hem korele paritede ara; herhangi
    # birinin son iki pivotunda ayrisma varsa SMT var kabul et.
    return _pivot_divergence(m, c, kind) or _pivot_divergence(c, m, kind)


def smt_level_features(
    df_main: Optional[pd.DataFrame],
    df_corr: Optional[pd.DataFrame],
    direction: str,
    c1_time: Optional[datetime],
    purge_time: Optional[datetime],
    bar_hours: float,
) -> dict:
    """SMT'nin C1 ucuna bagli iki tanimi -- YALNIZ OLCUM, skoru degistirmez (03.10, kullanici: "SMT onemli konfirme,
    cikarmak yerine duzeltelim").

    Bugunku SMT (`check_smt_divergence`) C2 cevresindeki herhangi iki LTF mini-swing'i karsilastiriyor; ICT/CRT
    kaynaklarinda SMT LTF'de okunur ama HTF'deki KILIT seviyede: bir varlik seviyeyi supururken korele olan supuremez.
    CRT'de o seviye C1'in ucu (LONG'da dip, SHORT'ta tepe). Iki tanim, ikisi de LTF mumlarindan (HTF serisi gerekmez,
    seans hizasi LTF'te zaten var):
      smt_htf : ana sembol C1 ucunu C1 sonrasindan C2 sonuna kadar supurdu, korele sembol KENDI C1 ucunu hic supurmedi.
      smt_lvl : ana sembolun supurme ucunun yapildigi LTF mumuna kadar korele sembol kendi C1 ucunu supurmedi
                (korele sonradan supurse de "supurme aninda tuttu"). smt_htf => smt_lvl.
    Surekli: smt_main_sweep / smt_corr_sweep = C1 ucunun otesine gidis / o sembolun C1 araligi (<= 0: supurmedi).
    Bar suresi `bar_hours` (4H 4, 1D 24, 1W 168). Pencere eksikse bos dict.
    """
    out: dict = {}
    if df_main is None or df_corr is None or df_main.empty or df_corr.empty or c1_time is None or purge_time is None:
        return out

    def _utc(t):
        t = pd.Timestamp(t)
        return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")

    def _norm(df):
        df = df.sort_index()
        idx = df.index
        if getattr(idx, "tz", None) is None:
            df = df.copy()
            df.index = idx.tz_localize("UTC")
        return df

    m, c = _norm(df_main), _norm(df_corr)
    bar = pd.Timedelta(hours=bar_hours)
    c1, pt = _utc(c1_time), _utc(purge_time)
    c1_end, c2_end = c1 + bar, pt + bar
    low = direction == "LONG"
    col = "low" if low else "high"

    def _c1(df):
        w = df[(df.index >= c1) & (df.index < c1_end)]
        if w.empty:
            return None
        rng = float(w["high"].max()) - float(w["low"].min())
        ext = float(w["low"].min()) if low else float(w["high"].max())
        return ext, rng

    def _depth(ext, rng, v):
        if rng <= 0:
            return None
        return (ext - v) / rng if low else (v - ext) / rng

    mc1, cc1 = _c1(m), _c1(c)
    mpost = m[(m.index >= c1_end) & (m.index < c2_end)]
    cpost = c[(c.index >= c1_end) & (c.index < c2_end)]
    if mc1 is None or cc1 is None or mpost.empty or cpost.empty:
        return out
    m_ext_t = mpost[col].idxmin() if low else mpost[col].idxmax()
    m_val = float(mpost[col].min()) if low else float(mpost[col].max())
    c_val = float(cpost[col].min()) if low else float(cpost[col].max())
    c_upto = cpost[cpost.index <= m_ext_t]
    c_val_at = (float(c_upto[col].min()) if low else float(c_upto[col].max())) if not c_upto.empty else None
    ms = _depth(mc1[0], mc1[1], m_val)
    cs = _depth(cc1[0], cc1[1], c_val)
    cs_at = _depth(cc1[0], cc1[1], c_val_at) if c_val_at is not None else None
    if ms is None or cs is None:
        return out
    out["smt_main_sweep"] = round(ms, 4)
    out["smt_corr_sweep"] = round(cs, 4)
    out["smt_htf"] = int(ms > 0 and cs <= 0)
    if cs_at is not None:
        out["smt_lvl"] = int(ms > 0 and cs_at <= 0)
    return out


# ──────────────────── PD Array (Price Delivery) tespiti ────────────────────
PD_ARRAY_LOOKBACK_4H = 40   # FVG / OB icin geriye bakilacak HTF mum sayisi (her TF)
EQ_TOLERANCE = 0.0006       # 29.09'a kadar EQH/EQL toleransi (seviyeye orani); artik EQ_TOLERANCE_ATR
# Key level duzeltmesi (29.09, kullanici karari -- BNB 4H #135 / UNI 4H #141). Ayrinti `detect_pd_arrays`.
EQ_TOLERANCE_ATR = 0.2      # esit dip/tepe: fark <= 0.2 x HTF ATR (sabit % yerine oynakliga gore)
HTF_ATR_BARS = 14           # ATR = C2 oncesi son 14 HTF mumunun ort. high-low
# Likidite (EQ / SSL / BSL) geriye bakisi: 4H'te 2 hafta; digerleri FVG/OB ile ayni (40).
LIQ_LOOKBACK_BARS = {"4h": 84}
SWING_LIQ_K = 2             # SSL/BSL: her iki yanda 2 mum daha yuksek dip / daha alcak tepe (5'li fraktal)
OB_BOS_BARS = 3             # OB sonrasi yapi kirilimi (son swing tepe/dip otesinde kapanis) en gec bu kadar mumda
MIN_HTF_FVG_ATR_FRAC = 0.15 # HTF FVG bosluk tabani (x ATR) -- LTF IFVG gurultu filtresiyle ayni oran


def _as_of_ts(df: pd.DataFrame) -> pd.Timestamp:
    """Slice'in son bari = as-of (utcnow yok; replay ile canli ayni)."""
    ts = pd.Timestamp(df.sort_index().index[-1])
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _bar_date(ts) -> object:
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC")
    return t.date()


def _previous_day_levels(
    df_1d: Optional[pd.DataFrame], now: pd.Timestamp | None = None,
) -> tuple[Optional[float], Optional[float]]:
    """Onceki KAPANAN gunun (PDH/PDL) high/low'u = serinin son KAPANMIS 1D bari.

    Eskiden "dun" serinin SON SATIRINDAN turetiliyordu (`_as_of_ts` + takvim gunu
    karsilastirmasi) ve son satirin bugunun olusan bari oldugu varsayiliyordu. Altcoinlerin
    1D'si yalnizca bakim dongusunde (1800 sn) yenilendigi icin 00:00 UTC'den sonra 30 dk'ya
    varan bir pencerede son satir hala DUNDU; kod onu "bugun" sanip PDH/PDL'yi EVVELSI GUNE
    kaydiriyordu. 00:00 UTC ayni zamanda bir 4H kapanisi oldugundan gunun alti tam-evren
    taramasindan biri bu bayat pencereye denk geliyordu. Olculen etkiye gore hata cogunlukla
    HAK EDILEN puani yedirtiyordu (pencere ici `pd_major` orani pencere disinin cok altinda;
    oranlar IZLEME.md -> "Gece yarisi PDH/PDL kaymasi duzeltildi"); skor tam 7 ise
    `_score7_strict_ok` bos olmayan `pd_array` aradigi icin setup busbutun elenebiliyordu.

    Cozum: "dun"u takvimden tahmin etmek yerine olusan gunu `_drop_forming_daily` ile dusup
    kalan son bari almak. Store'da bugunun bari VARSA da YOKSA da sonuc ayni (degismezlik).
    Ayni primitif 1D bias'ta da kullaniliyor (11.09) ve seans kovalarinda dogru calisir --
    takvim gunu karsilastirmasi NY 17:00 kovasinda yaniltici olurdu.

    `now` yalnizca test/replay icin; verilmezse duvar saati (bias tarafiyla ayni kural).
    """
    if df_1d is None or df_1d.empty or len(df_1d) < 2:
        return None, None
    closed = _drop_forming_daily(df_1d.sort_index(), now)
    if closed is None or closed.empty:
        return None, None
    last = closed.iloc[-1]
    return float(last["high"]), float(last["low"])


def _pd_as_of(d: pd.DataFrame, now: pd.Timestamp | None) -> pd.Timestamp:
    """PD seviyeleri icin "simdi": verilmisse `now`, yoksa duvar saati; en az son bar.

    Son bara guvenmek bayat store'da (bkz. `_previous_day_levels`) hafta/ay sinirinda ayni
    bir-gun-kaymasini uretiyordu. Gecmis dilimlerde (replay/test) `now` verilir; verilmezse
    son bardan geri gitmemek icin ikisinin buyugu alinir.
    """
    last = _as_of_ts(d)
    cur = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if cur.tzinfo is None:
        cur = cur.tz_localize("UTC")
    return max(last, cur)


def _previous_week_levels(
    df_1d: Optional[pd.DataFrame], now: pd.Timestamp | None = None,
) -> tuple[Optional[float], Optional[float]]:
    """Onceki KAPANAN haftanin (PWH/PWL) high/low'u.

    1D verisini ISO hafta bazinda gruplar, icinde bulunulan haftayi disarida birakir.
    """
    if df_1d is None or df_1d.empty or len(df_1d) < 7:
        return None, None
    d = df_1d.sort_index()
    shift = _trading_day_shift(d.index)  # seans kovalari islem haftasina
    weeks: dict[tuple, tuple[float, float]] = {}
    order: list[tuple] = []
    for ts, row in d.iterrows():
        iso = (pd.Timestamp(ts) + shift).isocalendar()
        key = (int(iso[0]), int(iso[1]))  # (iso_year, iso_week)
        hi = float(row["high"]); lo = float(row["low"])
        if key not in weeks:
            weeks[key] = (hi, lo)
            order.append(key)
        else:
            ph, pl = weeks[key]
            weeks[key] = (max(ph, hi), min(pl, lo))
    as_iso = (_pd_as_of(d, now) + shift).isocalendar()
    cur_key = (int(as_iso[0]), int(as_iso[1]))
    completed = [k for k in order if k != cur_key]
    if not completed:
        return None, None
    last_wk = completed[-1]
    return weeks[last_wk]


def _previous_month_levels(
    df_1d: Optional[pd.DataFrame], now: pd.Timestamp | None = None,
) -> tuple[Optional[float], Optional[float]]:
    """Onceki KAPANAN takvim ayinin (PMH/PML) high/low'u."""
    if df_1d is None or df_1d.empty or len(df_1d) < 20:
        return None, None
    d = df_1d.sort_index()
    shift = _trading_day_shift(d.index)  # seans kovalari islem gunune
    months: dict[tuple[int, int], tuple[float, float]] = {}
    order: list[tuple[int, int]] = []
    for ts, row in d.iterrows():
        t = pd.Timestamp(ts)
        if t.tzinfo is not None:
            t = t.tz_convert("UTC")
        t = t + shift
        key = (int(t.year), int(t.month))
        hi = float(row["high"]); lo = float(row["low"])
        if key not in months:
            months[key] = (hi, lo)
            order.append(key)
        else:
            ph, pl = months[key]
            months[key] = (max(ph, hi), min(pl, lo))
    as_of = _pd_as_of(d, now) + shift
    cur_key = (int(as_of.year), int(as_of.month))
    completed = [k for k in order if k != cur_key]
    if not completed:
        return None, None
    last_m = completed[-1]
    return months[last_m]


def _utc_ts(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


_KL_LIQ_LABELS = frozenset({"EQH", "EQL", "SSL", "BSL"})
KL_FVG_1D_LOOKBACK = 40   # 1D FVG icin geriye bakilan gun
# 10.12 (kullanici karari -- GBPCAD 1D #373, 26.11 mumu): 1D'de OB de key level temasi. Gevsek tanim (`_c2_respects_ob`).
# Journal 1D RR >= 2: ayni ham skor bandinda OB'li +17 puan TP once (iki yarida +12 / +33). 4H'e dokunulmadi (olculmedi;
# 29.10'da eski siki OB 4H'te ters cikmisti).
KL_OB_TFS = frozenset({"1d"})


def _fvg_zones_before(df: pd.DataFrame, last_third: int, lookback: int, atr: Optional[float],
                      is_short: bool, bar_len: pd.Timedelta) -> list[tuple[float, float, pd.Timestamp]]:
    """Islem yonlu FVG'ler: 3'lu desenin ucuncu mumu indeksi <= last_third. (alt, ust, ucuncu mumun kapanisi).
    Bosluk >= MIN_HTF_FVG_ATR_FRAC x ATR (detect_pd_arrays ile ayni taban)."""
    out = []
    for i in range(max(1, last_third - lookback), last_third):
        a, b = df.iloc[i - 1], df.iloc[i + 1]
        if is_short:
            z_lo, z_hi = float(b["high"]), float(a["low"])
        else:
            z_lo, z_hi = float(a["high"]), float(b["low"])
        if z_hi <= z_lo or (atr and (z_hi - z_lo) < MIN_HTF_FVG_ATR_FRAC * atr):
            continue
        out.append((z_lo, z_hi, df.index[i + 1] + bar_len))
    return out


def _c2_respects_ob(df: pd.DataFrame, crt_idx: int, purge_idx: int, is_short: bool,
                    lookback: int = KL_FVG_1D_LOOKBACK) -> bool:
    """OB key level temasi (10.12, kullanici tanimi -- broker grafigindeki OB).

    SHORT: C1'den once, ardindan dusus mumu gelen SON yukselis mumu; sonraki mumlar mumun tepesinin ustunde kapanmadan
    OB'den onceki son swing dibin (1'li pivot) altinda kapanmis (yapi kirildi, C1'den once). Bolge = OB mumunun dibi-tepesi.
    C2 bolgeye girdi ve altinda kapandi; bolge C2'ye kadar gecerli (ust kenarin ustunde kapanis yok, onceki temas serbest --
    1D FVG key level kuraliyla ayni). LONG simetrik. Motorun siki OB'si (`detect_pd_arrays`: 3 mumda kirilim + ilk temas)
    degil -- o tanimla GBPCAD 26.11 OB sayilmiyordu."""
    o, c = df["open"].values.astype(float), df["close"].values.astype(float)
    h, l = df["high"].values.astype(float), df["low"].values.astype(float)
    ref, kind = (l, "low") if is_short else (h, "high")
    c2h, c2l, c2c = h[purge_idx], l[purge_idx], c[purge_idx]
    for i in range(max(1, crt_idx - lookback), crt_idx - 1):
        if is_short and not (c[i] > o[i] and c[i + 1] < o[i + 1]):
            continue
        if not is_short and not (c[i] < o[i] and c[i + 1] > o[i + 1]):
            continue
        base = max(0, i - lookback)
        piv = _swing_indices(ref[base:i + 1], 1, kind)
        if not piv:
            continue
        struct = float(ref[base + piv[-1]])
        bos = False
        for j in range(i + 1, crt_idx):
            if (is_short and c[j] > h[i]) or (not is_short and c[j] < l[i]):
                break
            if (is_short and c[j] < struct) or (not is_short and c[j] > struct):
                bos = True
                break
        if not bos:
            continue
        z_lo, z_hi = l[i], h[i]
        mid = c[i + 1:purge_idx]
        if is_short:
            if (mid > z_hi).any():
                continue
            if c2h >= z_lo and c2c < z_lo:
                return True
        else:
            if (mid < z_lo).any():
                continue
            if c2l <= z_hi and c2c > z_hi:
                return True
    return False


def _c2_respects_fvg(zones, df_htf: pd.DataFrame, purge_idx: int, is_short: bool) -> bool:
    """C2 FVG'ye saygi duydu mu: bolge C2'ye kadar gecerli (oteki kenarin otesinde kapanis yok; onceki temas
    serbest -- 2. temas da sayilir), C2 bolgeye girdi ve bolgenin berisinde kapandi."""
    c2 = df_htf.iloc[purge_idx]
    lo, hi, cl = float(c2["low"]), float(c2["high"]), float(c2["close"])
    c2_open = df_htf.index[purge_idx]
    for z_lo, z_hi, formed in zones:
        between = df_htf[(df_htf.index >= formed) & (df_htf.index < c2_open)]
        if is_short:
            if (between["close"] > z_hi).any():
                continue
            if hi >= z_lo and cl < z_lo:
                return True
        else:
            if (between["close"] < z_lo).any():
                continue
            if lo <= z_hi and cl > z_hi:
                return True
    return False


def key_level_touch(df_htf: pd.DataFrame, crt_idx: int, purge_idx: int, direction: str,
                    df_1d: Optional[pd.DataFrame], labels, bar: pd.Timedelta = pd.Timedelta(hours=4),
                    ob: bool = False) -> dict:
    """4H key level temasi (29.10, kullanici tanimi): C2 bir key level'a dokunup saygi duydu mu.

    Turler (biri yeter, +1): 4H FVG (C1 acilmadan tamamlanmis) · 1D FVG (C1 acilmadan kapanmis gunlerden) -- C2 bolgeye
    girip berisinde kapandi, bolge o ana kadar gecerli; PD seviyesi (PDH/PDL/PWH/PWL/PMH/PML) ya da likidite (EQH/EQL,
    SSL/BSL) supurmesi -- `detect_pd_arrays` etiketleri. Journal 4H kripto: temasli %62 / temassiz %54 TP once (p 0.02).
    Donus {fvg4, fvg1d, pd, liq, hit} -> 0/1."""
    is_short = direction == "SHORT"
    lab = {str(x).upper() for x in (labels or ())}
    out = {"fvg4": 0, "fvg1d": 0,
           "pd": int(bool(lab & (_PD_MAJOR_LABELS | _PD_MONTHLY_LABELS))),
           "liq": int(bool(lab & _KL_LIQ_LABELS))}
    try:
        zones = _fvg_zones_before(df_htf, crt_idx - 1, PD_ARRAY_LOOKBACK_4H, _htf_atr(df_htf, purge_idx),
                                  is_short, bar)   # 11.11: 1D'de HTF = 1D (bar 1 gun)
        out["fvg4"] = int(_c2_respects_fvg(zones, df_htf, purge_idx, is_short))
        if df_1d is not None and not df_1d.empty:
            d1 = df_1d.sort_index()
            c1_open = df_htf.index[crt_idx]
            days = d1[d1.index + pd.Timedelta(days=1) <= c1_open]
            if len(days) > 3:
                last = d1.index.get_loc(days.index[-1])
                z1 = _fvg_zones_before(d1, last, KL_FVG_1D_LOOKBACK, _htf_atr(d1, last + 1), is_short,
                                       pd.Timedelta(days=1))
                out["fvg1d"] = int(_c2_respects_fvg(z1, df_htf, purge_idx, is_short))
        if ob:   # 10.12: 1D OB (KL_OB_TFS) -- HTF'in kendi mumlarindan
            out["ob"] = int(_c2_respects_ob(df_htf, crt_idx, purge_idx, is_short))
    except Exception:
        log.debug("key_level_touch hata", exc_info=True)
    out["hit"] = int(any(out.values()))
    return out


def key_level_labels(features: Optional[dict], labels) -> list[str]:
    """4H "Key Level" etiketleri (29.10, kullanici: sutun puani veren temasi gostersin): PD seviyesi ve likidite adlariyla,
    FVG temasi "4H FVG" / "1D FVG". OB ve key level temasi saymayan FVG/OB etiketi yazilmaz. `features` = kl_* olcumleri."""
    f = features or {}
    lab = [str(x).upper() for x in (labels or ())]
    out = [x for x in lab if x in (_PD_MAJOR_LABELS | _PD_MONTHLY_LABELS)] if f.get("kl_pd") else []
    out += [x for x in lab if x in _KL_LIQ_LABELS] if f.get("kl_liq") else []
    out += ["4H FVG"] if f.get("kl_fvg4") else []
    out += ["1D FVG"] if f.get("kl_fvg1d") else []
    out += ["OB"] if f.get("kl_ob") else []   # 10.12: 1D OB key level
    return out


def _htf_atr(df: pd.DataFrame, purge_idx: int) -> Optional[float]:
    """C2 oncesi son HTF_ATR_BARS mumun ort. high-low araligi (C2 dahil degil)."""
    win = df.iloc[max(0, purge_idx - HTF_ATR_BARS):purge_idx]
    if win.empty:
        return None
    atr = float((win["high"] - win["low"]).mean())
    return atr if atr > 0 else None


def _prior_period_levels(df_1d: Optional[pd.DataFrame], c2_open: pd.Timestamp) -> dict:
    """C2 ACILISINA gore onceki gun / hafta / ayin (high, low, bitis) uclusu.

    29.09 duzeltmesi: eskiden "simdi" (duvar saati) kullaniliyordu; gun sonundaki C2'yi (20:00 UTC)
    gece yarisindan sonra degerlendirince "onceki gun" C2'nin KENDI gunu oluyor ve PDL = C2'nin
    kendi dibi cikiyordu (UNI 4H #141). Bitis = donemin son 1D barinin baslangici + 24s; donemden
    sonra C2'ye kadar olan mumlar "seviye supuruldu mu" kontrolune girer.
    """
    out: dict = {}
    if df_1d is None or df_1d.empty:
        return out
    d = df_1d.sort_index()
    idx = pd.DatetimeIndex([_utc_ts(t) for t in d.index])
    d = d.set_axis(idx)
    d = d[d.index <= c2_open]
    if len(d) < 2:
        return out
    day = pd.Timedelta(hours=24)
    closed = _drop_forming_daily(d, c2_open)
    if closed is not None and not closed.empty and closed.index[-1] < c2_open:
        last = closed.iloc[-1]
        out["D"] = (float(last["high"]), float(last["low"]), closed.index[-1] + day)
    shift = _trading_day_shift(d.index)
    for key_name, keyfn, min_rows in (
        ("W", lambda t: tuple((t + shift).isocalendar()[:2]), 7),
        ("M", lambda t: ((t + shift).year, (t + shift).month), 20),
    ):
        if len(d) < min_rows:
            continue
        cur_key = keyfn(c2_open)
        groups: dict = {}
        order: list = []
        for ts, row in d.iterrows():
            k = keyfn(ts)
            if k == cur_key:
                continue
            hi, lo = float(row["high"]), float(row["low"])
            if k not in groups:
                groups[k] = [hi, lo, ts]
                order.append(k)
            else:
                g = groups[k]
                g[0], g[1], g[2] = max(g[0], hi), min(g[1], lo), ts
        if order:
            g = groups[order[-1]]
            out[key_name] = (g[0], g[1], g[2] + day)
    return out


def _unswept_between(df_htf: pd.DataFrame, df_1d: Optional[pd.DataFrame], level: float,
                     since: pd.Timestamp, c2_open: pd.Timestamp, is_short: bool) -> bool:
    """`since` ile C2 acilisi arasinda hicbir mum `level`i gecmedi mi (LONG: low < level)?

    HTF mumlari [since, C2) + C2'den once KAPANMIS 1D mumlari (HTF serisi o kadar geriye
    uzanmayabilir). Esitlik supurme sayilmaz.
    """
    def _broke(frame: pd.DataFrame) -> bool:
        if frame is None or frame.empty:
            return False
        return float(frame["high"].max()) > level if is_short else float(frame["low"].min()) < level

    h_idx = pd.DatetimeIndex([_utc_ts(t) for t in df_htf.index])
    h = df_htf.set_axis(h_idx)
    if _broke(h[(h.index >= since) & (h.index < c2_open)]):
        return False
    if df_1d is not None and not df_1d.empty:
        d_idx = pd.DatetimeIndex([_utc_ts(t) for t in df_1d.index])
        d = df_1d.set_axis(d_idx)
        d = d[(d.index >= since) & (d.index + pd.Timedelta(hours=24) <= c2_open)]
        if _broke(d):
            return False
    return True


def _swept_first(vals_after: np.ndarray, level: float, is_short: bool) -> bool:
    """Seviye olustuktan sonraki mumlar (C2 haric) seviyeyi gecmedi mi?"""
    if len(vals_after) == 0:
        return True
    return float(np.max(vals_after)) <= level if is_short else float(np.min(vals_after)) >= level


def _liquidity_pools(df: pd.DataFrame, purge_idx: int, is_short: bool, lookback: int,
                     atr: Optional[float], before_idx: Optional[int] = None) -> tuple[list[dict], list[dict]]:
    """C2'ye kadar ALINMAMIS likidite: (swing listesi, esit dip/tepe havuzlari).

    swing: 5'li fraktal (SWING_LIQ_K) dip/tepe; havuz: iki pivot (k=1), fark <= EQ_TOLERANCE_ATR x ATR,
    ilk pivottan C2'ye kadar (ikinci pivot haric) hicbir mum ikisinin uc olanini gecmemis.
    Her kayit: {"level", "i"} (havuzda "level" = uc olan pivot, "i" = ikinci pivot).
    `before_idx` (C1): pivot bu mumdan ONCE olusmali -- C1'in kendi dibi/tepesi "esit dip" ya da swing
    sayilirsa C2'nin CRT supurmesi tanim geregi key level olurdu (UNI 4H #141: 8.666 + C1 8.645).
    Supurulme kontrolu yine C2'ye kadar butun mumlarla (C1 dahil) yapilir.
    """
    lo = max(0, purge_idx - lookback)
    seg = df.iloc[lo:purge_idx]
    if len(seg) < 3:
        return [], []
    col = "high" if is_short else "low"
    vals = seg[col].values.astype(float)
    kind = "high" if is_short else "low"
    cut = (before_idx - lo) if before_idx is not None else len(vals)
    swings = []
    for i in _swing_indices(vals, SWING_LIQ_K, kind):
        if i >= cut:
            continue
        if _swept_first(vals[i + 1:], float(vals[i]), is_short):
            swings.append({"level": float(vals[i]), "i": lo + i})
    pools = []
    if atr:
        tol = EQ_TOLERANCE_ATR * atr
        piv = [i for i in _swing_indices(vals, 1, kind) if i < cut]
        for a_pos, ia in enumerate(piv):
            for ib in piv[a_pos + 1:]:
                va, vb = float(vals[ia]), float(vals[ib])
                if abs(va - vb) > tol:
                    continue
                ext = max(va, vb) if is_short else min(va, vb)
                rest = np.delete(vals[ia + 1:], ib - ia - 1)
                if _swept_first(rest, ext, is_short):
                    pools.append({"level": ext, "i": lo + ib, "pair": (va, vb)})
    return swings, pools


def detect_pd_arrays(
    df_4h: pd.DataFrame,
    df_1d: Optional[pd.DataFrame],
    crt_idx: int,
    direction: str,
    purge_idx: Optional[int] = None,
    now: pd.Timestamp | None = None,
    timeframe: str = "4h",
) -> list[str]:
    """Purge yapan C2 (HTF) mumunun degdigi / supurdugu KEY LEVEL'lar (UI'da "Key Level").

    Yalniz purge yonundeki (likidite tarafi) seviyeler: LONG (LOW purge) icin PDL/PWL/PML, bullish
    FVG, bullish OB, EQL, SSL; SHORT simetrik (PDH/PWH/PMH, bearish FVG/OB, EQH, BSL).

    29.09 duzeltmeleri (kullanici karari; BNB 4H #135 ve UNI 4H #141 -- ikisinde de "OB,EQL" /
    "PDL,OB" sahteydi, asil likidite purge'un OTESINDE alinmamis duruyordu):
      * Seviyeler C2 ACILISINA gore (`_prior_period_levels`); eskiden duvar saati -> gun sonu C2'de
        PDL = C2'nin kendi dibi.
      * **Seviyeyi ilk supuren C2 olmali:** PDL/PWL/PML, EQ ve SSL olustuktan sonra C2'ye kadar
        hicbir mum onlari gecmemis olmali (C1'in aldigi seviye C2 icin sayilmaz).
      * **Bolgeye ilk giren C2 olmali:** FVG ve OB olustuktan sonra C2'ye kadar bolgeye hic
        girilmemis olmali. FVG boslugu >= MIN_HTF_FVG_ATR_FRAC x ATR.
      * **OB = yapi kiran hamleden onceki son ters mum:** ters mum + ardindan OB_BOS_BARS icinde son
        swing tepe (LONG) / dip (SHORT) otesinde kapanis. Konsolidasyondaki "ters mum + ustunde
        kapanis" artik OB degil.
      * **EQ toleransi 0.2 x ATR** (eskiden %0.06), geriye bakis LIQ_LOOKBACK_BARS (4H'te 84).
        EQ artik C2'nin havuzu SUPURMESINI ister (uc pivotun otesine gecis).
      * **SSL / BSL** (yeni etiket): C2'nin supurdugu, o ana kadar alinmamis HTF swing dip/tepe.
        Seviye PDL/PWL/PML ile (0.2 ATR icinde) cakisiyorsa ya da bir EQ havuzunun parcasiysa
        yazilmaz. EQ ve SSL/BSL skor almaz (etiket + skor-esik kapisi icin key level).

    `now` 29.09'dan beri kullanilmiyor (imza uyumu); `timeframe` likidite geriye bakisini secer.
    """
    labels: list[str] = []
    n = len(df_4h)
    if purge_idx is None:
        purge_idx = crt_idx + 1
    if purge_idx >= n or purge_idx < 2:
        return labels

    c2 = df_4h.iloc[purge_idx]
    c2_low = float(c2["low"])
    c2_high = float(c2["high"])
    c2_open = _utc_ts(df_4h.index[purge_idx])
    is_short = direction == "SHORT"
    atr = _htf_atr(df_4h, purge_idx)
    tol = EQ_TOLERANCE_ATR * atr if atr else 0.0

    def touches_level(level: float) -> bool:
        return c2_low <= level <= c2_high

    def touches_zone(z_lo: float, z_hi: float) -> bool:
        return not (c2_high < z_lo or c2_low > z_hi)

    def swept(level: float) -> bool:
        return c2_high > level if is_short else c2_low < level

    # 1) PDH/PDL, PWH/PWL, PMH/PML -- C2 acilisina gore, C2 ilk supuren olmali.
    # 30.09 (kullanici karari, LTC 4H #146): donem ucunu C1 ya da C1-C2 arasi bir mum yaptiysa
    # seviye C1'den ONCE olusmamistir -> sayilmaz (C1'in ucunu supurmek zaten CRT'nin tanimi;
    # eskiden PDL = C1 dibi pd_major +1 ve NEUTRAL'da reversal-at-PD htf +2 getiriyordu).
    c1_to_c2 = df_4h.iloc[max(0, crt_idx):purge_idx]

    def made_since_c1(level: float) -> bool:
        if c1_to_c2.empty:
            return False
        if is_short:
            return float(c1_to_c2["high"].max()) >= level
        return float(c1_to_c2["low"].min()) <= level

    period_hits: list[float] = []
    levels = _prior_period_levels(df_1d, c2_open)
    for key, (lab_hi, lab_lo) in (("D", ("PDH", "PDL")), ("W", ("PWH", "PWL")), ("M", ("PMH", "PML"))):
        if key not in levels:
            continue
        hi, lo_, ended = levels[key]
        lvl = hi if is_short else lo_
        if made_since_c1(lvl):
            continue
        if touches_level(lvl) and _unswept_between(df_4h, df_1d, lvl, ended, c2_open, is_short):
            labels.append(lab_hi if is_short else lab_lo)
            period_hits.append(lvl)

    lo = max(1, purge_idx - PD_ARRAY_LOOKBACK_4H)
    highs = df_4h["high"].values.astype(float)
    lows = df_4h["low"].values.astype(float)

    def zone_untouched(z_lo: float, z_hi: float, from_i: int) -> bool:
        """from_i..C2 (haric) mumlari bolgeye girmedi mi (LONG: low > z_hi; SHORT: high < z_lo)?"""
        if from_i >= purge_idx:
            return True
        if is_short:
            return float(highs[from_i:purge_idx].max()) < z_lo
        return float(lows[from_i:purge_idx].min()) > z_hi

    # 2) FVG (HTF, purge oncesi, C2 bolgeye ilk giren, bosluk >= taban)
    min_gap = MIN_HTF_FVG_ATR_FRAC * atr if atr else 0.0
    for i in range(lo, purge_idx - 1):
        a = df_4h.iloc[i - 1]
        b = df_4h.iloc[i + 1]
        if is_short:
            z_lo, z_hi = float(b["high"]), float(a["low"])     # bearish FVG (direnc)
        else:
            z_lo, z_hi = float(a["high"]), float(b["low"])     # bullish FVG (destek)
        if z_hi <= z_lo or (z_hi - z_lo) < min_gap:
            continue
        if touches_zone(z_lo, z_hi) and zone_untouched(z_lo, z_hi, i + 2):
            labels.append("FVG")
            break

    # 3) Order Block: son ters mum + OB_BOS_BARS icinde yapi kirilimi; C2 bolgeye ilk giren
    piv_kind = "low" if is_short else "high"
    ref_vals = lows if is_short else highs
    for i in range(lo, purge_idx - 1):
        cur = df_4h.iloc[i]
        o, c = float(cur["open"]), float(cur["close"])
        h, l = float(cur["high"]), float(cur["low"])
        if is_short and not c > o:
            continue
        if not is_short and not c < o:
            continue
        # OB'den onceki son swing tepe (LONG) / dip (SHORT): kirilacak yapi
        piv = _swing_indices(ref_vals[max(0, i - PD_ARRAY_LOOKBACK_4H):i + 1], 1, piv_kind)
        if not piv:
            continue
        struct = float(ref_vals[max(0, i - PD_ARRAY_LOOKBACK_4H) + piv[-1]])
        bos_i = None
        for j in range(i + 1, min(i + 1 + OB_BOS_BARS, purge_idx)):
            oj, cj = float(df_4h.iloc[j]["open"]), float(df_4h.iloc[j]["close"])
            if (is_short and cj > oj) or (not is_short and cj < oj):
                break                     # arada yine ters mum: OB son ters mum olmali
            if (is_short and cj < struct) or (not is_short and cj > struct):
                bos_i = j
                break
        if bos_i is None:
            continue
        if touches_zone(l, h) and zone_untouched(l, h, bos_i + 1):
            labels.append("OB")
            break

    # 4) EQ ve 5) SSL/BSL -- C2'nin supurdugu, o ana kadar alinmamis likidite
    lookback = LIQ_LOOKBACK_BARS.get((timeframe or "4h").lower(), PD_ARRAY_LOOKBACK_4H)
    swings, pools = _liquidity_pools(df_4h, purge_idx, is_short, lookback, atr, before_idx=crt_idx)
    pool_levels = []
    for pl in pools:
        if swept(pl["level"]):
            labels.append("EQH" if is_short else "EQL")
            pool_levels = [pl["pair"][0], pl["pair"][1]]
            break
    for sw in swings:
        lvl = sw["level"]
        if not swept(lvl):
            continue
        if any(abs(lvl - x) <= tol for x in period_hits + pool_levels):
            continue
        labels.append("BSL" if is_short else "SSL")
        break

    return labels


def liquidity_beyond_purge(df: pd.DataFrame, purge_idx: int, direction: str,
                           timeframe: str = "4h", crt_idx: Optional[int] = None) -> dict:
    """YALNIZ OLCUM (29.09): purge ucunun OTESINDE, C2'nin de almadigi en yakin likidite.

    BNB 4H #135 / UNI 4H #141: C2 asil swing dibe (756.72 / 8.509) varmadan dondu, fiyat sonra oraya
    inip SL'yi aldi. Soru: "otede yakin alinmamis likidite varsa setup daha cok stop mu oluyor?"
    Donus (features'a): liq_beyond_atr (uzaklik / ATR), liq_beyond_frac (uzaklik / C1 araligi),
    liq_beyond_kind (1 = swing, 2 = esit dip/tepe), liq_beyond_level (fiyat, 28.10). Bulunamazsa bos dict.
    28.10'dan beri motor KARARI bunu kullanir: scanner `LIQ_SWEEP_REQUIRED_TFS` (yakin likidite alinmadan giris yok).
    """
    if purge_idx is None or purge_idx >= len(df) or purge_idx < 2:
        return {}
    is_short = direction == "SHORT"
    c2 = df.iloc[purge_idx]
    ext = float(c2["high"]) if is_short else float(c2["low"])
    atr = _htf_atr(df, purge_idx)
    lookback = LIQ_LOOKBACK_BARS.get((timeframe or "4h").lower(), PD_ARRAY_LOOKBACK_4H)
    swings, pools = _liquidity_pools(df, purge_idx, is_short, lookback, atr, before_idx=crt_idx)
    cands = [(sw["level"], 1) for sw in swings] + [(pl["level"], 2) for pl in pools]
    beyond = [(lvl, k) for lvl, k in cands if (lvl > ext if is_short else lvl < ext)]
    out: dict = {}
    if not beyond:
        return out
    lvl, kind = min(beyond, key=lambda x: abs(x[0] - ext))
    dist = abs(lvl - ext)
    if atr:
        out["liq_beyond_atr"] = round(dist / atr, 4)
    c1 = df.iloc[crt_idx if crt_idx is not None else purge_idx - 1]
    if c1 is not None:
        rng = float(c1["high"]) - float(c1["low"])
        if rng > 0:
            out["liq_beyond_frac"] = round(dist / rng, 4)
    out["liq_beyond_kind"] = kind
    out["liq_beyond_level"] = round(float(lvl), 8)
    return out


# LTF asil likidite (13.11, kullanici karari -- XLM 1D #211): C2 ucunun otesinde alinmamis BUYUK LTF swing dibi/tepesi
# (her yanda LTF_LIQ_K mum). Pivot C1'den LTF_LIQ_PRE_BARS HTF mumu once ile C2 acilisi arasinda olusmali (sag kanadi
# C2'ye tasabilir); C2 sonuna kadar alinmamis olmali. HTF 5'li fraktal (`liquidity_beyond_purge`) C1'den hemen onceki
# mumun dibini goremiyordu (sag kanadi C1 + C2) ve kapi yalniz 0.10 ATR'ye bakiyordu.
LTF_LIQ_K = 5
LTF_LIQ_PRE_BARS = 5


def ltf_liquidity_beyond(df_ltf: Optional[pd.DataFrame], direction: str, crt_bar_time, purge_time,
                         purge_extreme: float, htf_hours: float, c2_hours: float) -> list[float]:
    """C2 ucunun OTESINDEKI alinmamis buyuk LTF swing seviyeleri (C2 ucuna yakindan uzaga).

    Tanim yalniz C2 sonuna kadarki mumlara bakar: C2'den sonra supurulse de seviye ayni kalir (kapi o anda
    "swept" der). C2 aciksa (1D) "simdiye kadar" alinmamis olanlar.
    """
    if df_ltf is None or df_ltf.empty or crt_bar_time is None or purge_time is None or purge_extreme is None:
        return []
    is_short = direction == "SHORT"
    c1 = _as_utc_ts(crt_bar_time)
    c2 = _as_utc_ts(purge_time)
    c2_end = c2 + pd.Timedelta(hours=c2_hours)
    c2 = _fx_session.ltf_c2_start(c2, c2_hours)   # 30.11: Pazartesi FX C2'si Pazar acilis oncesi barlardan baslar
    seg = df_ltf[(df_ltf.index >= c1 - pd.Timedelta(hours=htf_hours * LTF_LIQ_PRE_BARS)) & (df_ltf.index < c2_end)]
    if len(seg) < 2 * LTF_LIQ_K + 1:
        return []
    col = "high" if is_short else "low"
    vals = seg[col].values.astype(float)
    idx = seg.index
    ext = float(purge_extreme)
    out = []
    for i in range(LTF_LIQ_K, len(vals) - LTF_LIQ_K):
        if idx[i] >= c2:
            break
        x = vals[i]
        if not ((x > ext) if is_short else (x < ext)):
            continue
        left, right = vals[i - LTF_LIQ_K:i], vals[i + 1:i + 1 + LTF_LIQ_K]
        if is_short:
            if not ((left < x).all() and (right < x).all()):
                continue
            if vals[i + 1:].max() > x:
                continue
        else:
            if not ((left > x).all() and (right > x).all()):
                continue
            if vals[i + 1:].min() < x:
                continue
        out.append(float(x))
    return sorted(set(out), key=lambda v: abs(v - ext))


@dataclass
class IFVGZone:
    """LTF inverted FVG: zone + %50 (mid) + inversion zamani."""
    low: float
    high: float
    mid: float
    inverted_time: datetime
    kind: str  # "bull" | "bear" | "bpr" (BPR'de low/high iki FVG'nin KESISIMIDIR)
    # Bosluk / son 20 LTF mumunun ort. range'i. Yalniz OLCUM (MIN_IFVG_GAP_RANGE_FRAC
    # esiginin dogru yerde olup olmadigini sonradan veriyle sorabilmek icin).
    gap_frac: Optional[float] = None
    # Yalniz kind="bpr" icin: kesisimi olusturan AYNI YONLU FVG'nin KENDI sinirlari
    # (kesisim degil). Kesisim bu FVG'nin icinde kaldigi icin bacagin girise yakin
    # kenari daima kesisiminkinden once dokunulur -- "BPR'ye degil bacaga limit
    # koysaydik" sorusu bu iki sayidan olculur. Motor KULLANMAZ (22.09).
    leg_low: Optional[float] = None
    leg_high: Optional[float] = None

    def entry_for(self, direction: str) -> float:
        """Girise EN YAKIN kenar: LONG'da ust, SHORT'ta alt.

        Retest'te fiyatin bolgeye ilk dokundugu nokta budur; mid'e gore fill
        olasiligi yuksek, karsiliginda entry SL'ye biraz uzak (RR bir miktar
        dusuk). mid alani hala zone bilgisi olarak duruyor.
        """
        return self.high if direction == "LONG" else self.low


def _drop_forming_bar(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return df
    if len(df) < 2:
        return df
    return df.sort_index().iloc[:-1]


def _ifvg_mid_inside_crt(
    z_lo: float,
    z_hi: float,
    crt_low: float | None,
    crt_high: float | None,
) -> bool:
    """IFVG %50 (mid) CRT C1 araliginda mi?"""
    if crt_low is None or crt_high is None:
        return False
    lo, hi = float(crt_low), float(crt_high)
    if hi < lo:
        lo, hi = hi, lo
    mid = (float(z_lo) + float(z_hi)) / 2.0
    return lo <= mid <= hi


def detect_displacement_fvg(
    df_ltf: Optional[pd.DataFrame],
    direction: str,
    *,
    confirm_time,
    since_time=None,
    lookback: int = 12,
    bars_after: int = 1,
) -> Optional[IFVGZone]:
    """Karakter degisimini yapan hamlenin ARKASINDA biraktigi FVG (yalniz OLCUM).

    Kullanici onerisi (18.09), Setup Journal `entries` karsilastirmasinin 3. modeli:
    CISD/MSS kirildiktan sonra fiyat genelde geri cekilir; kirilimi yapan ivmeli bacak
    bir imbalans (FVG) birakir ve giris oradan alinabilir. Bu seviye tipik olarak CISD
    seviyesinden DAHA SIG'dir (LONG'da daha yukarida): dolum olasiligi yuksek, RR dusuk.
    Olcum tam bu takasi tartacak.

    LONG icin bogа FVG: high[i-1] < low[i+1] -> bosluk [high[i-1], low[i+1]].
    Geri cekilmede fiyatin ILK dokundugu kenar ust siniridir (low[i+1]) -> zone.high,
    yani `entry_for("LONG")` yine "girise en yakin kenar"i verir (IFVG ile ayni anlam).
    SHORT simetrik: low[i-1] > high[i+1] -> bosluk [high[i+1], low[i-1]].

    Pencere: `since_time` (verilirse purge ekstremi) ile onay mumu + `bars_after` arasi;
    birden fazla aday varsa kirilima EN YAKIN (en son) olan secilir. Gurultu filtresi
    UYGULANMAZ -- `gap_frac` kaydedilir, elemeyi rapor yapar (esik sorusu da olculsun).

    MOTOR KARARI BUNU KULLANMAZ; yalnizca Journal'a aday entry olarak yazilir.
    """
    if df_ltf is None or df_ltf.empty or confirm_time is None:
        return None
    work = _drop_forming_bar(df_ltf.sort_index())
    if work is None or len(work) < 3:
        return None
    work = work.copy()
    if work.index.tz is None:
        work.index = work.index.tz_localize("UTC")
    else:
        work.index = work.index.tz_convert("UTC")
    n = len(work)
    confirm_ts = _as_utc_ts(confirm_time)
    idx = [t for t in work.index if t <= confirm_ts]
    if not idx:
        return None
    confirm_i = len(idx) - 1
    lo_i = 1
    if since_time is not None:
        since_ts = _as_utc_ts(since_time)
        for k, t in enumerate(work.index):
            if t >= since_ts:
                lo_i = max(1, k)
                break
    lo_i = max(lo_i, confirm_i - lookback, 1)
    hi_i = min(n - 2, confirm_i + max(0, bars_after))
    if hi_i < lo_i:
        return None

    _avg_range = float((work["high"] - work["low"]).tail(_IFVG_RANGE_LOOKBACK).mean())
    bull = direction == "LONG"
    best: Optional[tuple[float, float, object]] = None
    for i in range(lo_i, hi_i + 1):
        a = work.iloc[i - 1]
        b = work.iloc[i + 1]
        if bull:
            z_lo, z_hi = float(a["high"]), float(b["low"])
        else:
            z_lo, z_hi = float(b["high"]), float(a["low"])
        if z_hi <= z_lo:
            continue                      # bosluk yok
        best = (z_lo, z_hi, work.index[i])  # en son aday kazanir (kirilima en yakin)
    if best is None:
        return None
    z_lo, z_hi, ts = best
    return IFVGZone(
        low=round(z_lo, 8),
        high=round(z_hi, 8),
        mid=round((z_lo + z_hi) / 2, 8),
        inverted_time=ts.to_pydatetime(),
        kind="bull" if bull else "bear",
        gap_frac=round((z_hi - z_lo) / _avg_range, 4) if _avg_range > 0 else None,
    )



# CISD kirilim FVG'si (22.09, kullanici istegi) -- Setup Journal `entries` karsilastirmasinin
# 5. modeli. Soru: "CISD onayindan sonra fiyat, onayi yapan hamlenin arkada biraktigi FVG'ye
# retest veriyor mu; giris oradan daha mi iyi?" IFVG'ye de MSS'e de BAKMAZ: yalnizca CISD
# onayi + o hamlenin biraktigi bosluk.
#
# `detect_displacement_fvg`ten farki PENCERE ve ZAMANLAMA:
#   - O fonksiyon purge -> onay arasini tarar ve seviyeler DONDUGU AN cagrilir; onay mumu o an
#     serinin son kapali mumu oldugu icin, orta mumu ONAY MUMU OLAN FVG'yi yapisal olarak hic
#     goremez (3 mumluk desen bir mum daha ister). Olculdu: 1519 setup'in yalniz 283'unde
#     dfvg seviyesi var ve 142'si CISD'den daha DERIN -- yani bulunan sey kirilim bacaginin
#     degil, purge sonrasi eski bir boslugun FVG'si.
#   - Bu fonksiyon onay mumu MERKEZLI calisir (orta mum: onay-1 .. onay+bars_after) ve setup
#     journal tarafindan mum mum, ARTIMLI cagrilir; FVG onaydan sonra tamamlansa da yakalanir.
#
# Girdi DataFrame degil (ts, high, low) uclusu: journal'in kapanan mumlardan elinde yalnizca
# bunlar var (`track_bar`) ve FVG icin fazlasi gerekmiyor. Boylece tespit tek yerde yasar --
# canli artimli yol ile dogrulama betigi ayni kodu cagirir.
def cisd_fvg_candidates(
    bars,
    direction: str,
    *,
    confirm_ts,
    bars_before: int = 1,
    bars_after: int = 2,
) -> list[tuple]:
    """Onay hamlesinin biraktigi FVG adaylari: [(lo, hi, olustugu_mum_ts), ...] olusum sirasiyla.

    LONG (boga FVG): low[i+1] > high[i-1] -> bosluk [high[i-1], low[i+1]].
    SHORT simetrik: high[i+1] < low[i-1] -> bosluk [high[i+1], low[i-1]].
    Bosluk `bars[i+1]` kapaninca BILINIR; donen ts o mumdur (izleme SONRAKI mumdan baslar --
    yakin kenar tanim geregi o mumun low'u/high'i oldugu icin "retest" sorusu kendiliginden
    "evet" cikardi).

    Adaylar artan i ile taranir; cagiran ILKINI (kirilim origin'ine en yakin, derin = RR yuksek)
    kullanir, sayilari ise esik sorusu icin kaydedilir. Gurultu filtresi UYGULANMAZ.
    """
    out: list[tuple] = []
    try:
        rows = [(t, float(h), float(l)) for t, h, l in bars]
    except Exception:
        return out
    if len(rows) < 3 or confirm_ts is None:
        return out
    k = None
    for i, (t, _, _) in enumerate(rows):
        if t is not None and t <= confirm_ts:
            k = i
    if k is None:
        return out
    long = direction == "LONG"
    lo_i = max(1, k - max(0, bars_before))
    hi_i = min(len(rows) - 2, k + max(0, bars_after))
    for i in range(lo_i, hi_i + 1):
        _, a_high, a_low = rows[i - 1]
        _, b_high, b_low = rows[i + 1]
        if long:
            z_lo, z_hi = a_high, b_low
        else:
            z_lo, z_hi = b_high, a_low
        if z_hi <= z_lo:
            continue                      # bosluk yok
        out.append((round(z_lo, 8), round(z_hi, 8), rows[i + 1][0]))
    return out


# 29.11 (kullanici karari, LINK 1D #252): IFVG inversion'i supurmenin ucundan SONRA olmali. 1D'de C2 butun gun:
# 25.11 06:00 TSI'de invert olan 8.758-8.788 bolgesi 10:00'da asagi kirildi, fiyat 17:00'de 8.459'a supurdu, CISD
# 17:00 -- motor yine o bolgeyi giris aldi (C2 icindeki mitigasyon sayilmiyor) ve fiyat bolgenin ALTINDAyken 18:00
# mumunu "dolum" saydi (retest yoktu). Karakter degisimini yapan IFVG supurmeden sonra invert olandir. False eski kural.
IFVG_INVERT_AFTER_EXTREME = True


def _sweep_extreme_iloc(work: pd.DataFrame, direction: str, purge_ts, c2_hours: float | None,
                        sweep_extreme: float | None) -> Optional[int]:
    """Supurme ucunun LTF iloc'u (C2 acilisindan itibaren).

    `sweep_extreme` verilmisse fiyatin o seviyeye ILK ulastigi mum (likidite supurmesinde yeni uc C2'den
    sonra olabilir); bulunamazsa ya da verilmemisse C2 penceresindeki (kapanmis LTF mumlari) uc mumu."""
    if purge_ts is None or work is None or work.empty:
        return None
    p0 = int(work.index.searchsorted(_fx_session.ltf_c2_start(purge_ts, c2_hours), side="left"))   # 30.11
    if p0 >= len(work):
        return None
    lows = work["low"].values
    highs = work["high"].values
    if sweep_extreme is not None:
        ext = float(sweep_extreme)
        tol = abs(ext) * 1e-9
        for k in range(p0, len(work)):
            if (direction == "LONG" and lows[k] <= ext + tol) or (direction == "SHORT" and highs[k] >= ext - tol):
                return k
    if c2_hours is None or c2_hours <= 0:
        return None
    p1 = int(work.index.searchsorted(purge_ts + pd.Timedelta(hours=float(c2_hours)), side="left"))
    if p1 <= p0:
        return None
    if direction == "LONG":
        return p0 + int(lows[p0:p1].argmin())
    return p0 + int(highs[p0:p1].argmax())


def detect_ltf_ifvg(
    df_ltf: Optional[pd.DataFrame],
    direction: str,
    purge_time,
    *,
    crt_low: float | None = None,
    crt_high: float | None = None,
    crt_bar_time=None,
    c2_hours: float | None = None,
    sweep_extreme: float | None = None,
    min_gap_frac: float | None = None,
) -> Optional[IFVGZone]:
    """En son olusan acik IFVG (varlik / skor kalemi icin). Adaylarin hepsi:
    `detect_ltf_ifvgs`. Entry secimi bu fonksiyonu KULLANMAZ -- 27.09'dan beri
    `scanner._maybe_ifvg_entry` fiyata en yakin adayi secer."""
    zones = detect_ltf_ifvgs(
        df_ltf, direction, purge_time,
        crt_low=crt_low, crt_high=crt_high,
        crt_bar_time=crt_bar_time, c2_hours=c2_hours, sweep_extreme=sweep_extreme, min_gap_frac=min_gap_frac,
    )
    return zones[-1] if zones else None


def detect_ltf_ifvgs(
    df_ltf: Optional[pd.DataFrame],
    direction: str,
    purge_time,
    *,
    crt_low: float | None = None,
    crt_high: float | None = None,
    crt_bar_time=None,
    c2_hours: float | None = None,
    sweep_extreme: float | None = None,
    min_gap_frac: float | None = None,
) -> list[IFVGZone]:
    """CRT C1 icindeki, invert edilmis, henuz mitigate edilmemis LTF IFVG.

    LONG: bear FVG invert (close zone ustu) + bolge acik.
    SHORT: bull FVG invert (close zone alti) + bolge acik.
    FVG, C2 (purge) mumunun acilisindan itibaren aranir (29.09, `IFVG_FVG_FROM_C2`; eskiden
    CRT/C1 mumunun acilisindan). Mid'in C1 high-low icinde
    olmasi sarti 25.09'da kalkti (REQUIRE_IFVG_MID_IN_C1): purge fitilindeki FVG
    de sayilir. Butun acik adaylar FVG olusum sirasiyla doner (en son olusan sonda).
    Inversion purge sonrasi. C2 HTF mumu icindeki LTF ekstrem mitigasyon
    sayilmaz (purge fitili IFVG'yi iptal etmez).

    Bosluk (gap = z_hi - z_lo) son 20 LTF mumunun ort. range'inin
    MIN_IFVG_GAP_RANGE_FRAC katindan kucukse aday elenir (gurultu filtresi).

    29.11 (`IFVG_INVERT_AFTER_EXTREME`, kullanici -- LINK 1D #252): FVG'nin ILK inversion'i supurmenin UCUNDAN
    (C2'nin dibi/tepesi; likidite supurulduyse yeni uc -- `sweep_extreme`) sonra olmali: karakter degisimini o
    yaptirmali. Uctan once invert olmus bolge eskidir -- sonradan yeniden invert olsa da aday degil.
    """
    if df_ltf is None or df_ltf.empty or purge_time is None:
        return []
    if crt_low is None or crt_high is None:
        return []
    work = _drop_forming_bar(df_ltf.sort_index())
    if work is None or len(work) < 3:
        return []
    if work.index.tz is None:
        work = work.copy()
        work.index = work.index.tz_localize("UTC")
    else:
        work = work.copy()
        work.index = work.index.tz_convert("UTC")
    purge_ts = _as_utc_ts(purge_time)
    crt_ts = _as_utc_ts(crt_bar_time) if crt_bar_time is not None else None
    want_bear = direction == "LONG"
    n = len(work)

    # Gurultu bosluklarini elemek icin asgari gap esigi (son N LTF mum range ort.).
    _avg_range = float(
        (work["high"] - work["low"]).tail(_IFVG_RANGE_LOOKBACK).mean()
    )
    gap_frac = MIN_IFVG_GAP_RANGE_FRAC if min_gap_frac is None else float(min_gap_frac)   # 10.12: skor kalemi kendi esigi
    min_gap = gap_frac * _avg_range if _avg_range > 0 else 0.0
    start_i = 1
    c2_start = _fx_session.ltf_c2_start(purge_ts, c2_hours)   # 30.11: Pazartesi FX C2'si (bkz. session.ltf_c2_start)
    anchor_ts = c2_start if IFVG_FVG_FROM_C2 else crt_ts
    if anchor_ts is not None:
        # Sol mum C2 (eski kural: CRT) baslangicindan once olmasin (3'lu FVG).
        start_i = max(1, int(work.index.searchsorted(anchor_ts, side="left")) + 1)
    ext_k = _sweep_extreme_iloc(work, direction, purge_ts, c2_hours, sweep_extreme)         if IFVG_INVERT_AFTER_EXTREME else None
    picked: list[IFVGZone] = []
    for i in range(start_i, n - 1):
        a = work.iloc[i - 1]
        b = work.iloc[i + 1]
        if want_bear:
            if float(a["low"]) <= float(b["high"]):
                continue
            z_lo = float(b["high"])
            z_hi = float(a["low"])
            kind = "bear"
        else:
            if float(a["high"]) >= float(b["low"]):
                continue
            z_lo = float(a["high"])
            z_hi = float(b["low"])
            kind = "bull"
        if z_hi <= z_lo:
            continue
        if min_gap > 0 and (z_hi - z_lo) < min_gap:
            continue  # gurultu: gercek displacement yok
        if REQUIRE_IFVG_MID_IN_C1 and not _ifvg_mid_inside_crt(z_lo, z_hi, crt_low, crt_high):
            continue
        invert_from = max(i + 2, int(work.index.searchsorted(c2_start, side="right")))
        inverted_k: Optional[int] = None
        for k in range(invert_from, n):
            c = float(work.iloc[k]["close"])
            if want_bear and c > z_hi:
                inverted_k = k
                break
            if (not want_bear) and c < z_lo:
                inverted_k = k
                break
        if inverted_k is None:
            continue
        if ext_k is not None and inverted_k < ext_k:
            # 29.11 (kullanici): ILK inversion supurme ucundan once -> karakter degisimi yaptiramamis, bolge eskidi.
            # Uctan sonra yeniden invert olsa da aday degil (LINK 1D #252: 8.758-8.788 06:00 TSI'de invert, 20:00'de
            # yeniden; taze bolge 11:00-13:00 TSI'nin 8.676-8.698'i). Uc mumunun kendisi inversion olabilir.
            continue
        c2_end = None
        if c2_hours is not None and c2_hours > 0 and purge_ts is not None:
            c2_end = purge_ts + pd.Timedelta(hours=float(c2_hours))
        mitigated = False
        for k in range(inverted_k + 1, n):
            bar_ts = work.index[k]
            # C2 icindeki LTF ekstrem mitigasyon sayilmiyordu (purge fitili bolgeyi iptal etmesin). 29.11'den beri
            # inversion supurme ucundan sonra oldugu icin fitil inversion'dan oncedir; istisna yalniz eski kuralda.
            if not IFVG_INVERT_AFTER_EXTREME and c2_end is not None and bar_ts < c2_end:
                continue
            if want_bear and float(work.iloc[k]["low"]) < z_lo:
                mitigated = True
                break
            if (not want_bear) and float(work.iloc[k]["high"]) > z_hi:
                mitigated = True
                break
        if mitigated:
            continue
        inv_ts = work.index[inverted_k]
        picked.append(IFVGZone(
            low=round(z_lo, 8),
            high=round(z_hi, 8),
            mid=round((z_lo + z_hi) / 2.0, 8),
            inverted_time=inv_ts.to_pydatetime(),
            kind=kind,
            gap_frac=round((z_hi - z_lo) / _avg_range, 4) if _avg_range > 0 else None,
        ))
    return picked


def detect_ltf_bpr(
    df_ltf: Optional[pd.DataFrame],
    direction: str,
    zone: Optional[IFVGZone],
    *,
    bars_after: int = _BPR_BARS_AFTER,
) -> Optional[IFVGZone]:
    """BPR: invert olmus IFVG ile, inversiyonu yapan hamlenin biraktigi AYNI YONLU
    FVG'nin KESISIMI. Yoksa None.

    IFVG'de reversal kaniti tek sarta baglidir: fiyat ters yonlu FVG'nin tamamen
    otesinde kapanir. BPR'de buna ikinci bir kanit eklenir -- donus hamlesi kendi
    yonunde bir imbalans birakir ve bu imbalans eski FVG ile ust uste biner. Ortak
    alan hem "invert olmus arz/talep" hem "taze displacement boslugu" oldugu icin
    daha guclu bir konfirmasyon sayilir; entry de oradan alinir.

    LONG: invert olmus BEAR FVG + yeni BOGA FVG (high[i-1] < low[i+1]).
    SHORT: simetrik. Ikinci FVG'nin orta mumu inversiyon mumunun bir oncesinden
    `bars_after` sonrasina kadar aranir (tipik olarak inversiyon mumunun kendisi).

    Donen bolge KESISIMDIR: LONG'da [max(lo), min(hi)] -- yani IFVG'nin ust kenarindan
    daha asagida, daha derin bir entry (RR daha iyi, dolum olasiligi daha dusuk).
    `kind` "bpr" yazilir; `entry_for` aynen calisir (LONG'da ust, SHORT'ta alt kenar).

    Donen bolgede `leg_low`/`leg_high` ikinci FVG'nin KENDI sinirlaridir (kesisim degil).
    Yalniz olcum: kesisim bu araligin icinde kaldigi icin bacagin girise yakin kenari
    daima once dokunulur -- "kesisime degil bacaga limit koysaydik" sorusu oradan olculur.

    Ikinci FVG'ye ayni gurultu filtresi (MIN_IFVG_GAP_RANGE_FRAC) uygulanir; kesisimin
    kendisine asgari boyut sarti YOKTUR (kesisim tanim geregi daha kucuk). IFVG'nin
    mitigasyon kontrolu zaten yapilmistir, kesisim onun icinde kaldigi icin tekrarlanmaz.
    """
    if df_ltf is None or df_ltf.empty or zone is None:
        return None
    work = _drop_forming_bar(df_ltf.sort_index())
    if work is None or len(work) < 3:
        return None
    work = work.copy()
    if work.index.tz is None:
        work.index = work.index.tz_localize("UTC")
    else:
        work.index = work.index.tz_convert("UTC")
    if zone.inverted_time is None:
        return None
    inv_ts = _as_utc_ts(zone.inverted_time)
    inverted_k = int(work.index.searchsorted(inv_ts, side="left"))
    n = len(work)
    if inverted_k >= n:
        return None
    z_lo, z_hi = float(zone.low), float(zone.high)
    if z_hi <= z_lo:
        return None
    _avg_range = float((work["high"] - work["low"]).tail(_IFVG_RANGE_LOOKBACK).mean())
    min_gap = MIN_IFVG_GAP_RANGE_FRAC * _avg_range if _avg_range > 0 else 0.0
    long = direction == "LONG"
    lo_i = max(1, inverted_k - 1)
    hi_i = min(n - 2, inverted_k + max(0, bars_after))
    picked: Optional[tuple[float, float, object, float, float]] = None
    for i in range(lo_i, hi_i + 1):
        a = work.iloc[i - 1]
        b = work.iloc[i + 1]
        if long:
            f_lo, f_hi = float(a["high"]), float(b["low"])
        else:
            f_lo, f_hi = float(b["high"]), float(a["low"])
        if f_hi <= f_lo:
            continue                                  # ayni yonlu FVG yok
        if min_gap > 0 and (f_hi - f_lo) < min_gap:
            continue                                  # gurultu: gercek displacement yok
        ov_lo, ov_hi = max(z_lo, f_lo), min(z_hi, f_hi)
        if ov_hi <= ov_lo:
            continue                                  # kesismiyor -> BPR degil, sadece IFVG
        # en son aday kazanir (IFVG ile ayni kural); bacagin kendi sinirlari da tasinir
        picked = (ov_lo, ov_hi, work.index[i], f_lo, f_hi)
    if picked is None:
        return None
    ov_lo, ov_hi, ts, leg_lo, leg_hi = picked
    return IFVGZone(
        low=round(ov_lo, 8),
        high=round(ov_hi, 8),
        mid=round((ov_lo + ov_hi) / 2.0, 8),
        inverted_time=ts.to_pydatetime(),
        kind="bpr",
        gap_frac=round((ov_hi - ov_lo) / _avg_range, 4) if _avg_range > 0 else None,
        leg_low=round(leg_lo, 8),
        leg_high=round(leg_hi, 8),
    )


def _build_crt_setup(
    df_4h: pd.DataFrame,
    live_i: int,
    purge_j: int,
    direction: str,
    symbol: str,
    market_type: str,
    htf_bias: str,
    *,
    df_1d: Optional[pd.DataFrame] = None,
    timeframe: str = "4h",
    df_ltf: Optional[pd.DataFrame] = None,
    range_atr: Optional[float] = None,   # yalniz olcum: C1 range / ATR (cagiran zaten hesapliyor)
) -> CRTSetup:
    """C1 (live_i) + C2 (purge_j) cifti icin CRTSetup: skor, PD array, hedef tarafi.

    `df_4h` sirali olmali. detect_crt_setup'in gecerli adaylari ve build_rejected_setup
    (elenen adayin seviyelerini hesaplamak icin) ayni kodu kullanir.
    """
    live_crt = df_4h.iloc[live_i]
    purge_row = df_4h.iloc[purge_j]
    live_range = float(live_crt["high"] - live_crt["low"])
    crt_high = float(live_crt["high"])
    crt_low = float(live_crt["low"])

    # C1'den SONRAKI mumlar (purge/C2 ve forming dahil) — hedef taraf kontrolu icin.
    after = df_4h.iloc[live_i + 1:]
    # Hedef taraf tuketilmis olsa da aday kalir (radar); sinyal acilmaz.
    target_consumed = (
        (direction == "SHORT" and float(after["low"].min()) < crt_low)
        or (direction == "LONG" and float(after["high"].max()) > crt_high)
    )

    # C2'den SONRAKI mumlar (forming dahil) — purge/SL tarafi da alinmis mi?
    # Esitlik dahil: scanner'in _hits_sl'i de degmeyi vurus sayar.
    after_c2 = df_4h.iloc[purge_j + 1:]
    purge_ext = float(purge_row["high"]) if direction == "SHORT" else float(purge_row["low"])
    stop_breached = not after_c2.empty and (
        (direction == "SHORT" and float(after_c2["high"].max()) >= purge_ext)
        or (direction == "LONG" and float(after_c2["low"].min()) <= purge_ext)
    )

    pd_labels = detect_pd_arrays(df_4h, df_1d, live_i, direction, purge_idx=purge_j, timeframe=timeframe)
    if (timeframe or "").lower() == W1_TIMEFRAME:
        # 1W: onceki gun/hafta seviyeleri skor almaz; pd_array'e (UI + skor-esik kapisi) de girmez.
        pd_labels = [x for x in pd_labels if str(x).upper() not in _W1_TAUTOLOGICAL_PD]
    elif (timeframe or "").lower() == "1d":
        pd_labels = [x for x in pd_labels if str(x).upper() not in _D1_TAUTOLOGICAL_PD]
    bias, score, score_parts, score_features = _calc_live_setup_bias(
        df_4h, live_i, direction, htf_bias,
        pd_labels=pd_labels, purge_idx=purge_j, df_1d=df_1d,
        df_ltf=df_ltf, timeframe=timeframe, with_parts=True,
    )
    if range_atr is not None:
        score_features["range_atr"] = round(float(range_atr), 4)
    # Key level olcumleri (29.09): hard filtre sorusu (key_level_n = 0 olan setup) + purge otesi likidite.
    score_features["key_level_n"] = len(pd_labels)
    try:
        score_features.update(liquidity_beyond_purge(df_4h, purge_j, direction, timeframe, crt_idx=live_i))
    except Exception:
        pass
    purge_extreme = float(purge_row["high"]) if direction == "SHORT" else float(purge_row["low"])
    crt_bull = float(live_crt["close"]) > float(live_crt["open"])
    crt_bear = float(live_crt["close"]) < float(live_crt["open"])
    rev_bull = float(purge_row["close"]) > float(purge_row["open"])
    rev_bear = float(purge_row["close"]) < float(purge_row["open"])
    same_color = (crt_bull and rev_bull) or (crt_bear and rev_bear)
    # C1 sekli (29.09, yalniz olcum -- SEI 4H #133): C2 ile ayni renk mi, govde orani ve TP tarafindaki
    # fitil (LONG ust, SHORT alt / C1 range). Uzun TP fitili = hedef zaten reddedilmis bir tepe/dip.
    c1_open, c1_close = float(live_crt["open"]), float(live_crt["close"])
    score_features["c1_same_color"] = 1 if same_color else 0
    score_features["c1_body_frac"] = round(abs(c1_close - c1_open) / live_range, 4)
    tp_wick = crt_high - max(c1_open, c1_close) if direction == "LONG" else min(c1_open, c1_close) - crt_low
    score_features["c1_tp_wick_frac"] = round(tp_wick / live_range, 4)
    if direction == "LONG":
        inv_level = crt_low + (live_range * CRT_INVALIDATION_FRAC)
    else:
        inv_level = crt_high - (live_range * CRT_INVALIDATION_FRAC)
    return CRTSetup(
        symbol=symbol,
        direction=direction,
        purge_type="HIGH" if direction == "SHORT" else "LOW",
        bias=bias,
        bias_score=score,
        key_level_high=round(crt_high, 8),
        key_level_low=round(crt_low, 8),
        crt_bar_time=live_crt.name.to_pydatetime(),
        purge_time=purge_row.name.to_pydatetime(),
        invalidation_level=round(inv_level, 8),
        purge_extreme=round(purge_extreme, 8),
        last_4h_high=round(float(purge_row["high"]), 8),
        last_4h_low=round(float(purge_row["low"]), 8),
        market_type=market_type,
        # 29.10: 4H'te "Key Level" = puani veren key level temasi (kl_* olcumleri); 1D/1W eski etiketler
        pd_array=(",".join(key_level_labels(score_features, pd_labels)) or None) if (timeframe or "").lower() in SCORE_V2_TFS
        else (",".join(pd_labels) if pd_labels else None),
        c2_closed=purge_j < (len(df_4h) - 1),
        color_opposite=not same_color,
        timeframe=timeframe,
        target_consumed=target_consumed,
        stop_breached=stop_breached,
        c2_reclaim=c2_reclaim_pct(live_crt, purge_row, direction),
        score_parts=score_parts,
        score_features=score_features,
    )


def build_rejected_setup(
    df_4h: pd.DataFrame,
    symbol: str,
    market_type: str,
    htf_bias: str,
    crt_bar_time,
    purge_time,
    direction: str,
    *,
    df_1d: Optional[pd.DataFrame] = None,
    timeframe: str = "4h",
    df_ltf: Optional[pd.DataFrame] = None,
) -> Optional[CRTSetup]:
    """detect_crt_setup(rejected=...) kaydindaki C1/C2 icin setup'i yeniden kur.

    Yalniz Setup Journal'in seviye/skor kaydi icindir; motor karari degildir.
    """
    try:
        df = df_4h.sort_index()
        live_i = int(df.index.get_loc(pd.Timestamp(crt_bar_time)))
        purge_j = int(df.index.get_loc(pd.Timestamp(purge_time)))
    except Exception:
        return None
    return _build_crt_setup(
        df, live_i, purge_j, direction, symbol, market_type, htf_bias,
        df_1d=df_1d, timeframe=timeframe, df_ltf=df_ltf,
    )


def _first_swept_side(
    df_ltf: Optional[pd.DataFrame],
    df_htf: pd.DataFrame,
    j: int,
    high_lvl: float,
    low_lvl: float,
) -> Optional[str]:
    """C2 (df_htf'in j. mumu) C1'in iki ucunu da deldiyse hangisini ONCE deldi: "high" | "low" | None.

    LTF'de C2 penceresindeki [C2 acilisi, sonraki HTF mumun acilisi) mumlar sirayla taranir.
    Iki ucu ayni LTF mumunda delen mumda sira mum renginden tahmin edilir (yesil: once dip,
    kirmizi: once tepe). LTF yoksa ya da C2 acilisini kapsamiyorsa None -- cagiran eski
    davranisa duser (24.10, US500 4H).
    """
    if df_ltf is None or df_ltf.empty:
        return None
    try:
        start = df_htf.index[j]
        end = df_htf.index[j + 1] if j + 1 < len(df_htf) else None
        if j > 0 and (start - df_htf.index[j - 1]) >= pd.Timedelta(hours=20):
            start = _fx_session.ltf_c2_start(start, 24.0)   # 30.11: Pazartesi FX C2'si (session.ltf_c2_start)
        ltf = df_ltf if df_ltf.index.is_monotonic_increasing else df_ltf.sort_index()
        if ltf.index[0] > start:
            return None
        win = ltf[ltf.index >= start]
        if end is not None:
            win = win[win.index < end]
        for h, lo, o, c in zip(win["high"].to_numpy(float) > high_lvl, win["low"].to_numpy(float) < low_lvl,
                               win["open"].to_numpy(float), win["close"].to_numpy(float)):
            if h and lo:
                return "low" if c >= o else "high"
            if h:
                return "high"
            if lo:
                return "low"
    except Exception:
        return None
    return None


def detect_crt_setup(
    df_4h: pd.DataFrame,
    symbol: str,
    market_type: str = "crypto",
    htf_bias: str = "NEUTRAL",
    df_1d: Optional[pd.DataFrame] = None,
    timeframe: str = "4h",
    df_ltf: Optional[pd.DataFrame] = None,
    rejected: Optional[list] = None,
    prefer: Optional[tuple] = None,
) -> Optional[CRTSetup]:
    """4H verisinde CRT pattern tespit et; en guncel purge'un (esitse en buyuk) C1'ini sec.

    Aday C1 mumlari: 4H/1D icin len-2 .. len-5, 1H icin len-2 .. len-8.
    Her aday icin purge/C2, C1'den SONRAKI CRT_PURGE_SEARCH (1-3) mum icinde
    aranir. Boylece purge hemen bir sonraki mum olmasa bile (ornegin araya
    kucuk bir "inside bar" girse de) daha BUYUK olan asil range mumu C1
    olarak yakalanabilir.

    Purge/C2: C1'in bir tarafini (SHORT'ta high, LONG'ta low) esik kadar asip ayni
    mumda C1 araligina GERI kapatan ilk mum. Bir mum tarafi asip geri kapatmadan
    (breakout) kaparsa o C1 gecersiz sayilir.

    IKI UC DA SUPURULDUYSE (24.10, kullanici karari): ayni C2 hem C1 high'ini hem low'unu
    delerse yon LTF'de ILK delinen uca gore secilir (`_first_swept_side`); sonra delinen uc o
    setup'in hedefidir, oteki yon CRT sayilmaz (`c2_second_sweep`). LTF sirayi veremiyorsa eski
    davranis: once HIGH (SHORT) denenir.

    C1 govdesi (30.09): C1_BODY_FILTER_TFS'te (4H) govdesi araligin C1_MIN_BODY_FRAC'indan (0.30)
    kucuk C1 elenir (`c1_weak`).

    C2 doji (02.11): C2_DOJI_FILTER_TFS'te (4H) KAPANMIS C2 doji ise elenir (`c2_doji`).

    Purge mum rengi (reversal, A kurali):
      - Sweep + iceri kapanis zorunlu.
      - C2 dogru renk (LONG yesil / SHORT kirmizi) VEYA doji (govde/range <= %10).
      - Guclu yanlis renk (doji degil) C1'i eler -- yalniz C2_COLOR_HARD_FILTER_TFS
        (4H/1H). 1D'de yanlis renk gecer, skorda base 0 alir (25.09).

    BAYATLIK KONTROLU: Purge mumundan ONCE araya giren bir mum, C1'in ilgili
    ekstremini (LONG'ta low, SHORT'ta high) HAM olarak (esik alti kucuk delme
    dahil) zaten delmisse, o taraftaki likidite onceden alinmis demektir; C1
    bayat/gecersiz sayilir ve daha guncel bir C1 tercih edilir.

    HEDEF TARAF GECERLILIGI: C1'in hedef (TP) tarafi, C1'den SONRAKI bir mum
    tarafindan zaten supurulmusse setup gecersizdir (hedef likidite tuketilmis):
      - SHORT (purge HIGH, TP = C1 low): C1'den sonra bir mumun low'u C1 low altina inmisse -> gecersiz.
      - LONG  (purge LOW,  TP = C1 high): C1'den sonra bir mumun high'i C1 high ustune cikmisse -> gecersiz.

    Birden fazla gecerli aday varsa once YASAYAN adaylar gelir -- hedefi tuketilmis
    (`target_consumed`) ya da purge/SL tarafi sonradan alinmis (`stop_breached`) aday, canli
    bir aday varken secilmez (18.09; oncesinde yalniz `target_consumed` boyle davraniyordu ve
    stopu yenmis eski bir C1 genis range'i sayesinde slotu saatlerce tutabiliyordu). Yasayanlar
    arasinda (22.10, kullanici karari) EN GUNCEL KAPANMIS purge'un adayi secilir; ayni C2'nin
    adaylari arasinda high-low mesafesi (range) en buyuk olan (esitlikte hacim, sonra en guncel C1).
    Kapanmamis C2'nin purge'u kapanmis bir adayin onune gecmez (mum kapaninca breakout olabilir).
    Eskiden range guncellikten once geliyordu: XAUUSD 1W 12.10 SHORT purge'u, C1 araligi daha
    genis olan 05.10 LONG adayi (skor 4) yuzunden C2 haftasi boyunca hic degerlendirilmedi.
    `prefer` = (yon, purge_time): bekleyen/aktif sinyalin CRT'si; aday hala listede ve canliysa
    her zaman secilir -- yeni purge kayitli sinyali `crt_replaced` ile silmesin (22.10).
    Hicbiri canli degilse yine en iyi olu aday donulur: kapiyi scanner kapatir,
    radar/Journal nedeni gosterir.
    `rejected` (liste verilirse): setup'a cevrilmeden elenen adaylar -- yalniz KAPANMIS C2 ve
    C1 ucu gercekten delinmisse -- {reason, direction, crt_bar_time, purge_time, setup} olarak
    eklenir. reason: c2_wrong_color / c2_breakout / c1_stale / range_atr / sweep_small / c1_weak / c2_doji /
    c2_second_sweep (C2 once oteki ucu supurdu) / not_selected (gecerliydi, baska aday secildi; `setup` dolu). Motor karari DEGISMEZ; Setup
    Journal bu adaylarin sonrasini izler (14.09).
    """
    df_4h = df_4h.sort_index()

    if len(df_4h) < 16:
        return None

    n = len(df_4h)
    atr = compute_atr(df_4h)
    # Tum marketlerde ayni CRT purge eşiği kullanilir (crypto ile birebir).
    purge_threshold = PURGE_THRESHOLD_PCT

    # (range, volume, live_i, setup) — en sonda en buyuk range'li aday secilir.
    candidates: list[tuple[float, float, int, CRTSetup]] = []

    c1_back = CRT_C1_LOOKBACK_1H if (timeframe or "").lower() == "1h" else CRT_C1_LOOKBACK
    # 1D'de C2 rengi hard filtre degil (25.09); yanlis renk skorda base 0 alir.
    color_hard = (timeframe or "4h").lower() in C2_COLOR_HARD_FILTER_TFS
    c1_body_hard = (timeframe or "4h").lower() in C1_BODY_FILTER_TFS
    c2_doji_hard = (timeframe or "4h").lower() in C2_DOJI_FILTER_TFS

    def _reject(reason: str, direction: str, c1_i: int, c2_i: int) -> None:
        # Yalniz KAPANMIS C2: forming mumun rengi/kapanisi fiyatla degisir (gurultu).
        if rejected is None or c2_i >= n - 1:
            return
        rejected.append({
            "reason": reason,
            "direction": direction,
            "crt_bar_time": df_4h.index[c1_i].to_pydatetime(),
            "purge_time": df_4h.index[c2_i].to_pydatetime(),
            "setup": None,
        })

    def _scan_purge(c1_i: int, crt_high: float, crt_low: float):
        """Purge/C2'yi C1'den sonraki 1-3 mum icinde ara (ilk gecerli purge/breakout durdurur).

        Donus (direction, purge_j, red, second): gecerli purge'de direction ve purge_j dolu. C1
        elendiyse red = (reason, direction, j): c2_breakout / c2_wrong_color / c1_stale / sweep_small.
        second = (direction, j): C2 iki ucu da supurdu ve bu yon SONRA supuruldu -- CRT degil (24.10).
        """
        # C1 ekstreminin purge'den ONCE (araya giren bir mumla) HAM olarak delinip
        # delinmedigini izle. Delinmisse o taraftaki likidite zaten alinmis demektir
        # ve C1 bayat/gecersiz sayilir (esik alti kucuk delmeler de dahil).
        pre_low_breach = False
        pre_high_breach = False
        raw_breach = None
        for j in range(c1_i + 1, min(c1_i + 1 + CRT_PURGE_SEARCH, n)):
            c2 = df_4h.iloc[j]
            c2_high = float(c2["high"])
            c2_low = float(c2["low"])
            c2_close = float(c2["close"])
            hi_lvl = crt_high * (1 + purge_threshold)
            lo_lvl = crt_low * (1 - purge_threshold)
            hi = c2_high > hi_lvl
            lo = c2_low < lo_lvl
            # Iki uc da delindi: yon ilk delinen uctan (24.10). Sira bilinmiyorsa eski davranis (HIGH once).
            first = _first_swept_side(df_ltf, df_4h, j, hi_lvl, lo_lvl) if (hi and lo) else None
            second = ("LONG", j) if first == "high" else (("SHORT", j) if first == "low" else None)
            if hi and first != "low":  # HIGH supuruldu
                # geri kapatti + (kirmizi veya doji) + high onceden delinmemis -> SHORT
                c2_state = _candle_state(c2)
                color_ok = c2_state in ("bearish", "doji") or not color_hard
                if (
                    c2_close <= crt_high
                    and color_ok
                    and not pre_high_breach
                ):
                    return "SHORT", j, None, second
                # asti / guclu yanlis renk / bayat -> C1 gecersiz
                if c2_close > crt_high:
                    reason = "c2_breakout"
                elif not color_ok:
                    reason = "c2_wrong_color"
                else:
                    reason = "c1_stale"
                return None, None, (reason, "SHORT", j), second
            if lo:    # LOW supuruldu
                # geri kapatti + (yesil veya doji) + low onceden delinmemis -> LONG
                c2_state = _candle_state(c2)
                color_ok = c2_state in ("bullish", "doji") or not color_hard
                if (
                    c2_close >= crt_low
                    and color_ok
                    and not pre_low_breach
                ):
                    return "LONG", j, None, second
                if c2_close < crt_low:
                    reason = "c2_breakout"
                elif not color_ok:
                    reason = "c2_wrong_color"
                else:
                    reason = "c1_stale"
                return None, None, (reason, "LONG", j), second
            # Bu mum esikli purge yapmadi; ama C1 ekstremini HAM olarak delmisse
            # ilgili taraf bayat sayilir (likidite onceden tuketilmis).
            if c2_low < crt_low:
                pre_low_breach = True
                raw_breach = raw_breach or ("LONG", j)
            if c2_high > crt_high:
                pre_high_breach = True
                raw_breach = raw_breach or ("SHORT", j)
        if raw_breach is not None:
            return None, None, ("sweep_small", raw_breach[0], raw_breach[1]), None
        return None, None, None, None

    for live_i in range(n - 2, n - c1_back - 1, -1):
        if live_i < 1 or live_i + 1 >= n:
            continue

        live_crt = df_4h.iloc[live_i]
        live_range = float(live_crt["high"] - live_crt["low"])
        live_atr = atr.iloc[live_i]
        if live_atr == 0 or live_range <= 0:
            continue

        crt_high = float(live_crt["high"])
        crt_low = float(live_crt["low"])
        crt_vol = float(live_crt["volume"])

        direction, purge_j, red, second = _scan_purge(live_i, crt_high, crt_low)

        live_ratio = live_range / live_atr
        if live_ratio < MIN_RANGE_ATR_RATIO or live_ratio > MAX_RANGE_ATR_RATIO:
            # Aralik ATR bandi disinda: yalniz gecerli bir purge olsaydi kaydet.
            if direction is not None:
                _reject("range_atr", direction, live_i, purge_j)
            continue

        # Karasiz C1 (govde < C1_MIN_BODY_FRAC x aralik) CRT sayilmaz (30.09).
        c1_weak = c1_body_hard and abs(float(live_crt["close"]) - float(live_crt["open"])) < C1_MIN_BODY_FRAC * live_range

        # C2 iki ucu da supurdu: SONRA supurulen yon CRT degil (24.10); Journal kontrol grubu olarak izler.
        if second is not None and not c1_weak:
            _reject("c2_second_sweep", second[0], live_i, second[1])

        if direction is None or purge_j is None:
            if red is not None:
                _reject(red[0], red[1], live_i, red[2])
            continue

        if c1_weak:
            _reject("c1_weak", direction, live_i, purge_j)
            continue

        # Kapanmis C2 doji ise CRT sayilmaz (02.11); forming C2'nin govdesi fiyatla degisir.
        if c2_doji_hard and purge_j < n - 1 and _candle_state(df_4h.iloc[purge_j]) == "doji":
            _reject("c2_doji", direction, live_i, purge_j)
            continue

        candidates.append((live_range, crt_vol, live_i, _build_crt_setup(
            df_4h, live_i, purge_j, direction, symbol, market_type, htf_bias,
            df_1d=df_1d, timeframe=timeframe, df_ltf=df_ltf, range_atr=live_ratio,
        ), purge_j))

    if not candidates:
        return None

    # Once hedefi duran aday (eski kural, degismedi); esitse stopu yenmemis olan; sonra kayitli
    # sinyalin CRT'si (`prefer`), en guncel KAPANMIS purge (22.10), en buyuk range, hacim, en guncel C1.
    # Iki elemeyi AYRI kademede tutmak sart: tek kademeye katlamak, hedefi tuketilmis genis adayin
    # stopu yenmis dar adayin onune gecmesine yol aciyordu.
    pref_dir, pref_ts = (prefer or (None, None))
    if pref_ts is not None:
        pref_ts = pd.Timestamp(pref_ts)
        pref_ts = pref_ts.tz_localize("UTC") if pref_ts.tzinfo is None else pref_ts.tz_convert("UTC")

    def _is_pref(c) -> bool:
        if pref_ts is None or c[3].direction != pref_dir or c[3].purge_time is None:
            return False
        pt = pd.Timestamp(c[3].purge_time)
        pt = pt.tz_localize("UTC") if pt.tzinfo is None else pt.tz_convert("UTC")
        return pt == pref_ts

    best = max(
        candidates,
        key=lambda c: (0 if c[3].target_consumed else 1, 0 if c[3].stop_breached else 1,
                       1 if _is_pref(c) else 0, c[4] if c[3].c2_closed else -1,
                       c[0], c[1], c[2]),
    )
    if rejected is not None:
        for c in candidates:
            if c is not best and c[3].c2_closed:
                rejected.append({
                    "reason": "not_selected",
                    "direction": c[3].direction,
                    "crt_bar_time": c[3].crt_bar_time,
                    "purge_time": c[3].purge_time,
                    "setup": c[3],
                })
    return best[3]


def check_cisd_confirmation(
    df_15m: pd.DataFrame,
    setup: CRTSetup,
    c2_hours: float = 4.0,
    *,
    cisd_only: bool = False,
    stop_frac: float = 1.0,
    extend_extreme: bool = False,
) -> Optional[CISDConfirmation]:
    """15M seviyeleri + (varsa) MSS kapanis onayi.

    Seviyeler MSS kirilimindan bagimsiz hesaplanir; cisd_time None olabilir
    (henuz onay yok). Scanner RR/tight_stop gibi filtreleri onaydan once uygular;
    no_cisd yalnizca filtreler gectikten sonra kullanilir.

    Iki aday (tek seviye, birlikte DEGIL): son swing VE dusen/yukselen blogun
    ILK mumu (CISD). Hangisi daha genis stop (dusuk RR) veriyorsa o baz alinir —
    entry, kirilim ve mss_ref_time ayni adaya aittir.

    SL = purge ucu, TP = CRT karsi seviye.

    `cisd_only` (01.10, 1W kullanici karari): MSS adayi yarismaz, giris daima CISD seviyesi (gecersizse None).
    `stop_frac` (01.10, 1W): SL = giris + stop_frac x (purge ucu - giris); 1.0 = purge ucu. Adayin gecerliligi
    ve onay yine purge ucuna gore (SL yalniz yakinlasir).
    `extend_extreme` (28.10, scanner LIQ_SWEEP kapisi): dip/tepe C2 penceresiyle sinirli degil, C2 acilisindan
    serinin sonuna kadar aranir -- C2'nin almadigi yakin likidite sonradan supurulunce CISD / MSS o yeni uctan
    hesaplanir. SL'yi cagiran `setup.purge_extreme` ile verir (yeni uc).
    """
    if len(df_15m) < 3:
        return None

    recent = df_15m.sort_index()
    if setup.crt_bar_time:
        crt_ts = pd.Timestamp(setup.crt_bar_time)
        if crt_ts.tzinfo is None:
            crt_ts = crt_ts.tz_localize("UTC")
        else:
            crt_ts = crt_ts.tz_convert("UTC")
        recent = recent[recent.index >= crt_ts]

    if len(recent) < 3:
        return None

    min_confirm_time: Optional[pd.Timestamp] = None
    if setup.purge_time:
        purge_ts = pd.Timestamp(setup.purge_time)
        if purge_ts.tzinfo is None:
            purge_ts = purge_ts.tz_localize("UTC")
        else:
            purge_ts = purge_ts.tz_convert("UTC")
        min_confirm_time = purge_ts

    if setup.direction == "LONG":
        return _check_bullish_cisd(
            recent, setup, min_confirm_time=min_confirm_time, c2_hours=c2_hours,
            cisd_only=cisd_only, stop_frac=stop_frac, extend_extreme=extend_extreme,
        )
    else:
        return _check_bearish_cisd(
            recent, setup, min_confirm_time=min_confirm_time, c2_hours=c2_hours,
            cisd_only=cisd_only, stop_frac=stop_frac, extend_extreme=extend_extreme,
        )


def _is_swing_high(df: pd.DataFrame, idx: int, span: int = SWING_PIVOT_BARS) -> bool:
    if idx - span < 0 or idx + span >= len(df):
        return False
    level = float(df.iloc[idx]["high"])
    left_max = float(df.iloc[idx - span:idx]["high"].max())
    right_max = float(df.iloc[idx + 1:idx + 1 + span]["high"].max())
    return level > left_max and level > right_max


def _is_swing_low(df: pd.DataFrame, idx: int, span: int = SWING_PIVOT_BARS) -> bool:
    if idx - span < 0 or idx + span >= len(df):
        return False
    level = float(df.iloc[idx]["low"])
    left_min = float(df.iloc[idx - span:idx]["low"].min())
    right_min = float(df.iloc[idx + 1:idx + 1 + span]["low"].min())
    return level < left_min and level < right_min


def _bar_time(df: pd.DataFrame, idx: int) -> datetime:
    return df.index[idx].to_pydatetime()


def _planned_rr(entry: float, sl: float, tp: float) -> float:
    risk = abs(float(entry) - float(sl))
    if risk <= 0:
        return -1.0
    return abs(float(tp) - float(entry)) / risk


def _pick_wider_stop(
    swing_level: float,
    swing_time: datetime,
    cisd_level: float,
    cisd_time: datetime,
    sl: float,
    tp: float,
    direction: str,
    cisd_only: bool = False,
) -> Optional[tuple[float, datetime, str]]:
    """Swing vs CISD blogu: gecerli ve daha iyi RR (daha dar stop) olan adayi don.

    Yuksek RR = entry SL'ye yakin. Iki aday da gecerliyse |entry-SL| daha
    kucuk olani sec (RR hala scanner MIN_RR ile elenir).
    LONG: entry SL ile TP arasinda, SL < entry < TP.
    SHORT: TP < entry < SL.
    Esit mesafede swing tercih edilir.

    Donen ucuncu deger KAZANAN modeldir ("mss" | "cisd") - UI'daki Entry Model
    sutunu icin. Eskiden bu bilgi kayboluyordu ve `CISDConfirmation.entry_model`
    dataclass varsayilani olarak her halukarda "cisd" kaliyordu; yani MSS ile
    girilen islemler de "cisd" yaziliyordu.
    """
    def _ok(level: float) -> bool:
        if direction == "LONG":
            return sl < level < tp
        return tp < level < sl

    cisd_ok = _ok(cisd_level)
    if cisd_only:  # 01.10, 1W: MSS yarismaz
        return (float(cisd_level), cisd_time, "cisd") if cisd_ok else None
    swing_ok = _ok(swing_level)
    if not swing_ok and not cisd_ok:
        return None
    if swing_ok and not cisd_ok:
        return float(swing_level), swing_time, "mss"
    if cisd_ok and not swing_ok:
        return float(cisd_level), cisd_time, "cisd"
    if abs(float(cisd_level) - float(sl)) < abs(float(swing_level) - float(sl)):
        return float(cisd_level), cisd_time, "cisd"
    return float(swing_level), swing_time, "mss"


def _price_eq(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= 1e-12


def _is_equal_plateau_high(
    df: pd.DataFrame, idx: int, span: int = SWING_PIVOT_BARS,
) -> bool:
    """idx esit-high run'unun sag kenari ve dis komsular kati daha alçak."""
    if idx <= 0 or idx + 1 >= len(df):
        return False
    level = float(df.iloc[idx]["high"])
    if _price_eq(float(df.iloc[idx + 1]["high"]), level):
        return False
    left = idx
    while left - 1 >= 0 and _price_eq(float(df.iloc[left - 1]["high"]), level):
        left -= 1
    # En az 3 mumluk plato (2+ esit komsu). 2 mumluk durak fractal'e birakilir.
    if idx - left + 1 < 3:
        return False
    if left - span < 0 or idx + span >= len(df):
        return False
    left_max = float(df.iloc[left - span:left]["high"].max())
    right_max = float(df.iloc[idx + 1:idx + 1 + span]["high"].max())
    return level > left_max and level > right_max


def _is_equal_plateau_low(
    df: pd.DataFrame, idx: int, span: int = SWING_PIVOT_BARS,
) -> bool:
    """idx esit-low run'unun sag kenari ve dis komsular kati daha yuksek."""
    if idx <= 0 or idx + 1 >= len(df):
        return False
    level = float(df.iloc[idx]["low"])
    if _price_eq(float(df.iloc[idx + 1]["low"]), level):
        return False
    left = idx
    while left - 1 >= 0 and _price_eq(float(df.iloc[left - 1]["low"]), level):
        left -= 1
    if idx - left + 1 < 3:
        return False
    if left - span < 0 or idx + span >= len(df):
        return False
    left_min = float(df.iloc[left - span:left]["low"].min())
    right_min = float(df.iloc[idx + 1:idx + 1 + span]["low"].min())
    return level < left_min and level < right_min


def _is_mss_swing_high(df: pd.DataFrame, idx: int) -> bool:
    """MSS swing: klasik 1-bar fractal VEYA esit-tepe platosu."""
    return _is_swing_high(df, idx) or _is_equal_plateau_high(df, idx)


def _is_mss_swing_low(df: pd.DataFrame, idx: int) -> bool:
    """MSS swing: klasik 1-bar fractal VEYA esit-dip platosu."""
    return _is_swing_low(df, idx) or _is_equal_plateau_low(df, idx)


def _last_swing_high_before(
    df: pd.DataFrame, idx: int,
) -> Optional[tuple[float, datetime]]:
    """idx'ten (dip) ONCEKI son swing high: (high, mum_zamani).

    MSS yapisi 1: dip'e giden son dusus baginin fractal / esit-tepe platosu.
    Pivot yoksa fallback [0, idx) max high. CISD blogu (yapi 2) ayri hesaplanir.
    """
    for j in range(idx - 1, -1, -1):
        if _is_mss_swing_high(df, j):
            return float(df.iloc[j]["high"]), _bar_time(df, j)
    if idx > 0:
        j = int(df.iloc[:idx]["high"].values.argmax())
        return float(df.iloc[j]["high"]), _bar_time(df, j)
    return None


def _last_swing_low_before(
    df: pd.DataFrame, idx: int,
) -> Optional[tuple[float, datetime]]:
    """idx'ten (tepe) ONCEKI son swing low: (low, mum_zamani).

    MSS yapisi 1: tepeye giden son yukselis baginin fractal / esit-dip platosu.
    Pivot yoksa fallback [0, idx) min low. CISD blogu (yapi 2) ayri hesaplanir.
    """
    for j in range(idx - 1, -1, -1):
        if _is_mss_swing_low(df, j):
            return float(df.iloc[j]["low"]), _bar_time(df, j)
    if idx > 0:
        j = int(df.iloc[:idx]["low"].values.argmin())
        return float(df.iloc[j]["low"]), _bar_time(df, j)
    return None


def _strong_break_margin(df: pd.DataFrame, idx: int, level: float) -> float:
    start = max(0, idx - CISD_MARGIN_LOOKBACK + 1)
    window = df.iloc[start:idx + 1]
    avg_range = 0.0
    if not window.empty:
        avg_range = float((window["high"] - window["low"]).mean())
    pct_margin = abs(level) * CISD_STRONG_CLOSE_PCT
    range_margin = avg_range * CISD_STRONG_CLOSE_RANGE_MULT
    return max(pct_margin, range_margin, 1e-8)


def _as_utc_ts(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def _c2_extreme_iloc(
    work: pd.DataFrame,
    purge_time,
    direction: str,
    c2_hours: float = 4.0,
    extend: bool = False,
) -> Optional[int]:
    """4H purge (C2) mum araligindaki 15M ekstreminin work iloc'u.

    SHORT: C2 icindeki max high mumu; LONG: C2 icindeki min low mumu.
    Boylece C2 sonrasi yeni HH/LL MSS referansini kaydiramaz.
    `extend` (28.10): C2 acilisindan serinin sonuna kadar (yakin likidite C2'den sonra supuruldu).
    """
    if purge_time is None or work is None or work.empty:
        return None
    start = _as_utc_ts(purge_time)
    end = start + pd.Timedelta(hours=c2_hours)
    start = _fx_session.ltf_c2_start(start, c2_hours)   # 30.11: Pazartesi FX C2'si Pazar acilis oncesi barlardan
    seg = work[(work.index >= start) & ((work.index < end) | extend)]
    if seg.empty:
        return None
    if direction == "LONG":
        j = int(seg["low"].values.argmin())
    else:
        j = int(seg["high"].values.argmax())
    loc = work.index.get_loc(seg.index[j])
    if isinstance(loc, slice):
        return int(loc.start)
    if isinstance(loc, (list, tuple)) or getattr(loc, "size", 1) != 1:
        return int(loc[0])
    return int(loc)


def _check_bullish_cisd(
    df: pd.DataFrame,
    setup: CRTSetup,
    min_confirm_time: Optional[pd.Timestamp] = None,
    c2_hours: float = 4.0,
    cisd_only: bool = False,
    stop_frac: float = 1.0,
    extend_extreme: bool = False,
) -> Optional[CISDConfirmation]:
    """15M bullish onay: swing vs bearish blog (CISD), tek aday (genis stop).

    - Dip = 4H C2 purge araligindaki 15M min low (C2 sonrasi yeni LL sayilmaz).
    - CISD: C2 ekstreminden ONCEKI dusus blogunun ILK acilisi (yukari kapanan mum bitirir).
    - Swing: o dipten ONCEKI son swing high (esit tepe platosu dahil).
    - Entry + kirilim + ref = daha genis stop veren aday.
    """
    work = df.sort_index()
    if len(work) < 3:
        return None

    # Dip: C2 (4H purge) icindeki 15M ekstrem; yoksa eski fallback (purge sonrasi min).
    low_iloc = _c2_extreme_iloc(work, setup.purge_time, "LONG", c2_hours=c2_hours, extend=extend_extreme)
    if low_iloc is None:
        if min_confirm_time is not None:
            cand = work[work.index > min_confirm_time]
        else:
            cand = work
        if len(cand) < 1:
            return None
        low_pos_in_cand = int(cand["low"].values.argmin())
        low_iloc = (len(work) - len(cand)) + low_pos_in_cand

    # Dusus blogunu bul. Likiditeyi supuren mum KENDISI temiz bir dusus govdesi
    # ise (genis wick'li doji degil) CISD delivery'sinin basladigi yer odur;
    # bloga dahil edilir (acilisi = CISD seviyesi). Aksi halde (doji / wick
    # rejection) ondan ONCEKI dusus blogu alinir.
    # Blogun basini ters yonde KAPANAN ilk mum bitirir -- govdesi %10'un altinda
    # (doji) olsa bile (25.09, US100 1D: 24.09 10:00 TSI yesil %9.7 govdeli mum
    # blogu bolmedigi icin CISD 30450'ye kaymisti, dogrusu 11:00 acilisi 30264).
    # Ayni renkli doji blogu BOLMEZ (GBPCHF 07.09: 06:00/07:00 TSI yesil dojiler
    # yukselis blogunun icindeydi, ilk mum 04:00).
    run_end = low_iloc if _is_bear_body(work.iloc[low_iloc]) else low_iloc - 1
    while run_end >= 0 and not _is_bear_body(work.iloc[run_end]):
        run_end -= 1
    if run_end < 0:
        return None
    run_start = run_end
    while run_start - 1 >= 0 and not _closes_up(work.iloc[run_start - 1]):
        run_start -= 1

    # Serinin ILK (en yuksek acilisli) mumunun acilisi = CISD seviyesi.
    cisd_level = float(work.iloc[run_start]["open"])

    # Swing adayi: C2 dip ekstreminden ONCEKI son swing high (plato dahil).
    swing = _last_swing_high_before(work, low_iloc)
    if swing is None and not cisd_only:
        return None
    mss_level, mss_ref_time = swing if swing is not None else (None, None)

    sl = round(setup.purge_extreme, 8)
    tp = round(setup.key_level_high, 8)
    cisd_ref_time = _bar_time(work, run_start)

    picked = _pick_wider_stop(
        mss_level, mss_ref_time, cisd_level, cisd_ref_time, sl, tp, "LONG", cisd_only=cisd_only,
    )
    if picked is None:
        return None
    break_level, mss_ref_time, entry_model = picked
    entry = round(break_level, 8)
    # 01.10 (1W): SL girisle purge ucu arasinin `stop_frac`'i; 1.0 = purge ucu (eski davranis birebir).
    stop = sl if stop_frac >= 1.0 else round(entry + stop_frac * (sl - entry), 8)

    confirm_time: Optional[datetime] = None
    # Dipten sonra break_level USTUNDE kapatan ilk mum -> onay.
    # Strong-close margin gecici olarak kapali (FX'te onayi geciktirip CRT%60 ile catisiyordu).
    for i in range(low_iloc, len(work)):
        cur = work.iloc[i]
        if min_confirm_time is not None and cur.name <= min_confirm_time:
            continue
        # margin = _strong_break_margin(work, i, break_level)
        # if float(cur["close"]) > break_level + margin:
        if float(cur["close"]) > break_level:
            confirm_time = cur.name.to_pydatetime()
            break

    return CISDConfirmation(
        entry_price=entry,
        stop_loss=stop,
        take_profit=tp,
        invalidation_level=setup.invalidation_level,
        cisd_price=round(break_level, 8),
        cisd_time=confirm_time,
        mss_ref_time=mss_ref_time,
        entry_model=entry_model,
        cisd_level=round(float(cisd_level), 8),
        mss_level=round(float(mss_level), 8) if mss_level is not None else None,
    )


def _check_bearish_cisd(
    df: pd.DataFrame,
    setup: CRTSetup,
    min_confirm_time: Optional[pd.Timestamp] = None,
    c2_hours: float = 4.0,
    cisd_only: bool = False,
    stop_frac: float = 1.0,
    extend_extreme: bool = False,
) -> Optional[CISDConfirmation]:
    """15M bearish onay: swing vs bullish blog (CISD), tek aday (genis stop).

    - Tepe = 4H C2 purge araligindaki 15M max high (C2 sonrasi yeni HH sayilmaz).
    - CISD: C2 ekstreminden ONCEKI yukselis blogunun ILK acilisi (asagi kapanan mum bitirir).
    - Swing: o tepeden ONCEKI son swing low (esit dip platosu dahil).
    - Entry + kirilim + ref = daha genis stop veren aday.
    """
    work = df.sort_index()
    if len(work) < 3:
        return None

    # Tepe: C2 (4H purge) icindeki 15M ekstrem; yoksa eski fallback.
    high_iloc = _c2_extreme_iloc(work, setup.purge_time, "SHORT", c2_hours=c2_hours, extend=extend_extreme)
    if high_iloc is None:
        if min_confirm_time is not None:
            cand = work[work.index > min_confirm_time]
        else:
            cand = work
        if len(cand) < 1:
            return None
        high_pos_in_cand = int(cand["high"].values.argmax())
        high_iloc = (len(work) - len(cand)) + high_pos_in_cand

    # Yukselis blogunu bul. Likiditeyi supuren mum KENDISI temiz bir yukselis
    # govdesi ise (genis wick'li doji degil) CISD delivery'sinin basladigi yer
    # odur; bloga dahil edilir (acilisi = CISD seviyesi). Aksi halde (doji /
    # wick rejection) ondan ONCEKI yukselis blogu alinir.
    # Blogun basini ters yonde KAPANAN ilk mum bitirir (doji olsa bile, 25.09);
    # ayni renkli doji blogu BOLMEZ (GBPCHF 07.09). Bkz. _check_bullish_cisd.
    run_end = high_iloc if _is_bull_body(work.iloc[high_iloc]) else high_iloc - 1
    while run_end >= 0 and not _is_bull_body(work.iloc[run_end]):
        run_end -= 1
    if run_end < 0:
        return None
    run_start = run_end
    while run_start - 1 >= 0 and not _closes_down(work.iloc[run_start - 1]):
        run_start -= 1

    # Serinin ILK (en dusuk acilisli) mumunun acilisi = CISD seviyesi.
    cisd_level = float(work.iloc[run_start]["open"])

    # Swing adayi: C2 tepe ekstreminden ONCEKI son swing low (plato dahil).
    swing = _last_swing_low_before(work, high_iloc)
    if swing is None and not cisd_only:
        return None
    mss_level, mss_ref_time = swing if swing is not None else (None, None)

    sl = round(setup.purge_extreme, 8)
    tp = round(setup.key_level_low, 8)
    cisd_ref_time = _bar_time(work, run_start)

    picked = _pick_wider_stop(
        mss_level, mss_ref_time, cisd_level, cisd_ref_time, sl, tp, "SHORT", cisd_only=cisd_only,
    )
    if picked is None:
        return None
    break_level, mss_ref_time, entry_model = picked
    entry = round(break_level, 8)
    # 01.10 (1W): SL girisle purge ucu arasinin `stop_frac`'i; 1.0 = purge ucu (eski davranis birebir).
    stop = sl if stop_frac >= 1.0 else round(entry + stop_frac * (sl - entry), 8)

    confirm_time: Optional[datetime] = None
    # Tepeden sonra break_level ALTINDA kapatan ilk mum -> onay.
    # Strong-close margin gecici olarak kapali (FX'te onayi geciktirip CRT%60 ile catisiyordu).
    for i in range(high_iloc, len(work)):
        cur = work.iloc[i]
        if min_confirm_time is not None and cur.name <= min_confirm_time:
            continue
        # margin = _strong_break_margin(work, i, break_level)
        # if float(cur["close"]) < break_level - margin:
        if float(cur["close"]) < break_level:
            confirm_time = cur.name.to_pydatetime()
            break

    return CISDConfirmation(
        entry_price=entry,
        stop_loss=stop,
        take_profit=tp,
        invalidation_level=setup.invalidation_level,
        cisd_price=round(break_level, 8),
        cisd_time=confirm_time,
        mss_ref_time=mss_ref_time,
        entry_model=entry_model,
        cisd_level=round(float(cisd_level), 8),
        mss_level=round(float(mss_level), 8) if mss_level is not None else None,
    )


def check_signal_invalidation(
    current_price: float,
    direction: str,
    invalidation_level: float,
    entry_price: float,
) -> bool:
    """Fiyat CRT mumunun %60'ini (purge tarafindan) gecti mi?

    LONG: entry alttan, fiyat %60'in ustune cikarsa → expired
    SHORT: entry ustten, fiyat %60'in altina duserse → expired
    Entry zaten %60'in diger tarafindaysa (edge case) → False.
    """
    if direction == "LONG":
        if entry_price >= invalidation_level:
            return False
        return current_price > invalidation_level
    else:
        if entry_price <= invalidation_level:
            return False
        return current_price < invalidation_level


def check_breakeven(
    current_price: float,
    direction: str,
    entry_price: float,
) -> bool:
    """Expired sinyal breakeven mi? Fiyat %60'i gecip entry seviyesine geri dondu mu?

    LONG expired: fiyat yukarı geçmişti, şimdi entry'ye geri indi mi?
    SHORT expired: fiyat aşağı geçmişti, şimdi entry'ye geri çıktı mı?
    """
    if direction == "LONG":
        return current_price <= entry_price
    else:
        return current_price >= entry_price


def check_tp_sl_hit(
    current_price: float,
    direction: str,
    take_profit: float,
    stop_loss: float,
) -> Optional[str]:
    """TP veya SL'ye ulaşılıp ulaşılmadığını kontrol et.

    Returns: 'hit_tp', 'hit_sl', veya None.
    """
    if direction == "LONG":
        if current_price >= take_profit:
            return "hit_tp"
        if current_price <= stop_loss:
            return "hit_sl"
    else:
        if current_price <= take_profit:
            return "hit_tp"
        if current_price >= stop_loss:
            return "hit_sl"
    return None
