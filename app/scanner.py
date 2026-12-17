"""Market tarayici - BingX WebSocket event-driven, limit-order giris modeli.

Sinyal yasam dongusu:
1. HTF CRT + LTF MSS kapanisi -> waiting_entry
   (C2 kapanmadan waiting/fill YOK; pending + radar `c2_open`)
2. CISD/MSS onay MUMUNDAN SONRAKI LTF mumu KAPANDIGINDA entry retest
   (mum SL'ye gitmediyse) -> active. Forming mumda fill YOK.
3. Entry dolmadan CRT mumunun %60'i gecilirse waiting silinir (invalidated)
4. Entry dolmadan TP'ye ulasilirsa waiting silinir (missed)
5. Entry dolmadan SL gecilirse waiting silinir (past_sl)
6. Retest aninda skor < 7 ise sonradan fill/active yok (firsat kacti)
7. Aktif koruma:
   - 4H: +1R -> BE; trail TP %50 veya +1.5R
   - 1D/1H: trail TP yolunun %75'i (1s/5m gurultusu 1R'yi yer)
   - Trail SL, MFE'yi yapan LTF mumunda kesilmez (karsi iğne)

Olaylar market_data (BingX WS) tarafindan tetiklenir:
  - on_candle_closed -> setup / CISD + kapanis fill
  - on_price_update -> yalnizca aktif TP/SL/trail (fill yok)
run_scan() ise manuel tetikleme / REST mutabakati icin ayni mantigi calistirir.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import BOOTSTRAP_LIMITS, SESSION_1H_BARS, W1_ENABLED
from app.crt_engine import (
    CRTSetup,
    check_cisd_confirmation,
    check_signal_invalidation,
    check_smt_divergence,
    ltf_liquidity_beyond,
    smt_level_features,
    compute_daily_bias,
    compute_ict_bias,
    htf_bias_with_age,
    compute_weekly_bias,
    compute_monthly_bias,
    daily_to_weekly_bars,
    detect_crt_setup,
    detect_displacement_fvg,
    detect_ltf_bpr,
    detect_ltf_ifvg,
    detect_ltf_ifvgs,
    CISD_STRONG_DISP,
    MIN_IFVG_GAP_RANGE_FRAC,
    SCORE_V2_TFS,
    SCORE_CAP_V2,
    base_score_cap,
)
from app.database import async_session
from app.event_log import record_event
from app.exchange import (
    correlated_symbol,
    fetch_ohlcv,
    fetch_ohlcv_deep,
    from_display_symbol,
    get_active_markets,
    get_d1h_markets,
    get_h1_markets,
    get_h1_symbols_flat,
    get_w1_markets,
    is_d1_alt,
    is_session_symbol,
    is_w1_symbol,
    market_of,
    to_display_symbol,
)
from app.models import PotentialNotice, SetupJournal, Signal
from app import setup_journal as journal
from app import session as fx_session
from app.telegram import is_configured as tg_configured
from app.telegram import send_signal_active, send_signal_partial, send_signal_result
from app.telegram import (
    format_potential_crt, format_potential_filled, format_potential_lowq, format_potential_result,
    format_potential_waiting, send_potential_cancel, send_signal_potential, send_signal_entry_moved, send_signal_waiting, send_text,
)
from app.telegram import send_signal_void
from app.crt_engine import build_rejected_setup

log = logging.getLogger(__name__)

MIN_RR_RATIO = 2.0          # Varsayilan (metal/oil/index vb.)
CRYPTO_MIN_RR_RATIO = 2.0   # Kripto: 1:2 alti acilmaz
FX_MIN_RR_RATIO = 2.0       # FX: 1:2
MIN_QUALITY_SCORE = 7  # 7 alti sinyal acilmaz (SMT bonusu sonrasi skor)
SMT_QUALITY_BONUS = 2  # Korele parite ile 15M SMT divergence varsa +2
# 24.10 (kullanici karari): 4H ALTCOIN SMT bonusu +2 -> +1. Journal (29.09+, zamaninda gorulen, RR >= 2, TP once mi
# SL once mi): SMT'li setup ayni skor bandinda -0.63 R/setup kotu, iki yarida da (-0.97 / -0.17), altcoin -0.60.
# FX / BTC-ETH ve 1D/1W'de +2 kalir. Replay yapilmadi (kullanici karari). IZLEME "SMT +2 — segment bazinda".
# 29.10 (kullanici karari): +1 -> 0. Karar bandinda (SMT haric skor 6) SMT'li altcoin %48 / SMT'siz %69 TP once (40 / 103
# cozulmus, p 0.01; iki yarida, RR >= 2'de ve 02.10+ taze veride ayni yon; dolum R -0.51 / +0.08). SMT'nin belirleyici
# oldugu 3 gercek sinyal 3 SL. Puan 0 iken SMT yalniz OLCULUR (`features.smt_div`); smt_pair yazilmaz, arayuzde gorunmez.
SMT_ALT_4H_BONUS = 0
# 29.11 (kullanici karari): 4H'te SMT puani HER sembolde 0 -- 4H artik yalniz kripto sinyal aciyor (FX 29.11 kapandi), altcoin
# zaten 0; puan yalniz BTC<->ETH'te calisiyordu (iki ayda 4 setup). Olcum `features.smt_div` ile surer; tavan 10'a yeni
# kalem (guclu C2 donusu +1) girdi. 1D'de FX / BTC-ETH +2 kalir (tavan 10 icinde).
SMT_4H_BONUS = 0
_SMT_MAJORS = frozenset({"BTCUSDT", "ETHUSDT"})
MAX_QUALITY_SCORE = 11  # baz tavan 9 + SMT 2


# 11.11 (kullanici karari): 1D'ye altcoinler eklendi -- SMT puani orada da 0 (4H altcoin bulgusu; 1D altcoin verisi yok,
# olcum `features.smt_div` ile surer). 1W'de altcoin yok.
SMT_ALT_1D_BONUS = 0


def smt_bonus_for(strategy: str | None, symbol: str | None, market: str | None) -> int:
    """SMT bulunursa eklenecek puan: 4H hepsi 0 (29.11; altcoin 29.10), 1D altcoin 0 (11.11), digerleri +2. Sembol ham ya da
    gorunum adi."""
    if (strategy or "4h") == "4h":
        return SMT_4H_BONUS
    sym = (symbol or "").upper().replace("-", "").replace(".P", "")
    if (market or "").lower() == "crypto" and sym not in _SMT_MAJORS:
        if (strategy or "4h") == "4h":
            return SMT_ALT_4H_BONUS
        if strategy == STRATEGY_1D:
            return SMT_ALT_1D_BONUS
    return SMT_QUALITY_BONUS
# 4H yeni skor tablosu (29.10, crt_engine.SCORE_V2_TFS): her setupa +1 veren C2 kapali kalemi kalkti -> esik 7 -> 6
# (ayni sinyal kumesi), tavan 9, SMT ile 11. Kume muafiyeti de bir asagi (9 -> 8), sinir skor kapisi kapali.
MIN_QUALITY_SCORE_4H = 6
# 11.11 (kullanici karari): 1D de yeni tabloda (key level temasi + CISD mumu guclu; C2 kapali / PD x3 kalkti) -> esik 6.
MIN_QUALITY_SCORE_1D = 6
CLUSTER_EXEMPT_MIN_SCORE_1D = 8
CLUSTER_EXEMPT_MIN_SCORE_4H = 8
# 1W-4H (28.09): 1D bias (+2) ve 1W uyumu (+1) yerine aylik bias (+2); tavan 8, esik 6.
MIN_QUALITY_SCORE_1W = 6
MAX_QUALITY_SCORE_1W = 10  # baz tavan 8 + SMT 2
PREMIUM_QUALITY_SCORE = 11  # yalnizca 11 = Premium

# CRT %60 invalidation ("fiyat bizi almadan kacti" kontrolu).
#
# KAPALI (10.09.2026): fiyat %60 seviyesini gectikten SONRA entry'ye geri donup
# TP'ye gidebiliyor. Kronoloji kontrolu yalnizca "fill breach'ten once" halini
# kurtariyordu; ters sira (once breach, sonra fill) eleniyordu.
#
# True yapmak kurali eski haliyle geri getirir. Bayrak uc uygulama noktasini
# birden yonetir - setup olusturma, pending iptali, waiting iptali; yalnizca
# birini kapatmak tutarsiz olurdu (sinyal dogar, sonra beklerken ayni kuralla
# olurdu).
#
# Bilinen yan etki: %60'i gecip donmeyen setuplar artik `waiting`'de asili
# kalir ve acik sinyal kotasi ile kume limitini isgal eder.
REQUIRE_CRT_MID_INVALIDATION = False

# 1D bias (Swing structure + ICT): ayni yon veya NEUTRAL acilir.
# LONG=BULLISH/NEUTRAL, SHORT=BEARISH/NEUTRAL. Karsi yon -> bias_mismatch.
REQUIRE_HTF_BIAS_ALIGN = True

# Ayni yonde asiri yigin: YALNIZCA CRYPTO. Acik (waiting/active) + son N saatte
# olusan kripto sinyal limiti. FX/metal/oil/index bu limite dahil degil.
# BTC/ETH majors cluster'a takilmaz; her kosulda waiting/active olabilir.
# Altlar: ayni yonde en fazla 2 (STRATEGY_CFG). BTC/ETH muaf.
MAX_SAME_DIRECTION_OPEN = 2
MAX_SAME_DIRECTION_RECENT = 2
CLUSTER_WINDOW_HOURS = 4
CLUSTER_MARKET = "crypto"
CLUSTER_EXEMPT_SYMBOLS = frozenset({"BTCUSDT.P", "ETHUSDT.P"})
SAME_SETUP_EXEMPT = CLUSTER_EXEMPT_SYMBOLS   # 12.12: "ayni setup" limitinde BTC/ETH muaf (BingX auto_trader.MAJORS ile ayni)
# Skoru bu degerin ALTINDA olmayan setup kume limitine takilmaz.
# SMT'siz skor tavani 9, SMT bonusu +2. Yani 9 => "mukemmel baz skor VEYA
# SMT'li" (08.09 4H evreninde 40 setupta 8); 10 olsaydi yalnizca SMT'liler
# gecerdi (40'ta 1) ve kume limitine takilan ADA/BNB/TAO/XRP -- hepsi tam 9 --
# yine bloklu kalirdi.
# Muaf setup limiti DELER ama sayima DAHILDIR: kotayi doldurur, boylece
# siradan setuplar icin koruma calismaya devam eder.
CLUSTER_EXEMPT_MIN_SCORE = 9

# Ayni setup tek islem (28.10, kullanici karari): kriptoda ayni strateji + yon + C1 + C2 mumundan (crt_bar_time +
# purge_time) BASKA sembolde sinyal varsa (bekleyen, aktif ya da kapanmis) yeni sinyal acilmaz -- ilk kaydedilen
# kazanir. Vaka: LINK 4H #181 ve ETH 4H #182, ikisi de 26.10 19:00 TSI C1'li ayni LONG setup, ikisi de SL. Kume limiti
# bunu yakalamiyordu (ETH muaf, kota 2). Muafiyet YOK (BTC/ETH ve yuksek skor dahil). Dolmadan silinen sinyal
# tablodan gittigi icin engellemez. FX/metal/endeks/petrol etkilenmez. False eski davranis.
SAME_SETUP_ONE_TRADE = True
# 02.12 (kullanici, "sinyalleri kacirmayalim" -- ETH 1D SHORT skor 7 RR 6.05, yerleri once kaydedilen XLM / ICP
# (skor 7, RR 3.6-3.7) almisti): kota doluyken yeni setup, kopyalarin DOLMAMIS (pending / waiting, entry_filled_time
# bos) en zayifindan iyiyse (once skor, esitlikte RR) onun yerini alir -- zayif kopya silinir (`same_setup_swap`,
# kalici silme: geri donup yer kapmaca olmasin), WAITING mesajina "CANCELLED" reply gider. Dolmus / kapanmis kopya
# yerinden edilmez. False = 28.10 kurali (ilk kaydedilen kazanir).
SAME_SETUP_BEST_WINS = True

# 03.12 (kullanici): kume limiti ve "ayni setup" limiti yalniz DOLMUS islemleri sayar. Eskiden bekleyen sinyal de yer
# tutuyordu: XLM + ICP 1D SHORT yerleri aldi, XLM hic dolmadan silindi, ATOM / RENDER siraya giremedi. Artik waiting
# sinyal yer tutmaz; limit kayit aninda (dolu kota) ve DOLUM aninda (`_fill_limit_gate`) bakilir, kota doluysa bekleyen
# silinir (CANCELLED). Yer degistirme (SAME_SETUP_BEST_WINS) bu bayrakla calismaz -- gerek kalmadi. False = eski kural.
LIMIT_COUNTS_FILLED_ONLY = True
# 12.12 (kullanici: "motor ve BingX ayni olsun, 3'e cikaralim, skor sirasi olsun"): "ayni setup" limiti BEKLEYEN + dolmus
# kopyalari sayar (LIMIT_COUNTS_FILLED_ONLY yalniz kume + korele kapisinda kalir); kota (1D 3) doluyken yeni setup dolmamis en
# zayif kopyadan kesin iyiyse (skor, esitlikte RR) onun yerini alir (SAME_SETUP_BEST_WINS), dolmus / kapanmis kopya yerinden
# edilmez. BTC/ETH muaf (SAME_SETUP_EXEMPT: kotaya girmez, kota doluyken de acilir). BingX (auto_trader) birebir ayni kural.
SAME_SETUP_COUNTS_PENDING = True

# Yakin asil likidite alinmadan giris yok (28.10, kullanici karari): C2'nin uc'unun hemen otesinde (<= LIQ_NEAR_MAX_ATR
# x HTF ATR) alinmamis swing / esit dip-tepe varsa (`crt_engine.liquidity_beyond_purge`) C2 asil likiditeyi almadan
# donmus demektir -- MSS/CISD "sahte" sayilir, sinyal acilmaz (radar/Journal `liq_unswept`). Setup izlenmeye devam
# eder: fiyat C2'den sonra o seviyeyi delerse dip/tepe yeni uca tasinir (SL = yeni uc), CISD / MSS / bolge o uctan
# yeniden hesaplanir (`check_cisd_confirmation(extend_extreme=True)`), TP ayni (C1'in karsi ucu); retest gelirse islem.
# Vaka: LINK 4H #181 -- C2 dibi 11.246, 12 tick altinda 24.10'un alinmamis 4H swing dibi 11.234; C3 onu supurup
# (11.223) SL'yi aldi, fiyat TP'ye gitti. Yeni kuralla: CISD 11.292, RR 3.6, retest + TP. Journal 29.09-28.10: bu
# gruba (4H RR >= 2) 47 setup; dolan islemlerde sistematik kotu degildi -- kazanc beklentisi yeniden giristen.
LIQ_SWEEP_REQUIRED_TFS = frozenset({"4h", "1d", "1w"})
LIQ_NEAR_MAX_ATR = 0.10
# 13.11 (kullanici karari, XLM 1D #211 -- C2 dibi 0.14233, 0.17 ATR altinda 10.11 18:00 TSI'nin alinmamis 1H dibi
# 0.14082; HTF fraktali onu goremiyordu): ayni kapi LTF'teki asil likiditeye de bakar -- C2 ucunun <= 0.25 ATR
# otesinde alinmamis buyuk LTF swing'i (her yanda 5 mum, `crt_engine.ltf_liquidity_beyond`). Esik XLM'i yakalayan en
# kucuk deger; 0.5 cok setup'i bekletir. Veri karari desteklemiyordu (4H/15m 62 setup: <= 0.25 %60 vs taban %55).
LTF_LIQ_SWEEP_ENABLED = True
LTF_LIQ_NEAR_MAX_ATR = 0.25
# 01.12 (kullanici karari, "cok az sinyal"): LTF kismi 1D'de KAPALI -- Journal 1D 13.11-30.11: esigi gecen (skor, RR >= 2,
# bias ters degil) liq_unswept setuplarin neredeyse hepsini LTF kismi eliyordu, 11/11 TP once (2 dolup TP, SL yok). HTF kismi
# (LIQ_NEAR_MAX_ATR) 1D'de surer. Olcum surer: `ltf_liq_atr` her stratejide yazilir, kapiya yalniz burada sayilir.
# 01.12 (ayni gun, kullanici): 4H'te de KAPALI -- LTF kismi hicbir stratejide kapi degil (1W zaten kapali); HTF kismi
# 4H/1D'de surer. Geri acmak: TF'leri buraya ekle.
LTF_LIQ_SWEEP_TFS = frozenset()

# Dolmadan TP'ye yaklasma (28.10, kullanici karari "garanti olsun"): bekleyen sinyalde fiyat girise donmeden ONCE
# giris -> TP yolunun bu kesrini gorduyse firsat kacmis sayilir -- sinyal acilmaz / bekleyen silinir (Journal
# `near_tp`; tam TP eskisi gibi `past_tp`). Gerekce: BingX'in sentetik FX fiyati broker grafiginden 1-3 nokta farkli
# (AUDUSD 4H #184: TP'ye 1 nokta, %99; GBPJPY 4H #183: 3 pip, %89; ETH 4H #182 %89 -- ucu de sonra girise donup SL).
# Kosu dolumdan SONRA olursa islem kazanmaktadir, iptal sebebi degildir (ayni mumda giris + %80 -> dolum).
# Veri bunu desteklemiyordu: Journal'da %85-98 kosup dolan 75 islem +0.22 R/islem (taban -0.14); gercek
# sinyallerde >= %85 kosan 9 islem 1 TP / 6 SL. IZLEME "Dolmadan TP'ye %80 yaklasan sinyal iptal -- tuttu mu?".
PREFILL_TP_CANCEL_FRAC = 0.80

# Kacan setupa geride kalan FVG'den giris (03.12, kullanici: "nasil daha fazla islem gelir" -- XLM 1D SHORT): yalniz 1D.
# Fiyat motorun girisine donmeden giris -> TP yolunun %50'sini gittiyse emir, supurme ucundan beri olusmus, delinmemis,
# fiyata EN YAKIN ayni yonlu LTF FVG'nin yakin ucuna gecer (entry_model = "fvg"); sonra daha yakin FVG olursa ona, asla
# derine degil. TP ayni (C1 ucu); SL 13.12'den beri FVG'nin BACAGI (asagi), bu giriste de RR >= 2 (03.12 aksam, kullanici: FET #298 RR 1.12
# gelmemeliydi; sabah 1.0 ile acilmisti, XLM vakasi RR 1.04 artik dolmaz). %80 goruldu
# ve uygun FVG yoksa eski `near_tp` iptali (yalniz mum kapanisinda, tespitte). Portfoy oynatmasi (14.09-02.12): 52 -> 55
# islem, +30.0 -> +34.3R (RR >= 1 ile 62 / +35.6R). Dar stop (C1 / bacak ucu) portfoyde batti, 4H'te tutmadi. IZLEME "Kacan setupa geride kalan FVG'den
# giris". Bos kume = kapali.
RUNAWAY_FVG_TFS = frozenset({"1d"})
RUNAWAY_SWITCH_FRAC = 0.50
RUNAWAY_MIN_RR = 2.0
# 13.12 (kullanici, RUNE 1D 22.11: "fiyat o kadar ilerlediyse C2 ucuna donmez"): FVG girisinin SL'i C2 ucu degil FVG'yi yapan
# BACAK -- FVG'nin ilk iki mumunun ucu (LONG dip, SHORT tepe); girise en az 1 x son 20 LTF mumunun ort. araligi uzak (darsa
# acilir), C2 ucunu gecemez. C2 stopuyla FVG girisi RR 2'yi nadiren geciyordu (RUNE: 1.04, bacakla 2.57). Portfoy
# (tmp/tmp_runaway_stop.py tmp/bos_data, 14.09-02.12): 55 -> 64 islem, +34.3 -> +38.0R. False = C2 ucu (eski).
RUNAWAY_LEG_STOP = True


def _runaway_on(strategy: str | None) -> bool:
    return (strategy or "4h") in RUNAWAY_FVG_TFS

# Entry'ye gore minimum stop mesafesi (%). Simdilik tum marketlerde kapali.
# Tekrar acmak icin ilgili satiri geri al (fx / index).
MIN_STOP_PCT_BY_MARKET: dict[str, float] = {
    # "fx": 0.20,
    # "index": 0.25,  # US100 / US500
}

# Gecmiste kalmis gecerli bir retest'i (limit emri dolmus sayilir) sinyale
# cevirirken kabul edilen azami gecikme: fill'den sonra en fazla bu kadar
# KAPANMIS LTF mumu olabilir. 5m->30dk, 15m->90dk, 1h->6sa. 0 => backfill kapali.
MAX_BACKFILL_FILL_BARS = 6

# 09.12 (kullanici, SUI 1D #342): YENI kayit gecmis dolumla active dogar ve fill'den bugune yeniden oynatmada islem
# zaten kapanirsa (TP / SL / BE) sinyal ACILMAZ -- kayit olustugunda bitmis islem alinamazdi (SUI: dolum 15:00, BE 18:00,
# sinyal 20:00'de dogdu, ACTIVE + sonuc ayni saniyede gitti). Radar/Journal `stale`, log `SKIPPED (DONE BEFORE SIGNAL)`,
# kalici silme. Duyurulmus WAITING (mesaji gitmis) emrin gecmis dolumu muaf: o emir gercekten bekliyordu. False eski davranis.
DONE_BEFORE_SIGNAL_SKIP = True

# 09.12 (kullanici: "bildirimleri aninda alamaz miyim" -- WAITING'de limit emri konmus varsayiliyor): bekleyen sinyal fiyat
# girise DEGDIGI AN dolar (forming LTF guncellemesi), ACTIVE o an gider; eskiden yalniz mum kapanisinda (1D'de 1 saate,
# 4H'te 15 dk'ya kadar gecikme). Dolum mumunda yalniz orijinal SL (on_fill_bar, degismedi). Ayni mumda giris + SL: emir
# dolup stop oldu sayilir (-1R) -- eskiden "dolmadan SL" diye silinirdi (gercekte limit emri dolup stop olur; Journal da
# kayip sayiyordu). False eski davranis (dolum mum kapanisinda, ayni mumda SL = silme).
FILL_ON_TOUCH = True
# Yeniden oynatma sirasinda manage'in Telegram gonderimi susturulur (gorev bazinda; diger semboller etkilenmez).
_TG_MUTED: contextvars.ContextVar[bool] = contextvars.ContextVar("_TG_MUTED", default=False)

# 09.12 (kullanici, SUI 1D #342): as-of (dolum ani) skorunda HTF'in asof'ta henuz kapanmamis mumu (C2 / C3) asof'a kadarki
# LTF mumlarindan yeniden kurulur. Eskiden mum SON haliyle okunuyordu: SUI'de ayni dolum 16:00-18:00 TSI skor 5 (missed_quality),
# C2 sonra geri donunce 20:00'de skor 6 -> gecmis dolumla sinyal. False eski davranis.
ASOF_HTF_FROM_LTF = True

# Fill: LTF mum acilisindan sonra en az bu kadar sn bekle (anlik fill azaltir).
MIN_FILL_BAR_AGE_SEC = 60
MIN_FILL_BAR_AGE_SEC_1D = 300
MIN_FILL_BAR_AGE_SEC_1H = 20

STRATEGY_4H = "4h"
STRATEGY_1D = "1d"
STRATEGY_1H = "1h"  # 28.09 KAPALI (config.H1_5M_ENABLED); kayitlar ve kod duruyor
STRATEGY_1W = "1w"
MIN_FILL_BAR_AGE_SEC_1W = 300
# Ortak risk kapilari: C2 kapanmadan fill yok, +1R BE, erken trail.
# SL tamponu KALDIRILDI: C2 kapanmadan fill olmadigi icin C2 sonrasi yeni bir
# ekstrem beklemiyoruz; SL dogrudan purge ucudur (bkz. _check_*_cisd).
_RISK_GATES = {
    "require_c2_closed": True,
    "ifvg_requires_c2_closed": True,
    "score7_requires_cisd_pd": True,
    # entry <-> C2 ucu mesafesi < bu oran * ort. LTF range -> tight_stop.
    # 1.5 degeri SL tamponuyla AYNI commit'te (113d4a0) 1.0'dan yukseltilmisti;
    # stop zaten 1.5-2x range genisletildigi icin esik pratikte olu koddu. Tampon
    # kaldirilinca (ham purge ucu) 1.5 kalibrasyonu bozuldu ve en yuksek RR'li
    # (= en dar stoplu) setuplari eliyordu. Tampon oncesi degerine dondu.
    "min_stop_range_mult": 1.0,
    "max_backfill_fill_bars": MAX_BACKFILL_FILL_BARS,
    # BE ve trail esikleri TP yolunun kesri olarak; sabit R katlari kapali.
    # Sabit +1R BE / +1.5R trail, 5R'lik bir islemde yolun %20'sinde tetikleyip
    # islemi erken bogar. TP kesri hedefe gore olceklenir; minimum RR 2.0'da
    # TP %50 zaten +1R'ye denk gelir, yani yalnizca genis islemlerde gecikir.
    # be_arm_tp_fraction varsayilan None: BE opt-in (1D/1H'te kapali kalmali,
    # bkz. STRATEGY_1D yorumu / NZDUSD).
    "be_arm_r": None,
    "be_arm_tp_fraction": None,
    # Trail arm esigi TP yolunun %90'i (uc stratejide de ayni).
    # %75'te trail, hedefe kalan mesafeden (yolun %25'i) DAHA GENIS bir offset
    # ile calisiyor ve TP'ye varma yarisini yapisal olarak kaybediyordu:
    # offset = max(1R, 1.3 x ort. LTF range) tipik olarak 1-1.5R, kalan yol ise
    # 3R'lik bir islemde yalnizca 0.75R. ARB 09.09 4H LONG: MFE TP yolunun
    # %82.6'sina cikti, %75 arm ile trail +1.13R'de kesti; fiyat 30 dk sonra
    # TP'yi vurup +5.6R'ye gitti. %85/%90 arm ile sonuc TP +3.16R.
    # %90: trail yalnizca hedefe cok yaklasip donen islemi korur, yoldakini kesmez.
    "trail_arm_tp_fraction": 0.90,
    "trail_arm_r": None,
    # Kismi kar: BE esigine gelindiginde pozisyonun bu kesri kapatilir (None = kapali).
    # Kapanista toplam R = kesir x kismi R + (1 - kesir) x kalan R (_blend_partial_rr).
    "partial_close_fraction": None,
    "cluster_open": 2,
    "cluster_recent": 2,
    "cluster_window_hours": 4.0,
}
# Uzak giris -> MSS (12.12, kullanici karari; 1D, STRATEGY_CFG "far_entry_mss_rr"): secilen girisin (CISD / IFVG / BPR)
# RR'si FAR_ENTRY_MSS_RR'nin USTUNDEYSE ve fiyata ondan daha yakin MSS seviyesi (C2 ucundan onceki son swing'in ucu: LONG'da
# swing high, SHORT'ta swing low) min RR'yi geciyor ve C2 ucundan sonra KAPANISLA kirilmissa limit emir MSS'e konur.
# Journal 1D 11.11+ (skor >= 6, RR >= 2, 132 setup): RR > 4'te 15 setup -6.0 -> +2.4R; RR 3-4 bandinda MSS'e gecmek
# kaybettiriyordu (+4.8 -> +1.9R), RR 2-3 bugunku girisle %58 doluyor. Esik ZONE_HIGH_RR ile ayni. IZLEME.md "1D giris darbogazi".
FAR_ENTRY_MSS_RR = 4.0

STRATEGY_CFG = {
    STRATEGY_4H: {
        "htf": "4h",
        "ltf": "15m",
        "c2_hours": 4.0,
        "smt_window_hours": 4.0,
        "min_fill_sec": MIN_FILL_BAR_AGE_SEC,
        **_RISK_GATES,
        # SUI 08.09: trail TP %50'de (+1.356R) acilip 1R geride durunca yalnizca
        # ~0.36R kilitliyordu; MFE +1.48R iken ilk geri cekilme islemi 0.48R'de
        # kesti. Arm esigi ile trail mesafesi neredeyse esitti. BE TP %50'ye,
        # trail TP %75'e cekildi (ikisi de _RISK_GATES'ten; burada yalnizca BE
        # acik edilir).
        "be_arm_tp_fraction": 0.50,
        # 22.11 (kullanici karari, dogrudan canli): BE ayrica +1R'de (hangisi once). Kismi kar TP yolunun %50'sinde
        # kalir -- RR <= 2'de %50 zaten <= +1R, degisiklik yok. Gerekce: 54 SL'nin 13'u once >= +1R gordu.
        "be_arm_r": 1.0,
        # Kismi kar (11.09): TP yolunun %50'sinde yarisi kapatilir, kalan yari
        # SL=entry ile devam eder; trail kapali. Replay 22.06-10.09 (175 islem):
        # ayni setup'larda +8.3R ama donemler arasi tutarsiz (GA sifiri iceriyor).
        # BE zaten %50'de oldugu icin SL sayisi degismez; WR %22 -> %47.
        # Bkz. IZLEME.md "Kismi kar - 4H replay".
        # 22.11 (kullanici karari): KISMI KAR KAPALI -- BE kalir (%50 ya da +1R). Canli 45 islemde kismi kar -1.97R
        # (kalan yari TP 24 / BE 21, simetrik). Olcum surer: `reached_50pct` = TP yolunun %50'si goruldu (kismi kar
        # alinsaydi), scripts/partial_vs_be.py iki yonu de sayar.
        "partial_close_fraction": None,
        "trail_arm_tp_fraction": None,
        # 29.10 yeni skor tablosu: esik 6, kume muafiyeti 8. Sinir skor kapisi (`_score7_strict_ok`, esikte bolge
        # girisi yok + key level sarti) KAPALI: yeni esikte sinirdaki 79 setupun 59'unu eliyordu, gecen %75 / elenen %76.
        "min_score": MIN_QUALITY_SCORE_4H,
        "max_score": SCORE_CAP_V2,   # 29.11: tavan 10 (SMT 0 + guclu C2 donusu +1)
        "cluster_exempt_score": CLUSTER_EXEMPT_MIN_SCORE_4H,
        "score7_requires_cisd_pd": False,
        # 02.11 (kullanici karari -- AUDJPY 4H #191): key level temasi ya da guclu CISD'den en az biri olmadan sinyal
        # yok (`no_confirm`), yalniz bu marketlerde. FX ayri izleniyor (IZLEME "4H FX: key level temasi ve guclu CISD").
        "confirm_required_markets": ("crypto",),
    },
    STRATEGY_1D: {
        "htf": "1d",
        "ltf": "1h",
        "c2_hours": 24.0,
        "smt_window_hours": 24.0,
        "min_fill_sec": MIN_FILL_BAR_AGE_SEC_1D,
        **_RISK_GATES,
        "cluster_window_hours": 24.0,
        # 11.11 (kullanici karari): 1D yeni skor tablosu (crt_engine.SCORE_V2_TFS) -- C2 kapali +1 kalkti -> esik 7 -> 6,
        # kume muafiyeti 9 -> 8, sinir skor kapisi kapali (4H 29.10 ile ayni mantik).
        "min_score": MIN_QUALITY_SCORE_1D,
        "max_score": SCORE_CAP_V2,   # 29.11: tavan 10, SMT dahil (4H ile ayni)
        "cluster_exempt_score": CLUSTER_EXEMPT_MIN_SCORE_1D,
        "score7_requires_cisd_pd": False,
        # 11.11 (kullanici karari): 1D'ye altcoinler girince "ayni setup tek islem" en fazla 2 -- butun coinler ayni gun
        # mumunu paylasiyor, 1 coin basina 1 kripto 1D sinyali birakiyordu; kume limiti (2) ile tutarli. 4H'te 1 kalir.
        # 12.12 (kullanici: "sinyal sayisi artsin"): 2 -> 3. Journal 11.11-12.12: limitin eledigi skor >= 6, RR >= 2 setuplar
        # 14 TP / 4 SL (TP once, kapilari gecenler %61); dolan 7, +3.2R, iki yarida arti. Yalniz DOLMUS kopya sayilir (03.12).
        # 17.12 (kullanici: "bu limit 1 olsun" -- POL + CRV 1D LONG, C1 10.12, ikisi SL, -2R): 3 -> 1. Yeni setup dolmamis
        # kopyayi yalniz daha yuksek skorla (esitlikte RR) yerinden eder (SAME_SETUP_BEST_WINS).
        "same_setup_max": 1,
        # 12.12 (kullanici karari): bugunku girisin RR'si bunun USTUNDEYSE fiyata daha yakin, kirilmis MSS (swing ucu) RR >= 2
        # ise giris MSS olur (`_far_entry_to_mss`). None = kapali.
        "far_entry_mss_rr": FAR_ENTRY_MSS_RR,
        "be_arm_r": None,
        "trail_arm_r": None,
        # Kismi kar (11.09): TP yolunun %50'sinde yarisi kapatilir, kalan yari
        # SL=entry ile devam eder; trail kapali. Eskiden 1D'de BE kapaliydi (1h mum
        # boyu 1R'ye yakin, NZDUSD sahte trail); yari kar realize edildigi icin
        # BE'ye donus artik 0R degil. Replay 01.11.25-10.09.26 (108 islem): ayni
        # setup'larda fark 0R, WR %31 -> %44. Bkz. IZLEME.md "Kismi kar - 1D replay".
        "be_arm_tp_fraction": 0.50,
        "partial_close_fraction": None,   # 22.11 (kullanici karari): kismi kar kapali, BE %50'de kalir (4H ile ayni gerekce)
        "trail_arm_tp_fraction": None,
        # 25.09 (kullanici karari): 1D C2 kapanisini BEKLEMEZ, IFVG girisi de C2 acikken
        # serbest. 11.09'da "C2 yeni dip/tepe yapip SL'yi yiyebilir" diye geri alinmisti;
        # bedel artik skorda: kapanmamis C2 c2_closed kalemini (+1) almaz. Vaka: US100 1D
        # LONG 24.09 -- CISD 30264 / IFVG retesti C2 acikken oldu, C2 kapaninca fiyat
        # geri donmedi. Journal: C2 icinde dolan 48 setup R/setup -0.375 (taban -0.395).
        # Bkz. IZLEME.md "1D C2 hard filtreleri kalkti".
        "require_c2_closed": False,
        "ifvg_requires_c2_closed": False,
    },
    # 1H-5M 28.09'da KAPATILDI (kullanici karari, yerine 1W-4H). Geri acmak icin bu blogu ac
    # ve config.H1_5M_ENABLED = True yap (5m abonelikleri + bootstrap + tespit geri gelir).
    # STRATEGY_1H: {
    #     "htf": "1h",
    #     "ltf": "5m",
    #     "c2_hours": 1.0,
    #     "smt_window_hours": 1.0,
    #     "min_fill_sec": MIN_FILL_BAR_AGE_SEC_1H,
    #     **_RISK_GATES,
    #     # 1H'te C2 yalnizca 1 saat; kapanisini beklemek CISD onayindan sonra
    #     # 45 dk'ya kadar olu bekleme demek ve retest tipik olarak o pencerede
    #     # olusuyor (US100 08.09: 17:20 CISD -> 17:25 retest -> 18:00 C2 kapanis).
    #     # Ters donus kanitini zaten CISD onayi veriyor; kapanmamis C2'nin skorda
    #     # -1 bedeli var. IFVG girisi ise C2 kapanmadan HALA kapali (_RISK_GATES):
    #     # C2 penceresinde daima daha saglam olan CISD/MSS kullanilir.
    #     # Takas: daha cok firsat, karsiliginda C2 icinde yeni dip/tepe olursa
    #     # tamponsuz SL yenebilir.
    #     # NOT: score7 kapisi acik kalir; _score7_strict_ok icindeki C2 sarti
    #     # require_c2_closed'a bagli oldugu icin 1H'te otomatik dusuyor
    #     # (CISD entry + PD array sarti aynen duruyor).
    #     "require_c2_closed": False,
    #     "be_arm_r": None,
    #     "trail_arm_r": None,
    # },
    STRATEGY_1W: {
        # 1W-4H (28.09, kullanici karari): haftalik CRT + 4H CISD. Evren 1D ile ayni (BTC/ETH +
        # FX/metal/endeks/petrol); yeni abonelik yok -- 4H kriptoda WS, seansta 1H sentezi;
        # haftalik mum uzun 1D gecmisinden (`_w1_frames`). Skor: `crt_engine.W1_TIMEFRAME`.
        "htf": "1w",
        "ltf": "4h",
        "c2_hours": 168.0,
        "smt_window_hours": 168.0,
        "min_fill_sec": MIN_FILL_BAR_AGE_SEC_1W,
        **_RISK_GATES,
        "cluster_window_hours": 168.0,
        "min_score": MIN_QUALITY_SCORE_1W,
        "max_score": MAX_QUALITY_SCORE_1W,
        # 1D gibi: C2 butun bir hafta -- kapanisini beklemek FX'te Cuma kapanisiyla islemi
        # imkansiz kilar. Bedeli skorda (acik C2 c2_closed kalemini almaz).
        "require_c2_closed": False,
        "ifvg_requires_c2_closed": False,
        # 1D bias hard filtresi YOK; aylik bias yalniz skorda (+2/-2).
        "require_bias_align": False,
        # Giris modeli (01.10, kullanici karari): yalniz CISD limit emri -- MSS / IFVG / BPR girisi yok;
        # SL girisle purge ucu arasinin %80'i (`_cisd_opts`). Journal'in 1W SL'i de bu SL'dir: 01.10
        # sonrasi 1W satirlarinda "stop %100" = motorun %80 stopu (raporlari buna gore oku).
        "zone_entry": False,
        "entry_cisd_only": True,
        "stop_frac": 0.80,
        # Koruma 4H/1D ile ayni (kullanici karari): yarisi TP yolunun %50'sinde + BE, trail kapali.
        "be_arm_r": None,
        "trail_arm_r": None,
        "be_arm_tp_fraction": 0.50,
        "partial_close_fraction": 0.50,
        "trail_arm_tp_fraction": None,
    },
}

# 22.11: 1W kapali (config.W1_ENABLED) -- ayari STRATEGY_CFG'de durur (eski kayitlar, Skor Tablosu), tespit/tarama yok.
ENABLED_STRATEGIES = tuple(s for s in STRATEGY_CFG if s != STRATEGY_1W or W1_ENABLED)
# 29.11 (kullanici): 4H kripto disi (FX + metal + endeks + petrol) KAPATILDI -- gercek islem 23'te -7.3R, dolan FX sinyali 3 TP /
# 14 SL (IZLEME "4H kripto disi: gercek islem zarar, Journal kar"). Tespit ve butun kapilar calisir (Radar + Setup Journal olcmeye
# devam eder); kapilari gecen setup sinyal acmaz: radar/Journal `market_off`, log `SKIPPED (MARKET OFF)`. Gecmis sinyaller
# main._visible_tf ile her yerden gizli. Geri acmak: True.
D4_NON_CRYPTO_ENABLED = False
# 12.12 (kullanici): 4H kripto da KAPATILDI -- 86 canli islem +0.6R (84'u altcoin; 1D altcoin karda), 30.10'dan beri 22 islem -2.6R;
# "bolge yoksa sinyal yok" testi gecmedi (IZLEME "4H kripto: kapat mi, esik mi, skor tablosu mu?"). Ayni desen: tespit + kapilar
# calisir (Setup Journal olcer), sinyal / Telegram yok, radar/Journal `market_off`. Gecmis 4H sinyalleri main.HIDDEN_TFS ile her
# yerden gizli. Geri acmak: True (+ main.HIDDEN_TFS'ten "4h"i cikar).
D4_CRYPTO_ENABLED = False


def _market_enabled(strategy: str, market: str | None) -> bool:
    """Strateji bu markette sinyal acar mi? (29.11: 4H yalniz kripto; 12.12: 4H hic.)"""
    if strategy == STRATEGY_4H:
        if (market or "crypto").lower() == "crypto":
            return D4_CRYPTO_ENABLED
        return D4_NON_CRYPTO_ENABLED
    return True


def _min_score(cfg: dict | None) -> int:
    """Stratejinin acilma esigi (1W: 6, digerleri MIN_QUALITY_SCORE)."""
    return int((cfg or {}).get("min_score", MIN_QUALITY_SCORE))


# 03.12 (kullanici: "standart olsun, farkli olmasin"): 1D altcoin esigi 7 -> 6 (FX ve BTC/ETH ile ayni). 22.11 sonrasi skor 6
# TP once %83 (12), 7+ %82 (38) -- tetik (30) beklenmedi. 22.11'deki gerekce:
# 22.11 (kullanici karari): 1D ALTCOINLERDE sinyal esigi 7 (FX, BTC/ETH 6 kalir). Journal 1D yeni tablo (11.11+, RR >= 2,
# TP once mi): altcoin skor 6 3 TP / 11 SL (%21) vs 7+ 11 / 4 (%73), p 0.003, LONG / SHORT ikisinde de; FX skor 6 3 / 0.
# Cekince: 11 gun, tek rejim (kripto dususu). IZLEME "1D nasil iyilesir?" + "1D altcoin esigi 7".
MIN_QUALITY_SCORE_1D_ALT = MIN_QUALITY_SCORE_1D


def _min_score_for(cfg: dict | None, strategy: str | None, bingx_symbol: str | None) -> int:
    """Sinyal kapisinin esigi: strateji esigi, 1D altcoinde en az MIN_QUALITY_SCORE_1D_ALT (22.11; 03.12'den beri ayni = 6)."""
    base = _min_score(cfg)
    if strategy == STRATEGY_1D and bingx_symbol and is_d1_alt(bingx_symbol):
        return max(base, MIN_QUALITY_SCORE_1D_ALT)
    return base


def _w1_daily(bingx_symbol: str, store: object | None, df_1d: pd.DataFrame | None) -> pd.DataFrame | None:
    """1W icin uzun 1D serisi: store "1d_deep" (bootstrap'ta bir kez) + guncel "1d" (o kazanir).

    "1d" kisa ama canli (forming gun dahil); "1d_deep" uzun ama bootstrap aninda donmus. Ikisi
    her zaman ortusur ("1d" en az 60 gun), birlesim kayipsizdir.
    """
    deep = None
    if store is not None:
        try:
            deep = store.get_df(bingx_symbol, "1d_deep")
        except Exception:
            deep = None
    if deep is None or deep.empty:
        return df_1d
    if df_1d is None or df_1d.empty:
        return deep.copy()
    old = deep[deep.index < df_1d.index[0]]
    return pd.concat([old, df_1d]).sort_index()


# Trail offset (tum TF): SL, MFE'nin max(1R, 1.3x LTF range) gerisine cekilir.
# Arm esigi STRATEGY_CFG (trail_arm_tp_fraction / trail_arm_r) ile gelir.
TRAIL_ARM_TP_FRACTION = 0.50
TRAIL_OFFSET_R = 1.0
TRAIL_RANGE_MULT = 1.3
TRAIL_RANGE_LOOKBACK = 20
MIN_STOP_RANGE_MULT = 1.0  # stop mesafesi < 1x ort. LTF range -> tight_stop

# Gercekci olmayan bolge girisi (01.11, kullanici karari): secilen IFVG/BPR'nin RR'si ZONE_HIGH_RR'nin ustunde VE stopu
# CISD/MSS girisinin stopunun ZONE_TIGHT_STOP_FRAC'inden kisaysa, CISD/MSS RR'si min RR'yi geciyorsa giris CISD/MSS olur
# (`_maybe_ifvg_entry`). Kayan ortalama yok: iki stop ayni SL'den olculur. Vaka NEAR 4H #189: BPR 4.529 RR 6.39, stop
# CISD'ninkinin %44'u -> CISD 4.489 RR 2.23 (fiyat 4.492'de dondu, BPR dolmadi). Journal 81 bolge girisli setupta 1'ini
# degistirirdi; RR > 3 esigi (stop sartsiz) -0.27 R/setup kaybettiriyordu.
ZONE_HIGH_RR = 4.0
ZONE_TIGHT_STOP_FRAC = 0.5

WAITING_STATUS = "waiting_entry"
PENDING_STATUS = "pending_cisd"
OPEN_STATUSES = (PENDING_STATUS, WAITING_STATUS, "active")

# ──────────────────── Radar (canli izleme durumu) ────────────────────
# Her sembol icin son degerlendirmenin ozeti bellekte tutulur; /radar
# sayfasi bunu okuyarak sistemin ne gordugunu gosterir (sinyal olmasa bile).
_RADAR: dict[tuple[str, str], dict] = {}
_RADAR_META: dict = {"last_update": None}


def _near_c1(direction: str | None, key_low, key_high):
    """Yakin C1 ucu: LONG'da C1 low, SHORT'ta C1 high (TP karsi uc). Golge izlemenin C1 varyanti icin."""
    return key_low if direction == "LONG" else key_high


def _set_radar(
    display_symbol: str,
    market: str | None,
    state: str,
    *,
    direction: str | None = None,
    score: int | None = None,
    bias: str | None = None,
    weekly_bias: str | None = None,
    rr: float | None = None,
    entry: float | None = None,
    sl: float | None = None,
    tp: float | None = None,
    smt: str | None = None,
    pd: str | None = None,
    c2_closed: bool | None = None,
    ifvg: bool | None = None,
    bpr: bool | None = None,
    model: str | None = None,
    parts: dict | None = None,
    features: dict | None = None,
    c1: float | None = None,
    entries: dict | None = None,
    purge_time=None,
    crt_bar_time=None,
    strategy: str = STRATEGY_4H,
    reason: str | None = None,
    journal_base: tuple | None = None,   # 03.12 (entry, rr, model): emir FVG'ye gecmis, Journal motorun kendi girisini izler
) -> None:
    now = datetime.now(timezone.utc)
    key = (strategy, display_symbol)
    prev = _RADAR.get(key) or {}
    if state in ("no_setup", "no_data") and c2_closed is None:
        stored_c2 = None
    elif c2_closed is not None:
        stored_c2 = bool(c2_closed)
    else:
        stored_c2 = prev.get("c2_closed")
    if state in ("no_setup", "no_data"):
        stored_ifvg = ifvg
        stored_bpr = bpr
    else:
        stored_ifvg = bool(ifvg) if ifvg is not None else prev.get("ifvg")
        stored_bpr = bool(bpr) if bpr is not None else prev.get("bpr")
    _RADAR[key] = {
        "symbol": display_symbol,
        "market": market,
        "state": state,
        "direction": direction,
        "score": score,
        "bias": bias,
        "weekly_bias": weekly_bias if weekly_bias is not None else prev.get("weekly_bias"),
        "rr": rr,
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "smt": smt,
        "pd": pd,
        "c2_closed": stored_c2,
        "ifvg": stored_ifvg,
        # BPR = IFVG ile ayni yonlu FVG'nin KESISIMI var mi (IFVG'nin guclu hali).
        "bpr": stored_bpr,
        # Entry modeli: cisd | mss | ifvg | bpr. Bolge "var mi" (ifvg/bpr) ile "girisi
        # hangi model verdi" (model) ayri sorular - IFVG-RR korumasindan sonra
        # gercekten ayrisiyorlar (IFVG var ama RR'yi kotulestirdigi icin CISD).
        "model": model if model is not None else (
            None if state in ("no_setup", "no_data") else prev.get("model")
        ),
        "purge_time": purge_time if purge_time is not None else (
            None if state in ("no_setup", "no_data") else prev.get("purge_time")
        ),
        "crt_bar_time": crt_bar_time if crt_bar_time is not None else (
            None if state in ("no_setup", "no_data") else prev.get("crt_bar_time")
        ),
        "strategy": strategy,
        "updated_at": now,
    }
    _RADAR_META["last_update"] = now
    # Setup Journal: radar ayni state kodunu iki farkli kapi icin kullaniyor ("missed" = hedef
    # tuketilmis / entry oncesi TP; "low_quality" = skor<7 / skor-7 kapisi); ayrim `reason` ile.
    # purge_time yalniz ACIKCA verildiyse kullanilir (radar'daki onceki setup'a yazilmasin).
    stage = reason or {"missed": "past_tp", "same_bar_sl": "past_sl"}.get(state, state)
    if journal_base is not None:
        entry, rr, model = journal_base[:3]
        if len(journal_base) > 3 and journal_base[3] is not None:
            sl = journal_base[3]     # 13.12: FVG emrinin SL'i bacak -- Journal motorun kendi SL'ini (C2 ucu) izler
    journal.note(
        strategy, display_symbol, market, stage,
        direction=direction, purge_time=purge_time, crt_bar_time=crt_bar_time,
        score=score, bias=bias, weekly_bias=weekly_bias, rr=rr, entry=entry, sl=sl, tp=tp,
        c2_closed=c2_closed, model=model, parts=parts, features=features, c1=c1,
        entries=entries, now=now,
    )


def get_radar_snapshot(strategy: str = STRATEGY_4H) -> dict:
    symbols = [v for (st, _), v in _RADAR.items() if st == strategy]
    return {"last_update": _RADAR_META["last_update"], "symbols": symbols, "strategy": strategy}


def _min_rr_for_market(market_type: str | None) -> float:
    m = (market_type or "").lower()
    if m == "crypto":
        return CRYPTO_MIN_RR_RATIO
    if m == "fx":
        return FX_MIN_RR_RATIO
    return MIN_RR_RATIO


def _bias_aligned(direction: str | None, htf_bias: str | None) -> bool:
    """LONG: BULLISH veya NEUTRAL; SHORT: BEARISH veya NEUTRAL.

    htf_bias birlesik daily bias'tir (Swing structure + ICT).
    NEUTRAL sinyal acmaya izin verir; yalnizca karsi yon engellenir.
    """
    d = (direction or "").upper()
    b = (htf_bias or "").upper() or "NEUTRAL"
    if b == "NEUTRAL":
        return True
    if d == "LONG":
        return b == "BULLISH"
    if d == "SHORT":
        return b == "BEARISH"
    return False


def _min_stop_pct(market_type: str | None) -> float | None:
    return MIN_STOP_PCT_BY_MARKET.get((market_type or "").lower())


def _stop_distance_pct(entry: float, stop_loss: float) -> float | None:
    if not entry:
        return None
    return abs(float(entry) - float(stop_loss)) / abs(float(entry)) * 100.0


def _tight_stop_info(entry, stop_loss, df_ltf, cfg: dict | None, market_type: str | None) -> dict:
    """Dar stop kapisinin olcumu: entry <-> SL < `min_stop_range_mult` x ort. LTF range, ya da market
    min stop %'si altinda. Kapi (detect) ve bolge secimi (`_maybe_ifvg_entry`, 29.09) ayni formulu kullanir."""
    min_pct = _min_stop_pct(market_type)
    stop_pct = _stop_distance_pct(entry, stop_loss)
    stop_dist = abs(float(entry) - float(stop_loss))
    avg_range = _avg_ltf_range(df_ltf)
    range_mult = float((cfg or {}).get("min_stop_range_mult", MIN_STOP_RANGE_MULT))
    tight_range = avg_range is not None and stop_dist < range_mult * avg_range
    tight_pct = min_pct is not None and (stop_pct is None or stop_pct < min_pct)
    return {
        "tight": bool(tight_range or tight_pct), "tight_range": bool(tight_range),
        "tight_pct": bool(tight_pct), "stop_dist": stop_dist, "avg_range": avg_range,
        "range_mult": range_mult, "stop_pct": stop_pct, "min_pct": min_pct,
    }


async def _count_direction_cluster(
    session: AsyncSession,
    direction: str,
    timeframe: str = STRATEGY_4H,
    window_hours: float | None = None,
    exclude_id: int | None = None,
) -> tuple[int, int]:
    """Crypto'da ayni yon icin (acik_adet, son_penceredeki_adet) dondur."""
    filled = LIMIT_COUNTS_FILLED_ONLY   # 03.12: yalniz dolmus islem sayilir; pencere de dolum anindan
    skip = (Signal.id != exclude_id,) if exclude_id is not None else ()
    open_q = await session.execute(
        select(func.count()).where(
            Signal.direction == direction,
            Signal.market_type == CLUSTER_MARKET,
            Signal.timeframe == timeframe,
            (Signal.status == "active") if filled else Signal.status.in_(list(OPEN_STATUSES)),
            Signal.symbol.notin_(tuple(CLUSTER_EXEMPT_SYMBOLS)),
            *skip,
        )
    )
    open_n = int(open_q.scalar() or 0)

    hours = float(window_hours) if window_hours else float(CLUSTER_WINDOW_HOURS)
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    recent_q = await session.execute(
        select(func.count()).where(
            Signal.direction == direction,
            Signal.market_type == CLUSTER_MARKET,
            Signal.timeframe == timeframe,
            (Signal.entry_filled_time if filled else Signal.created_at) >= since,
            Signal.symbol.notin_(tuple(CLUSTER_EXEMPT_SYMBOLS)),
            *skip,
        )
    )
    recent_n = int(recent_q.scalar() or 0)
    return open_n, recent_n


# ──────────────────── Acik sinyal sembol onbellegi ────────────────────
# Fiyat guncellemelerinde her sembol icin gereksiz DB sorgusu yapmamak icin,
# waiting_entry/active sinyali olan display sembolleri bellekte tutariz.
_OPEN_SYMBOLS: set[tuple[str, str]] = set()
# Bekleyen sinyalin girisi yeni seviyeye tasindigi an (02.10). Tasima o an kapanan mumla olur (ornegin
# IFVG'yi invert eden mum); o mum ve oncesi yeni girisi dolduramaz -- emir o mum kapandiktan sonra kondu.
# Kayit zamani kuralinin (`_bar_closed_before(bar, created_at)`) seviye degisimi icin karsiligi. Bellekte;
# restart'ta bos baslar (bekleyen sinyal yeniden tespit edilir).
_ENTRY_MOVED_AT: dict[int, datetime] = {}
_CREATE_LOCKS: dict[tuple[str, str], asyncio.Lock] = {}


def _create_lock(display_symbol: str, strategy: str) -> asyncio.Lock:
    key = (display_symbol, strategy)
    lock = _CREATE_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _CREATE_LOCKS[key] = lock
    return lock


async def refresh_open_symbols(session: AsyncSession) -> None:
    _OPEN_SYMBOLS.clear()
    rows = await session.execute(
        select(Signal.symbol, Signal.timeframe).where(
            Signal.status.in_(list(OPEN_STATUSES))
        )
    )
    for sym, tf in rows.all():
        _OPEN_SYMBOLS.add((sym, tf or STRATEGY_4H))


def has_open_symbol(display_symbol: str, timeframe: str | None = None) -> bool:
    if timeframe is not None:
        return (display_symbol, timeframe) in _OPEN_SYMBOLS
    return any(sym == display_symbol for sym, _tf in _OPEN_SYMBOLS)


async def _sync_open_symbol(
    session: AsyncSession,
    display_symbol: str,
    timeframe: str = STRATEGY_4H,
) -> None:
    r = await session.execute(
        select(func.count()).where(
            Signal.symbol == display_symbol,
            Signal.timeframe == timeframe,
            Signal.status.in_(list(OPEN_STATUSES)),
        )
    )
    key = (display_symbol, timeframe)
    if (r.scalar() or 0) > 0:
        _OPEN_SYMBOLS.add(key)
    else:
        _OPEN_SYMBOLS.discard(key)


# ──────────────────── DB yardimcilari ────────────────────


async def _is_duplicate_setup(session: AsyncSession, setup: CRTSetup) -> bool:
    result = await session.execute(
        select(Signal).where(
            Signal.symbol == setup.symbol,
            Signal.direction == setup.direction,
            Signal.purge_time == setup.purge_time,
            Signal.timeframe == (setup.timeframe or STRATEGY_4H),
        )
    )
    return result.scalars().first() is not None


async def _same_setup_signal(session: AsyncSession, setup: CRTSetup, max_n: int = 1,
                             filled_only: bool | None = None) -> Signal | None:
    """Ayni setup'tan (strateji + yon + C1 + C2 zamani) baska kripto sembolde kayitli sinyal (SAME_SETUP_ONE_TRADE).

    11.11: `max_n` (STRATEGY_CFG `same_setup_max`, 1D 3): kayitli kopya sayisi `max_n`'e ulastiysa ilki doner (engeller),
    altindaysa None. 12.12: BTC/ETH muaf (kendisi kontrol edilmez, kopyalarda sayilmaz); bekleyen de sayilir
    (SAME_SETUP_COUNTS_PENDING)."""
    if setup.symbol in SAME_SETUP_EXEMPT:
        return None
    result = await session.execute(
        select(Signal).where(
            Signal.market_type == CLUSTER_MARKET,
            Signal.symbol != setup.symbol,
            Signal.direction == setup.direction,
            Signal.timeframe == (setup.timeframe or STRATEGY_4H),
            Signal.crt_bar_time == setup.crt_bar_time,
            Signal.purge_time == setup.purge_time,
            Signal.symbol.notin_(tuple(SAME_SETUP_EXEMPT)),
            *((Signal.entry_filled_time.is_not(None),)
              if (_same_setup_filled_only() if filled_only is None else filled_only) else ()),   # 03.12: bekleyen yer tutmaz
        ).order_by(Signal.id)
    )
    twins = result.scalars().all()
    return twins[0] if len(twins) >= max(1, int(max_n)) else None


def _same_setup_filled_only() -> bool:
    """"Ayni setup" limiti yalniz dolmus kopyalari mi sayar? 03.12-12.12 evet; 12.12'den beri bekleyen de (skor sirasi)."""
    return LIMIT_COUNTS_FILLED_ONLY and not SAME_SETUP_COUNTS_PENDING


def _same_setup_swap_on() -> bool:
    """Kota doluyken daha iyi setup dolmamis en zayif kopyanin yerini alir mi (SAME_SETUP_BEST_WINS)?"""
    return SAME_SETUP_BEST_WINS and not _same_setup_filled_only()


async def _same_setup_weakest_unfilled(session: AsyncSession, setup: CRTSetup) -> Signal | None:
    """SAME_SETUP_BEST_WINS (02.12): ayni setup'in dolmamis kopyalarindan en zayifi (skor, sonra RR en dusuk)."""
    result = await session.execute(
        select(Signal).where(
            Signal.market_type == CLUSTER_MARKET,
            Signal.symbol != setup.symbol,
            Signal.direction == setup.direction,
            Signal.timeframe == (setup.timeframe or STRATEGY_4H),
            Signal.crt_bar_time == setup.crt_bar_time,
            Signal.purge_time == setup.purge_time,
            Signal.status.in_((PENDING_STATUS, WAITING_STATUS)),
            Signal.entry_filled_time.is_(None),
            Signal.symbol.notin_(tuple(SAME_SETUP_EXEMPT)),
        )
    )
    rows = result.scalars().all()
    if not rows:
        return None
    return min(rows, key=lambda s: (float(s.bias_score or 0), float(s.planned_rr or 0), -int(s.id or 0)))


def _same_setup_beats(score, rr, sig: Signal) -> bool:
    """Yeni setup (skor, RR) kayitli kopyadan kesin iyi mi -- once skor, esitlikte RR."""
    return (float(score or 0), float(rr or 0)) > (float(sig.bias_score or 0), float(sig.planned_rr or 0))


async def _fill_limit_gate(session: AsyncSession, item, strategy: str, *, exclude_id: int | None = None) -> str | None:
    """Dolum aninda limitler (03.12, LIMIT_COUNTS_FILLED_ONLY): "corr_open" (butun marketler) | "same_setup" |
    "cluster_limit" (kripto) | None (dolabilir).

    `item`: CRTSetup ya da bekleyen Signal (symbol, direction, timeframe, market_type, crt_bar_time, purge_time,
    bias_score). Kurallar tespit kapisiyla ayni; yalniz dolmus islemler sayilir, kendisi (`exclude_id`) haric."""
    if not LIMIT_COUNTS_FILLED_ONLY:
        return None
    corr = correlated_symbol(from_display_symbol(item.symbol)[0])
    if corr is not None and await _has_open_signal_for_symbol(
            session, to_display_symbol(corr), timeframe=strategy, filled_only=True):
        return "corr_open"
    if (item.market_type or "").lower() != CLUSTER_MARKET:
        return None
    cfg = STRATEGY_CFG.get(strategy, STRATEGY_CFG[STRATEGY_4H])
    # 12.12: dolumda yalniz DOLMUS kopyalar sayilir -- kayitta bekleyen de sayildigi icin normalde kota asilmaz; eski
    # (12.12 oncesi) fazla bekleyen kopyalar birbirini kilitlemesin, ilk dolan kota icindeyse dolar.
    if SAME_SETUP_ONE_TRADE and await _same_setup_signal(session, item, int(cfg.get("same_setup_max", 1)),
                                                         filled_only=True) is not None:
        return "same_setup"
    if item.symbol in CLUSTER_EXEMPT_SYMBOLS or int(item.bias_score or 0) >= int(
            cfg.get("cluster_exempt_score", CLUSTER_EXEMPT_MIN_SCORE)):
        return None
    open_n, recent_n = await _count_direction_cluster(
        session, item.direction, timeframe=strategy, exclude_id=exclude_id,
        window_hours=float(cfg.get("cluster_window_hours", CLUSTER_WINDOW_HOURS)))
    if open_n >= int(cfg.get("cluster_open", MAX_SAME_DIRECTION_OPEN)) or recent_n >= int(
            cfg.get("cluster_recent", MAX_SAME_DIRECTION_RECENT)):
        return "cluster_limit"
    return None


_HTF_HOURS = {"4h": 4, "1d": 24, "1w": 168, "1h": 1}


def _weekend_beyond_features(setup: CRTSetup, df_1h_raw: pd.DataFrame | None, strategy: str,
                             bingx_symbol: str) -> dict:
    """09.12 (kullanici, XAG 1D #343): C1 ile C2 arasindaki OLU SEANS (hafta sonu) BingX barlari C1 ucunu gecti mi?

    YALNIZ OLCUM -- motor karari degismez (kullanici karari: seans grafigi kalir, hafta sonu sayilmaz). BingX kripto
    disi sentetikleri 7/24 isletiyor; kullanicinin BingX (UTC) grafiginde hafta sonu mumu C1 ucunun otesinde kapanip
    setup "kirilim" gorunebiliyor, motorun seans grafiginde ise C2 iceriden acilip supuruyor. Kaynak store'un ham 1H
    barlari (09.12'den beri store "1h_wkend": REST derin cekiminin eledigi olu barlar; WS yazmaz) -- yoksa olcum yazilmaz.
      wkend_n: C1 bitisi ile C2 etiketi arasindaki olu 1H bar sayisi
      wkend_beyond_frac: olu barlarin C1 ucunu asma miktari / C1 araligi (negatif = ulasmadi)
      wkend_close_beyond: olu barlardan biri C1 ucunun otesinde KAPANDI mi (1/0)
    """
    if (not is_session_symbol(bingx_symbol) or df_1h_raw is None or df_1h_raw.empty
            or setup.crt_bar_time is None or setup.purge_time is None):
        return {}
    try:
        hi, lo = float(setup.key_level_high or 0), float(setup.key_level_low or 0)
        rng = hi - lo
        if rng <= 0:
            return {}
        c1 = pd.Timestamp(setup.crt_bar_time)
        c1 = c1.tz_localize("UTC") if c1.tzinfo is None else c1.tz_convert("UTC")
        c2 = pd.Timestamp(setup.purge_time)
        c2 = c2.tz_localize("UTC") if c2.tzinfo is None else c2.tz_convert("UTC")
        start = c1 + pd.Timedelta(hours=_HTF_HOURS.get(strategy, 4))
        win = df_1h_raw[(df_1h_raw.index >= start) & (df_1h_raw.index < c2)]
        if win.empty:
            return {}
        live = fx_session.drop_dead_session(win, bingx_symbol)
        dead = win.loc[~win.index.isin(live.index)]
        if dead.empty:
            return {}
        if setup.direction == "SHORT":
            beyond = (float(dead["high"].max()) - hi) / rng
            close_beyond = bool((dead["close"] > hi).any())
        else:
            beyond = (lo - float(dead["low"].min())) / rng
            close_beyond = bool((dead["close"] < lo).any())
        return {"wkend_n": int(len(dead)), "wkend_beyond_frac": round(beyond, 4),
                "wkend_close_beyond": int(close_beyond)}
    except Exception as e:   # olcum akisi bozmasin
        log.debug("wkend olcumu basarisiz %s: %s", bingx_symbol, e)
        return {}


def _liq_sweep_state(setup: CRTSetup, df_ltf: pd.DataFrame | None, strategy: str) -> dict | None:
    """LIQ_SWEEP kapisi (28.10): kural bu setup'a uygulaniyorsa {"level", "swept", "ext"}; uygulanmiyorsa None.

    `swept`: C2 acilisindan beri bir LTF mumu seviyeyi deldi (LONG low < seviye, SHORT high > seviye). `ext`: o
    araliktaki yeni uc (LONG min low / SHORT max high) -- swept ise yeni SL. Seviye ve uzaklik setup'in kendi
    olcumunden (`score_features.liq_beyond_*`, her tespitte taze)."""
    if strategy not in LIQ_SWEEP_REQUIRED_TFS or df_ltf is None or df_ltf.empty:
        return None
    feats = setup.score_features or {}
    if setup.purge_time is None:
        return None
    levels = []
    dist, level = feats.get("liq_beyond_atr"), feats.get("liq_beyond_level")
    if dist is not None and level is not None and float(dist) <= LIQ_NEAR_MAX_ATR:
        levels.append(float(level))
    # 13.11: LTF asil likidite (`crt_engine.ltf_liquidity_beyond`), <= LTF_LIQ_NEAR_MAX_ATR x HTF ATR
    # (ATR = C1 araligi / range_atr). Bant icindeki EN UZAK seviye alinmali -- yakini alip donen setup yine sahte.
    ra = feats.get("range_atr")
    c1_rng = float(setup.key_level_high or 0) - float(setup.key_level_low or 0)
    if LTF_LIQ_SWEEP_ENABLED and ra and c1_rng > 0:
        atr = c1_rng / float(ra)
        hrs = float(STRATEGY_CFG.get(strategy, {}).get("c2_hours", 4.0))
        ltf = ltf_liquidity_beyond(df_ltf, setup.direction, setup.crt_bar_time, setup.purge_time,
                                   setup.purge_extreme, hrs, hrs)
        near = [lv for lv in ltf if abs(lv - float(setup.purge_extreme)) <= LTF_LIQ_NEAR_MAX_ATR * atr]
        if near and isinstance(setup.score_features, dict):
            setup.score_features["ltf_liq_atr"] = round(abs(near[-1] - float(setup.purge_extreme)) / atr, 4)
        if strategy in LTF_LIQ_SWEEP_TFS:   # 01.12: 1D'de yalniz olcum
            levels += near
    if not levels:
        return None
    level = min(levels) if setup.direction == "LONG" else max(levels)
    start = pd.Timestamp(setup.purge_time)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    # 30.11: Pazartesi FX C2'si Pazar acilis oncesi barlardan baslar (session.ltf_c2_start)
    start = fx_session.ltf_c2_start(start, float(STRATEGY_CFG.get(strategy, {}).get("c2_hours", 4.0)))
    seg = df_ltf[df_ltf.index >= start]
    if seg.empty:
        return {"level": float(level), "swept": False, "ext": None}
    if setup.direction == "LONG":
        ext = float(seg["low"].min())
        swept = ext < float(level)
    else:
        ext = float(seg["high"].max())
        swept = ext > float(level)
    return {"level": float(level), "swept": bool(swept), "ext": ext}


# Likidite kapisinda CRT bozulmasi (29.11, kullanici karari -- ARB 4H #258): kapi bu setup'a uygulaniyorsa (C2
# ucunun hemen otesinde alinmamis likidite) ve C2'den sonra KAPANMIS bir HTF mumu C2 ucunun (supurmenin kendisi,
# `purge_extreme`) otesinde kapandiysa (SHORT: close > C2 high, LONG: close < C2 low) setup biter -- radar/Journal
# `liq_broken`, log `SKIPPED (CRT BROKEN)`, bekleyen kayit silinir. Neden: supurmeden sonra yeni uc (SL) C2
# acilisindan bugune en uc fiyat oldugu icin sinirsiz kayiyordu; ARB'de C3 C2 tepesinin (0.11488) ustunde 0.11651'de
# kapandi, fiyat 0.12011'e cikti, motor o tepeden yeni CISD/BPR ile SL 0.12011'li "26.11 CRT'si" sinyali acti.
# Olcu C1 ucu degil C2 ucu (kullanici 29.11): LINK #181'de (kuralin dogdugu vaka) C3 C1 dibinin 9 tick altinda
# kapandi ama C2 dibinin hep ustunde kaldi, likidite iki mum sonra alinip TP'ye gitti -- C1 olcusu onu da eliyordu.
# Kapi yokken (yakin likidite yok) davranis degismez. False eski davranis.
LIQ_CRT_BREAK_CANCEL = True

# Gecmis dolum aramasinda (backfill + dinlenen emir) dolum mumu girise retest tarafindan gelmeli (29.11, LINK 1D #252;
# `_retest_side_ok`). Canli mum kapanisi yolu acilisi gormedigi icin kural orada yok; bolge tarafinda
# `crt_engine.IFVG_INVERT_AFTER_EXTREME` (inversion uctan sonra + C2 icinde de mitigasyon) ayni durumu engelliyor.
RETEST_SIDE_REQUIRED = True


def _crt_broken_after_c2(setup: CRTSetup, df_htf: pd.DataFrame | None, df_ltf: pd.DataFrame | None,
                         c2_hours: float, ltf_key: str):
    """C2'den sonra C2 ucunun (`setup.purge_extreme`) otesinde kapanan ilk KAPANMIS HTF mumunun acilisi ya da None.

    Supurme dalindaki `dataclasses.replace(purge_extreme=yeni uc)`'tan ONCE cagrilmali -- uc o anda C2'ninkidir.

    "Simdi" serinin son LTF mumunun bitisi (duvar saatiyle kirpilir): olusan HTF mumunun anlik fiyati
    kapanis sayilmaz."""
    if (df_htf is None or df_htf.empty or df_ltf is None or df_ltf.empty or setup.purge_time is None):
        return None
    c2_ext = setup.purge_extreme
    if c2_ext is None:
        return None
    start = pd.Timestamp(setup.purge_time)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    hrs = pd.Timedelta(hours=float(c2_hours))
    start = start + hrs                                  # C2'den sonraki ilk HTF mumu
    try:
        ltf_dur = pd.Timedelta(ltf_key)
    except ValueError:
        ltf_dur = pd.Timedelta(0)
    last = pd.Timestamp(df_ltf.index[-1])
    last = last.tz_localize("UTC") if last.tzinfo is None else last.tz_convert("UTC")
    end = min(last + ltf_dur, pd.Timestamp.now(tz="UTC"))
    idx = df_htf.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    mask = (idx >= start) & (idx + hrs <= end)
    if not mask.any():
        return None
    closes = df_htf["close"].values[mask]
    opens = idx[mask]
    hit = closes > float(c2_ext) if setup.direction == "SHORT" else closes < float(c2_ext)
    if not hit.any():
        return None
    return opens[int(hit.argmax())]


# Kalici silme (01.10, kullanici karari — IZLEME.md "Silinen waiting setup" H3): bekleyen kayit bir kez
# silindiyse ayni CRT'den (strateji + sembol + yon + purge) bir daha sinyal acilmaz. Kapi girdileri (skor, dar
# stop esigi, CRT penceresi) mum mum oynadigi icin sinirdaki setup silinip ilk gectigi mumda yeniden doguyordu:
# 09.09–01.10'da boyle dogan 13 islem 2 TP / 11 SL (−0.68 R/islem), kalan 54 islem +0.17. Muaf: `no_levels`
# (seviye henuz yok — veri), `week_close` (hafta boslugu kapisi zaten tutar). Restart'ta Journal'in
# `deleted_reason` satirlarindan yuklenir (yeni tablo yok). False yapmak eski davranisi geri getirir.
STICKY_DELETE_ENABLED = True
_STICKY_EXEMPT_REASONS = frozenset({"no_levels", "week_close", "liq_unswept"})   # 28.10: likidite sonra supurulunce setup yeniden acilabilmeli
_STICKY_LOOKBACK = timedelta(days=60)
_STICKY: set[tuple] = set()
_STICKY_LOADED = False
# Engellenen setup her LTF kapanisinda yeniden degerlendiriliyor; log satiri anahtar basina bir kez yazilir.
_STICKY_LOGGED: set[tuple] = set()

# Skor kilidi (30.11, kullanici karari: "surekli skor degisiyor, skor dustu deyip islemlere girmiyor"): sinyal
# WAITING (duyurulmus emir) ya da aktif olduktan sonra skor kapilari onu silmez -- `low_quality`, sinir skor
# kapisi, dolum anindaki skor (`missed_quality`) ve VOID FILL kayitli sinyale uygulanmaz; skor kayittaki haliyle
# kalir. Neden: 1D'de C2 gun boyu acik, skor mum icinde oynuyor (donus %, renk, fitil). BTC 1D 29.11: 21:40 TSI
# skor 6 (guclu C2 donusu %56 +1) ile WAITING, 23:00'te donus %36 -> skor 5 -> silindi, fiyat 00:00'da girise
# dokundu. 01.10-30.11 Journal: skor dususuyle silinen 42 WAITING sinyalin dolanlari toplam ~+1R (notr) -- silme
# bir sey kazandirmiyordu. Diger kapilar (bias, SL/TP, near_tp, CRT bozuldu, likidite...) aynen calisir;
# `pending_cisd` (duyurulmamis) eski kuralda. False yapmak eski davranisi geri getirir.
SCORE_LOCK_ON_RECORD = True
_SCORE_LOCK_LOGGED: set[tuple] = set()
# C2 kapaninca kilit dolmamis sinyalde biter (13.12, kullanici -- TIA 1D #390): kayit C2 acikken skor 6 (C2 doji +1,
# donus %56 +1), C2 kirmizi kapandi + donus %36 -> skor 4; kilit silmeyi engelledigi icin esigin altindaki sinyal
# WAITING'de kaldi. Kilidin gerekcesi C2 acikken mum ici oynamaydi; C2 kapaninca skor kesin. Yalniz C2'yi beklemeyen
# stratejilerde (1D/1W -- 4H zaten C2 kapanisinda kayit eder) ve yalniz DOLMAMIS sinyalde; dolmus islem kilitli kalir.
# False yapmak 30.11-13.12 davranisini geri getirir.
SCORE_LOCK_RELEASE_AT_C2_CLOSE = True
_SCORE_RELEASE_LOGGED: set[tuple] = set()

# Skoru esigin altindayken olan dokunus dolum degildir (17.12, kullanici -- XAUUSD 1D SHORT 14.12, US500 1D LONG
# 16.12): YENI kayitta (bekleyen sinyal yok) gecmis dolum aramasi ilk dokunusta durmaz; o anki as-of skor < esik ise
# o an sinyal (yani emir) yoktu -- dokunus atlanir, arama sonraki dokunustan surer. Eskiden ilk dokunusun skoru dusukse
# setup `missed_quality` ile olurdu: 1D'de C2 gun boyu acik, ilk saatlerde skor dusuk (XAU CISD+1 saat skor 4), C2
# kapaninca 8; fiyat girise ikinci kez donup TP'ye gitti, motor bakmadi. Potansiyel kayitlari (02.12-17.12): bu kapida
# dolan 10 islem 3 TP / 5 SL / 2 BE, +2.6R. Kayitli bekleyen sinyalde eski kural (emir gercekten bekliyordu).
# False yapmak eski davranisi geri getirir.
LOW_SCORE_TOUCH_SKIP = True
# 17.12 (kullanici, EURCHF 1D SHORT 15.12): TP yolunun %80'i kurali kacan-setup FVG emrine de -- `_runaway_fvg_entry`.
PREFILL_FVG_NEAR_TP = True
_LOW_SCORE_TOUCH_MAX = 48            # sembol/tespit basina en fazla bu kadar dokunus skorlanir (1h'te 2 gun)
_ASOF_SCORE_CACHE: dict[tuple, int | None] = {}   # gecmis an icin as-of skor degismez; her tespitte yeniden hesaplanmasin
_LOW_TOUCH_LOGGED: set[tuple] = set()

# Dinamik 1D bias -- YALNIZ OLCUM (17.12, kullanici: "bias C2'nin kapanmasini beklemeden dinamik calisamaz mi?"; gecmis
# veri testi yerine canli izleme). C2 acikken motor bias'i C1'e kadarki gunlerden okur; C2 kapaninca ict "failed low/high" ile
# donebiliyor (US500 1D LONG 16.12: BEARISH -> NEUTRAL, skor 3 -> 7). Karsi-olgu: o ana kadarki C2 kapanmis sayilir
# (`bias_dyn`), htf kalemi buna gore (hizali +2 / ters -2 / NEUTRAL'da reversal-at-PD +2). Bugunku motor setup'i
# almiyorken (skor < esik ya da bias ters) dinamik skor esigi gecip bias ters degilse ilk an `dyn_pass_at`. Izleme
# `/izleme` "1D dinamik bias (C2 acikken C2'yi gorsun) -- tuttu mu?". False yapmak olcumu kapatir.
DYN_BIAS_MEASURE = True
_DYN_PASS: dict[tuple, str] = {}


def _dyn_bias_features(setup, df_htf, static_bias: str, min_score: int, max_score: int) -> None:
    if setup is None or setup.c2_closed or not isinstance(setup.score_features, dict) or df_htf is None:
        return
    p0 = _as_utc(setup.purge_time)
    if p0 is None:
        return
    d = df_htf[df_htf.index <= _asof_index(df_htf, p0)]
    if d.empty or _as_utc(d.index[-1].to_pydatetime()) != p0:
        return
    d = d.copy()
    d.index = d.index - pd.Timedelta(days=1)   # olusan C2 'kapanmis' sayilsin (bias fonksiyonlari duvar saatine bakar)
    dyn = compute_daily_bias(d)
    long_ = setup.direction == "LONG"
    aligned = (dyn == "BULLISH") if long_ else (dyn == "BEARISH")
    contrary = (dyn == "BEARISH") if long_ else (dyn == "BULLISH")
    htf_dyn = 2 if aligned else (-2 if contrary else (2 if setup.score_features.get("rev_pd_ok") else 0))
    parts = setup.score_parts or {}
    if "raw" in parts:      # kirpilmamis ham toplam (skor 0'da kirpilir) -- _rescore_item formulu
        raw = int(parts.get("raw") or 0) - int(parts.get("htf") or 0) + htf_dyn
        smt = int(parts.get("smt") or 0)
        score_dyn = min(max_score, max(0, min(base_score_cap(STRATEGY_1D), raw - smt)) + smt)
    else:
        score_dyn = max(0, min(max_score, int(setup.bias_score or 0) - int(parts.get("htf") or 0) + htf_dyn))
    s_contrary = (static_bias == "BEARISH") if long_ else (static_bias == "BULLISH")
    f = setup.score_features
    f["bias_dyn"], f["score_dyn"] = dyn, score_dyn
    key = (STRATEGY_1D, setup.symbol, setup.direction, p0)
    if key not in _DYN_PASS and score_dyn >= min_score and not contrary and (
            int(setup.bias_score or 0) < min_score or s_contrary):
        _DYN_PASS[key] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        log.info("DYN BIAS PASS: %s %s skor %s -> %s, bias %s -> %s (olcum)", setup.symbol, setup.direction,
                 setup.bias_score, score_dyn, static_bias, dyn)
    if key in _DYN_PASS:
        f["dyn_pass_at"] = _DYN_PASS[key]


def _score_locked(sig, setup) -> bool:
    """Kayitli sinyal ayni CRT'nin WAITING / aktif kaydiysa skor kapilari ona uygulanmaz."""
    if not SCORE_LOCK_ON_RECORD or sig is None or setup is None:
        return False
    if sig.status not in (WAITING_STATUS, "active"):
        return False
    if (sig.direction or "").upper() != (setup.direction or "").upper():
        return False
    if sig.purge_time is None or setup.purge_time is None:
        return False
    if _as_utc(sig.purge_time) != _as_utc(setup.purge_time):
        return False
    if (SCORE_LOCK_RELEASE_AT_C2_CLOSE and getattr(setup, "c2_closed", False)
            and sig.status == WAITING_STATUS and sig.entry_filled_time is None
            and not STRATEGY_CFG.get(sig.timeframe, {}).get("require_c2_closed", True)):
        key = _sticky_key(sig.timeframe, sig.symbol, sig.direction, sig.purge_time)
        if key not in _SCORE_RELEASE_LOGGED:
            _SCORE_RELEASE_LOGGED.add(key)
            log.info("SCORE LOCK RELEASED (C2 closed): %s %s %s -- dolmamis sinyal, skor kapilari uygulanir.",
                     sig.symbol, sig.timeframe, sig.direction)
        return False
    return True


def _log_score_lock(sig, setup, strategy: str | None, score, min_score) -> None:
    key = _sticky_key(strategy, setup.symbol, setup.direction, setup.purge_time)
    if key in _SCORE_LOCK_LOGGED:
        return
    _SCORE_LOCK_LOGGED.add(key)
    log.info("SCORE LOCK: %s %s skor %s (< %s) ama sinyal kayitli (%s, skor %s) -- silinmez.",
             setup.symbol, setup.direction, score, min_score, sig.status, sig.bias_score)


def _sticky_key(strategy: str | None, symbol: str | None, direction: str | None, purge_time) -> tuple:
    return (strategy or STRATEGY_4H, symbol, (direction or "").upper(), _as_naive(purge_time))


def _mark_sticky(s: Signal, reason: str) -> None:
    if reason in _STICKY_EXEMPT_REASONS or getattr(s, "purge_time", None) is None:
        return
    _STICKY.add(_sticky_key(s.timeframe, s.symbol, s.direction, s.purge_time))


async def _load_sticky(session: AsyncSession) -> None:
    """Ilk cagrida Journal'daki silinmis setup anahtarlarini yukler (son 60 gun)."""
    global _STICKY_LOADED
    if _STICKY_LOADED:
        return
    _STICKY_LOADED = True
    since = _as_naive(datetime.now(timezone.utc) - _STICKY_LOOKBACK)
    t = SetupJournal
    rows = (await session.execute(
        select(t.strategy, t.symbol, t.direction, t.purge_time).where(
            t.deleted_reason.is_not(None),
            t.deleted_reason.not_in(tuple(_STICKY_EXEMPT_REASONS)),
            t.deleted_at >= since,
        )
    )).all()
    for r in rows:
        _STICKY.add(_sticky_key(r.strategy, r.symbol, r.direction, r.purge_time))
    log.info("STICKY DELETE: %d silinmis setup anahtari yuklendi", len(rows))


async def _was_deleted_before(session: AsyncSession, setup: CRTSetup) -> bool:
    if not STICKY_DELETE_ENABLED or setup.purge_time is None:
        return False
    try:
        await _load_sticky(session)
    except Exception:
        log.exception("sticky delete load failed")
    return _sticky_key(setup.timeframe, setup.symbol, setup.direction, setup.purge_time) in _STICKY


async def _has_open_signal_for_symbol(
    session: AsyncSession,
    symbol: str,
    timeframe: str = STRATEGY_4H,
    *,
    exclude_id: int | None = None,
    filled_only: bool = False,
) -> bool:
    q = select(Signal.id).where(
        Signal.symbol == symbol,
        Signal.timeframe == timeframe,
        (Signal.status == "active") if filled_only else Signal.status.in_(list(OPEN_STATUSES)),
    )
    if exclude_id is not None:
        q = q.where(Signal.id != exclude_id)
    result = await session.execute(q)
    return result.first() is not None


async def _get_open_signal(
    session: AsyncSession,
    symbol: str,
    timeframe: str,
) -> Signal | None:
    result = await session.execute(
        select(Signal).where(
            Signal.symbol == symbol,
            Signal.timeframe == timeframe,
            Signal.status.in_(list(OPEN_STATUSES)),
        )
    )
    return result.scalars().first()


async def _get_pending_signal(
    session: AsyncSession,
    symbol: str,
    timeframe: str,
) -> Signal | None:
    result = await session.execute(
        select(Signal).where(
            Signal.symbol == symbol,
            Signal.timeframe == timeframe,
            Signal.status == PENDING_STATUS,
        )
    )
    return result.scalars().first()


async def _get_unfilled_setup_signal(
    session: AsyncSession,
    symbol: str,
    timeframe: str,
) -> Signal | None:
    """pending_cisd veya henuz dolmamis waiting_entry (C2 bekleyen 4H dahil)."""
    pending = await _get_pending_signal(session, symbol, timeframe)
    if pending is not None:
        return pending
    open_sig = await _get_open_signal(session, symbol, timeframe)
    if (
        open_sig is not None
        and open_sig.status == WAITING_STATUS
        and open_sig.entry_filled_time is None
    ):
        return open_sig
    return None


async def _delete_pending(
    session: AsyncSession,
    sig: Signal | None,
    reason: str,
) -> None:
    if sig is None:
        return
    log.info("PENDING DELETE: %s %s (%s)", sig.symbol, sig.direction, reason)
    _note_deleted(sig, reason)
    await session.delete(sig)
    await session.commit()
    _OPEN_SYMBOLS.discard((sig.symbol, sig.timeframe or STRATEGY_4H))


# ──────────────────── 1D potansiyel CRT bildirimi ────────────────────
# 1D, C2 kapanmadan fill yapmaz (11.09 karari). Kullanici manuel karar verebilsin
# diye CISD/MSS onayli ve tum kapilardan gecmis 1D setup'lar Telegram'a
# "POTANSIYEL" olarak bildirilir (14.09). C2 kapaninca ve setup sinyale donusmeden
# silinince ilk mesaja reply gider; fill olursa ACTIVE mesaji da ona reply olur.
# Motor davranisina etkisi yok. Tekrar gonderim `tg_potential_state` (DB) ile engellenir.
_POTENTIAL_OUTBOX: list[dict] = []

# 29.09 (kullanici karari): POTANSIYEL bildirimleri KAPALI -- hem 1D POTANSIYEL zinciri hem kapida
# elenen setup bildirimi (ELENDI). Tum stratejilerde yalniz WAITING ENTRY gider (`_notify_waiting`);
# ACTIVE / IPTAL ona reply olur. True yapmak eski davranisi geri getirir (kod duruyor).
POTENTIAL_NOTICES_ENABLED = False

# 24.10 (kullanici istegi): kapida elenen setup bildirimi ("POTANSIYEL ... ELENDI") 1D + 1W icin yeniden
# acik -- kullanici dolmadan TP'ye giden 1D/1W setuplardan habersiz kaliyordu. Skor tabani 4 (kullanici
# karari; Journal 25.09-24.10, TP once mi SL once mi: skor >= 4 1D %50 / 1W %50, 0-2 %18-26). 1D POTANSIYEL
# zinciri (tum kapilardan gecen setup) kapali kalir, WAITING onu karsiliyor. Motor karari degismez.
# 11.11: ESKI "ELENDI" zinciri kapandi -> yerine POTANSIYEL zinciri (asagi). Kod duruyor (eski satirlar okunur).
GATED_NOTICES_ENABLED = False
GATED_NOTICE_STRATEGIES = frozenset({STRATEGY_1D, STRATEGY_1W})
GATED_MIN_SCORE = 4

# 11.11 (kullanici karari): 1D / 1W POTANSIYEL zinciri -- motorun ALMADIGI kaliteli setup icin
#   CRT (C2 C1 ucunu supurdu, CISD yok)  -> "CRT" mesaji: yapi (C2 rengi yanlis degil, zayif donus cezasi yok)
#                                           + skor >= POT_CRT_MIN
#   CISD + kalite                        -> "POTANSIYEL WAITING" (CRT mesajina reply): RR >= min RR, skor >= POT_WAIT_MIN,
#                                           yapi; portfoy / bias kapilari ENGELLEMEZ (korele acik islem olsa bile)
#   C2 kapali + CISD var + kalite yok    -> "kalite yetersiz", zincir biter
#   fiyat girise degdi / sonuc           -> reply (islem acilmasa da; motorun %50 kismi kar + BE kuraliyla,
#                                           MESAJDAKI seviyelerden -- `_track_potential_bar`)
# Iptal mesaji YOK (kullanici): CRT asamasinda bozulan / yerine yenisi gelen zincir sessizce biter (sayfada "Iptal").
# Setup gercek sinyale donerse sinyalin WAITING / ACTIVE / sonuc mesajlari zincire reply olur (`_notify_waiting`),
# zincirin kendi sonucu gitmez. Journal 1D (25.09+): skor >= 5 + yapi + RR >= 2 haftada ~6, %54 TP once.
POTENTIAL_CHAIN_ENABLED = True
POT_STRATEGIES = frozenset({STRATEGY_1D, STRATEGY_1W})
POT_WAIT_MIN = {STRATEGY_1D: 5, STRATEGY_1W: 4}      # 1D 12.11 kullanici: 4 -> 5 (sinyal esigi 6 - 1); 1W sinyal esigi 6 - 2
POT_CRT_MIN = {STRATEGY_1D: 2, STRATEGY_1W: 2}       # WAITING esigi - 2
# 12.11 (kullanici: "mesaj kalabaligi"): CRT asamasi Telegram'a GITMEZ -- ilk mesaj CISD + kalitede POTANSIYEL WAITING.
# CRT satiri yine kaydedilir (Potential Signals "CRT · waiting CISD"), "kalite yetersiz" de yalniz CRT mesaji
# gitmis eski zincirlere reply. True = eski davranis.
POT_CRT_MESSAGE = False
# 02.12 (kullanici): POTANSIYEL WAITING de Telegram'a GITMEZ -- bildirim yalniz zincir dolunca (POTENTIAL ACTIVE) ve onun
# sonucu; dolmamis zincirin sonucu (TP no fill / sure doldu) da gitmez. Satir yine kaydedilir (Potential Signals sayfasi),
# gercek sinyalin WAITING mesaji normal gider. True = eski davranis.
POT_WAIT_MESSAGE = False
POT_HORIZON = {STRATEGY_1D: timedelta(hours=120), STRATEGY_1W: timedelta(days=9)}   # Journal ufku ile ayni
POT_LTF = {STRATEGY_1D: timedelta(hours=1), STRATEGY_1W: timedelta(hours=4)}
# WAITING'e izin veren kapilar: motor almiyor ama firsat suruyor (kalite ayrica olculur).
POT_WAIT_GATES = frozenset({
    "bias_mismatch", "low_quality", "score7_gate", "cluster_limit", "has_open", "corr_open", "duplicate",
    "same_setup", "deleted_before",
    # 02.12 (kullanici, KAS / BCH 1D 01.12): C2 acikken dusuk skorla girise degip elenen setup C2 kapaninca skor 8-9
    # aldi; firsat suruyor (seviyeler ayni), zincir bildirsin. Motor karari degismez; takip bildirim anindan.
    "missed_quality",
})
# Firsat bitti: TP tarafi tuketildi / fiyat SL'yi gecti / bayat. CRT asamasindaki zincir C2 kapaninca sessizce biter.
POT_DEAD_GATES = frozenset({
    "target_taken", "past_tp", "near_tp", "past_sl", "stale", "week_gap", "invalidated",
    "liq_unswept", "liq_broken", "tight_stop",
})
POT_LIVE_STATES = ("crt", "wait", "fill")
POT_NEW_STATES = frozenset({"crt", "wait", "fill", "lowq", "done", "signal"})


def _note_deleted(s: Signal, reason: str) -> None:
    """Setup Journal silme kaydi + potansiyel bildirimi gittiyse iptal reply'i kuyruga.

    Silme noktalari commit'ten once calisir ve nesne sonra expire olabilir; bu
    yuzden gereken alanlar burada kopyalanir, gonderim `_flush_potential_outbox`'ta.
    """
    journal.note_deleted(s, reason)
    _mark_sticky(s, reason)
    try:
        mid = getattr(s, "tg_potential_id", None)
        if mid:
            _POTENTIAL_OUTBOX.append({
                "symbol": s.symbol, "direction": s.direction,
                "reason": reason, "reply_to": int(mid),
                "strategy": getattr(s, "timeframe", None),
            })
    except Exception:
        log.exception("potential cancel queue failed for %s", getattr(s, "symbol", "?"))


async def _flush_potential_outbox(session: AsyncSession | None = None) -> None:
    if not _POTENTIAL_OUTBOX:
        return
    items = list(_POTENTIAL_OUTBOX)
    _POTENTIAL_OUTBOX.clear()
    if not tg_configured():
        return
    sent: list[int] = []
    for it in items:
        try:
            await send_potential_cancel(
                it["symbol"], it["direction"], it["reason"], it["reply_to"], it.get("strategy"),
                gated=bool(it.get("gated")),
            )
            sent.append(int(it["reply_to"]))
        except Exception:
            log.warning("telegram potential cancel failed for %s", it["symbol"])
    if session is not None and sent:
        # Zincir kapandi: ayni mesaja ikinci bir IPTAL gitmesin.
        try:
            await session.execute(
                update(PotentialNotice)
                .where(PotentialNotice.tg_message_id.in_(sent))
                .values(cancelled=True, updated_at=datetime.now(timezone.utc))
            )
            await session.commit()
        except Exception:
            log.exception("potential notice cancel flag failed")


async def _flush_journal_and_potential(session: AsyncSession) -> None:
    """Olay isleyicilerinin sonunda: Setup Journal yazimi + bekleyen iptal reply'lari."""
    await journal.flush(session)
    await _flush_potential_outbox(session)


_REJECTED_RETRY = timedelta(minutes=30)
_REJECTED_TRIED: dict[tuple, datetime] = {}


def _rejected_levels(todo, df_htf, df_1d, df_ltf, display_sym, market, htf_bias, strategy, cfg) -> list[dict]:
    """Elenen CRT adaylari icin journal notu; seviyesi bilinmeyenlerde skor + CISD/MSS seviyeleri (thread'de)."""
    out = []
    for r, known in todo:
        note = {
            "stage": r["reason"], "direction": r["direction"],
            "purge_time": r["purge_time"], "crt_bar_time": r["crt_bar_time"],
        }
        if not known:
            try:
                cand = r.get("setup") or build_rejected_setup(
                    df_htf, display_sym, market, htf_bias, r["crt_bar_time"], r["purge_time"],
                    r["direction"], df_1d=df_1d, timeframe=strategy, df_ltf=df_ltf,
                )
                if cand is not None:
                    note["score"] = cand.bias_score
                    note["parts"] = cand.score_parts
                    note["c1"] = _near_c1(cand.direction, cand.key_level_low, cand.key_level_high)
                    preview = _preview_trade_levels(cand, df_ltf, cfg["c2_hours"], cfg)
                    _apply_cisd_item(cand, (preview.get("features") or {}).get("cisd_disp"), strategy,
                                     int(cfg.get("max_score", MAX_QUALITY_SCORE)))
                    _apply_rsi_item(cand, df_ltf, strategy, cfg["c2_hours"], int(cfg.get("max_score", MAX_QUALITY_SCORE)))
                    note["score"] = cand.bias_score
                    note.update({k: preview[k] for k in ("rr", "entry", "sl", "tp", "model", "entries")
                                 if k in preview})
                    feats = dict(cand.score_features or {})
                    feats.update(preview.get("features") or {})
                    if r["reason"] == "not_selected":
                        # 12.12 (kullanici): secim aninda hedefi alinmis / stopu yenmis aday motorun ilk kademesinde
                        # (`target_consumed`, `stop_breached`) duser -- Eliminated "TP once"yu tanim geregi sayiyordu.
                        feats["ns_target_consumed"] = int(bool(getattr(cand, "target_consumed", False)))
                        feats["ns_stop_breached"] = int(bool(getattr(cand, "stop_breached", False)))
                    note["features"] = feats or None
            except Exception:
                log.exception("rejected CRT levels failed for %s %s", display_sym, r.get("reason"))
        out.append(note)
    return out


async def _journal_rejected(
    rejected, setup, df_htf, df_1d, df_ltf, display_sym, market, htf_bias, weekly_bias, strategy, cfg,
) -> list[dict]:
    """detect_crt_setup'in setup'a cevirmeden eledigi adaylari (kapanmis C2) Setup Journal'a yaz.

    Motor karari degismez. Seviyeler anahtar basina bir kez hesaplanir (journal'da seviyesi olan
    aday tekrar hesaplanmaz); agir kisim thread'de, journal yazimi event loop'ta.
    """
    best_key = (setup.direction, journal._naive_utc(setup.purge_time)) if setup is not None else None
    now = datetime.now(timezone.utc)
    if len(_REJECTED_TRIED) > 5000:
        for k in [k for k, t in _REJECTED_TRIED.items() if now - t > timedelta(days=1)]:
            _REJECTED_TRIED.pop(k, None)
    todo, seen = [], set()
    for r in rejected:
        key = (r["direction"], journal._naive_utc(r["purge_time"]))
        # Ayni yon + C2 motorun setup'iyla (farkli C1) ortak journal anahtari: setup'in kaydini bozma.
        if key == best_key or key in seen:
            continue
        seen.add(key)
        known = journal.has_levels(strategy, display_sym, r["direction"], r["purge_time"])
        if not known:
            # Seviyesi cikmayan aday (cogu c2_breakout: CISD yok) her LTF kapanisinda yeniden
            # hesaplanmasin: anahtar basina _REJECTED_RETRY'de bir.
            tried_key = (strategy, display_sym) + key
            last = _REJECTED_TRIED.get(tried_key)
            if last is not None and now - last < _REJECTED_RETRY:
                known = True
            else:
                _REJECTED_TRIED[tried_key] = now
        todo.append((r, known))
    if not todo:
        return []
    notes = await _cpu(_rejected_levels, todo, df_htf, df_1d, df_ltf, display_sym, market, htf_bias, strategy, cfg)
    for n_ in notes:
        journal.note(
            strategy, display_sym, market, n_["stage"],
            direction=n_["direction"], purge_time=n_["purge_time"], crt_bar_time=n_["crt_bar_time"],
            score=n_.get("score"), bias=htf_bias, weekly_bias=weekly_bias, rr=n_.get("rr"),
            entry=n_.get("entry"), sl=n_.get("sl"), tp=n_.get("tp"), c2_closed=True, model=n_.get("model"),
            parts=n_.get("parts"), features=n_.get("features"), c1=n_.get("c1"),
            entries=n_.get("entries"),
        )
    return notes


# Bildirim zincirinin kalici durumu `potential_notices` tablosunda: kapida elenen setup'in
# Signal kaydi yoktur, tekrar gonderimi engelleyecek alan tasiyacak nesne de yok. Anahtar
# (strategy, symbol, direction, purge_time) — Setup Journal ile ayni. Durum
# "<open|closed>:<gated|pass>"; degistiginde zincire yeni bir reply gider, yani C2 kapanisi
# VE "kapi acildi/kapandi" gecisleri birer mesaj uretir. Kapi ADI durumun parcasi DEGIL:
# skor ve bias mum icinde salinip duruyor, her salinim mesaj olmamali.
_PREVIEW_NON_RADAR = frozenset({"features", "cisd_confirmed", "cisd_time"})


async def _get_potential_notice(
    session: AsyncSession, strategy: str, symbol: str, direction: str, purge_time,
) -> PotentialNotice | None:
    res = await session.execute(
        select(PotentialNotice).where(
            PotentialNotice.strategy == strategy,
            PotentialNotice.symbol == symbol,
            PotentialNotice.direction == direction,
            PotentialNotice.purge_time == _as_naive(purge_time),
        )
    )
    return res.scalars().first()


async def _signal_for_setup(
    session: AsyncSession, strategy: str, symbol: str, direction: str, purge_time,
) -> Signal | None:
    """Ayni CRT'nin (strateji + sembol + yon + purge) gercek sinyali -- durumu ne olursa olsun (28.11)."""
    pt = _as_naive(purge_time)
    if pt is None:
        return None
    res = await session.execute(select(Signal).where(
        Signal.timeframe == strategy, Signal.symbol == symbol, Signal.direction == direction,
    ))
    for sig in res.scalars().all():
        if sig.purge_time is not None and _as_naive(sig.purge_time) == pt:
            return sig
    return None


def _pot_corr_display(symbol: str) -> str | None:
    """Potansiyel zincirin korele paritesi (gercek sinyalin corr_open kapisiyla ayni eslestirme). 28.11."""
    try:
        from app.exchange import from_display_symbol
        cs = correlated_symbol(from_display_symbol(symbol)[0])
        return to_display_symbol(cs) if cs else None
    except Exception:
        return None


async def _pot_corr_trade_open(session: AsyncSession, strategy: str, symbol: str) -> bool:
    """28.11 (kullanici): korele paritenin potansiyel zinciri ISLEMDE mi (dolmus, bitmemis)? Oyleyse bu sembolun
    zinciri sayfaya hic yazilmaz."""
    corr = _pot_corr_display(symbol)
    if corr is None:
        return False
    res = await session.execute(select(PotentialNotice.id).where(
        PotentialNotice.strategy == strategy, PotentialNotice.symbol == corr,
        PotentialNotice.cancelled.is_(False), PotentialNotice.state == "fill",
    ))
    return res.first() is not None


async def _send_potential(
    session: AsyncSession,
    sig: Signal,
    cfg: dict,
    *,
    strategy: str,
    gate: str | None,
    crt_bar_time=None,
    persist_on_signal: bool = True,
) -> None:
    """POTANSIYEL bildirimi gonder/guncelle. `gate` doluysa setup o kapida elendi.

    Zincir durumu `potential_notices`'ta tutulur; `sig` DB'ye yazili olmayabilir.
    """
    state = f"{'closed' if sig.c2_closed else 'open'}:{'gated' if gate else 'pass'}"
    notice = await _get_potential_notice(session, strategy, sig.symbol, sig.direction, sig.purge_time)
    # Eski kayitlarda zincir durumu Signal uzerindeydi (sadece open/closed); notice yoksa
    # onu da kabul et ki bu degisiklikten once bildirilmis setuplar bastan mesaj uretmesin.
    legacy = getattr(sig, "tg_potential_state", None)
    if notice is None and legacy in (state, state.split(":")[0]):
        return
    if notice is not None and (notice.state == state or notice.cancelled):
        return
    # 24.10: Telegram kapaliyken de satir yazilir (/potential-signals sayfasi bildirim kaydini gosterir).
    # Telegram acik ama gonderim basarisizsa eskisi gibi yazilmaz -- sonraki degerlendirmede tekrar denenir.
    mid = None
    if tg_configured():
        purge = _as_utc(sig.purge_time)
        c2_close_at = purge + timedelta(hours=float(cfg["c2_hours"])) if purge else None
        reply_to = notice.tg_message_id if notice is not None else getattr(sig, "tg_potential_id", None)
        mid = await send_signal_potential(sig, c2_close_at=c2_close_at, reply_to=reply_to, gate=gate)
        if not mid:
            return
    if notice is None:
        notice = PotentialNotice(
            strategy=strategy, symbol=sig.symbol, direction=sig.direction,
            purge_time=_as_naive(sig.purge_time),
            crt_bar_time=_as_naive(crt_bar_time if crt_bar_time is not None else sig.crt_bar_time),
        )
        session.add(notice)
    # Zincirin SON mesaji saklanir: sonraki reply (C2 KAPALI / IPTAL / ACTIVE) ona gider
    # (15.09: ACTIVE eski C2 ACIK mesajina gidiyordu).
    if mid:
        notice.tg_message_id = mid
    notice.state = state
    notice.gate = gate
    # Sayfa icin bildirim anindaki seviyeler (her durum degisiminde -- C2 kapaninca seviyeler kesinlesir).
    notice.score = int(sig.bias_score or 0)
    notice.entry, notice.sl, notice.tp = sig.entry_price, sig.stop_loss, sig.take_profit
    notice.rr = sig.planned_rr
    notice.model = getattr(sig, "entry_model", None)
    notice.updated_at = datetime.now(timezone.utc)
    if persist_on_signal and mid:
        # IPTAL ve ACTIVE mesajlari Signal.tg_potential_id'yi okuyor; aynada tut.
        sig.tg_potential_id = mid
        sig.tg_potential_state = state
    await session.commit()
    log.info(
        "POTENTIAL %s%s: %s %s C2 %s Entry:%s SL:%s TP:%s (mid=%s)",
        strategy.upper(), f" GATED ({gate})" if gate else "",
        sig.symbol, sig.direction, "KAPALI" if sig.c2_closed else "ACIK",
        sig.entry_price, sig.stop_loss, sig.take_profit, mid,
    )


async def _notify_potential_1d(session: AsyncSession, sig: Signal, cfg: dict) -> None:
    """CISD onayli, tum kapilardan gecmis 1D setup: POTANSIYEL bildirimi."""
    try:
        notice = await _get_potential_notice(
            session, STRATEGY_1D, sig.symbol, sig.direction, sig.purge_time,
        )
        # Setup daha once kapida elendigi icin bildirildiyse zincir devam etsin:
        # C2 KAPALI / IPTAL / ACTIVE reply'lari o mesaja gitmeli.
        if notice is not None and notice.tg_message_id and not sig.tg_potential_id:
            sig.tg_potential_id = notice.tg_message_id
        await _send_potential(session, sig, cfg, strategy=STRATEGY_1D, gate=None)
    except Exception:
        log.exception("potential notify failed for %s", getattr(sig, "symbol", "?"))


# Kapida elenen setup icin mesaj YALNIZCA insanin motordan farkli karar verebilecegi
# kapilarda gider (18.09 aksami daraltildi). Disarida kalanlar "firsat zaten bitti"
# diyor: target_taken / past_tp (TP tarafi tuketilmis), past_sl (fiyat SL'yi gecmis),
# invalidated, stale. tight_stop ve no_cisd de olcum; manuel karar degil.
# Olculen sebep: ilk 2,5 saatte 16 zincirin 14'u bu kapilardandi (US100 LONG RR=0.19
# dahil) ve her biri ayrica IPTAL reply'i uretiyordu.
_GATED_NOTIFY_GATES = frozenset({
    "bias_mismatch", "low_quality", "score7_gate",
    "cluster_limit", "has_open", "corr_open", "duplicate", "same_setup",
})

# RR tabani: min RR'nin bu kesrinin altindaki setup manuel de alinmaz, mesaj gitmez.
# 2.0 minimumda taban 1.5 olur — "kil payi kacirdi" ile "zaten alinmaz" ayrimi.
_GATED_MIN_RR_FRAC = 0.75


async def _notify_gated_potential(
    session: AsyncSession,
    setup: CRTSetup,
    preview: dict,
    gate: str,
    *,
    strategy: str,
    cfg: dict,
    htf_bias: str | None,
    weekly_bias: str | None,
) -> None:
    """Kapida elenen 1D / 1W setup icin bilgi bildirimi (18.09 kullanici istegi; 24.10 1W + skor tabani).

    Motor bu setup'i ALMAZ; mesaj yalnizca manuel karar icin gider. Sartlar: CRT yapisi tam
    ve CISD/MSS onayli olsun (motorun CRT saymadigi adaylar — c2_breakout, c2_wrong_color,
    sweep_small, not_selected — buraya hic gelmez, onlar `setup is None` dalinda kaliyor),
    kapi `_GATED_NOTIFY_GATES` icinde olsun, skor `GATED_MIN_SCORE`'u ve RR tabani gecsin.
    """
    if POTENTIAL_CHAIN_ENABLED and strategy in POT_STRATEGIES:
        if setup is None or _pot_alt_excluded(getattr(setup, "symbol", None), getattr(setup, "market_type", None)):
            return   # 11.11 (kullanici): 1D altcoinlerinde potansiyel bildirimi simdilik yok
        await _potential_chain_step(session, setup, preview, gate, strategy=strategy)
        return
    if not GATED_NOTICES_ENABLED or strategy not in GATED_NOTICE_STRATEGIES:
        return
    try:
        if not preview.get("cisd_confirmed"):
            return
        if int(setup.bias_score or 0) < GATED_MIN_SCORE:
            return
        if preview.get("entry") is None or preview.get("sl") is None or preview.get("tp") is None:
            return
        if gate not in _GATED_NOTIFY_GATES:
            return
        rr = preview.get("rr")
        if rr is None or float(rr) < _GATED_MIN_RR_FRAC * _min_rr_for_market(setup.market_type):
            return
        sig = Signal(
            symbol=setup.symbol, direction=setup.direction, purge_type=setup.purge_type,
            bias_score=setup.bias_score, c2_closed=bool(setup.c2_closed),
            crt_bar_time=_as_naive(setup.crt_bar_time), purge_time=_as_naive(setup.purge_time),
            entry_price=preview.get("entry"), stop_loss=preview.get("sl"),
            take_profit=preview.get("tp"), planned_rr=preview.get("rr"),
            htf_bias=htf_bias, weekly_bias=weekly_bias,
            entry_model=preview.get("model") or "cisd",
            cisd_time=_as_naive(preview.get("cisd_time")),
            market_type=setup.market_type, timeframe=strategy,
        )
        # `sig` DB'ye YAZILMAZ (motor bu setup'i almiyor); durum notice satirinda tutulur.
        await _send_potential(
            session, sig, cfg, strategy=strategy, gate=gate,
            crt_bar_time=setup.crt_bar_time, persist_on_signal=False,
        )
    except Exception:
        log.exception("gated potential notify failed for %s", getattr(setup, "symbol", "?"))


async def _cancel_gated_notices(
    session: AsyncSession, strategy: str, symbol: str, reason: str, *, keep_purge_time=None,
    keep_direction: str | None = None, keep_crt_bar_time=None,
) -> None:
    """Sinyale donusmeden olen "elenen setup" bildirimlerine IPTAL reply'i kuyruga.

    Yalniz `:gated` durumundakiler; sinyale donusmus olanlarin iptalini `_note_deleted`
    zaten yapiyor (Signal.tg_potential_id uzerinden).

    ~~Ayni yonde yeni CRT = tasima (18.09)~~ -- **12.11'de kaldirildi**: anahtar tasiniyor, seviyeler eski
    setup'ta kaliyordu (AUDJPY 1D #112). Artik her eski satir kendi anahtariyla (mesajsiz) kapanir.

    11.11: yeni POTANSIYEL zincirinin CRT asamasi (`crt`) burada MESAJSIZ biter (kullanici: iptal mesaji yok);
    WAITING'i gitmis zincir (`wait` / `fill`) bitmez -- fiyat takibi mesajdaki seviyelerle surer.
    """
    if POTENTIAL_CHAIN_ENABLED and strategy in POT_STRATEGIES:
        await _end_potential_crt(session, strategy, symbol, reason, keep_purge_time, keep_direction)
    # 11.11: eski zincir kapali (GATED_NOTICES_ENABLED) ama hala acik eski satirlar (`:gated`) kapanmaya devam eder --
    # MESAJSIZ (kullanici: iptal mesaji yok); yoksa sayfada sonsuza dek "Watching" kalirdi.
    if not (GATED_NOTICES_ENABLED or POTENTIAL_CHAIN_ENABLED) or strategy not in GATED_NOTICE_STRATEGIES:
        return
    try:
        keep = _as_naive(keep_purge_time)
        res = await session.execute(
            select(PotentialNotice).where(
                PotentialNotice.strategy == strategy,
                PotentialNotice.symbol == symbol,
                PotentialNotice.cancelled.is_(False),
                PotentialNotice.state.like("%:gated"),
            )
        )
        stale = [n for n in res.scalars().all() if keep is None or n.purge_time != keep]
        if not stale:
            return
        # 12.11 (kullanici): TASIMA KALDIRILDI. Satir yeni CRT'nin anahtarina tasiniyor ama seviyeleri eski
        # setup'ta kaliyordu -- AUDJPY 1D #112: 10.11 C2'sinin bildirimi (Entry 109.27) 12.11 C2'sine tasindi,
        # sayfada 12.11 setup'unun tarihi + durumu ile 10.11'in seviyeleri ayni satirda. Eski zincir mesaj
        # gondermedigi icin (GATED_NOTICES_ENABLED kapali) tasimanin onledigi "IPTAL + yeni ELENDI" ikilisi de yok:
        # eski satir kendi anahtariyla kapanir, sonucu /potential-signals bildirimdeki seviyelerle hesaplar.
        # (`keep_direction` / `keep_crt_bar_time` artik kullanilmiyor; cagiranlar ayni kalsin diye imzada.)
        changed = False
        for n in stale:
            n.cancelled = True
            n.cancel_reason = reason
            n.updated_at = datetime.now(timezone.utc)
            changed = True
            if n.tg_message_id and GATED_NOTICES_ENABLED:
                _POTENTIAL_OUTBOX.append({
                    "symbol": n.symbol, "direction": n.direction,
                    "reason": reason, "reply_to": int(n.tg_message_id),
                    "strategy": strategy, "gated": True,
                })
        if changed:
            await session.commit()
    except Exception:
        log.exception("gated potential cancel failed for %s", symbol)


# 11.11 (kullanici): 1D'ye eklenen altcoinler icin potansiyel zinciri simdilik KAPALI (sinyal / WAITING normal gider).
# 02.12 (kullanici, "sinyalleri kacirmayalim"): ACIK. Altcoinde WAITING esigi sinyal esigi - 1 (03.12: 6 - 1 = 5, `_pot_wait_min`).
POT_ALTS_ENABLED = True
POT_WAIT_MIN_ALT_1D = MIN_QUALITY_SCORE_1D_ALT - 1


def _pot_is_alt(symbol: str | None, market: str | None) -> bool:
    sym = (symbol or "").upper().replace("-", "").replace(".P", "")
    return (market or "").lower() == "crypto" and sym not in _SMT_MAJORS


def _pot_wait_min(strategy: str, symbol: str | None, market: str | None) -> int:
    thr = POT_WAIT_MIN[strategy]
    if strategy == STRATEGY_1D and _pot_is_alt(symbol, market):
        thr = max(thr, POT_WAIT_MIN_ALT_1D)
    return thr


def _pot_alt_excluded(symbol: str | None, market: str | None) -> bool:
    return (not POT_ALTS_ENABLED) and _pot_is_alt(symbol, market)


async def _pot_send(text: str, reply_to: int | None) -> int | None:
    if not tg_configured():
        return None
    try:
        return await send_text(text, reply_to=reply_to)
    except Exception:
        log.warning("telegram potential chain send failed")
        return None


def _pot_quality(setup: CRTSetup, preview: dict, gate: str, strategy: str) -> tuple[bool, bool, bool]:
    """(yapi, cisd_seviyeli, waiting_kalitesi)."""
    parts = setup.score_parts or {}
    structural = (parts.get("base") or 0) > 0 and (parts.get("reclaim") or 0) >= 0
    cisd_ok = bool(preview.get("cisd_confirmed")) and all(
        preview.get(k) is not None for k in ("entry", "sl", "tp"))
    rr = preview.get("rr")
    quality = (
        structural and cisd_ok and gate in POT_WAIT_GATES and rr is not None
        and float(rr) >= _min_rr_for_market(setup.market_type)
        and float(rr) <= POT_MAX_RR   # 28.11 (kullanici): 5R ustu gercekci degil (OILBRENT 1D 32.13R)
        and int(setup.bias_score or 0) >= _pot_wait_min(strategy, setup.symbol, setup.market_type)
    )
    return structural, cisd_ok, quality


async def _potential_chain_step(
    session: AsyncSession, setup: CRTSetup, preview: dict, gate: str, *, strategy: str,
) -> None:
    """1D / 1W POTANSIYEL zinciri, kapida elenen setup'in her degerlendirmesinde (11.11). Motor karari DEGISMEZ."""
    try:
        notice = await _get_potential_notice(session, strategy, setup.symbol, setup.direction, setup.purge_time)
        if notice is not None and (notice.cancelled or notice.state not in POT_NEW_STATES):
            return   # eski zincir (open:gated ...) ya da sessizce bitmis
        if notice is not None and notice.state != "crt":
            return   # WAITING gitti / bitti / sinyal: fiyat takibi ya da sinyal mesajlari surduruyor
        if await _pot_corr_trade_open(session, strategy, setup.symbol):
            # 28.11 (kullanici): korele parite potansiyel islemde -- bu zincir yazilmaz (CRT asamasindaki satir da duser).
            if notice is not None:
                notice.cancelled, notice.cancel_reason, notice.updated_at = True, POT_CORR_REASON, datetime.now(timezone.utc)
                await session.commit()
            return
        # 28.11 (GBPNZD 1D 24.11): sinyal backfill'le ACTIVE dogdu, 1 sn sonra ayni CRT'nin yeniden tespiti KENDI acik
        # sinyaline "has_open" deyip POTENTIAL WAITING gonderdi (USDJPY 1D 29.10 eski zincirde ayni). Gercek sinyali olan
        # setup potansiyel degildir: zincir acilmaz, CRT asamasindaysa sinyale gecer.
        if await _signal_for_setup(session, strategy, setup.symbol, setup.direction, setup.purge_time) is not None:
            if notice is not None:
                notice.state, notice.updated_at = "signal", datetime.now(timezone.utc)
                await session.commit()
            return
        structural, cisd_ok, quality = _pot_quality(setup, preview, gate, strategy)
        score = int(setup.bias_score or 0)
        now = datetime.now(timezone.utc)
        if quality:
            text = format_potential_waiting(
                setup.symbol, strategy, setup.direction, preview.get("entry"), preview.get("sl"), preview.get("tp"),
                preview.get("rr"), score, gate, preview.get("model") or "cisd",
            )
            mid = None
            if POT_WAIT_MESSAGE:
                mid = await _pot_send(text, notice.tg_message_id if notice is not None else None)
            if notice is None:
                notice = PotentialNotice(
                    strategy=strategy, symbol=setup.symbol, direction=setup.direction,
                    purge_time=_as_naive(setup.purge_time), crt_bar_time=_as_naive(setup.crt_bar_time),
                )
                session.add(notice)
            if mid:
                notice.tg_message_id = mid
            notice.state, notice.gate, notice.score = "wait", gate, score
            notice.entry, notice.sl, notice.tp = preview.get("entry"), preview.get("sl"), preview.get("tp")
            notice.rr, notice.model = preview.get("rr"), preview.get("model") or "cisd"
            notice.cisd_time = _as_naive(preview.get("cisd_time"))
            notice.wait_at = notice.tracked_to = now.replace(tzinfo=None)
            notice.updated_at = now
            await session.commit()
            log.info("POTENTIAL WAITING %s: %s %s skor %s RR %s gate=%s Entry:%s SL:%s TP:%s (mid=%s)",
                     strategy.upper(), setup.symbol, setup.direction, score, preview.get("rr"), gate,
                     preview.get("entry"), preview.get("sl"), preview.get("tp"), mid)
            return
        if notice is None:
            # CRT mesaji: yapi + skor; CISD varsa ve C2 kapaliysa karar kesin (kalite yok) -> hic mesaj yok.
            if gate in POT_DEAD_GATES or not structural or score < POT_CRT_MIN[strategy]:
                return
            if cisd_ok and setup.c2_closed:
                return
            target = setup.key_level_low if setup.direction == "SHORT" else setup.key_level_high
            mid = None
            if POT_CRT_MESSAGE:
                mid = await _pot_send(format_potential_crt(setup.symbol, strategy, setup.direction, target, score), None)
            if POT_CRT_MESSAGE and tg_configured() and not mid:
                return   # gonderim basarisiz: sonraki degerlendirmede tekrar
            notice = PotentialNotice(
                strategy=strategy, symbol=setup.symbol, direction=setup.direction,
                purge_time=_as_naive(setup.purge_time), crt_bar_time=_as_naive(setup.crt_bar_time),
                tg_message_id=mid, state="crt", gate=gate, score=score, tp=target, updated_at=now,
            )
            session.add(notice)
            await session.commit()
            log.info("POTENTIAL CRT %s: %s %s skor %s gate=%s (mid=%s)",
                     strategy.upper(), setup.symbol, setup.direction, score, gate, mid)
            return
        # CRT asamasi, WAITING kalitesi yok
        if not setup.c2_closed:
            return   # C2 acik: skor / RR mum icinde oynuyor, kapanisi bekle
        if gate in POT_DEAD_GATES:
            notice.cancelled, notice.cancel_reason, notice.updated_at = True, gate, now
            await session.commit()
            return
        if cisd_ok:
            mid = None
            if notice.tg_message_id:   # CRT mesaji gitmemisse (12.11+) tek basina "kalite yetersiz" anlamsiz
                mid = await _pot_send(format_potential_lowq(setup.symbol, strategy, score, preview.get("rr"),
                                                            setup.direction),
                                      notice.tg_message_id)
            if mid:
                notice.tg_message_id = mid
            notice.state, notice.gate, notice.score, notice.rr = "lowq", gate, score, preview.get("rr")
            notice.cisd_time = _as_naive(preview.get("cisd_time"))
            notice.updated_at = now
            await session.commit()
            log.info("POTENTIAL LOW QUALITY %s: %s %s skor %s RR %s gate=%s",
                     strategy.upper(), setup.symbol, setup.direction, score, preview.get("rr"), gate)
    except Exception:
        log.exception("potential chain step failed for %s", getattr(setup, "symbol", "?"))


async def _end_potential_crt(session: AsyncSession, strategy: str, symbol: str, reason: str,
                             keep_purge_time=None, keep_direction: str | None = None) -> None:
    """CRT asamasindaki zincir (WAITING gitmemis) setup bozulunca / yerine yenisi gelince MESAJSIZ biter."""
    try:
        keep = _as_naive(keep_purge_time)
        res = await session.execute(select(PotentialNotice).where(
            PotentialNotice.strategy == strategy, PotentialNotice.symbol == symbol,
            PotentialNotice.cancelled.is_(False), PotentialNotice.state == "crt",
        ))
        rows = [n for n in res.scalars().all()
                if keep is None or not (n.purge_time == keep and n.direction == keep_direction)]
        for n in rows:
            n.cancelled, n.cancel_reason, n.updated_at = True, reason, datetime.now(timezone.utc)
        if rows:
            await session.commit()
    except Exception:
        log.exception("potential crt end failed for %s", symbol)


def _pot_hits(n: PotentialNotice, high: float, low: float) -> tuple[bool, bool, bool, bool]:
    """(giris, SL, TP, TP yolunun %50'si) -- mesajdaki seviyeler."""
    if n.direction == "LONG":
        half = n.entry + 0.5 * (n.tp - n.entry)
        return low <= n.entry, low <= n.sl, high >= n.tp, high >= half
    half = n.entry - 0.5 * (n.entry - n.tp)
    return high >= n.entry, high >= n.sl, low <= n.tp, low <= half


# 28.11 (kullanici): korele paritenin potansiyel zinciri doldu (islemde) -> bu zincir sayfaya yazilmaz. Satir silinmez
# (yeniden kurulmasin diye cancelled + bu neden), /potential-signals gizler. Mesaj yok.
POT_CORR_REASON = "corr_potential"
POT_MAX_RR = 5.0   # 28.11 (kullanici, once 10): potansiyel WAITING RR tavani; ustu "kalite yok" (lowq), sayfa da gizler


async def _pot_corr_in_trade(session: AsyncSession, strategy: str, n: PotentialNotice) -> str | None:
    """13.12 (kullanici: "korele paritede mevcut islem varsa, gercek sistemimizdeki gibi 2. islem hic mevcut olmamali"):
    zincir dolarken korele parite islemde mi -- ayni stratejide dolmus (`active`) gercek sinyal ya da dolmus, bitmemis
    potansiyel zincir. Gercek sistemin `corr_open` kapisi dolum aninda da bakar (03.12, yalniz dolmus islem); ayni eslestirme
    (`correlated_symbol`). Doluysa kisa aciklama, degilse None."""
    corr = _pot_corr_display(n.symbol)
    if corr is None:
        return None
    sig = (await session.execute(select(Signal.id).where(
        Signal.timeframe == strategy, Signal.symbol == corr, Signal.status == "active"))).first()
    if sig is not None:
        return f"{corr} sinyal #{sig[0]}"
    pot = (await session.execute(select(PotentialNotice.id).where(
        PotentialNotice.strategy == strategy, PotentialNotice.symbol == corr, PotentialNotice.id != n.id,
        PotentialNotice.cancelled.is_(False), PotentialNotice.state == "fill"))).first()
    if pot is not None:
        return f"{corr} potansiyel #{pot[0]}"
    return None


async def _pot_drop_correlated(session: AsyncSession, strategy: str, n: PotentialNotice) -> None:
    """Zincir doldugu an korele paritenin dolmamis (crt / wait) zincirini sessizce dusur. 28.11."""
    try:
        corr = _pot_corr_display(n.symbol)
        if corr is None:
            return
        res = await session.execute(select(PotentialNotice).where(
            PotentialNotice.strategy == strategy, PotentialNotice.symbol == corr,
            PotentialNotice.cancelled.is_(False), PotentialNotice.state.in_(("crt", "wait")),
        ))
        for o in res.scalars().all():
            o.cancelled, o.cancel_reason, o.updated_at = True, POT_CORR_REASON, datetime.now(timezone.utc)
            log.info("POTENTIAL CORR DROP %s: %s %s (korele %s %s doldu)", strategy.upper(), o.symbol, o.direction,
                     n.symbol, n.direction)
    except Exception:
        log.exception("potential corr drop failed for %s", getattr(n, "symbol", "?"))


POT_PARTIAL_OFF_SINCE = datetime(2026, 11, 22)   # 22.11: 1D kismi kar kapandi (STRATEGY_CFG); oncesinde dolan zincir eski kural


def _pot_partial_frac(n) -> float | None:
    """Zincirin kismi kar kesri: motorun strateji ayari (`partial_close_fraction`; 1D 22.11'den beri None, 1W 0.5).
    22.11'den once dolmus zincir eski kuralla (0.5) kapanir -- mesaji o kurala gore gitti."""
    fa = getattr(n, "filled_at", None)
    if fa is not None and fa.replace(tzinfo=None) < POT_PARTIAL_OFF_SINCE:
        return 0.5
    cfg = STRATEGY_CFG.get(getattr(n, "strategy", None) or "") or {}
    f = cfg.get("partial_close_fraction")
    return float(f) if f else None


def pot_step_bar(n: PotentialNotice, bar_ts: datetime, high: float, low: float, ltf: timedelta) -> list[str]:
    """Zincirin fiyat adimi (saf; DB / Telegram yok). Donus: olaylar ("fill", "result").

    Motorun kurallari: dolum mumunda yalniz orijinal SL (mum ici sira bilinmez) · dolumdan sonra TP yolunun
    %50'si gorulunce SL girise (`partial_at` = o mum) -- kismi kar aciksa (`_pot_partial_frac`, 1W) yarisi da o seviyeden
    kapanir; BE tetik mumundan SONRAKI mumdan gecerli (koruma geriye uygulanmaz) · ayni mumda stop ve TP -> stop.
    R: kismi kar acik (f = 0.5): tp 0.75 x RR, be50 0.25 x RR · kapali (22.11, 1D): tp RR, be 0 · sl -1.
    """
    ev: list[str] = []
    rr = float(n.rr or 0.0)
    hit_e, hit_sl, hit_tp, hit_half = _pot_hits(n, high, low)

    def _done(res: str, r):
        n.result, n.result_r, n.state = res, r, "done"
        n.result_at = (bar_ts + ltf).replace(tzinfo=None)
        ev.append("result")

    if n.state == "wait":
        if hit_e:
            n.state, n.filled_at = "fill", bar_ts.replace(tzinfo=None)
            ev.append("fill")
            if hit_sl:
                _done("sl", -1.0)
        elif hit_tp:
            _done("tp_nofill", None)
        return ev
    if n.state == "fill":
        if n.filled_at is not None and bar_ts.replace(tzinfo=None) <= n.filled_at:
            return ev   # dolum mumu zaten islendi
        partial = n.partial_at is not None          # %50 goruldu -> BE (kismi kar aciksa yarisi da alindi)
        frac = _pot_partial_frac(n)
        stop_hit = hit_sl if not partial else (low <= n.entry if n.direction == "LONG" else high >= n.entry)
        if stop_hit:
            if not partial:
                _done("sl", -1.0)
            elif frac:
                _done("be50", round(frac * 0.5 * rr, 2))
            else:
                _done("be", 0.0)
        elif hit_tp:
            f_tp = frac if partial and frac else 0.0
            _done("tp", round(f_tp * 0.5 * rr + (1.0 - f_tp) * rr, 2))
        elif hit_half and not partial:
            n.partial_at = bar_ts.replace(tzinfo=None)
    return ev


def pot_bars(df, since, ltf: timedelta, until=None) -> list[tuple[datetime, float, float]]:
    """Kapanmis mumlardan (son satir olusan mum, haric) KAPANISI `since`ten sonra ve `until`e kadar olanlar:
    [(acilis UTC aware, high, low)]. Indeks sirali kabul edilir; ikili arama + numpy (11.11: tum seriyi iterrows ile
    gezmek Potential Signals sayfasini 58 sn surduruyor, event loop'u bloke ediyordu). `since` / `until` naive UTC."""
    if df is None or len(df) < 2:
        return []
    closed = df.iloc[:-1]
    idx = closed.index

    def _ts(x):
        t = pd.Timestamp(x)
        if idx.tz is not None:
            t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        elif t.tzinfo is not None:
            t = t.tz_convert("UTC").tz_localize(None)
        return t

    lo = idx.searchsorted(_ts(since) - ltf, side="right") if since is not None else 0   # kapanis > since
    hi = idx.searchsorted(_ts(until) - ltf, side="right") if until is not None else len(idx)   # kapanis <= until
    if hi <= lo:
        return []
    sub = closed.iloc[lo:hi]
    out = []
    for ts, h, l_ in zip(sub.index, sub["high"].to_numpy(), sub["low"].to_numpy()):
        bts = ts.to_pydatetime()
        if bts.tzinfo is None:
            bts = bts.replace(tzinfo=timezone.utc)
        out.append((bts, float(h), float(l_)))
    return out


async def _track_potential_bar(session: AsyncSession, strategy: str, symbol: str, df_ltf) -> None:
    """Potansiyel zincirin fiyat takibi: kapanmis LTF mumlari (restart'ta `tracked_to`'dan devam). 11.11."""
    if not POTENTIAL_CHAIN_ENABLED or strategy not in POT_STRATEGIES:
        return
    try:
        res = await session.execute(select(PotentialNotice).where(
            PotentialNotice.strategy == strategy, PotentialNotice.symbol == symbol,
            PotentialNotice.cancelled.is_(False), PotentialNotice.state.in_(POT_LIVE_STATES),
        ))
        rows = res.scalars().all()
        if not rows:
            return
        ltf, now = POT_LTF[strategy], datetime.now(timezone.utc)
        changed = False
        for n in rows:
            # 28.11 (OILWTI 1D 27.11): zincir WAITING'deyken sinyal backfill'le ACTIVE dogdu (`_notify_waiting` calismaz,
            # bag kurulmaz) -> zincir kendi sonucunu da gonderiyordu. Sinyal varsa zincir susar, mesajlari sinyal surdurur.
            if await _signal_for_setup(session, strategy, n.symbol, n.direction, n.purge_time) is not None:
                n.state, n.updated_at = "signal", now
                changed = True
                continue
            if n.state == "crt":
                # CISD hic gelmeyen CRT ufukta sessizce biter
                if now - _as_utc(n.created_at) > POT_HORIZON[strategy]:
                    n.cancelled, n.cancel_reason, n.updated_at = True, "expired", now
                    changed = True
                continue
            if df_ltf is not None and len(df_ltf) >= 2 and n.entry is not None and n.sl is not None and n.tp is not None:
                since = n.tracked_to or n.wait_at
                for bts, hi_, lo_ in pot_bars(df_ltf, since, ltf):   # yalniz kapanmis, `since`ten sonra kapanan
                    close_at = (bts + ltf).replace(tzinfo=None)
                    for e in pot_step_bar(n, bts, hi_, lo_, ltf):
                        if e == "fill":
                            # 13.12: korele parite islemdeyse ikinci islem yok -- zincir sessizce duser (ACTIVE gitmez),
                            # satir silinmez (yeniden kurulmasin), sayfa `POT_CORR_REASON`'u gizler.
                            busy = await _pot_corr_in_trade(session, strategy, n)
                            if busy is not None:
                                n.cancelled, n.cancel_reason = True, POT_CORR_REASON
                                log.info("POTENTIAL CORR DROP %s: %s %s dolumda (korele islemde: %s)",
                                         strategy.upper(), n.symbol, n.direction, busy)
                                break
                            await _pot_drop_correlated(session, strategy, n)
                            mid = await _pot_send(format_potential_filled(
                                n.symbol, strategy, n.direction, n.entry, n.sl, n.tp, n.rr, n.score, n.model), n.tg_message_id)
                            n.tg_message_id = mid or n.tg_message_id
                        else:
                            # 02.12: dolmamis zincirin sonucu (TP no fill) gitmez -- ACTIVE mesaji yoksa sessiz.
                            if POT_WAIT_MESSAGE or n.filled_at is not None:
                                mid = await _pot_send(format_potential_result(n.symbol, strategy, n.result,
                                                                              n.result_r, n.direction),
                                                      n.tg_message_id)
                                n.tg_message_id = mid or n.tg_message_id
                            log.info("POTENTIAL RESULT %s: %s %s %s %s", strategy.upper(), n.symbol, n.direction,
                                     n.result, n.result_r)
                    n.tracked_to = close_at
                    changed = True
                    if n.state == "done" or n.cancelled:
                        break
            if (not n.cancelled and n.state in ("wait", "fill") and n.wait_at is not None
                    and now - _as_utc(n.wait_at) > POT_HORIZON[strategy]):
                n.result, n.result_r, n.state = "expired", None, "done"
                n.result_at = now.replace(tzinfo=None)
                if POT_WAIT_MESSAGE or n.filled_at is not None:   # 02.12: dolmamis zincirin "sure doldu"su gitmez
                    mid = await _pot_send(format_potential_result(n.symbol, strategy, "expired", None, n.direction),
                                          n.tg_message_id)
                    n.tg_message_id = mid or n.tg_message_id
                changed = True
            if changed:
                n.updated_at = now
        if changed:
            await session.commit()
    except Exception:
        log.exception("potential track failed for %s %s", strategy, symbol)


def _calc_planned_rr(entry: float | None, sl: float | None, tp: float | None) -> float | None:
    if entry is None or sl is None or tp is None:
        return None
    risk = abs(entry - sl)
    if risk <= 0:
        return None
    reward = abs(tp - entry)
    return round(reward / risk, 2)


def _apply_signal_levels(
    sig: Signal,
    setup: CRTSetup,
    cisd,
    planned_rr: float,
    htf_bias: str,
    weekly_bias: str | None = None,
    *,
    status: str,
) -> None:
    sig.direction = setup.direction
    sig.purge_type = setup.purge_type
    sig.bias = setup.bias
    # Skor kilidi (30.11): WAITING / aktif kaydin skoru C2 ACIKKEN kayittaki haliyle kalir (mum ici oynama gosterilmez).
    # 12.12 (kullanici, AAVE 1D #376): C2 kapandiktan sonra skor guncel degeri izler -- kayit C2 acikken skor 6 (1D bias
    # NEUTRAL, C2 henuz bias'a girmemis), C2 kapaninca bias BEARISH -> 8; kilit 6'da tuttugu icin otomatik islem (>= 7)
    # emri gondermedi, radar 8 / Open Signals 6 gosterdi. Silme kilidi (`_score_locked`) aynen: dusen skor sinyali silmez.
    _lock = (SCORE_LOCK_ON_RECORD and sig.status in (WAITING_STATUS, "active") and sig.bias_score is not None
             and not getattr(setup, "c2_closed", False))
    if not _lock:
        if (sig.bias_score is not None and setup.bias_score is not None
                and float(sig.bias_score) != float(setup.bias_score)):
            log.info("SCORE UPDATE (C2 closed): %s %s %s -> %s", setup.symbol, setup.direction,
                     sig.bias_score, setup.bias_score)
        sig.bias_score = setup.bias_score
    sig.key_level_high = setup.key_level_high
    sig.key_level_low = setup.key_level_low
    sig.crt_bar_time = setup.crt_bar_time
    sig.purge_time = setup.purge_time
    sig.entry_price = cisd.entry_price
    sig.stop_loss = cisd.stop_loss
    sig.initial_stop_loss = cisd.stop_loss
    sig.take_profit = cisd.take_profit
    sig.invalidation_level = cisd.invalidation_level
    sig.cisd_confirmed = bool(cisd.confirmed)
    sig.cisd_time = cisd.cisd_time
    sig.cisd_price = cisd.cisd_price
    sig.mss_ref_time = getattr(cisd, "mss_ref_time", None)
    sig.planned_rr = planned_rr
    sig.rr_value = planned_rr
    sig.htf_bias = htf_bias
    sig.weekly_bias = weekly_bias
    sig.smt_pair = setup.smt_pair
    sig.pd_array = setup.pd_array
    # 14.12: 1D RSI uyumsuzlugu kalemi (Signals / Open Signals "RSI Div" sutunu); kalemi olmayan stratejide bos
    if setup.timeframe in RSI_ITEM_TFS and isinstance(setup.score_parts, dict) and "rsi" in setup.score_parts:
        sig.rsi_div = int(setup.score_parts.get("rsi") or 0)
    sig.c2_closed = setup.c2_closed
    sig.market_type = setup.market_type
    sig.timeframe = setup.timeframe
    sig.entry_model = getattr(cisd, "entry_model", None) or "cisd"
    # 12.12: uzak giris -> MSS isareti; dinlenen MSS emri korunurken (kural o turda uygulanmadi) isaret silinmez
    if getattr(cisd, "far_mss_from", None) is not None and sig.entry_model == "mss":
        sig.far_mss_from = float(cisd.far_mss_from)
    elif sig.entry_model != "mss":
        sig.far_mss_from = None
    # 17.12: emirsiz dokunus kurallariyla acilan sinyal (izleme) -- ilk kayitta yazilir, sonra degismez
    if getattr(cisd, "orderless_touch_at", None) is not None and getattr(sig, "orderless_touch_at", None) is None:
        sig.orderless_touch_at = _as_utc(cisd.orderless_touch_at).replace(tzinfo=None)
    sig.ifvg_low = getattr(cisd, "ifvg_low", None)
    sig.ifvg_high = getattr(cisd, "ifvg_high", None)
    if sig.ifvg_low is None and sig.ifvg_high is None:
        # 10.12: 1D skor kalemi giris esiginin (0.15) altindaki bolgeyi de sayiyor (IFVG_SCORE_GAP_FRAC) -- rozet o bolgeyi
        # gostersin; giris modeli degismez (bu bolge giris adayi degil, `_keep_resting_entry` yalniz ifvg/bpr modelde okur).
        _sf = getattr(setup, "score_features", None) or {}
        if _sf.get("ifvg_s_low") is not None and _sf.get("ifvg_s_high") is not None:
            sig.ifvg_low, sig.ifvg_high = float(_sf["ifvg_s_low"]), float(_sf["ifvg_s_high"])
    sig.bpr_low = getattr(cisd, "bpr_low", None)
    sig.bpr_high = getattr(cisd, "bpr_high", None)
    sig.status = status


def _build_waiting_signal(
    setup: CRTSetup,
    cisd,
    planned_rr: float,
    htf_bias: str,
    weekly_bias: str | None = None,
    *,
    status: str = WAITING_STATUS,
) -> Signal:
    sig = Signal(
        symbol=setup.symbol,
        created_at=datetime.now(timezone.utc),
    )
    _apply_signal_levels(
        sig, setup, cisd, planned_rr, htf_bias, weekly_bias, status=status,
    )
    return sig


# ──────────────────── Intrabar degerlendiriciler ────────────────────


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _as_naive(dt: datetime | None) -> datetime | None:
    """DB kolonlari naive UTC tutuyor; store'dan gelen tz-aware damgayi ona cevir."""
    utc = _as_utc(dt)
    return utc.replace(tzinfo=None) if utc is not None else None


def _is_post_cisd_candle(candle_ts: datetime | None, cisd_time: datetime | None) -> bool:
    """Fill/missed yalnizca MSS onay mumundan SONRAKI 15M mumlarinda gecerli.

    candle_ts ve cisd_time mum acilis zamanidir (BingX T / df index).
    Ayni mum (candle_ts <= cisd_time) wick'i retest SAYILMAZ.
    """
    c = _as_utc(candle_ts)
    cisd = _as_utc(cisd_time)
    if c is None or cisd is None:
        return False
    return c > cisd


def _bar_closed_before(bar_ts, created_at, ltf: str) -> bool:
    """LTF mumu (acilis zamani `bar_ts`) sinyal kaydi olusturulmadan ONCE kapanmis mi?"""
    b, c = _as_utc(bar_ts), _as_utc(created_at)
    if b is None or c is None:
        return False
    return b + pd.Timedelta(ltf).to_pytimedelta() <= c


def _blend_partial_rr(sig: Signal, rr_rest: float, bar_ts=None) -> float:
    """Kismi kar alinmissa toplam R: kesir x kismi R + (1 - kesir) x kalan R.

    Cikis mumu kismi kardan ONCE aciliyorsa (reconcile gecmisi yeniden oynatirken)
    kismi kar o an henuz yoktu; kalan R aynen doner.
    """
    size = float(getattr(sig, "partial_size", None) or 0.0)
    if size <= 0 or getattr(sig, "partial_rr", None) is None:
        return float(rr_rest)
    p_time, b = _as_utc(sig.partial_time), _as_utc(bar_ts)
    if p_time is not None and b is not None and b < p_time:
        return float(rr_rest)
    return size * float(sig.partial_rr) + (1.0 - size) * float(rr_rest)


def _tp_cancel_level(entry: float, take_profit: float) -> float:
    """Giris -> TP yolunun PREFILL_TP_CANCEL_FRAC'i (LONG/SHORT ayni formul)."""
    return float(entry) + PREFILL_TP_CANCEL_FRAC * (float(take_profit) - float(entry))


def _waiting_event(
    direction: str,
    high: float,
    low: float,
    entry: float,
    take_profit: float,
    invalidation_level: float | None = None,
    *,
    close: float | None = None,
    bar_closed: bool = False,
    near_tp: bool = True,
) -> str | None:
    """Bekleyen giris icin: 'invalidated' | 'fill' | 'missed' | 'near_tp' | None.

    CRT %60: yalniz kapanmis LTF close (wick iptal yok); fill'den once.
    Fill ve missed iğnede. Ayni mumda entry+TP varsa fill; TP o mumda yazilmaz
    (mum ici sira bilinmez), bir sonraki mumdan itibaren degerlendirilir.
    'near_tp' (28.10): TP'ye degmedi ama giris -> TP yolunun PREFILL_TP_CANCEL_FRAC'ini gordu; 'missed' gibi iptal.
    `near_tp=False` (03.12, 1D kacan setup): bu karari mum kapanisinda tespit verir (FVG'ye gecis ya da iptal).
    """
    if (
        REQUIRE_CRT_MID_INVALIDATION
        and bar_closed
        and close is not None
        and invalidation_level is not None
        and check_signal_invalidation(
            float(close), direction, float(invalidation_level), entry,
        )
    ):
        return "invalidated"
    near = _tp_cancel_level(entry, take_profit)
    if direction == "LONG":
        if low <= entry:
            return "fill"
        if high >= take_profit:
            return "missed"
        if near_tp and high >= near:
            return "near_tp"
    else:
        if high >= entry:
            return "fill"
        if low <= take_profit:
            return "missed"
        if near_tp and low <= near:
            return "near_tp"
    return None


def _near_tp_before_fill(
    df_ltf: pd.DataFrame,
    direction: str,
    entry: float | None,
    take_profit: float | None,
    after_time: datetime | None,
    fill_from: datetime | None = None,
) -> bool:
    """Tespit icin (28.10): `after_time`'dan sonra fiyat GIRISE DEGMEDEN TP yolunun PREFILL_TP_CANCEL_FRAC'ini gordu mu?

    `_price_hit_tp_after` ile ayni mumlar (forming dahil). Giris once dolduysa (ayni mum dahil) False: dolumdan
    sonraki kosu kazanan islemdir. Tam TP'yi `_price_hit_tp_after` zaten ayri yakalar (past_tp).
    `fill_from`: bundan once ACILAN mumdaki giris dokunusu dolum sayilmaz (require_c2_closed: C2 kapanisi) -- GBPJPY
    4H #183: giris C2 acikken (04:00 UTC) test edildi, kosu %89, gercek dolum 05:45."""
    if entry is None or take_profit is None:
        return False
    work = _slice_ltf_after(df_ltf, after_time, closed_only=False)
    if work is None or work.empty:
        return False
    ent, near = float(entry), _tp_cancel_level(entry, take_profit)
    start = _as_utc(fill_from)
    for ts, row in work.iterrows():
        high, low = float(row["high"]), float(row["low"])
        fillable = start is None or _as_utc(ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts) >= start
        if fillable and ((low <= ent) if direction == "LONG" else (high >= ent)):
            return False
        if (high >= near) if direction == "LONG" else (low <= near):
            return True
    return False


def _closed_ltf_bars(df_15m: pd.DataFrame) -> pd.DataFrame:
    """Store forming son bari dus; yalniz kapanmis LTF mumlari."""
    d = df_15m.sort_index()
    if len(d) < 2:
        return d.iloc[0:0]
    return d.iloc[:-1]


def _slice_ltf_after(
    df_ltf: pd.DataFrame,
    after_time: datetime | None,
    *,
    closed_only: bool = False,
) -> pd.DataFrame:
    """after_time acilisindan SONRAKI LTF bari (onay mumu haric)."""
    if df_ltf is None or df_ltf.empty:
        return df_ltf.iloc[0:0] if df_ltf is not None else pd.DataFrame()
    work = _closed_ltf_bars(df_ltf) if closed_only else df_ltf.sort_index()
    if work.empty:
        return work
    start = _as_utc(after_time)
    if start is None:
        return work
    idx = work.index
    start_ts = pd.Timestamp(start)
    if idx.tz is None:
        start_ts = start_ts.tz_localize(None) if start_ts.tzinfo is not None else start_ts
    else:
        start_ts = (
            start_ts.tz_localize("UTC") if start_ts.tzinfo is None
            else start_ts.tz_convert(idx.tz)
        )
    return work[idx > start_ts]


def _first_past_crt_mid_ts(
    df_15m: pd.DataFrame,
    direction: str,
    entry: float,
    invalidation_level: float,
    cisd_time: datetime | None,
    after_time: datetime | None = None,
) -> datetime | None:
    """CRT %60 otesine ILK kapanan LTF mumunun zamani; yoksa None. Iğne sayilmaz."""
    closed = _slice_ltf_after(
        df_15m, _as_utc(cisd_time) or _as_utc(after_time), closed_only=True,
    )
    if closed.empty:
        return None
    for ts, row in closed.iterrows():
        if check_signal_invalidation(
            float(row["close"]), direction, invalidation_level, entry,
        ):
            t = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
            return _as_utc(t)
    return None


def _price_past_crt_mid(
    df_15m: pd.DataFrame,
    direction: str,
    entry: float,
    invalidation_level: float,
    cisd_time: datetime | None,
    after_time: datetime | None = None,
) -> bool:
    """Kapanmis LTF close CRT %60 otesine gecti mi? Iğne sayilmaz."""
    return _first_past_crt_mid_ts(
        df_15m, direction, entry, invalidation_level, cisd_time, after_time,
    ) is not None


def _price_hit_sl_after(
    df_ltf: pd.DataFrame,
    direction: str,
    stop_loss: float | None,
    after_time: datetime | None,
) -> bool:
    """CISD sonrasi LTF (forming dahil) SL'ye iğne ile degdi mi?"""
    if stop_loss is None:
        return False
    work = _slice_ltf_after(df_ltf, after_time, closed_only=False)
    if work.empty:
        return False
    sl = float(stop_loss)
    for _, row in work.iterrows():
        if _hits_sl(direction, float(row["high"]), float(row["low"]), sl):
            return True
    return False


def _week_gap_since_cisd(
    bingx_symbol: str,
    cisd_time: datetime | None,
    df_ltf: pd.DataFrame,
) -> pd.Timestamp | None:
    """CISD ile serinin son bari arasinda FX hafta kapanisi kaldi mi?

    Kripto 7/24 oldugu icin yalniz seans sembollerinde anlamli. "Simdi" duvar
    saati degil serinin son bari - reconcile/replay ayni sonucu versin.
    """
    if not is_session_symbol(bingx_symbol):
        return None
    cisd_ts = _as_utc(cisd_time)
    if cisd_ts is None or df_ltf is None or df_ltf.empty:
        return None
    now = pd.Timestamp(df_ltf.index[-1])
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    close = fx_session.last_week_close(now)
    if close is None or close <= pd.Timestamp(cisd_ts):
        return None
    return close


def _price_hit_tp_after(
    df_ltf: pd.DataFrame,
    direction: str,
    take_profit: float | None,
    after_time: datetime | None,
) -> bool:
    """Purge/CISD sonrasi LTF (forming dahil) TP'ye iğne ile degdi mi?"""
    if take_profit is None:
        return False
    work = _slice_ltf_after(df_ltf, after_time, closed_only=False)
    if work.empty:
        return False
    tp = float(take_profit)
    for _, row in work.iterrows():
        if _hits_tp(direction, float(row["high"]), float(row["low"]), tp):
            return True
    return False


def _first_hit_ts(work: pd.DataFrame, direction: str, level: float, *, favorable: bool):
    """`work` icinde seviyeye degen ilk mumun zamani (yoksa None). Vektorel -- her LTF kapanisinda calisir."""
    if work is None or work.empty:
        return None
    if favorable == (direction == "LONG"):
        mask = work["high"].to_numpy(dtype=float) >= level
    else:
        mask = work["low"].to_numpy(dtype=float) <= level
    hits = mask.nonzero()[0]
    return work.index[hits[0]] if len(hits) else None


def _sl_hit_before_tp(
    df_ltf: pd.DataFrame | None,
    direction: str,
    stop_loss: float | None,
    take_profit: float | None,
    *,
    sl_from: datetime | None,
    tp_from: datetime | None,
) -> bool:
    """Hedef tarafi tuketilmis setup'ta fiyat TP'den ONCE SL'ye mi degdi? (24.10, yalniz radar etiketi)

    TP aramasi C2 acilisindan (`tp_from`), SL aramasi CISD onayindan (`sl_from`) baslar: purge ucu C2 icinde
    olusurken SL'yi tanim geregi gecebilir (1W'de SL girisle purge ucu arasinda). Ayni mumda ikisi -> SL
    (mum ici sira bilinmez; Journal'in kotumser kurali). Giris dolsun dolmasin bakilir (kullanici olcusu).
    """
    if df_ltf is None or stop_loss is None or take_profit is None or sl_from is None:
        return False
    try:
        t_sl = _first_hit_ts(_slice_ltf_after(df_ltf, sl_from), direction, float(stop_loss), favorable=False)
        if t_sl is None:
            return False
        t_tp = _first_hit_ts(_slice_ltf_after(df_ltf, tp_from), direction, float(take_profit), favorable=True)
        return t_tp is None or t_sl <= t_tp
    except Exception:
        log.exception("sl-before-tp check failed")
        return False


def _asof_index(df: pd.DataFrame, asof: datetime) -> pd.Timestamp:
    t = pd.Timestamp(_as_utc(asof) or asof)
    if df.index.tz is None:
        return t.tz_localize(None) if t.tzinfo is not None else t
    if t.tzinfo is None:
        return t.tz_localize("UTC").tz_convert(df.index.tz)
    return t.tz_convert(df.index.tz)


def _cut_asof(df: pd.DataFrame | None, asof: datetime | None) -> pd.DataFrame | None:
    if df is None or df.empty or asof is None:
        return df
    return df[df.index <= _asof_index(df, asof)]


def _htf_asof_from_ltf(
    htf: pd.DataFrame | None, ltf: pd.DataFrame | None, asof: datetime, htf_hours: float,
) -> pd.DataFrame | None:
    """As-of kesilmis HTF'in son mumu asof'ta henuz kapanmamissa onu asof'a kadarki LTF'ten kur (09.12).

    `_cut_asof` mumu acilisina gore tutar ama degerleri SON halidir (gelecek bilgisi): SUI 1D #342'de dolum anindaki
    C2 sonradan geri donunce as-of skor 5 -> 6 oldu. `ltf` zaten asof'a kesilmis (dolum mumu dahil); kova basi
    `ltf_c2_start` (FX Pazar acilis barlari). LTF yoksa / pencerede mum yoksa dokunulmaz."""
    if htf is None or htf.empty or ltf is None or ltf.empty or not htf_hours:
        return htf
    last = htf.index[-1]
    end = pd.Timestamp(last) + pd.Timedelta(hours=float(htf_hours))
    if end <= ltf.index[-1]:
        return htf                       # son HTF mumu asof'tan once kapanmis
    try:
        start = _asof_index(ltf, fx_session.ltf_c2_start(last, htf_hours).to_pydatetime())
    except Exception:
        start = _asof_index(ltf, _as_utc(last.to_pydatetime() if hasattr(last, "to_pydatetime") else last))
    win = ltf[ltf.index >= start]
    if win.empty:
        return htf
    out = htf.copy()
    out.iloc[-1, out.columns.get_loc("high")] = float(win["high"].max())
    out.iloc[-1, out.columns.get_loc("low")] = float(win["low"].min())
    out.iloc[-1, out.columns.get_loc("close")] = float(win["close"].iloc[-1])
    if "volume" in out.columns and "volume" in win.columns:
        out.iloc[-1, out.columns.get_loc("volume")] = float(win["volume"].sum())
    return out


def _retest_side_ok(direction: str, row, entry: float) -> bool:
    """Dolum mumu girise retest tarafindan mi geldi? (29.11, kullanici -- LINK 1D #252)

    LONG limit emri fiyat girisin USTUNDEYKEN asagi gelince dolar: mum girisin altinda ACILDIYSA fiyat zaten
    girisin altindaydi, dokunus retest degil (LINK: 18:00 TSI mumu 8.557-8.740, giris 8.788 -- "dolum" sayildi,
    fiyat 8.788'e hic donmeden TP'ye gitti). SHORT aynasi. Acilis kolonu yoksa engellemez."""
    if not RETEST_SIDE_REQUIRED:
        return True
    try:
        o = float(row["open"])
    except (KeyError, TypeError, ValueError):
        return True
    return o >= entry if direction == "LONG" else o <= entry


def _first_post_cisd_fill_ts(
    df_ltf: pd.DataFrame | None,
    direction: str,
    entry: float | None,
    stop_loss: float | None,
    take_profit: float | None,
    cisd_time: datetime | None,
) -> datetime | None:
    """CISD sonrasi ilk gercek fill mumu (sweep/SL ayni mum degil)."""
    if df_ltf is None or df_ltf.empty or entry is None or cisd_time is None:
        return None
    work = _slice_ltf_after(df_ltf, cisd_time, closed_only=True)
    if work.empty:
        return None
    sl = float(stop_loss) if stop_loss is not None else None
    tp = float(take_profit) if take_profit is not None else None
    ent = float(entry)
    for ts, row in work.iterrows():
        high = float(row["high"])
        low = float(row["low"])
        if direction == "LONG":
            if low > ent:
                continue
        elif high < ent:
            continue
        if not _retest_side_ok(direction, row, ent):
            continue                     # 29.11: fiyat girisin yanlis tarafindan geliyor -- retest degil
        if sl is not None and _hits_sl(direction, high, low, sl) and (
            tp is None or not _hits_tp(direction, high, low, tp)
        ):
            continue
        t = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        return _as_utc(t)
    return None


def _fill_within_backfill_window(
    df_ltf: pd.DataFrame | None,
    fill_ts: datetime | None,
    cfg: dict | None,
) -> bool:
    """Gecmisteki fill hala 'taze' mi? (fill'den sonra <= N kapanmis LTF mumu)

    Uygulama kapaliyken / bir kapi sonradan acildiginda gecmis bir retest
    yakalanabilir. Saatler oncesini diriltmemek icin pencere sinirlidir.
    """
    if fill_ts is None:
        return False
    max_bars = int((cfg or {}).get("max_backfill_fill_bars", MAX_BACKFILL_FILL_BARS))
    if max_bars <= 0:
        return False
    work = _closed_ltf_bars(df_ltf) if df_ltf is not None else None
    if work is None or work.empty:
        return False
    after = work[work.index > _asof_index(work, fill_ts)]
    return len(after) <= max_bars


def _last_closed_ltf_ts(df_ltf: pd.DataFrame | None) -> datetime | None:
    """Store'daki son KAPANMIS LTF mumunun acilis zamani (forming son bar haric)."""
    work = _closed_ltf_bars(df_ltf) if df_ltf is not None and not df_ltf.empty else None
    if work is None or work.empty:
        return None
    ts = work.index[-1]
    return _as_utc(ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts)


def _resting_fill_ts(sig: Signal, df_ltf: pd.DataFrame | None, cfg: dict) -> datetime | None:
    """Bekleyen (waiting) sinyalin DINLENEN emri kayittan sonra kapanan bir mumda doldu mu?

    `manage_symbol_on_price`'in waiting dalinin kurallariyla birebir: kayittan once
    kapanmis mum ve CISD onay mumu (ve oncesi) sayilmaz; SL once gorulurse emir dolmadan
    olmustur, TP once gorulurse firsat kacmistir (ikisinde de emir yok, None);
    require_c2_closed'da C2 kapanisindan once acilan mum dolum sayilmaz. Dolum mumunun
    acilis zamanini doner.
    """
    if sig.entry_price is None or sig.take_profit is None or sig.cisd_time is None:
        return None
    if df_ltf is None or df_ltf.empty:
        return None
    work = _slice_ltf_after(df_ltf, sig.cisd_time, closed_only=True)
    if work.empty:
        return None
    ltf = cfg["ltf"]
    entry = float(sig.entry_price)
    tp = float(sig.take_profit)
    sl_raw = sig.initial_stop_loss if sig.initial_stop_loss is not None else sig.stop_loss
    sl = float(sl_raw) if sl_raw is not None else None
    inv = float(sig.invalidation_level) if sig.invalidation_level is not None else None
    c2_end = None
    if cfg.get("require_c2_closed"):
        c2_open = _as_utc(sig.purge_time)
        if c2_open is not None:
            c2_end = c2_open + timedelta(hours=float(cfg["c2_hours"]))
    for ts, row in work.iterrows():
        bar_ts = _as_utc(ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts)
        if _bar_closed_before(bar_ts, sig.created_at, ltf) or _bar_closed_before(
                bar_ts, getattr(sig, "entry_moved_at", None), ltf):
            continue
        high, low, close = float(row["high"]), float(row["low"]), float(row["close"])
        if sl is not None and _hits_sl(sig.direction, high, low, sl):
            return None
        ev = _waiting_event(
            sig.direction, high, low, entry, tp,
            invalidation_level=inv, close=close, bar_closed=True, near_tp=not _runaway_on(sig.timeframe),
        )
        if ev in ("invalidated", "missed", "near_tp"):
            return None
        if ev != "fill":
            continue
        if not _retest_side_ok(sig.direction, row, entry):
            continue                     # 29.11: yanlis taraftan dokunus retest degil
        if cfg.get("require_c2_closed") and (
            not sig.c2_closed or (c2_end is not None and bar_ts < c2_end)
        ):
            continue
        return bar_ts
    return None


def _runaway_fvg_entry(
    df_ltf: pd.DataFrame | None,
    direction: str,
    entry: float,
    stop_loss: float,
    take_profit: float,
    cisd_time: datetime | None,
    c2_from,
    keep: float | None = None,
    keep_sl: float | None = None,
    orderless_until=None,
) -> dict | None:
    """Kacan setup (03.12, RUNAWAY_FVG_TFS): {"entry", "sl", "moved", "bar"} ya da None (gecis yok).
    `sl` (13.12): RUNAWAY_LEG_STOP ise FVG'nin bacagi, degilse motorun SL'i (`stop_loss`, C2 ucu).
    `keep_sl`: korunan FVG emrinin SL'i.

    Yalniz KAPANMIS LTF mumlari. `entry` motorun kendi girisi. Giris onaydan sonra gorulduyse gecis yok (normal dolum yolu).
    `keep`: emir daha once FVG'ye gecmisse o seviye -- yalniz fiyata daha yakin FVG onun yerini alir, derine inmez.
    `bar`: karar verilen son kapanmis mum (emir ondan sonraki mumdan canli).
    `orderless_until` (17.12, US500 1D 16.12): bu mumun (acilis zamani) dahil oncesindeki dokunuslar EMIRSIZDI (skor esik
    altindaydi / sinyal kayitli degildi) -- "girise dondu" kontrolu ve %50 kosusu ondan sonraki mumlardan bakilir.
    17.12 (EURCHF 1D SHORT 15.12): %80 kurali (PREFILL_TP_CANCEL_FRAC) FVG emrine de uygulanir -- FVG olustuktan sonra fiyat
    FVG girisinden TP'ye giden yolun %80'ini gorduyse o FVG aday degil; korunan emirde (`keep`) CISD'den bakilir -- emrin
    kondugu andan bakmak EURCHF'i kacirdi (%89 kosu emirden once). FVG geride kalan bosluk oldugu icin olusmadan onceki
    mumlar oranin gerisinde kalir; CISD'den olcmek pratikte "FVG olustugundan beri" ile ayni. Eskiden uygun FVG varsa near_tp iptali hic calismiyordu (EURCHF %89 kosmustu, emir motorun
    girisinin 0.6 pip yanindaki FVG'ye kondu)."""
    work = _closed_ltf_bars(df_ltf) if df_ltf is not None and not df_ltf.empty else None
    if work is None or len(work) < 5 or cisd_time is None:
        return None
    sg = 1.0 if direction == "LONG" else -1.0
    hi, lo = work["high"].to_numpy(float), work["low"].to_numpy(float)
    close = sg * work["close"].to_numpy(float)
    H, L = (hi, lo) if sg > 0 else (-lo, -hi)          # LONG uzayi
    e0, sl, tp = sg * float(entry), sg * float(stop_loss), sg * float(take_profit)
    if not sl < e0 < tp:
        return None
    n = len(work)
    cb = int(work.index.searchsorted(_asof_index(work, cisd_time)))
    a = int(work.index.searchsorted(_asof_index(work, c2_from))) if c2_from is not None else 0
    if cb >= n or a > cb:
        return None
    s0 = cb
    if orderless_until is not None:
        s0 = min(n - 1, max(cb, int(work.index.searchsorted(_asof_index(work, orderless_until), side="right")) - 1))
    keep_dead = False
    if keep is not None and PREFILL_FVG_NEAR_TP:
        kp = sg * float(keep)
        if H[cb:].max() >= kp + PREFILL_TP_CANCEL_FRAC * (tp - kp):
            keep, keep_sl, keep_dead = None, None, True  # korunan FVG emrinden %80 kosuldu -- yalniz daha yakin FVG gecebilir
    if keep is None and not keep_dead:
        if s0 + 1 < n and L[s0 + 1:].min() <= e0:
            return None                                # motorun girisine donmus -- normal dolum yolu
        if H[s0:].max() < e0 + RUNAWAY_SWITCH_FRAC * (tp - e0):
            return None
    ext = a + int(np.argmin(L[a:cb + 1]))
    avg = float((H[max(0, n - 20):] - L[max(0, n - 20):]).mean())   # karar anindaki ort. LTF araligi (bacak stopunun tabani)
    _dec = max(len(f"{abs(float(v)):.10f}".rstrip("0").split(".")[1]) for v in (entry, stop_loss, take_profit))
    best = None                                        # (giris, sl) -- LONG uzayi
    for k in range(max(ext + 1, 1), n - 1):            # k = orta mum
        f_lo, f_hi = H[k - 1], L[k + 1]
        if f_hi <= f_lo or not e0 < f_hi < min(tp, close[-1]):
            continue
        s = max(0, k - 19)
        if f_hi - f_lo < MIN_IFVG_GAP_RANGE_FRAC * float((H[s:k + 1] - L[s:k + 1]).mean()):
            continue
        if k + 2 < n and L[k + 2:].min() <= f_lo:
            continue                                   # delinmis
        f_sl = sl
        if RUNAWAY_LEG_STOP:
            f_sl = max(sl, min(min(L[k - 1], L[k]), f_hi - avg))   # bacak ucu, en az 1 x ort. aralik, C2 ucunu gecmez
            f_sl = sg * round(sg * f_sl, _dec)                     # fiyatin ondalik sayisina (gosterim; borsa kendi adimina yuvarlar)
        if (tp - f_hi) / (f_hi - f_sl) < RUNAWAY_MIN_RR:
            continue
        if PREFILL_FVG_NEAR_TP and k + 2 < n and H[k + 2:].max() >= f_hi + PREFILL_TP_CANCEL_FRAC * (tp - f_hi):
            continue                                   # FVG olustuktan sonra TP yolunun %80'i goruldu (17.12)
        if best is None or f_hi > best[0]:
            best = (f_hi, f_sl)
    bar = work.index[-1].to_pydatetime()
    if keep is not None and (best is None or best[0] <= sg * float(keep)):
        return {"entry": float(keep), "sl": float(keep_sl if keep_sl is not None else stop_loss), "moved": False, "bar": bar}
    if best is None:
        return None
    return {"entry": float(sg * best[0]), "sl": float(sg * best[1]), "moved": True, "bar": bar}


def _keep_resting_entry(cisd, sig: Signal):
    """Tespitin yeni girisi yerine bekleyen sinyalin dinlenen emrini koru (yerinde yazar)."""
    cisd.entry_price = float(sig.entry_price)
    cisd.entry_model = sig.entry_model or "cisd"
    if cisd.entry_model in ("ifvg", "bpr"):
        # Emrin geldigi bolge: onu mitigate eden mumla yapilan tespitte artik yok.
        cisd.ifvg_low, cisd.ifvg_high = sig.ifvg_low, sig.ifvg_high
        cisd.bpr_low, cisd.bpr_high = sig.bpr_low, sig.bpr_high
    return cisd


async def _replay_after_fill(
    session: AsyncSession,
    display_symbol: str,
    df_ltf: pd.DataFrame,
    fill_ts: datetime,
    strategy: str,
) -> None:
    """Backfill ile active yapilan sinyali fill mumundan bugune yurut.

    Fill ile simdi arasinda TP/SL/BE/trail olmus olabilir; bunlari yakalamak
    icin kapanmis LTF mumlari sirayla manage_symbol_on_price'tan gecirilir.
    """
    work = _closed_ltf_bars(df_ltf)
    if work.empty:
        return
    seg = work[work.index >= _asof_index(work, fill_ts)]
    if seg.empty:
        return
    avg_range = _avg_ltf_range(df_ltf)
    for ts, row in seg.iterrows():
        bar_ts = _as_utc(ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts)
        await manage_symbol_on_price(
            session, display_symbol,
            float(row["high"]), float(row["low"]), float(row["close"]),
            ts=bar_ts, candle_ts=bar_ts, timeframe=strategy,
            avg_ltf_range=avg_range, bar_closed=True,
        )
        if not has_open_symbol(display_symbol, timeframe=strategy):
            break


def _quality_score_asof(
    df_htf: pd.DataFrame | None,
    df_ltf: pd.DataFrame | None,
    df_1d: pd.DataFrame | None,
    symbol: str,
    market: str,
    strategy: str,
    asof: datetime,
    htf_bias: str,
    corr_ltf: pd.DataFrame | None = None,
    smt_window_hours: float = 4.0,
    max_score: int = MAX_QUALITY_SCORE,
    prefer: tuple | None = None,
) -> int | None:
    """Retest anindaki (asof) CRT kalite skoru. Setup yoksa None.

    `prefer` = (yon, purge_time): skoru olculen sinyalin CRT'si (22.10) -- asof aninda daha guncel bir
    purge varsa aday secimi onu dondururdu ve baska setup'in skoru okunurdu.

    04.10 (kullanici karari): `corr_ltf` verilirse SMT de asof'a kadarki veriyle sayilir
    (+SMT_QUALITY_BONUS, tavan `max_score`) -- tespit kapisiyla ayni olcut. Eskiden SMT'siz
    hesaplaniyordu: skoru 7'ye yalniz SMT ile cikan sinyal dolup VOID FILL ile siliniyordu
    (SUI 4H 04.10).
    """
    htf = _cut_asof(df_htf, asof)
    ltf = _cut_asof(df_ltf, asof)
    if ASOF_HTF_FROM_LTF and strategy != STRATEGY_1W:
        try:
            htf = _htf_asof_from_ltf(htf, ltf, asof, (STRATEGY_CFG.get(strategy) or {}).get("c2_hours"))
        except Exception:                # (or. tz uyumsuz index) -- eski davranis: mum son haliyle
            log.debug("as-of HTF yeniden kurma hata %s", symbol, exc_info=True)
    d1 = _cut_asof(df_1d, asof)
    # asof aninda henuz kapanmamis gun dusulur (02.10). Yoksa asof'un gunu, gun
    # bitince "kapanmis" sayilip bias'a asof SONRASI veriyle giriyordu: ONDO 4H
    # 01.10 21:15 UTC dolumu 00:00 UTC'de BULLISH -> NEUTRAL (skor 7 -> 5), BE +
    # kismi kar almis aktif islem VOID FILL ile silindi.
    if d1 is not None and not d1.empty:
        t = _asof_index(d1, asof)
        d1 = d1[d1.index + pd.Timedelta(days=1) <= t]
    if htf is None or htf.empty:
        return None
    bias = htf_bias
    if d1 is not None and not d1.empty:
        try:
            bias = compute_monthly_bias(d1, now=asof) if strategy == STRATEGY_1W else compute_daily_bias(d1)
        except Exception:
            pass
    setup = detect_crt_setup(
        htf, symbol, market, bias, df_1d=d1, timeframe=strategy, df_ltf=ltf, prefer=prefer,
    )
    if setup is None:
        return None
    if strategy in SCORE_V2_TFS and ltf is not None and not ltf.empty:   # 29.10: CISD mumu guclu kalemi
        cfg = STRATEGY_CFG.get(strategy) or {}
        try:
            cisd = check_cisd_confirmation(ltf, setup, c2_hours=cfg.get("c2_hours", 4.0), **_cisd_opts(cfg))
            _apply_cisd_item(setup, _cisd_features(cisd, ltf, setup.direction).get("cisd_disp"), strategy, max_score)
        except Exception:
            log.debug("as-of CISD hata %s", symbol, exc_info=True)
        try:   # 14.12: 1D RSI uyumsuzlugu kalemi, dolum anina kesilmis LTF'ten
            _apply_rsi_item(setup, ltf, strategy, cfg.get("c2_hours", 24.0), max_score)
        except Exception:
            log.debug("as-of RSI hata %s", symbol, exc_info=True)
    score = int(setup.bias_score or 0)
    if corr_ltf is not None and not corr_ltf.empty and ltf is not None and not ltf.empty:
        try:
            if check_smt_divergence(
                ltf, _cut_asof(corr_ltf, asof), setup.direction, setup.purge_time,
                window_hours=smt_window_hours,
            ):
                score = min(max_score, score + smt_bonus_for(strategy, symbol, market))
        except Exception:
            log.debug("as-of SMT hata %s", symbol, exc_info=True)
    return score


async def _corr_ltf_for(
    bingx_symbol: str, store: object | None, client: object | None, ltf: str,
) -> pd.DataFrame | None:
    """As-of skor icin korele LTF (yoksa None -> SMT sayilmaz, eski davranis)."""
    corr = correlated_symbol(bingx_symbol)
    if corr is None:
        return None
    try:
        return await _load_corr_ltf(corr, store, client, ltf=ltf)
    except Exception:
        return None


def _entry_between_stops(direction: str, entry: float, sl: float, tp: float) -> bool:
    if direction == "LONG":
        return sl < entry < tp
    return tp < entry < sl


def _c2_hours_for_setup(setup: CRTSetup) -> float:
    tf = (getattr(setup, "timeframe", None) or "4h").lower()
    if tf == STRATEGY_1W:
        return float(STRATEGY_CFG[STRATEGY_1W]["c2_hours"])
    if tf == "1d":
        return 24.0
    if tf == "1h":
        return 1.0
    return 4.0


def _zone_candidates(setup: CRTSetup, df_ltf: pd.DataFrame | None, c2_hours: float):
    """Acik IFVG'ler ve BPR'leri, FIYATA EN YAKIN once (27.09).

    Donus: (zones, bprs, pairs) -- zones: IFVGZone listesi; bprs: (bpr, kaynak IFVG)
    listesi; pairs: (IFVG, BPR|None). LONG'da giris yuksekten asagi, SHORT'ta
    dusukten yukari siralanir.
    """
    zones = detect_ltf_ifvgs(
        df_ltf, setup.direction, setup.purge_time,
        crt_low=setup.key_level_low,
        crt_high=setup.key_level_high,
        crt_bar_time=setup.crt_bar_time,
        c2_hours=c2_hours,
        sweep_extreme=getattr(setup, "purge_extreme", None),   # 29.11: inversion uctan sonra (supurmede yeni uc)
    )
    long = setup.direction == "LONG"
    zones.sort(key=lambda z: z.entry_for(setup.direction), reverse=long)
    pairs = [(z, detect_ltf_bpr(df_ltf, setup.direction, z)) for z in zones]
    bprs = sorted(
        [(b, z) for z, b in pairs if b is not None],
        key=lambda bz: bz[0].entry_for(setup.direction), reverse=long,
    )
    return zones, bprs, pairs


def _maybe_ifvg_entry(
    cisd,
    setup: CRTSetup,
    df_ltf: pd.DataFrame,
    c2_hours: float | None = None,
    *,
    allow_ifvg: bool = True,
    cfg: dict | None = None,
):
    """Giris secimi: bolge / CISD / MSS (`_maybe_ifvg_entry_base`), ardindan uzak giris -> MSS (12.12, `_far_entry_to_mss`)."""
    cisd, rr = _maybe_ifvg_entry_base(cisd, setup, df_ltf, c2_hours, allow_ifvg=allow_ifvg, cfg=cfg)
    return _far_entry_to_mss(cisd, setup, df_ltf, cfg, rr)


def _far_entry_to_mss(cisd, setup: CRTSetup, df_ltf: pd.DataFrame | None, cfg: dict | None, rr):
    """Uzak giris -> MSS (12.12, kullanici karari; `FAR_ENTRY_MSS_RR`).

    Sartlar: stratejide `far_entry_mss_rr` acik, CISD onayli, secilen girisin RR'si esigin USTUNDE, MSS seviyesi
    SL-TP arasinda ve secilen giristen fiyata YAKIN (LONG'da yukarida), MSS RR >= min RR, MSS dar stop kapisina
    takilmiyor ve onay aninda ya da sonra KAPALI bir LTF mumu MSS'in otesinde kapandi (swing kirildi -- kirilmamis
    swing'e konan limit emir aninda dolardi, retest olmazdi). Dolum aramasi kirilim mumundan SONRA baslar
    (`zone_ready_time`); bolge alanlari (rozet) yazili kalir. Sartlardan biri tutmazsa giris aynen kalir.
    """
    thr = (cfg or {}).get("far_entry_mss_rr")
    try:
        if (thr is None or rr is None or rr <= thr or not getattr(cisd, "confirmed", False)
                or getattr(cisd, "entry_model", None) == "mss"):
            return cisd, rr
        mss = getattr(cisd, "mss_level", None)
        if mss is None or cisd.entry_price is None or df_ltf is None or len(df_ltf) < 2:
            return cisd, rr
        mss = float(mss)
        long = setup.direction == "LONG"
        if not _entry_between_stops(setup.direction, mss, float(cisd.stop_loss), float(cisd.take_profit)):
            return cisd, rr
        if not ((mss > float(cisd.entry_price)) if long else (mss < float(cisd.entry_price))):
            return cisd, rr                      # MSS secilen girisin gerisinde: zaten daha derin degil
        mss_rr = _calc_planned_rr(mss, cisd.stop_loss, cisd.take_profit)
        if mss_rr is None or mss_rr < _min_rr_for_market(getattr(setup, "market_type", None)):
            return cisd, rr
        if cfg is not None and _tight_stop_info(
            mss, cisd.stop_loss, df_ltf, cfg, getattr(setup, "market_type", None),
        )["tight"]:
            return cisd, rr
        closed = df_ltf.sort_index().iloc[:-1]
        since = pd.Timestamp(_as_utc(cisd.cisd_time))
        idx = closed.index if closed.index.tz is not None else closed.index.tz_localize("UTC")
        brk = None
        for ts, c in zip(idx, closed["close"].astype(float).to_numpy()):
            if ts >= since and ((c > mss) if long else (c < mss)):
                brk = ts.tz_convert("UTC").to_pydatetime()
                break
        if brk is None:
            return cisd, rr                      # swing henuz kirilmadi: sonraki mumda yeniden bakilir
        old_entry, old_model = cisd.entry_price, getattr(cisd, "entry_model", None) or "cisd"
        cisd.entry_price = round(mss, 8)
        cisd.entry_model = "mss"
        cisd.far_mss_from = float(old_entry)     # signals.far_mss_from (izleme)
        zr = getattr(cisd, "zone_ready_time", None)
        cisd.zone_ready_time = brk if zr is None or _as_utc(zr) < brk else zr
        key = (getattr(setup, "symbol", None), setup.direction, str(getattr(setup, "purge_time", None)))
        if key not in _FAR_MSS_LOGGED:
            _FAR_MSS_LOGGED.add(key)
            log.info("FAR ENTRY -> MSS: %s %s %s (%s) RR %.2f -> MSS %s RR %.2f (kirilim %s)",
                     setup.symbol, setup.direction, old_entry, old_model, rr, cisd.entry_price, mss_rr, brk)
        return cisd, mss_rr
    except Exception:
        log.exception("far entry -> MSS failed for %s", getattr(setup, "symbol", "?"))
        return cisd, rr


_FAR_MSS_LOGGED: set = set()


def _maybe_ifvg_entry_base(
    cisd,
    setup: CRTSetup,
    df_ltf: pd.DataFrame,
    c2_hours: float | None = None,
    *,
    allow_ifvg: bool = True,
    cfg: dict | None = None,
):
    """LTF IFVG/BPR varsa ve min RR'yi geciyorsa onu kullan; yoksa CISD/MSS.

    Dar stoplu bolge atlanir (29.09, kullanici karari; `cfg` verildiyse): bolge SL'ye yakin oldugu
    icin stop `min_stop_range_mult` altinda kalabiliyor ve eskiden setup `tight_stop` ile TAMAMEN
    siliniyordu -- CISD girisiyle gecerli olacak olsa bile. Artik siradaki bolge, o da yoksa
    CISD/MSS denenir. CISD <-> MSS gecisi YOK: onay zamani secilen yapisal seviyeden hesaplaniyor.

    CISD/MSS adayi check_cisd_confirmation icinde zaten daha iyi RR ile secilir.
    Bolge girisi SL-TP arasinda OLMALI. 28.09'a kadar ayrica CISD adayindan daha
    kotu RR VERMEMELIYDI (US100 08.09 1H: CISD 29485.74 -> RR 2.46 iken IFVG
    29519.79 -> RR 1.31). Artik min RR'yi gecen bolge CISD'den sig olsa da secilir
    (kullanici karari; Journal'da 32 setupta bolge +0.28 R/setup); bu koruma yalniz
    hicbir bolge min RR'yi gecmediginde devrede. Esigi gecmeyen secimi cagiran
    min_rr ile eler.

    BPR (21.09, kullanici istegi) ayni ailenin daha guclu hali: invert olmus FVG
    ile donus hamlesinin biraktigi AYNI YONLU FVG kesisiyorsa entry KESISIM
    bolgesinden alinir (`entry_model = "bpr"`). Kesisim IFVG'nin icinde kaldigi
    icin entry daha derin, RR daha iyi, dolum olasiligi bir miktar dusuktur --
    bu yuzden once BPR denenir, olmazsa IFVG, o da olmazsa CISD/MSS kalir.

    Birden cok acik IFVG (27.09, kullanici karari): eskiden EN SON olusan bolge
    seciliyordu, bu da cogu zaman fiyata en UZAK olani demekti ve fiyat oraya
    gelmiyordu (ETH 1D 24.09: 2672.90-2678.36 yerine 2648.43-2654.30). Artik
    her aile icinde FIYATA EN YAKIN aday (LONG'da en yuksek, SHORT'ta en dusuk
    giris) secilir. Sira degismedi: once BPR adaylari, sonra IFVG, sonra CISD/MSS.
    Yakin aday min RR'nin altinda kaliyorsa, esigi gecen bir sonraki (daha uzak)
    aday denenir -- yakin bolge yuzunden setup `low_rr` ile olmesin. Hicbiri
    esigi gecmiyorsa eski koruma: CISD'den kotu olmayan en oncelikli aday.
    Tek bolgeli setupta davranis aynen eskisi.

    Zone bilgisi (ifvg_low/high, bpr_low/high) entry olarak kullanilmasa bile cisd
    uzerine yazilir; UI'daki IFVG / BPR rozeti bunu gosterir. Yazilan bolge
    kullanilan bolgedir; bolge kullanilmadiysa fiyata en yakin aday.
    """
    planned = _calc_planned_rr(cisd.entry_price, cisd.stop_loss, cisd.take_profit)
    hours = c2_hours if c2_hours is not None else _c2_hours_for_setup(setup)
    # Zone VARLIGI her halukarda tespit edilir; `allow_ifvg` yalnizca "entry
    # olarak kullan" kararini etkiler. Eskiden erken return yuzunden
    # detect_ltf_ifvg hic cagrilmiyordu ve UI'daki IFVG sutunu "var mi" yerine
    # "var VE kullanilabilir" gosteriyordu (C2 formasyondayken hep "-").
    zones, bprs, pairs = _zone_candidates(setup, df_ltf, hours)
    bpr_of = {id(z): b for z, b in pairs}

    def _show(zone) -> None:
        # Bolge ve kendi BPR'si birlikte yazilir (rozet baska bolgenin BPR'sini gostermesin).
        if zone is None:
            return
        cisd.ifvg_low = zone.low
        cisd.ifvg_high = zone.high
        bpr = bpr_of.get(id(zone))
        cisd.bpr_low = bpr.low if bpr is not None else None
        cisd.bpr_high = bpr.high if bpr is not None else None
        cisd.bleg_low = bpr.leg_low if bpr is not None else None   # yalniz olcum (Journal -> bfvg_*)
        cisd.bleg_high = bpr.leg_high if bpr is not None else None

    # Varsayilan gosterim: en yakin IFVG (+ kendi BPR'si).
    _show(zones[0] if zones else None)
    if not allow_ifvg:
        return cisd, planned
    # Guclu olan once: BPR -> IFVG.
    # Min RR'yi gecen bolge, CISD'den SIG olsa da secilir (28.09, kullanici karari): CISD bolgenin
    # altinda (LONG) kaldiginda fiyat oraya nadiren iniyor. NZDUSD 4H #133: CISD 0.56531 RR 5.62,
    # IFVG 0.5657 RR 2.43 -- fiyat IFVG'ye dokunup gitti. Hicbir bolge min RR'yi gecmiyorsa eski
    # koruma: CISD'den kotu olmayan en oncelikli bolge, o da yoksa CISD/MSS.
    cands = [(b, "bpr", z) for b, z in bprs] + [(z, "ifvg", z) for z in zones]
    min_rr = _min_rr_for_market(getattr(setup, "market_type", None))
    valid: list = []
    for cand, model, zone in cands:
        cand_entry = cand.entry_for(setup.direction)
        if not _entry_between_stops(
            setup.direction, cand_entry, float(cisd.stop_loss), float(cisd.take_profit),
        ):
            continue
        cand_rr = _calc_planned_rr(cand_entry, cisd.stop_loss, cisd.take_profit)
        if cand_rr is None:
            continue
        if cfg is not None and _tight_stop_info(
            cand_entry, cisd.stop_loss, df_ltf, cfg, getattr(setup, "market_type", None),
        )["tight"]:
            continue                      # dar stop: bu bolge setup'i oldururdu, sonrakine bak
        valid.append((cand, model, zone, cand_entry, cand_rr))
    pick = next((c for c in valid if c[4] >= min_rr), None)
    if pick is None:
        pick = next((c for c in valid if planned is None or c[4] >= planned), None)
    if pick is None:
        return cisd, planned
    cand, model, zone, cand_entry, cand_rr = pick
    if _zone_unrealistic(cand_entry, cand_rr, cisd, planned, min_rr):
        return cisd, planned              # 01.11: yuksek RR + cok dar stop -> CISD/MSS (bolge rozeti yine gorunur)
    _show(zone)
    cisd.entry_price = cand_entry
    cisd.entry_model = model
    cisd.zone_ready_time = _zone_ready_time(df_ltf, zone, cand if model == "bpr" else None)
    return cisd, cand_rr


def _zone_unrealistic(zone_entry, zone_rr, cisd, cisd_rr, min_rr) -> bool:
    """Bolge girisi gercekci degil mi (01.11): RR > ZONE_HIGH_RR, stop < ZONE_TIGHT_STOP_FRAC x CISD/MSS stopu
    ve CISD/MSS girisi min RR'yi geciyor. CISD RR'si min RR'nin altindaysa bolge kalir."""
    if zone_rr is None or zone_rr <= ZONE_HIGH_RR or cisd_rr is None or cisd_rr < min_rr:
        return False
    if cisd.entry_price is None or cisd.stop_loss is None:
        return False
    zone_stop = abs(float(zone_entry) - float(cisd.stop_loss))
    cisd_stop = abs(float(cisd.entry_price) - float(cisd.stop_loss))
    return cisd_stop > 0 and zone_stop < ZONE_TIGHT_STOP_FRAC * cisd_stop


def _entry_deeper(direction: str, new_entry, old_entry) -> bool:
    """Yeni giris eskisinden SL'ye daha mi yakin (LONG'da asagi, SHORT'ta yukari)?"""
    if new_entry is None or old_entry is None:
        return False
    return float(new_entry) < float(old_entry) if direction == "LONG" else float(new_entry) > float(old_entry)


def _zone_ready_time(df_ltf: pd.DataFrame | None, zone, bpr=None) -> datetime | None:
    """Bolgenin bilindigi son LTF mumunun acilisi (02.10).

    IFVG inversion mumunun KAPANISIYLA bilinir; BPR ayrica ayni yonlu FVG'nin 3. mumunun
    kapanisini bekler (`bpr.inverted_time` FVG'nin orta mumu). Dolum bu mumdan SONRA olabilir.
    Vaka: ONDO 4H 01.10 -- IFVG 01:00 TSI mumuyla invert oldu, backfill dolumu 00:15 mumuna
    (bolgenin ust kenarini kendi dibiyle olusturan mum) yazdi; bolge yokken limit emri dolmus sayildi.
    """
    t = _as_utc(getattr(zone, "inverted_time", None)) if zone is not None else None
    if (bpr is not None and getattr(bpr, "inverted_time", None) is not None and df_ltf is not None
            and isinstance(df_ltf.index, pd.DatetimeIndex)):
        mid = pd.Timestamp(_as_utc(bpr.inverted_time))
        idx = df_ltf.sort_index().index
        later = idx[idx > _asof_index(df_ltf, mid)]
        third = _as_utc(later[0].to_pydatetime()) if len(later) else _as_utc(mid.to_pydatetime())
        t = max(t, third) if t is not None else third
    return t


def _ifvg_allowed(setup: CRTSetup, cfg: dict | None) -> bool:
    """FVG bolgesinden (IFVG veya BPR) entry alinabilir mi?"""
    cfg = cfg or {}
    if cfg.get("zone_entry") is False:      # 01.10: 1W yalniz CISD
        return False
    if cfg.get("ifvg_requires_c2_closed") and not setup.c2_closed:
        return False
    if cfg.get("score7_requires_cisd_pd") and int(setup.bias_score or 0) == 7:
        return False
    return True


def _score7_strict_ok(setup: CRTSetup, cisd, cfg: dict | None) -> bool:
    """Skor tam 7 (sinirda): yalniz yapisal entry + PD array (+ kapali C2).

    C2 sarti stratejinin `require_c2_closed` ayarina baglidir; C2 kapanisini
    zorunlu tutmayan strateji (1H-5M) icin skor7 kapisi da C2 aramaz.

    "Yapisal entry" = FVG BOLGESI DISINDAKI adaylar. `entry_model` artik "cisd" ve
    "mss"i ayirt ediyor (Entry Model sutunu icin); ikisi de yapisal seviye
    oldugundan bu kapi acisindan esdegerdir - eskiden ikisi de "cisd" yaziyordu,
    kontrol `== "cisd"` kalsaydi MSS girisleri sessizce elenirdi.
    BPR de IFVG gibi bolge girisidir ve bu kapidan GECMEZ (kullanici karari 21.09:
    BPR entry seviyesini degistirir, kapi sikiligini degistirmez; gevsetme karari
    olcum birikince verilecek).
    """
    cfg = cfg or {}
    if not cfg.get("score7_requires_cisd_pd"):
        return True
    # Sinir skor stratejinin esigidir (1W: 6).
    if int(setup.bias_score or 0) != _min_score(cfg):
        return True
    model = getattr(cisd, "entry_model", None) or "cisd"
    c2_ok = bool(setup.c2_closed) or not cfg.get("require_c2_closed")
    return c2_ok and model not in ("ifvg", "bpr") and bool(setup.pd_array)


def _confirm_ok(setup: CRTSetup, cfg: dict | None) -> bool:
    """4H yeni tablo (02.11): key level temasi (`key_level`) ya da guclu CISD (`cisd`) kaleminden en az biri olmali.

    Yalniz `confirm_required_markets` marketlerinde (4H kripto). Ikisi de skor kalemi; kapi ayrica "teyitsiz" setupu
    eler -- skor 6'ya yalniz C2 rengi + 1D bias + fitil + IFVG ile ulasan setup. Journal 4H (21.10+, RR >= 2) kripto
    teyitsiz %54 / teyitli %76 TP once (81 / 92), iki yarida ayni yonde; FX'te fark yok (%48 / %52, 31 / 31).
    Kirilimi olmayan (eski tablo) setup gecer."""
    markets = (cfg or {}).get("confirm_required_markets")
    parts = setup.score_parts
    if not markets or (setup.market_type or "").lower() not in markets or not isinstance(parts, dict):
        return True
    if "key_level" not in parts:
        return True
    return bool(int(parts.get("key_level") or 0) or int(parts.get("cisd") or 0))


def _level_features(entry: float, stop_loss: float, df_ltf: pd.DataFrame | None) -> dict:
    """Seviyeye bagli olcumler (yalniz Setup Journal icin; kapi karari bunlari kullanmaz).

    `stop_range_mult` dar stop kapisinin ta kendisidir (stop mesafesi / ort. LTF range);
    esigin (min_stop_range_mult) dogru yerde olup olmadigini sonradan veriyle sorabilmek icin.
    """
    out: dict = {}
    try:
        avg = _avg_ltf_range(df_ltf)
        dist = abs(float(entry) - float(stop_loss))
        if avg:
            out["stop_range_mult"] = round(dist / avg, 4)
        pct = _stop_distance_pct(entry, stop_loss)
        if pct is not None:
            out["stop_pct"] = round(pct, 4)
    except Exception:
        return out
    return out


def _cisd_features(cisd, df_ltf: pd.DataFrame | None, direction: str | None) -> dict:
    """CISD onay mumunun gucu (21.10, yalniz OLCUM -- "Skor tablosu yeni adaylar"): onay mumunun islem yonundeki
    govdesi / onay ONCESI son N LTF mumunun ort. araligi. Negatif = ters renkli onay mumu. Kapi karari kullanmaz."""
    out: dict = {}
    try:
        t = getattr(cisd, "cisd_time", None)
        if t is None or df_ltf is None or df_ltf.empty:
            return out
        df = df_ltf.sort_index()
        ts = pd.Timestamp(t)
        if df.index.tz is not None and ts.tzinfo is None:
            ts = ts.tz_localize(df.index.tz)
        if ts not in df.index:
            return out
        bar = df.loc[ts]
        avg = _avg_ltf_range(df[df.index < ts])
        if not avg:
            return out
        body = float(bar["close"]) - float(bar["open"])
        out["cisd_disp"] = round((body if direction == "LONG" else -body) / avg, 4)
    except Exception:
        return out
    return out


RSI_DIV_PERIOD = 14
RSI_DIV_PIVOT = 3      # swing tanimi: her yanda 3 LTF mumu


def _rsi_div_features(setup: CRTSetup, df_ltf: pd.DataFrame | None, c2_hours: float) -> dict:
    """1H RSI uyumsuzlugu (14.12, kullanici; yalniz OLCUM -- skor adayi `rsi_div`, izleme "1D RSI uyumsuzluğu").
    RSI(14) Wilder, LTF kapanislarindan. Iki tanim:
      rsi_div    : C1'in uc LTF mumu (SHORT en yuksek high) ile C2'nin uc LTF mumu kiyasi -- CRT'nin supurdugu seviye.
                   SHORT: C2 mumu daha yuksek (tanim geregi) ve RSI'i daha dusuk -> 1. LONG ayna.
      rsi_div_sw : C2 ucundan once ONAYLANMIS (her yanda RSI_DIV_PIVOT mum) en son LTF swing'i, C2 ucunca asilmis olani --
                   klasik "iki tepe" uyumsuzlugu; swing C1 ucu da olabilir, C1-C2 arasi ya da C2 ici de.
    C2 penceresi `session.ltf_c2_start`'tan, yalniz kapanmis mumlar (C2 aciksa o ana kadarki uc). Kapi karari kullanmaz."""
    out: dict = {}
    try:
        if df_ltf is None or df_ltf.empty or setup.purge_time is None or setup.crt_bar_time is None:
            return out
        df = df_ltf.sort_index()
        tz = df.index.tz

        def _ts(t):
            t = pd.Timestamp(t)
            if tz is not None and t.tzinfo is None:
                return t.tz_localize(tz)
            if tz is None and t.tzinfo is not None:
                return t.tz_convert("UTC").tz_localize(None)
            return t

        hrs = pd.Timedelta(hours=float(c2_hours or 24))
        c1, c2 = _ts(setup.crt_bar_time), _ts(fx_session.ltf_c2_start(setup.purge_time, c2_hours))
        c2_end = _ts(setup.purge_time) + hrs
        df = df[df.index < c2_end].tail(800)
        if len(df) < RSI_DIV_PERIOD * 4:
            return out
        d = df["close"].astype(float).diff()
        up = d.clip(lower=0).ewm(alpha=1 / RSI_DIV_PERIOD, adjust=False).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / RSI_DIV_PERIOD, adjust=False).mean()
        rsi = 100 - 100 / (1 + up / dn.replace(0, float("nan")))
        rsi = rsi.fillna(100.0)
        short = setup.direction == "SHORT"
        col = "high" if short else "low"
        w1 = df[(df.index >= c1) & (df.index < c1 + hrs)]
        w2 = df[df.index >= c2]
        if len(w1) < 2 or len(w2) < 1 or int((df.index < c1).sum()) < RSI_DIV_PERIOD * 3:
            return out
        i1 = w1[col].idxmax() if short else w1[col].idxmin()
        i2 = w2[col].idxmax() if short else w2[col].idxmin()
        r1, r2 = float(rsi[i1]), float(rsi[i2])
        out["rsi_c1"], out["rsi_c2"] = round(r1, 2), round(r2, 2)
        out["rsi_div"] = 1 if ((r2 < r1) if short else (r2 > r1)) else 0
        # Son onaylanmis swing (C2 ucundan once, C2 ucunca asilmis); arama C1'den bir mum boyu geri.
        k = RSI_DIV_PIVOT
        seg = df[(df.index >= c1 - hrs) & (df.index <= i2)]
        vals = seg[col].to_numpy(dtype=float)
        p2 = len(seg) - 1
        ext = float(df.at[i2, col])
        for j in range(p2 - k, k - 1, -1):
            win = vals[j - k:j + k + 1]
            v = vals[j]
            piv = (v >= win.max()) if short else (v <= win.min())
            if piv and ((v < ext) if short else (v > ext)):
                rs = float(rsi[seg.index[j]])
                out["rsi_sw"] = round(rs, 2)
                out["rsi_div_sw"] = 1 if ((r2 < rs) if short else (r2 > rs)) else 0
                break
    except Exception:
        return {}
    return out


def _apply_cisd_item(setup: CRTSetup, cisd_disp, strategy: str | None, max_score: int = MAX_QUALITY_SCORE) -> None:
    """4H yeni tablo (29.10): CISD onay mumu guclu (`cisd_disp` >= CISD_STRONG_DISP) +1, tavan icinde (29.11'den beri 10,
    `base_score_cap`), SMT tavandan sonra. Onay mumu yoksa 0. Idempotent -- ayni setupa ikinci cagri (gercek CISD onizlemeden farkliysa) farki duzeltir.
    Journal 4H (21.10+ 328 setup): guclu %81 / degil %60 TP once."""
    if strategy not in SCORE_V2_TFS:
        return
    want = 1 if (isinstance(cisd_disp, (int, float)) and cisd_disp >= CISD_STRONG_DISP) else 0
    _rescore_item(setup, "cisd", want, strategy, max_score)


# 14.12 (kullanici): 1D'de 1H RSI uyumsuzlugu (son onayli 1H swing <-> C2 ucu, `rsi_div_sw`) +1 -- tavan icinde, SMT
# tavandan sonra. Journal 1D 11.11+ karar bandi (raw 5, RR >= 2) %75 / %52 TP once (12 / 23, p 0.10; diger bantlarda da
# lehte); eklenecek 6 dolan setup +6.9R. Canlida izleniyor: /izleme "1D RSI uyumsuzluğu +1 canlıda — tuttu mu?".
# Kapatmak: bos kume (olcum features.rsi_div* surer).
RSI_ITEM_TFS = frozenset({"1d"})


def _apply_rsi_item(setup: CRTSetup, df_ltf: pd.DataFrame | None, strategy: str | None, c2_hours: float,
                    max_score: int = MAX_QUALITY_SCORE) -> None:
    """RSI uyumsuzlugu kalemi (RSI_ITEM_TFS): olcumu (`_rsi_div_features`) setup'in features'ina yazar, `rsi` kalemini
    `rsi_div_sw` = 1 ise +1 yapar; olculemezse 0. Idempotent."""
    if strategy not in RSI_ITEM_TFS or not isinstance(setup.score_parts, dict):
        return
    f = _rsi_div_features(setup, df_ltf, c2_hours)
    if isinstance(setup.score_features, dict) and f:
        setup.score_features.update(f)
    _rescore_item(setup, "rsi", 1 if f.get("rsi_div_sw") == 1 else 0, strategy, max_score)


def _rescore_item(setup: CRTSetup, key: str, want: int, strategy: str | None, max_score: int) -> None:
    """Kirilimdaki tek kalemi `want`'a cekip raw / skor / bias'i yeniden kurar (tavan `base_score_cap`, SMT sonra)."""
    parts = setup.score_parts
    if not isinstance(parts, dict):
        return
    have = int(parts.get(key) or 0)
    if want == have:
        return
    raw = int(parts.get("raw") or 0) + want - have
    smt = int(parts.get("smt") or 0)
    score = min(max_score, max(0, min(base_score_cap(strategy), raw - smt)) + smt)
    parts.update({key: want, "raw": raw, "score": score})
    setup.bias_score = score
    if score >= _min_score(STRATEGY_CFG.get(strategy)):
        setup.bias = "BULLISH" if setup.direction == "LONG" else "BEARISH"
    elif score <= 3:
        setup.bias = "BEARISH" if setup.direction == "LONG" else "BULLISH"
    else:
        setup.bias = "NEUTRAL"


def _entry_candidates(setup: CRTSetup, cisd, df_ltf, zone=None, bpr=None) -> dict:
    """AYNI setup icin butun aday entry seviyeleri (yalniz OLCUM -- Setup Journal `entries`).

    Motor tek bir entry secer ve digerleri kaybolur; bu yuzden "hangi model daha iyi" sorusu
    bugune kadar FARKLI setuplari kiyaslayarak sorulabiliyordu (IFVG yalniz CISD adayi kotuyken
    seciliyor -- bolgenin EN KOTU RR'li noktasiyla yaristigi icin). Burada hepsi ayni setupta
    dondurulur: SL/TP sabit, yalniz entry degisir.

    IFVG uc noktaya bolunur (kullanici istegi 18.09): bolgenin ust / orta / alt noktasindan
    limit emri dolar miydi? Bugun LONG'da UST kenar kullaniliyor (`IFVGZone.entry_for`).
    """
    out: dict = {}
    try:
        long = setup.direction == "LONG"
        if cisd is None:
            return out
        # Seviye dondugu andaki fiyat: adayin fiyatin gerisinde kalip kalmadigini ayirmak icin
        # (limit emri aninda dolardi -> "fiyat geri geldi mi" sorusuna cevap degil).
        if df_ltf is not None and not df_ltf.empty:
            out["_ref"] = float(df_ltf.sort_index().iloc[-1]["close"])
        out["chosen"] = float(cisd.entry_price)
        for name, val in (("cisd", getattr(cisd, "cisd_level", None)),
                          ("mss", getattr(cisd, "mss_level", None))):
            if val is not None:
                out[name] = float(val)
        z_lo, z_hi = getattr(cisd, "ifvg_low", None), getattr(cisd, "ifvg_high", None)
        if z_lo is None and zone is not None:
            z_lo, z_hi = zone.low, zone.high
        if z_lo is not None and z_hi is not None:
            out["ifvg_near"] = float(z_hi if long else z_lo)     # entry_for: girise en yakin
            out["ifvg_mid"] = round((float(z_lo) + float(z_hi)) / 2, 8)
            out["ifvg_far"] = float(z_lo if long else z_hi)      # derin kenar (RR yuksek)
        # BPR: IFVG ile ayni yonlu FVG'nin kesisimi (varsa). Motor artik near kenari
        # kullaniyor; uc nokta da izlenir ki "BPR gercekten daha iyi mi" olculebilsin.
        b_lo, b_hi = getattr(cisd, "bpr_low", None), getattr(cisd, "bpr_high", None)
        if b_lo is None and bpr is not None:
            b_lo, b_hi = bpr.low, bpr.high
        if b_lo is not None and b_hi is not None:
            out["bpr_near"] = float(b_hi if long else b_lo)
            out["bpr_mid"] = round((float(b_lo) + float(b_hi)) / 2, 8)
            out["bpr_far"] = float(b_lo if long else b_hi)
        # BPR bacagi: kesisimi olusturan AYNI YONLU FVG'nin kendisi (kullanici sorusu 22.09).
        # Kesisim bacagin icinde kaldigi icin bacagin yakin kenari daima daha sig -> dolum
        # olasiligi yuksek, RR dusuk. AUDUSD 1D #85: fiyat BPR girisine 1 pip kala donmustu.
        l_lo, l_hi = getattr(cisd, "bleg_low", None), getattr(cisd, "bleg_high", None)
        if l_lo is None and bpr is not None:
            l_lo, l_hi = getattr(bpr, "leg_low", None), getattr(bpr, "leg_high", None)
        if l_lo is not None and l_hi is not None:
            out["bfvg_near"] = float(l_hi if long else l_lo)
            out["bfvg_mid"] = round((float(l_lo) + float(l_hi)) / 2, 8)
            out["bfvg_far"] = float(l_lo if long else l_hi)
        # 3. model: kirilimi yapan hamlenin arkasinda biraktigi FVG (purge -> onay penceresi)
        if getattr(cisd, "cisd_time", None) is not None:
            d = detect_displacement_fvg(
                df_ltf, setup.direction,
                confirm_time=cisd.cisd_time, since_time=setup.purge_time,
            )
            if d is not None:
                out["dfvg_near"] = float(d.high if long else d.low)
                out["dfvg_mid"] = float(d.mid)
                out["dfvg_far"] = float(d.low if long else d.high)
            # 5. model (cfvg): AYNI fikir ama onay mumu MERKEZLI pencere ve GEC tespit.
            # Seviye burada hesaplanamaz -- onayi yapan hamlenin FVG'si 3 mumluk bir desendir
            # ve orta mumu genelde onay mumudur, yani bosluk bir mum SONRA belli olur (dfvg bu
            # yuzden bu FVG'yi hic goremiyor). Journal'a tespitin TOHUMU verilir: onay zamani +
            # cevresindeki kapali mumlar; gerisini `setup_journal._cfvg_step` mum mum tamamlar.
            out[journal.CFVG_STATE] = _cfvg_seed(df_ltf, cisd.cisd_time)
        out[journal.BREAK_SEED] = _break_seed(setup, cisd, df_ltf)
        # 29.11 (OILBRENT 1D #28708): motorun dolum aramasinin basladigi an -- CISD onay mumu, bolge girisinde
        # bolgenin olustugu mum (gecmis dolum aramasiyla ayni kural). Journal 1D'de seviyeleri C2 kapanisinda
        # yeniden dondurunca bu andan donmaya kadarki kapanmis mumlari geriye oynatir (`setup_journal._replay_c2_window`).
        if getattr(cisd, "confirmed", False) and getattr(cisd, "cisd_time", None) is not None:
            ff = _as_utc(cisd.cisd_time)
            zr = getattr(cisd, "zone_ready_time", None)
            if zr is not None and _as_utc(zr) > ff:
                ff = _as_utc(zr)
            out[journal.FILL_FROM_SEED] = ff
    except Exception:
        log.exception("entry candidates failed for %s", getattr(setup, "symbol", "?"))
    return out


def _break_seed(setup: CRTSetup, cisd, df_ltf) -> dict | None:
    """CISD / MSS seviyesinin purge'den sonra KAPANISLA ilk kirildigi LTF mumu (29.09, yalniz olcum).

    Soru: "sadece CISD onayli setup, CISD + MSS onaylidan daha cok mu stop oluyor?" Seviyeler donana
    kadarki kirilimlar burada (kapali mumlar, son satir forming), sonrasi `setup_journal._apply_retrace`
    kapanislariyla. Zaman = kirilim mumunun ACILISI (entries `t` ile ayni gelenek).
    """
    cl, ml = getattr(cisd, "cisd_level", None), getattr(cisd, "mss_level", None)
    if df_ltf is None or len(df_ltf) < 2 or (cl is None and ml is None) or setup.purge_time is None:
        return None
    long = setup.direction == "LONG"
    closed = df_ltf.sort_index().iloc[:-1]
    since = pd.Timestamp(setup.purge_time)
    since = since.tz_localize("UTC") if since.tzinfo is None else since.tz_convert("UTC")
    idx = closed.index if closed.index.tz is not None else closed.index.tz_localize("UTC")
    closes = closed["close"].astype(float).to_numpy()
    out = {"cl": float(cl) if cl is not None else None, "ml": float(ml) if ml is not None else None,
           "cisd": None, "mss": None}
    for ts, c in zip(idx, closes):
        if ts < since:
            continue
        for key, lvl in (("cisd", out["cl"]), ("mss", out["ml"])):
            if out[key] is None and lvl is not None and (c > lvl if long else c < lvl):
                out[key] = ts.tz_convert("UTC").tz_localize(None).isoformat()
    return out


def _cfvg_seed(df_ltf, confirm_time) -> dict | None:
    """CISD kirilim FVG'si icin tohum: onay zamani + onayin cevresindeki KAPALI mumlar.

    Tampon bilincli olarak kucuk: pencere (onay-1 .. onay+2 orta mum) icin gereken en fazla
    mum kadar. Son satir forming oldugu icin dusulur (`_drop_forming_bar` ile ayni gelenek).
    """
    if df_ltf is None or len(df_ltf) < 3 or confirm_time is None:
        return None
    try:
        closed = df_ltf.sort_index().iloc[:-1]
        confirm_ts = pd.Timestamp(confirm_time)
        if confirm_ts.tzinfo is None:
            confirm_ts = confirm_ts.tz_localize("UTC")
        idx = closed.index
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        pos = [i for i, t in enumerate(idx) if t <= confirm_ts]
        if not pos:
            return None
        k = pos[-1]
        lo = max(0, k - journal.CFVG_BARS_BEFORE - 1)
        hi = k + journal.CFVG_BARS_AFTER + 2
        win = closed.iloc[lo:hi]
        bars = [[t.to_pydatetime(), float(r["high"]), float(r["low"])]
                for t, r in zip(idx[lo:hi], (row for _, row in win.iterrows()))]
        return {"confirm": confirm_ts.to_pydatetime(), "bars": bars,
                "avg": _avg_ltf_range(df_ltf)}
    except Exception:
        return None


def _cisd_opts(cfg: dict | None) -> dict:
    """Stratejinin CISD secenekleri (01.10, 1W): yalniz CISD girisi + dar stop kesri."""
    cfg = cfg or {}
    return {"cisd_only": bool(cfg.get("entry_cisd_only")), "stop_frac": float(cfg.get("stop_frac") or 1.0)}


def _preview_trade_levels(
    setup: CRTSetup,
    df_ltf: pd.DataFrame | None,
    c2_hours: float,
    cfg: dict | None = None,
) -> dict:
    """Radar icin setup sonrasi RR / entry / IFVG. Seviye yoksa kismi dict."""
    if df_ltf is None or df_ltf.empty:
        return {}
    zones, bprs, _pairs = _zone_candidates(setup, df_ltf, c2_hours)
    zone = zones[0] if zones else None
    bpr_zone = bprs[0][0] if bprs else None
    allow_ifvg = _ifvg_allowed(setup, cfg)
    # `ifvg` / `bpr` = bolge VAR MI (varlik). Kullanilip kullanilmadigi ayri bir soru;
    # onu `model` cevaplar. Eskiden allow_ifvg ile AND'lendigi icin C2
    # formasyondayken IFVG fiilen var olsa bile "-" gorunuyordu.
    # 10.12: 1D skor kalemi daha kucuk bolgeyi de sayar (IFVG_SCORE_GAP_FRAC) -- radar sutunu kalemle tutarli olsun
    ifvg = zone is not None or bool((getattr(setup, "score_parts", None) or {}).get("ifvg"))
    bpr = bpr_zone is not None
    cisd = check_cisd_confirmation(df_ltf, setup, c2_hours=c2_hours, **_cisd_opts(cfg))
    if cisd is not None:
        cisd, planned = _maybe_ifvg_entry(
            cisd, setup, df_ltf, c2_hours=c2_hours, allow_ifvg=allow_ifvg, cfg=cfg,
        )
        planned = _calc_planned_rr(cisd.entry_price, cisd.stop_loss, cisd.take_profit)
        return {
            "rr": planned,
            "entry": cisd.entry_price,
            "sl": cisd.stop_loss,
            "tp": cisd.take_profit,
            "ifvg": ifvg,
            "bpr": bpr,
            "model": getattr(cisd, "entry_model", None) or "cisd",
            "features": {**_level_features(cisd.entry_price, cisd.stop_loss, df_ltf),
                         **_cisd_features(cisd, df_ltf, setup.direction),
                         **_rsi_div_features(setup, df_ltf, c2_hours)},   # 14.12: yalniz olcum
            "entries": _entry_candidates(setup, cisd, df_ltf) or None,  # bolgeler cisd'de
            "cisd_confirmed": bool(getattr(cisd, "confirmed", False)),
            "cisd_time": getattr(cisd, "cisd_time", None),
        }
    if allow_ifvg and zone is not None and setup.purge_extreme is not None:
        sl = float(setup.purge_extreme)
        tp = float(
            setup.key_level_high if setup.direction == "LONG" else setup.key_level_low
        )
        # CISD onayi yokken de guclu olan once: BPR kesisimi, yoksa IFVG; her ailede
        # fiyata en yakin aday (27.09).
        for cand, model in [(b, "bpr") for b, _z in bprs] + [(z, "ifvg") for z in zones]:
            z_entry = cand.entry_for(setup.direction)
            if not _entry_between_stops(setup.direction, z_entry, sl, tp):
                continue
            return {
                "rr": _calc_planned_rr(z_entry, sl, tp),
                "features": _level_features(z_entry, sl, df_ltf),
                "entry": z_entry,
                "sl": sl,
                "tp": tp,
                "ifvg": True,
                "bpr": bpr,
                "model": model,
            }
        return {"ifvg": True, "bpr": bpr}
    return {"ifvg": ifvg, "bpr": bpr}


def _hits_tp(direction: str, high: float, low: float, take_profit: float) -> bool:
    return high >= take_profit if direction == "LONG" else low <= take_profit


def _hits_sl(direction: str, high: float, low: float, stop_loss: float) -> bool:
    return low <= stop_loss if direction == "LONG" else high >= stop_loss


def _hits_level(direction: str, high: float, low: float, level: float, *, favorable: bool) -> bool:
    """favorable=True: TP / partial yonu; False: SL yonu."""
    if favorable:
        return high >= level if direction == "LONG" else low <= level
    return low <= level if direction == "LONG" else high >= level


def _tp_path_level(
    direction: str, entry: float, take_profit: float, fraction: float
) -> float:
    """Entry→TP yolunun verilen fraksiyonundaki seviye."""
    if direction == "LONG":
        return entry + fraction * (take_profit - entry)
    return entry - fraction * (entry - take_profit)


def _trail_arm_level(
    direction: str,
    entry: float,
    take_profit: float,
    fraction: float | None = None,
) -> float:
    """Trail acilis asamasi: TP yolunun verilen fraksiyonundaki seviye."""
    frac = TRAIL_ARM_TP_FRACTION if fraction is None else float(fraction)
    return _tp_path_level(direction, entry, take_profit, frac)


def _r_price_level(direction: str, entry: float, risk: float, r_mult: float) -> float:
    """Entry'den r_mult * risk kadar lehine fiyat."""
    if direction == "LONG":
        return float(entry) + float(r_mult) * float(risk)
    return float(entry) - float(r_mult) * float(risk)


def _bar_holds_mfe(direction: str, mfe: float | None, high: float, low: float) -> bool:
    """Bu LTF mumu mevcut MFE ekstremine sahip mi? (trail'i ayni mum kesmesin)."""
    if mfe is None:
        return False
    if direction == "LONG":
        return float(high) >= float(mfe) - 1e-12
    return float(low) <= float(mfe) + 1e-12


def _update_mfe(direction: str, mfe: float | None, entry: float, high: float, low: float) -> float:
    if direction == "LONG":
        base = entry if mfe is None else mfe
        return max(base, high)
    base = entry if mfe is None else mfe
    return min(base, low)


def _avg_ltf_range(df: pd.DataFrame | None, lookback: int = TRAIL_RANGE_LOOKBACK) -> float | None:
    """Son N LTF mumunun ortalama high-low araligi (trail nefes payi)."""
    if df is None or df.empty:
        return None
    win = df.sort_index().tail(max(1, int(lookback)))
    if win.empty:
        return None
    avg = float((win["high"] - win["low"]).mean())
    return avg if avg > 0 else None


def _trail_offset(risk: float, avg_ltf_range: float | None) -> float:
    """Trail mesafesi: en az 1R, gürültülü paritede LTF range tabani."""
    offset = TRAIL_OFFSET_R * float(risk)
    if avg_ltf_range is not None and avg_ltf_range > 0:
        offset = max(offset, TRAIL_RANGE_MULT * float(avg_ltf_range))
    return offset


def _trail_stop(
    direction: str,
    mfe: float,
    entry: float,
    risk: float,
    avg_ltf_range: float | None = None,
) -> float:
    """MFE'nin dinamik trail gerisi; entry'den aleyhte gecmez."""
    offset = _trail_offset(risk, avg_ltf_range)
    if direction == "LONG":
        return max(entry, mfe - offset)
    return min(entry, mfe + offset)


def _risk_from_stops(entry: float, initial_sl: float) -> float:
    return abs(float(entry) - float(initial_sl))


def _rr_at_exit(direction: str, entry: float, exit_price: float, risk: float) -> float:
    if risk <= 0:
        return 0.0
    if direction == "LONG":
        return (float(exit_price) - float(entry)) / risk
    return (float(entry) - float(exit_price)) / risk


def _planned_rr(entry: float, initial_sl: float, take_profit: float) -> float:
    risk = _risk_from_stops(entry, initial_sl)
    if risk <= 0:
        return 0.0
    return abs(float(take_profit) - float(entry)) / risk


# ──────────────────── Veri yukleme ────────────────────


def _copy_df(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    return df.copy()


async def _cpu(fn, /, *args, **kwargs):
    """Pandas/CRT hesaplarini event loop disinda calistir."""
    return await asyncio.to_thread(fn, *args, **kwargs)


def _htf_biases(df_1d: pd.DataFrame | None) -> tuple[str, int | None, str, str, str]:
    """(structure, structure_age, ict, daily, weekly).

    Bilesenler ayri dondurulur cunku NEUTRAL'in sebebini gormeden bias takip
    edilemiyor; `structure_age` (son yapisal kirilimdan bu yana gecen kapali
    gun) bayat yapiyi gorunur kilar (bkz. STRUCTURE_STALE_DAYS).
    """
    if df_1d is None or df_1d.empty:
        return "NEUTRAL", None, "NEUTRAL", "NEUTRAL", "NEUTRAL"
    structure = ict = daily = weekly = "NEUTRAL"
    age: int | None = None
    try:
        structure, age = htf_bias_with_age(df_1d)
    except Exception:
        pass
    try:
        ict = compute_ict_bias(df_1d)
    except Exception:
        pass
    try:
        daily = compute_daily_bias(df_1d)
    except Exception:
        pass
    try:
        weekly = compute_weekly_bias(df_1d)
    except Exception:
        pass
    return structure, age, ict, daily, weekly


async def _load_frames(
    bingx_symbol: str,
    store: object | None,
    client: object | None = None,
) -> dict[str, pd.DataFrame]:
    """4H / 1D / 15M / 1H / 5M dataframe'lerini store'dan (varsa) ya da REST'ten yukle."""
    frames: dict[str, pd.DataFrame] = {}

    if store is not None:
        frames["4h"] = _copy_df(store.get_df(bingx_symbol, "4h"))
        frames["15m"] = _copy_df(store.get_df(bingx_symbol, "15m"))
        frames["1d"] = _copy_df(store.get_df(bingx_symbol, "1d"))
        frames["1h"] = _copy_df(store.get_df(bingx_symbol, "1h"))
        frames["5m"] = _copy_df(store.get_df(bingx_symbol, "5m"))
    elif is_session_symbol(bingx_symbol):
        # Store yoksa da HTF'yi BingX'ten ham cekmeyiz: 4H/1D NY-hizali
        # sentezlenir, LTF'den olu seans barlari elenir (bkz. app/session.py).
        df1h = await fetch_ohlcv_deep(bingx_symbol, "1h", bars=SESSION_1H_BARS, client=client)
        if df1h.attrs.get("deep_partial"):   # 29.11: yarim seri gunler once biter -> veri yok say
            df1h = df1h.iloc[0:0]
        frames["1h"] = fx_session.drop_dead_session(df1h, bingx_symbol)
        frames["4h"] = fx_session.resample_from_1h(df1h, "4h", bingx_symbol)
        frames["1d"] = fx_session.resample_from_1h(df1h, "1d", bingx_symbol)
        frames["15m"] = fx_session.drop_dead_session(
            await fetch_ohlcv(bingx_symbol, "15m", limit=BOOTSTRAP_LIMITS["15m"], client=client),
            bingx_symbol,
        )
        frames["5m"] = fx_session.drop_dead_session(
            await fetch_ohlcv(bingx_symbol, "5m", limit=BOOTSTRAP_LIMITS["5m"], client=client),
            bingx_symbol,
        )
    else:
        frames["4h"] = await fetch_ohlcv(bingx_symbol, "4h", limit=BOOTSTRAP_LIMITS["4h"], client=client)
        frames["15m"] = await fetch_ohlcv(bingx_symbol, "15m", limit=BOOTSTRAP_LIMITS["15m"], client=client)
        frames["1d"] = await fetch_ohlcv(bingx_symbol, "1d", limit=BOOTSTRAP_LIMITS["1d"], client=client)
        frames["1h"] = await fetch_ohlcv(bingx_symbol, "1h", limit=BOOTSTRAP_LIMITS["1h"], client=client)
        frames["5m"] = await fetch_ohlcv(bingx_symbol, "5m", limit=BOOTSTRAP_LIMITS["5m"], client=client)
    return frames


# ──────────────────── Setup tespiti (4H kapanisinda) ────────────────────


async def _load_corr_ltf(
    corr_symbol: str,
    store: object | None,
    client: object | None,
    ltf: str = "15m",
) -> pd.DataFrame | None:
    """SMT icin korele paritenin LTF verisini store'dan ya da REST'ten yukle."""
    df: pd.DataFrame | None = None
    if store is not None:
        try:
            df = _copy_df(store.get_df(corr_symbol, ltf))
        except Exception:
            df = None
    if (df is None or df.empty) and client is not None:
        df = await fetch_ohlcv(corr_symbol, ltf, limit=BOOTSTRAP_LIMITS.get(ltf, 200), client=client)
    return df


async def _apply_smt_bonus(
    setup: CRTSetup,
    df_ltf: pd.DataFrame | None,
    bingx_symbol: str,
    store: object | None,
    client: object | None,
    ltf: str = "15m",
    window_hours: float = 4.0,
    max_score: int = MAX_QUALITY_SCORE,
    strategy: str | None = None,
) -> bool:
    """Korele parite ile LTF SMT divergence varsa setup skorunu +SMT bonusu (max 11; 1W 10) yap.
    Bonus `smt_bonus_for` (29.10: 4H altcoin 0, digerleri +2).

    SMT bulunursa setup.smt_pair'e korele paritenin gosterim adi yazilir -- yalniz puan veriyorsa (29.10: puansiz SMT
    arayuzde / Telegram'da gorunmez, yalniz `features.smt_div` olcumu kalir).
    """
    corr = correlated_symbol(bingx_symbol)
    if isinstance(setup.score_features, dict):
        # Olcum: SMT hic mumkun muydu? ("smt: 0" ile "korele paritesi yok" ayri seyler.)
        setup.score_features["smt_possible"] = int(corr is not None)
    if df_ltf is None or df_ltf.empty or corr is None:
        return False
    corr_ltf = await _load_corr_ltf(corr, store, client, ltf=ltf)
    if corr_ltf is None or corr_ltf.empty:
        return False
    if isinstance(setup.score_features, dict):
        # 03.10 (kullanici): SMT'nin C1 ucuna bagli tanimlari -- YALNIZ OLCUM, puan bugunku tanimdan gelir.
        # Cift turu: alt->BTC ayri degerlendirilir; FX/metal/endeks ciftleri ve BTC<->ETH ayri.
        setup.score_features["smt_kind"] = (
            "alt_btc" if corr == "BTC-USDT" and bingx_symbol != "ETH-USDT"
            else "major" if bingx_symbol in ("BTC-USDT", "ETH-USDT") else "fx")
        try:
            setup.score_features.update(smt_level_features(
                df_ltf, corr_ltf, setup.direction, setup.crt_bar_time, setup.purge_time, window_hours))
        except Exception:
            log.debug("smt_level_features hata %s", setup.symbol, exc_info=True)
    found = await _cpu(
        check_smt_divergence,
        df_ltf, corr_ltf, setup.direction, setup.purge_time,
        window_hours=window_hours,
    )
    if isinstance(setup.score_features, dict):
        setup.score_features["smt_div"] = int(bool(found))   # 29.10: bugunku tanim, puandan bagimsiz olcum
    if not found:
        return False
    bonus = smt_bonus_for(strategy, bingx_symbol, setup.market_type)
    if bonus <= 0:
        log.debug("SMT (puansiz): %s %s (korele %s)", setup.symbol, setup.direction, to_display_symbol(corr))
        return False

    setup.smt_pair = to_display_symbol(corr)
    new_score = min(max_score, int(setup.bias_score or 0) + bonus)
    setup.bias_score = new_score
    if isinstance(setup.score_parts, dict):
        # Olcum kirilimi: SMT motorda skora sonradan ekleniyor, kirilim da izlesin.
        setup.score_parts["smt"] = bonus
        setup.score_parts["raw"] = int(setup.score_parts.get("raw") or 0) + bonus
        setup.score_parts["score"] = new_score
    if new_score >= _min_score(STRATEGY_CFG.get(strategy or STRATEGY_4H)):
        setup.bias = "BULLISH" if setup.direction == "LONG" else "BEARISH"
    elif new_score <= 3:
        setup.bias = "BEARISH" if setup.direction == "LONG" else "BULLISH"
    log.info("SMT+%d: %s %s (korele %s) -> skor %d",
             bonus, setup.symbol, setup.direction, setup.smt_pair, new_score)
    return True


async def detect_and_create_waiting(
    session: AsyncSession,
    bingx_symbol: str,
    frames: dict[str, pd.DataFrame],
    store: object | None = None,
    client: object | None = None,
    strategy: str = STRATEGY_4H,
) -> Signal | None:
    """HTF CRT setup + LTF CISD onayi ara; varsa waiting_entry olustur.

    strategy='4h' → 4H CRT + 15M CISD, hard filter 1D bias.
    strategy='1d' → 1D CRT + 1H CISD, hard filter 1D bias (1W bilgi).
    strategy='1h' → 1H CRT + 5M CISD, hard filter 1D bias (XAU/EUR/US100/BTC).
    """
    if strategy not in STRATEGY_CFG:
        return None  # kapali strateji (1H-5M, 28.09)
    cfg = STRATEGY_CFG[strategy]
    if strategy == STRATEGY_1H and bingx_symbol not in get_h1_symbols_flat():
        return None
    if strategy == STRATEGY_1W and not is_w1_symbol(bingx_symbol):
        return None
    htf_key = cfg["htf"]
    ltf_key = cfg["ltf"]
    df_ltf = frames.get(ltf_key)
    df_1d = frames.get("1d")
    if strategy == STRATEGY_1W:
        # Haftalik HTF + aylik bias uzun 1D gecmisinden (store "1d_deep" + canli "1d").
        df_1d = _w1_daily(bingx_symbol, store, df_1d)
        df_htf = daily_to_weekly_bars(df_1d) if df_1d is not None and not df_1d.empty else None
    else:
        df_htf = frames.get(htf_key)

    market = market_of(bingx_symbol)
    display_sym = to_display_symbol(bingx_symbol)
    async with _create_lock(display_sym, strategy):
        return await _detect_and_create_waiting_locked(
            session, bingx_symbol, frames, store, client, strategy,
            cfg, htf_key, ltf_key, df_htf, df_ltf, df_1d, market, display_sym,
        )


async def _detect_and_create_waiting_locked(
    session: AsyncSession,
    bingx_symbol: str,
    frames: dict[str, pd.DataFrame],
    store: object | None,
    client: object | None,
    strategy: str,
    cfg: dict,
    htf_key: str,
    ltf_key: str,
    df_htf,
    df_ltf,
    df_1d,
    market: str,
    display_sym: str,
) -> Signal | None:
    df_4h = df_htf
    df_15m = df_ltf

    def _radar(state: str, **kwargs):
        _set_radar(display_sym, market, state, strategy=strategy, **kwargs)

    if df_htf is None or df_htf.empty or len(df_htf) < 16:
        _radar("no_data")
        return None

    structure_bias, structure_age, ict_bias, htf_bias, weekly_bias = await _cpu(_htf_biases, df_1d)
    if strategy == STRATEGY_1W:
        # 1W: "bias" sutunu/kaydi aylik bias'tir (skor kalemi `htf`); 1D bias kullanilmaz.
        htf_bias = await _cpu(compute_monthly_bias, df_1d)

    filter_bias = htf_bias

    existing_pending = await _get_unfilled_setup_signal(session, display_sym, strategy)

    # 22.10 (kullanici karari): aday seciminde en guncel kapanmis purge kazanir; ama kayitli bekleyen
    # (waiting_entry) ya da aktif sinyalin CRT'si hala adaysa slotu korur -- yeni purge onu `crt_replaced`
    # ile silmesin, VOID FILL de baska CRT'nin skoruna bakmasin.
    keep_sig = existing_pending if (existing_pending is not None
                                    and existing_pending.status == WAITING_STATUS) else None
    if keep_sig is None:
        _open = await _get_open_signal(session, display_sym, strategy)
        if _open is not None and _open.status == "active":
            keep_sig = _open
    prefer = ((keep_sig.direction, keep_sig.purge_time)
              if keep_sig is not None and keep_sig.purge_time is not None else None)

    rejected: list[dict] = []
    setup = await _cpu(
        detect_crt_setup,
        df_htf, display_sym, market, htf_bias,
        df_1d=df_1d, timeframe=strategy, df_ltf=df_ltf, rejected=rejected, prefer=prefer,
    )
    rejected_notes = await _journal_rejected(
        rejected, setup, df_htf, df_1d, df_ltf, display_sym, market, htf_bias, weekly_bias, strategy, cfg,
    ) if rejected else []
    if setup is None:
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "crt_gone")
        # Sinyale donusmeden bildirilmis setup varsa zinciri kapat (Signal'i olmadigi
        # icin `_delete_pending` yolundan gecmiyor).
        await _cancel_gated_notices(session, strategy, display_sym, "crt_gone")
        if rejected_notes:
            # Motorun CRT saymadigi en guncel aday: radar "no_setup" yerine elenme nedenini gostersin.
            r = max(rejected_notes, key=lambda x: _as_utc(x["purge_time"]))
            _radar(
                r["stage"], direction=r["direction"], score=r.get("score"),
                bias=htf_bias, weekly_bias=weekly_bias, rr=r.get("rr"),
                entry=r.get("entry"), sl=r.get("sl"), tp=r.get("tp"), c2_closed=True,
                model=r.get("model"), purge_time=r["purge_time"], crt_bar_time=r["crt_bar_time"],
            )
        else:
            _radar("no_setup", bias=htf_bias, weekly_bias=weekly_bias)
        return None

    # Motor artik baska bir CRT'yi izliyorsa, onceki anahtar icin gonderilmis "elenen
    # setup" bildirimi olulmustur: zincire IPTAL reply'i.
    await _cancel_gated_notices(
        session, strategy, display_sym, "crt_replaced", keep_purge_time=setup.purge_time,
        keep_direction=setup.direction, keep_crt_bar_time=setup.crt_bar_time,
    )

    _radar_base = _radar
    preview = await _cpu(_preview_trade_levels, setup, df_ltf, cfg["c2_hours"], cfg)
    # 09.12: hafta sonu (olu seans) BingX barlari C1 ucunu gecti mi -- yalniz olcum (features.wkend_*)
    if store is not None and isinstance(setup.score_features, dict):
        setup.score_features.update(
            _weekend_beyond_features(setup, store.get_df(bingx_symbol, "1h_wkend"), strategy, bingx_symbol))
    # 29.10 4H: CISD mumu guclu kalemi onizlemenin CISD'sinden (kapilar skoru bundan sonra okur); likidite supurmesi
    # CISD'yi tasirsa asagida gercek CISD ile yeniden hesaplanir.
    _apply_cisd_item(setup, (preview.get("features") or {}).get("cisd_disp"), strategy,
                     int(cfg.get("max_score", MAX_QUALITY_SCORE)))
    # 14.12 1D: 1H RSI uyumsuzlugu kalemi (kapilar skoru bundan sonra okur)
    _apply_rsi_item(setup, df_ltf, strategy, cfg["c2_hours"], int(cfg.get("max_score", MAX_QUALITY_SCORE)))
    # 17.12: dinamik bias -- yalniz olcum (features.bias_dyn / dyn_pass_at), motor karari degismez
    if DYN_BIAS_MEASURE and strategy == STRATEGY_1D:
        try:
            _dyn_bias_features(setup, df_htf, htf_bias, _min_score_for(cfg, strategy, bingx_symbol),
                               int(cfg.get("max_score", MAX_QUALITY_SCORE)))
        except Exception:
            log.debug("dinamik bias olcum hata %s", display_sym, exc_info=True)

    def _radar(state: str, **kwargs):
        kwargs.setdefault("c2_closed", bool(setup.c2_closed))
        kwargs.setdefault("purge_time", setup.purge_time)
        kwargs.setdefault("crt_bar_time", setup.crt_bar_time)
        # Golge izlemenin C1 varyanti icin yakin C1 ucu (TP zaten karsi uc).
        kwargs.setdefault("c1", _near_c1(setup.direction, setup.key_level_low, setup.key_level_high))
        # Skor kirilimi cagri aninda okunur: SMT bonusu bu satirdan sonra eklenebiliyor.
        kwargs.setdefault("parts", setup.score_parts)
        feats = dict(setup.score_features or {})
        feats.update(preview.get("features") or {})
        kwargs.setdefault("features", feats or None)
        for key, val in preview.items():
            if key in _PREVIEW_NON_RADAR:   # features yukarida birlestirildi; digerleri
                continue                     # potansiyel bildirimi icin, _set_radar bilmez
            kwargs.setdefault(key, val)
        _radar_base(state, **kwargs)

    async def _gated(gate: str) -> None:
        """Kapida elenen 1D setup'i Telegram'a bildir. Motor karari DEGISMEZ."""
        await _notify_gated_potential(
            session, setup, preview, gate,
            strategy=strategy, cfg=cfg, htf_bias=htf_bias, weekly_bias=weekly_bias,
        )

    # CRT/purge ayni renk hard filter DEGIL ve skorda da yok (baz yalniz C2 rengine bakar);
    # 29.09'dan beri Journal features.c1_same_color olarak olculuyor. Eski hard filter (geri almak icin ac):
    # if not setup.color_opposite:
    #     _radar("same_color", direction=setup.direction,
    #                score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
    #                smt=setup.smt_pair, pd=setup.pd_array)
    #     log.info("SKIPPED (SAME COLOR): %s %s CRT/purge ayni renk.",
    #              setup.symbol, setup.direction)
    #     return None

    # Hard filter: 4H/1D'de 1D bias. 1W-4H stratejisinde yok (aylik bias yalniz skorda).
    if (
        REQUIRE_HTF_BIAS_ALIGN and cfg.get("require_bias_align", True)
        and not _bias_aligned(setup.direction, filter_bias)
    ):
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "bias_mismatch")
        _radar("bias_mismatch", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                   smt=setup.smt_pair, pd=setup.pd_array)
        log.info(
            "SKIPPED (BIAS): %s %s filter=%s daily=%s structure=%s(%s) ict=%s weekly=%s",
            setup.symbol, setup.direction, filter_bias, htf_bias,
            structure_bias, structure_age, ict_bias, weekly_bias,
        )
        await _gated("bias_mismatch")
        return None

    await _apply_smt_bonus(
        setup, df_ltf, bingx_symbol, store, client,
        ltf=ltf_key, window_hours=cfg["smt_window_hours"],
        max_score=int(cfg.get("max_score", MAX_QUALITY_SCORE)), strategy=strategy,
    )

    if getattr(setup, "target_consumed", False):
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "past_tp")
        # 24.10 (kullanici): fiyat TP'den once SL'ye gittiyse radar "Missed (TP before fill)" degil "Stopped"
        # yazar. Journal asamasi ayni (`reason`), motor karari degismez.
        stopped = bool(preview.get("cisd_confirmed")) and _sl_hit_before_tp(
            df_ltf, setup.direction, preview.get("sl"), preview.get("tp"),
            sl_from=preview.get("cisd_time"), tp_from=setup.purge_time,
        )
        _radar(
            "stopped" if stopped else "missed",
            reason="target_taken",
            direction=setup.direction,
            score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
            smt=setup.smt_pair, pd=setup.pd_array,
        )
        log.info(
            "SKIPPED (TARGET TAKEN): %s %s C1 hedef tarafı C2 sonrasi tuketildi.",
            setup.symbol, setup.direction,
        )
        await _gated("target_taken")
        return None

    min_score = _min_score_for(cfg, strategy, bingx_symbol)   # 22.11-03.12 1D altcoin 7, sonra 6
    score_locked = _score_locked(existing_pending, setup)     # 30.11: WAITING sinyal skordan silinmez
    if int(setup.bias_score or 0) < min_score and score_locked:
        _log_score_lock(existing_pending, setup, strategy, setup.bias_score, min_score)
    if int(setup.bias_score or 0) < min_score and not score_locked:
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "low_quality")
        _radar("low_quality", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                   smt=setup.smt_pair, pd=setup.pd_array)
        log.info("SKIPPED (LOW QUALITY): %s %s score=%s", setup.symbol, setup.direction, setup.bias_score)
        await _gated("low_quality")
        return None

    same_pending = (
        existing_pending is not None
        and existing_pending.purge_time is not None
        and setup.purge_time is not None
        and _as_utc(existing_pending.purge_time) == _as_utc(setup.purge_time)
    )
    if existing_pending is not None and not same_pending:
        await _delete_pending(session, existing_pending, "crt_replaced")
        existing_pending = None

    open_sig = await _get_open_signal(session, setup.symbol, strategy)
    if (
        open_sig is not None
        and open_sig.status == "active"
        and open_sig.entry_filled_time is not None
        and existing_pending is None
        # Skor kilidi (30.11): kayitli aktif islem dolum anindaki skordan silinmez.
        and not SCORE_LOCK_ON_RECORD
        # Kismi kar alinmis islem silinmez (02.10, kullanici karari): Telegram'a
        # aktif + kismi kar gitmis, kasaya R girmis bir islemi sessizce yok ediyordu.
        and open_sig.partial_time is None
    ):
        q_fill = await _cpu(
            _quality_score_asof,
            df_htf, df_ltf, df_1d, setup.symbol, market, strategy,
            _as_utc(open_sig.entry_filled_time), filter_bias,
            await _corr_ltf_for(bingx_symbol, store, client, ltf_key),
            cfg["smt_window_hours"], int(cfg.get("max_score", MAX_QUALITY_SCORE)),
            (open_sig.direction, open_sig.purge_time) if open_sig.purge_time is not None else None,
        )
        if q_fill is not None and q_fill < min_score:
            await record_event(
                "cancelled",
                f"Retest aninda skor {q_fill} (< {min_score}), sonradan fill gecersiz",
                symbol=setup.symbol, direction=setup.direction,
                market_type=setup.market_type, level="warning", session=session,
            )
            _radar(
                "missed_quality",
                direction=setup.direction,
                score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                entry=open_sig.entry_price, sl=open_sig.stop_loss, tp=open_sig.take_profit,
                smt=setup.smt_pair, pd=setup.pd_array,
            )
            log.info(
                "VOID FILL (LOW QUALITY AT ENTRY): %s %s fill=%s score_asof=%s",
                setup.symbol, setup.direction, open_sig.entry_filled_time, q_fill,
            )
            _mark_sticky(open_sig, "missed_quality")
            void_reply_to = open_sig.tg_message_id
            await session.delete(open_sig)
            await session.commit()
            _OPEN_SYMBOLS.discard((setup.symbol, strategy))
            open_sig = None
            # 04.10: aktif mesaji gittiyse ona IPTAL reply'i (eskiden sessiz silinirdi).
            if void_reply_to and tg_configured():
                try:
                    await send_signal_void(
                        setup.symbol, setup.direction, strategy, int(void_reply_to), q_fill, min_score,
                    )
                except Exception:
                    log.warning("telegram void notice failed for %s", setup.symbol)

    exclude_id = existing_pending.id if existing_pending is not None else None
    if await _has_open_signal_for_symbol(
        session, setup.symbol, timeframe=strategy, exclude_id=exclude_id,
    ):
        _radar("has_open", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                   smt=setup.smt_pair, pd=setup.pd_array)
        log.info("SKIPPED (OPEN EXISTS): %s already has waiting/active signal.", setup.symbol)
        await _gated("has_open")
        return None

    corr = correlated_symbol(bingx_symbol)
    if corr is not None:
        corr_disp = to_display_symbol(corr)
        # 03.12 (kullanici): bekleyen korele sinyal engellemez, yalniz dolmus islem; dolum aninda da bakilir.
        if await _has_open_signal_for_symbol(session, corr_disp, timeframe=strategy, filled_only=LIMIT_COUNTS_FILLED_ONLY):
            _radar("corr_open", direction=setup.direction,
                       score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                   smt=setup.smt_pair, pd=setup.pd_array)
            log.info("SKIPPED (CORR OPEN): %s korele parite %s zaten acik.", setup.symbol, corr_disp)
            await _gated("corr_open")
            return None

    if existing_pending is None and await _is_duplicate_setup(session, setup):
        _radar("duplicate", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                   smt=setup.smt_pair, pd=setup.pd_array)
        await _gated("duplicate")
        return None

    if existing_pending is None and await _was_deleted_before(session, setup):
        _radar("deleted_before", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                   smt=setup.smt_pair, pd=setup.pd_array)
        sk = _sticky_key(setup.timeframe, setup.symbol, setup.direction, setup.purge_time)
        if sk not in _STICKY_LOGGED:
            _STICKY_LOGGED.add(sk)
            log.info("SKIPPED (DELETED BEFORE): %s %s purge=%s bir kez silindi, yeniden acilmaz.",
                     setup.symbol, setup.direction, setup.purge_time)
        await _gated("deleted_before")
        return None

    if (
        SAME_SETUP_ONE_TRADE
        and (setup.market_type or "").lower() == CLUSTER_MARKET
        and existing_pending is None
    ):
        twin = await _same_setup_signal(session, setup, int(cfg.get("same_setup_max", 1)))
        if twin is not None and _same_setup_swap_on():
            # 02.12: dolmamis en zayif kopyadan skorca geride degilse devam; RR esitligi kayit aninda (RR orada belli).
            weak = await _same_setup_weakest_unfilled(session, setup)
            if weak is not None and float(setup.bias_score or 0) >= float(weak.bias_score or 0):
                setup._same_setup_swap = weak.id
                twin = None
        if twin is not None:
            _radar("same_setup", direction=setup.direction,
                       score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                       smt=setup.smt_pair, pd=setup.pd_array)
            sk = ("same_setup",) + _sticky_key(setup.timeframe, setup.symbol, setup.direction, setup.purge_time)
            if sk not in _STICKY_LOGGED:   # her LTF kapanisinda yeniden degerlendiriliyor; satir anahtar basina bir kez
                _STICKY_LOGGED.add(sk)
                log.info("SKIPPED (SAME SETUP): %s %s C1=%s ayni setup %s #%s'de zaten sinyal (%s).",
                         setup.symbol, setup.direction, setup.crt_bar_time, twin.symbol, twin.id, twin.status)
            await _gated("same_setup")
            return None

    if (
        (setup.market_type or "").lower() == CLUSTER_MARKET
        and existing_pending is None
        and setup.symbol not in CLUSTER_EXEMPT_SYMBOLS
        and int(setup.bias_score or 0) < int(cfg.get("cluster_exempt_score", CLUSTER_EXEMPT_MIN_SCORE))
    ):
        cluster_window = float(cfg.get("cluster_window_hours", CLUSTER_WINDOW_HOURS))
        open_n, recent_n = await _count_direction_cluster(
            session, setup.direction, timeframe=strategy, window_hours=cluster_window,
        )
        open_max = int(cfg.get("cluster_open", MAX_SAME_DIRECTION_OPEN))
        recent_max = int(cfg.get("cluster_recent", MAX_SAME_DIRECTION_RECENT))
        if open_n >= open_max or recent_n >= recent_max:
            _radar("cluster_limit", direction=setup.direction,
                       score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                       smt=setup.smt_pair, pd=setup.pd_array)
            log.info(
                "SKIPPED (CLUSTER): %s %s open=%d/%d recent=%d/%d (%dh)",
                setup.symbol, setup.direction,
                open_n, open_max,
                recent_n, recent_max,
                cluster_window,
            )
            await _gated("cluster_limit")
            return None

    if df_ltf is None or df_ltf.empty:
        _radar("no_data", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                   smt=setup.smt_pair, pd=setup.pd_array)
        return None

    # Yakin asil likidite (28.10, LIQ_SWEEP_*): alinmadiysa giris yok, setup izlenir; alindiysa uc + SL yeni uca.
    liq = _liq_sweep_state(setup, df_ltf, strategy)
    if liq is not None and LIQ_CRT_BREAK_CANCEL:
        broke_at = _crt_broken_after_c2(setup, df_htf, df_ltf, cfg["c2_hours"], ltf_key)
        if broke_at is not None:
            if existing_pending is not None:
                await _delete_pending(session, existing_pending, "liq_broken")
            _radar("liq_broken", direction=setup.direction,
                       score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                       smt=setup.smt_pair, pd=setup.pd_array)
            lk = ("liq_broken",) + _sticky_key(strategy, setup.symbol, setup.direction, setup.purge_time)
            if lk not in _STICKY_LOGGED:   # her LTF kapanisinda yeniden degerlendiriliyor; satir anahtar basina bir kez
                _STICKY_LOGGED.add(lk)
                log.info("SKIPPED (CRT BROKEN): %s %s likidite kapisinda C2 ucu %s otesinde HTF kapanis (%s) -- setup bitti.",
                         setup.symbol, setup.direction, setup.purge_extreme, broke_at)
            await _gated("liq_broken")
            return None
    if liq is not None and not liq["swept"]:
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "liq_unswept")
        _radar("liq_unswept", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                   smt=setup.smt_pair, pd=setup.pd_array)
        lk = ("liq_unswept",) + _sticky_key(strategy, setup.symbol, setup.direction, setup.purge_time)
        if lk not in _STICKY_LOGGED:   # her LTF kapanisinda yeniden degerlendiriliyor; satir anahtar basina bir kez
            _STICKY_LOGGED.add(lk)
            log.info("SKIPPED (LIQ UNSWEPT): %s %s C2 ucu %s, yakin likidite %s alinmadi -- supurulmesi bekleniyor.",
                     setup.symbol, setup.direction, setup.purge_extreme, liq["level"])
        await _gated("liq_unswept")
        return None
    extend_extreme = liq is not None
    if extend_extreme and liq["ext"] is not None:
        lk = ("liq_swept",) + _sticky_key(strategy, setup.symbol, setup.direction, setup.purge_time)
        if lk not in _STICKY_LOGGED:
            _STICKY_LOGGED.add(lk)
            log.info("LIQ SWEPT: %s %s likidite %s alindi, yeni uc %s (C2 ucu %s) -- giris yeni uctan.",
                     setup.symbol, setup.direction, liq["level"], liq["ext"], setup.purge_extreme)
        setup = dataclasses.replace(setup, purge_extreme=liq["ext"])

    cisd = await _cpu(check_cisd_confirmation, df_ltf, setup, c2_hours=cfg["c2_hours"],
                      extend_extreme=extend_extreme, **_cisd_opts(cfg))
    if cisd is None:
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "no_levels")
        _radar("no_cisd", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                   smt=setup.smt_pair, pd=setup.pd_array)
        log.info("SKIPPED (NO LEVELS): %s %s entry/MSS seviyeleri henuz yok.", setup.symbol, setup.direction)
        await _gated("no_cisd")
        return None

    if extend_extreme and cisd.cisd_time != preview.get("cisd_time"):
        # Likidite supurmesi CISD'yi yeni uca tasidi: CISD kalemi gercek onay mumundan (29.10, 4H).
        _apply_cisd_item(setup, _cisd_features(cisd, df_ltf, setup.direction).get("cisd_disp"), strategy,
                         int(cfg.get("max_score", MAX_QUALITY_SCORE)))
        if int(setup.bias_score or 0) < min_score and _score_locked(existing_pending, setup):
            _log_score_lock(existing_pending, setup, strategy, setup.bias_score, min_score)
        elif int(setup.bias_score or 0) < min_score:
            if existing_pending is not None:
                await _delete_pending(session, existing_pending, "low_quality")
            _radar("low_quality", direction=setup.direction,
                       score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                       smt=setup.smt_pair, pd=setup.pd_array)
            log.info("SKIPPED (LOW QUALITY): %s %s score=%s (likidite sonrasi CISD)",
                     setup.symbol, setup.direction, setup.bias_score)
            await _gated("low_quality")
            return None

    min_rr = _min_rr_for_market(setup.market_type)
    cisd, planned_rr = await _cpu(
        _maybe_ifvg_entry, cisd, setup, df_ltf, cfg["c2_hours"],
        allow_ifvg=_ifvg_allowed(setup, cfg), cfg=cfg,
    )
    planned_rr = _calc_planned_rr(cisd.entry_price, cisd.stop_loss, cisd.take_profit)
    # Dinlenen emir (26.09): bekleyen sinyalin girisine kayittan sonra kapanan bir mum
    # dokunduysa limit emri o mumda doldu. Tespit ayni mumla seviyeyi yeniden hesaplayinca
    # emir kayiyordu: bolgeyi boydan boya gecen mum bolgeyi mitigate sayip siliyor, giris
    # CISD'ye dusuyor ve manage dolumu YENI seviyeden yapiyordu (FIL 4H #105: BPR 0.9889
    # -> CISD 0.9828; 09-26.09 loglarinda 8 vaka). Ters yonde, dokunulan mumda beliren
    # bolge girisi derinlestirip dolumu kaciriyordu. Emir yerinde kalir; SL/TP ve
    # asagidaki kapilar her zamanki gibi.
    # 03.12: emir geride kalan FVG'ye gecmisse (1D kacan setup) bu iki blok calismaz -- kapilar motorun kendi girisiyle,
    # FVG emri asagida `_runaway_fvg_entry` ile korunur.
    fvg_pending = (
        existing_pending is not None and _runaway_on(strategy)
        and existing_pending.status == WAITING_STATUS and existing_pending.entry_model == "fvg"
        and existing_pending.direction == setup.direction
    )
    if (
        existing_pending is not None and not fvg_pending
        and existing_pending.status == WAITING_STATUS
        and existing_pending.direction == setup.direction
        and existing_pending.entry_price is not None
        and float(existing_pending.entry_price) != float(cisd.entry_price)
        and _resting_fill_ts(existing_pending, df_ltf, cfg) is not None
    ):
        log.info(
            "RESTING ENTRY: %s %s emir %s (%s) yerinde; tespit %s (%s) onerdi.",
            setup.symbol, setup.direction,
            existing_pending.entry_price, existing_pending.entry_model or "cisd",
            cisd.entry_price, getattr(cisd, "entry_model", "cisd"),
        )
        cisd = _keep_resting_entry(cisd, existing_pending)
        planned_rr = _calc_planned_rr(cisd.entry_price, cisd.stop_loss, cisd.take_profit)
    # Duyurulmus emir derinlesmez (01.11, kullanici karari): WAITING mesaji gitmis sinyalin girisi SL'ye dogru
    # tasinmaz -- SL ve TP ayniyken yeni tespit daha derin giris onerirse emir yerinde kalir. NEAR 4H #189: giris
    # 00:00 TSI'de IFVG 4.488 -> BPR 4.529'a sessizce kaydi, fiyat 4.492'de dondu. Fiyata yaklasan tasima serbest;
    # SL/TP degistiyse (or. LIQ SWEPT yeni uc) setup'in yapisi degismistir, yeni giris gecerli.
    if (
        existing_pending is not None and not fvg_pending
        and existing_pending.status == WAITING_STATUS
        and existing_pending.direction == setup.direction
        and existing_pending.stop_loss is not None
        and existing_pending.take_profit is not None
        and float(existing_pending.stop_loss) == float(cisd.stop_loss)
        and float(existing_pending.take_profit) == float(cisd.take_profit)
        and _entry_deeper(setup.direction, cisd.entry_price, existing_pending.entry_price)
    ):
        log.info(
            "KEEP ENTRY: %s %s emir %s (%s) yerinde; tespit daha derin %s (%s) onerdi.",
            setup.symbol, setup.direction,
            existing_pending.entry_price, existing_pending.entry_model or "cisd",
            cisd.entry_price, getattr(cisd, "entry_model", "cisd"),
        )
        cisd = _keep_resting_entry(cisd, existing_pending)
        # Eski emre kayittan once dokunan mum dolum sayilmasin (kayittan sonraki dolumu RESTING ENTRY yakalar).
        cisd.zone_ready_time = _as_utc(existing_pending.created_at)
        planned_rr = _calc_planned_rr(cisd.entry_price, cisd.stop_loss, cisd.take_profit)
    if planned_rr is None or planned_rr < min_rr:
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "low_rr")
        _radar("low_rr", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
        log.info("SKIPPED (LOW RR): %s %s RR=%s (< %.2f)", setup.symbol, setup.direction, planned_rr, min_rr)
        await _gated("low_rr")
        return None

    if not _score7_strict_ok(setup, cisd, cfg) and not _score_locked(existing_pending, setup):
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "score7_gate")
        _radar("low_quality", reason="score7", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
        log.info(
            "SKIPPED (SCORE7): %s %s score=7 requires closed C2 + CISD + PD (c2=%s model=%s pd=%s)",
            setup.symbol, setup.direction, setup.c2_closed,
            getattr(cisd, "entry_model", "cisd"), setup.pd_array,
        )
        await _gated("score7_gate")
        return None

    # Teyit kapisi (02.11, 4H kripto): key level temasi ya da guclu CISD yoksa sinyal yok.
    if not _confirm_ok(setup, cfg):
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "no_confirm")
        _radar("no_confirm", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
        ck = ("no_confirm",) + _sticky_key(strategy, setup.symbol, setup.direction, setup.purge_time)
        if ck not in _STICKY_LOGGED:   # her LTF kapanisinda yeniden degerlendiriliyor; satir anahtar basina bir kez
            _STICKY_LOGGED.add(ck)
            log.info("SKIPPED (NO CONFIRM): %s %s score=%s key level temasi da guclu CISD de yok.",
                     setup.symbol, setup.direction, setup.bias_score)
        await _gated("no_confirm")
        return None

    # Kacan setup FVG emri (03.12) dar stop kapisindan ONCE hesaplanir (12.12, kullanici -- OILWTI 1D 07.12: emir FVG 84.0'a
    # tasinmisti, stop daha genisti; kapi motorun kendi CISD girisiyle olcup sinyali sildi). Kapi sinyalin GERCEK emrini
    # olcer: motorun girisi dar ama FVG emri dar degilse setup gecer (asagida giris FVG olur).
    # As-of (dokunus ani) skor, onbellekli (17.12): gecmis an icin degismez, her tespitte yeniden hesaplanmasin.
    _corr_box: list = []

    async def _asof_q(ts):
        ck = (strategy, setup.symbol, setup.direction, _as_utc(setup.purge_time), _as_utc(ts))
        if ck not in _ASOF_SCORE_CACHE:
            if len(_ASOF_SCORE_CACHE) > 20000:
                _ASOF_SCORE_CACHE.clear()
            if not _corr_box:
                _corr_box.append(await _corr_ltf_for(bingx_symbol, store, client, ltf_key))
            _ASOF_SCORE_CACHE[ck] = await _cpu(
                _quality_score_asof,
                df_htf, df_ltf, df_1d, setup.symbol, market, strategy,
                ts, filter_bias, _corr_box[0],
                cfg["smt_window_hours"], int(cfg.get("max_score", MAX_QUALITY_SCORE)),
                (setup.direction, setup.purge_time),
            )
        return _ASOF_SCORE_CACHE[ck]

    runaway = None
    orderless_until = None
    if _runaway_on(strategy) and cisd.confirmed:
        # 17.12 (US500 1D 16.12): emirsiz dokunus kacan-setup kuralini kapatmasin. Yeni kayitta skoru esik altindaki
        # dokunuslar (LOW_SCORE_TOUCH_SKIP), kayitli bekleyen sinyalde kayittan once kapanmis mumlar emirsizdi.
        orderless_until = None
        if LOW_SCORE_TOUCH_SKIP:
            if existing_pending is None:
                # girise degen her kapanmis mum (retest yonu aranmaz -- FVG kurali da aramaz); skor esigi gecene kadar emirsiz
                work = _slice_ltf_after(df_ltf, cisd.cisd_time, closed_only=True)
                if work is not None and not work.empty:
                    ent = float(cisd.entry_price)
                    hit = (work["low"] <= ent) if setup.direction == "LONG" else (work["high"] >= ent)
                    for ts in list(work.index[hit.to_numpy()])[:_LOW_SCORE_TOUCH_MAX]:
                        t = _as_utc(ts.to_pydatetime())
                        q = await _asof_q(t)
                        if q is not None and q >= min_score:
                            break
                        orderless_until = t
                if orderless_until is not None:
                    cisd.orderless_touch_at = orderless_until      # signals.orderless_touch_at (izleme)
            elif existing_pending.created_at is not None:
                orderless_until = _as_utc(existing_pending.created_at) - pd.Timedelta(cfg["ltf"]).to_pytimedelta()
        keep = None
        # 13.12: FVG emrinin SL'i kendi bacagi (C2 ucu degil) -- emir, SL'i C2 ucunu gecmiyorsa ve TP ayniysa korunur
        # (eskiden SL esitligi aranirdi). Eski (C2 stoplu) FVG emri de bu kosulu saglar, kendi SL'iyle korunur.
        _sg = 1.0 if setup.direction == "LONG" else -1.0
        if (fvg_pending and existing_pending.stop_loss is not None
                and _sg * float(existing_pending.stop_loss) >= _sg * float(cisd.stop_loss)
                and float(existing_pending.take_profit) == float(cisd.take_profit)
                # RR tabaninin altinda kalan emir korunmaz (03.12: taban 1 -> 2'den once konmus) -- motorun girisine doner
                and (_calc_planned_rr(existing_pending.entry_price, existing_pending.stop_loss, cisd.take_profit) or 0) >= RUNAWAY_MIN_RR):
            keep = float(existing_pending.entry_price)
        keep_sl = float(existing_pending.stop_loss) if keep is not None else None
        resting = keep is not None and _resting_fill_ts(existing_pending, df_ltf, cfg) is not None
        if resting:      # FVG emri son mumda doldu -- tasinmaz
            runaway = {"entry": keep, "sl": keep_sl, "moved": False, "bar": None}
        else:
            runaway = await _cpu(
                _runaway_fvg_entry, df_ltf, setup.direction, cisd.entry_price, cisd.stop_loss, cisd.take_profit,
                cisd.cisd_time, fx_session.ltf_c2_start(setup.purge_time, cfg["c2_hours"]), keep, keep_sl,
                orderless_until,
            )

    ts_info = _tight_stop_info(cisd.entry_price, cisd.stop_loss, df_ltf, cfg, setup.market_type)
    if ts_info["tight"] and runaway is not None:
        alt = _tight_stop_info(runaway["entry"], runaway["sl"], df_ltf, cfg, setup.market_type)
        if not alt["tight"]:
            tk = ("tight_fvg",) + _sticky_key(strategy, setup.symbol, setup.direction, setup.purge_time)
            if tk not in _STICKY_LOGGED:
                _STICKY_LOGGED.add(tk)
                log.info("TIGHT STOP (FVG emri gecer): %s %s motor girisi %s dar, FVG emri %s degil.",
                         setup.symbol, setup.direction, cisd.entry_price, runaway["entry"])
            ts_info = alt
    min_pct, stop_pct = ts_info["min_pct"], ts_info["stop_pct"]
    stop_dist, avg_range, range_mult = ts_info["stop_dist"], ts_info["avg_range"], ts_info["range_mult"]
    tight_range = ts_info["tight_range"]
    if ts_info["tight"]:
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "tight_stop")
        _radar("tight_stop", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
        if tight_range:
            log.info(
                "SKIPPED (TIGHT STOP): %s %s dist=%.8f < %.2fx LTF range %.8f",
                setup.symbol, setup.direction, stop_dist, range_mult, avg_range,
            )
        else:
            log.info(
                "SKIPPED (TIGHT STOP): %s %s stop=%.3f%% < min %.2f%%",
                setup.symbol, setup.direction, stop_pct or 0.0, min_pct,
            )
        await _gated("tight_stop")
        return None

    # Hafta boslugu: CISD hafta kapanisindan once olustu, arada FX haftasi kapanip
    # yeniden acildi. Cuma kapanisi dolmamis setuplari zaten siliyor (Pazar acilis
    # gap'i SL'nin otesinden acabilir, motor bunu olcemez); ayni setup Pazartesi
    # dirilirse o koruma bosa cikar. Ustelik hafta sonu hareketi olu seans olarak
    # elendigi icin past_tp/past_sl kapilari bu araligi goremez - yani setup'i
    # "hala gecerli" sanmak veriyle degil verinin yoklugu ile desteklenir.
    week_gap_at = _week_gap_since_cisd(bingx_symbol, cisd.cisd_time, df_ltf) if cisd.confirmed else None
    if week_gap_at is not None:
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "week_gap")
        _radar("week_gap", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
        log.info(
            "SKIPPED (WEEK GAP): %s %s CISD %s hafta kapanisindan (%s) once, setup dirilmez.",
            setup.symbol, setup.direction, cisd.cisd_time, week_gap_at,
        )
        await _gated("week_gap")
        return None

    tp_after = cisd.cisd_time if cisd.confirmed else setup.purge_time
    if _price_hit_tp_after(df_ltf, setup.direction, cisd.take_profit, tp_after):
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "past_tp")
        _radar("missed", reason="past_tp", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
        log.info(
            "SKIPPED (PAST TP): %s %s entry oncesi TP %s gecildi.",
            setup.symbol, setup.direction, cisd.take_profit,
        )
        await _gated("past_tp")
        return None

    near_fill_from = (
        _as_utc(setup.purge_time) + timedelta(hours=float(cfg["c2_hours"]))
        if cfg.get("require_c2_closed") and setup.purge_time is not None else None
    )
    # 17.12 (KAS 1D LONG 15.12): emirsiz dokunus (skor esik altindaydi / sinyal kayitli degildi) %80 kurali icin de dolum
    # degildir -- yoksa sonrasindaki %92 kosu "dolumdan sonraki kazanc" sayiliyor, sinyal TP'nin dibinde WAITING doguyordu.
    if orderless_until is not None:
        _of = _as_utc(orderless_until) + pd.Timedelta(cfg["ltf"]).to_pytimedelta()
        near_fill_from = _of if near_fill_from is None else max(_as_utc(near_fill_from), _of)
    base_entry, base_rr, base_model, base_sl = None, None, None, None
    if runaway is not None:
        base_entry, base_rr, base_model = cisd.entry_price, planned_rr, getattr(cisd, "entry_model", None) or "cisd"
        base_sl = cisd.stop_loss
        cisd.entry_price, cisd.entry_model = runaway["entry"], "fvg"
        cisd.stop_loss = runaway["sl"]                  # 13.12: bacak stopu (RUNAWAY_LEG_STOP)
        planned_rr = _calc_planned_rr(cisd.entry_price, cisd.stop_loss, cisd.take_profit)
        if runaway["moved"]:
            cisd.zone_ready_time = runaway["bar"]       # emir bu mum kapaninca kondu; dolum sonraki mumdan
        else:                                           # dolum aramasi `index > t`: emrin kondugu andaki mum da sayilir
            moved = _as_utc(existing_pending.entry_moved_at) or _as_utc(existing_pending.created_at)
            cisd.zone_ready_time = moved - pd.Timedelta(cfg["ltf"]).to_pytimedelta()
    elif _near_tp_before_fill(df_ltf, setup.direction, cisd.entry_price, cisd.take_profit, tp_after,
                              fill_from=near_fill_from):
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "near_tp")
        _radar("missed", reason="near_tp", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
        nk = ("near_tp",) + _sticky_key(strategy, setup.symbol, setup.direction, setup.purge_time)
        if nk not in _STICKY_LOGGED:   # her LTF kapanisinda yeniden degerlendiriliyor; satir anahtar basina bir kez
            _STICKY_LOGGED.add(nk)
            log.info("SKIPPED (NEAR TP): %s %s entry %s dolmadan TP yolunun %%%.0f'i goruldu (TP %s).",
                     setup.symbol, setup.direction, cisd.entry_price, PREFILL_TP_CANCEL_FRAC * 100, cisd.take_profit)
        await _gated("near_tp")
        return None

    # 17.12 (US500 1D): kacan-setup FVG emrinde SL FVG'nin bacagi -- emir FVG'ye kondugu andan (`zone_ready_time`) once
    # bacagin altina inen mum (FVG'den once olan emirsiz dokunus) o emrin stopu degildir; CISD'den bakmak emri yanlis siliyordu.
    sl_from = cisd.cisd_time
    if runaway is not None and getattr(cisd, "zone_ready_time", None) is not None:
        sl_from = max(_as_utc(cisd.cisd_time), _as_utc(cisd.zone_ready_time))
    if cisd.confirmed and _price_hit_sl_after(
        df_ltf, setup.direction, cisd.stop_loss, sl_from,
    ):
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "past_sl")
        _radar("past_sl", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
        log.info(
            "SKIPPED (PAST SL): %s %s CISD sonrasi SL %s gecildi, waiting yok.",
            setup.symbol, setup.direction, cisd.stop_loss,
        )
        await _gated("past_sl")
        return None

    # Kronoloji: limit emri entry'de bekliyordu. CISD sonrasi ilk gecerli retest
    # (fill) CRT %60 ihlalinden ONCE olduysa emir dolmus sayilir; ihlal setup'i
    # oldurmez. Ters sirada (once ihlal, sonra donus) setup gercekten gecersizdir.
    fill_ts = None
    if cisd.confirmed:
        # Bolge girisinde arama bolgenin olustugu mumdan sonra baslar (02.10, `_zone_ready_time`).
        fill_from = cisd.cisd_time
        zr = getattr(cisd, "zone_ready_time", None)
        if zr is not None and fill_from is not None and _as_utc(zr) > _as_utc(fill_from):
            fill_from = zr
        # 09.12 (ETC 4H #348): kayitli bekleyen sinyalin emrine KAYITTAN (ve giris tasimasindan) once kapanmis mum
        # dokunamaz -- manage'in `_bar_closed_before` kurali. Eskiden RESTING ENTRY eski girisi korurken bolgenin
        # olusma zamanini tasimiyordu; arama CISD'den basladi, emir 13:00'te kondu, dolum 11:45 mumuna yazildi.
        if existing_pending is not None and existing_pending.status in (WAITING_STATUS, PENDING_STATUS):
            bar = pd.Timedelta(cfg["ltf"]).to_pytimedelta()
            for t in (existing_pending.created_at, getattr(existing_pending, "entry_moved_at", None)):
                g = _as_utc(t)
                if g is not None and (fill_from is None or g - bar > _as_utc(fill_from)):
                    fill_from = g - bar
        fill_ts = _first_post_cisd_fill_ts(
            df_ltf, setup.direction, cisd.entry_price,
            cisd.stop_loss, cisd.take_profit, fill_from,
        )
    # 17.12 (LOW_SCORE_TOUCH_SKIP): yeni kayitta skoru esik altindaki dokunus emir yokken oldu -- atla, sonrakine bak.
    q_at_fill = None
    if cisd.confirmed and fill_ts is not None:
        if LOW_SCORE_TOUCH_SKIP and existing_pending is None:
            first_low = None
            for _ in range(_LOW_SCORE_TOUCH_MAX):
                q_at_fill = await _asof_q(fill_ts)
                if q_at_fill is not None and q_at_fill >= min_score:
                    break
                first_low = first_low or (fill_ts, q_at_fill)
                nxt = _first_post_cisd_fill_ts(
                    df_ltf, setup.direction, cisd.entry_price,
                    cisd.stop_loss, cisd.take_profit, fill_ts,
                )
                if nxt is None:
                    fill_ts, q_at_fill = None, None
                    break
                fill_ts = nxt
            if first_low is not None:
                if getattr(cisd, "orderless_touch_at", None) is None:
                    cisd.orderless_touch_at = first_low[0]          # signals.orderless_touch_at (izleme)
                lk = _sticky_key(strategy, setup.symbol, setup.direction, setup.purge_time)
                if lk not in _LOW_TOUCH_LOGGED:
                    _LOW_TOUCH_LOGGED.add(lk)
                    log.info(
                        "LOW SCORE TOUCH SKIPPED: %s %s retest %s skor=%s (< %s) -- o an emir yoktu, sonraki dokunus %s.",
                        setup.symbol, setup.direction, first_low[0], first_low[1], min_score,
                        fill_ts if fill_ts is not None else "bekleniyor",
                    )
    breach_ts = _first_past_crt_mid_ts(
        df_ltf, setup.direction, cisd.entry_price,
        cisd.invalidation_level, cisd.cisd_time, after_time=setup.purge_time,
    ) if REQUIRE_CRT_MID_INVALIDATION else None
    # Gecmis fill'i yalnizca taze ise (pencere ici) ve C2 kosulu saglanmisken
    # dirilt; boylece saatler once dolmus bayat bir emir sinyale donusmez.
    backfill_ts = fill_ts if (
        fill_ts is not None
        and (breach_ts is None or fill_ts <= breach_ts)
        and _fill_within_backfill_window(df_ltf, fill_ts, cfg)
    ) else None
    if backfill_ts is not None and cfg.get("require_c2_closed"):
        if not setup.c2_closed:
            backfill_ts = None
        else:
            c2_open = _as_utc(setup.purge_time)
            if c2_open is not None and backfill_ts < (
                c2_open + timedelta(hours=float(cfg["c2_hours"]))
            ):
                backfill_ts = None  # fill C2 kapanmadan once olmus, gecersiz

    if breach_ts is not None and backfill_ts is None:
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "crt_50")
        _radar("invalidated", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
        log.info(
            "SKIPPED (CRT 60%%): %s %s price past invalidation %s before entry"
            " (breach=%s fill=%s).",
            setup.symbol, setup.direction, cisd.invalidation_level, breach_ts, fill_ts,
        )
        await _gated("invalidated")
        return None

    if cisd.confirmed:
        # Skor kilidi (30.11): kayitli WAITING sinyalin dolumu skordan iptal edilmez.
        if fill_ts is not None and not _score_locked(existing_pending, setup):
            q_at_fill = await _asof_q(fill_ts)   # yukarida tanimli (fill_ts varsa), onbellekli
            if q_at_fill is None or q_at_fill < min_score:
                if existing_pending is not None:
                    await _delete_pending(session, existing_pending, "missed_quality")
                _radar(
                    "missed_quality",
                    direction=setup.direction,
                    score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias,
                    rr=planned_rr,
                    entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                    smt=setup.smt_pair, pd=setup.pd_array,
                )
                log.info(
                    "SKIPPED (MISSED QUALITY): %s %s retest %s skor=%s (< %s), fill yok.",
                    setup.symbol, setup.direction, fill_ts, q_at_fill, min_score,
                )
                # 02.12: potansiyel zinciri bu kapiyi da gorsun (KAS 1D 01.12) -- eskiden hic cagrilmiyordu.
                await _gated("missed_quality")
                return None

    # Bayat retest: fiyat entry'yi backfill penceresinden ONCE zaten test etmis ve
    # limit emri o an canliymis -> emir o zaman dolmustu; islem ya coktan
    # sonuclandi ya da gercek zamanda hic alinamazdi. Setup ACILMAZ.
    # Eskiden bu durumda duz `waiting` aciliyor, reconcile de onu dunun
    # mumlariyla doldurup kapatiyordu - kayit olustugunda islem bitmis, Telegram
    # aktif+sonuc ayni saniyede ("hayalet islem"). CRT %60 kurali bu vakalarin
    # cogunu tesadufen eliyordu; kural kapatilinca acik ortaya cikti.
    if cisd.confirmed and fill_ts is not None and backfill_ts is None:
        order_live_at_fill = True
        if cfg.get("require_c2_closed"):
            c2_open = _as_utc(setup.purge_time)
            order_live_at_fill = bool(setup.c2_closed) and (
                c2_open is None
                or _as_utc(fill_ts) >= c2_open + timedelta(hours=float(cfg["c2_hours"]))
            )
        if order_live_at_fill and not _fill_within_backfill_window(df_ltf, fill_ts, cfg):
            if existing_pending is not None:
                await _delete_pending(session, existing_pending, "stale")
            _radar("stale", direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
            log.info(
                "SKIPPED (STALE FILL): %s %s entry %s zaten %s tarihinde test edilmis (pencere disi).",
                setup.symbol, setup.direction, cisd.entry_price, fill_ts,
            )
            await _gated("stale")
            return None

    # 29.11: strateji bu markette kapali (4H kripto disi) -- butun kapilari gecti, sinyal acilmaz; Journal olcer.
    if not _market_enabled(strategy, market):
        if existing_pending is not None:
            await _delete_pending(session, existing_pending, "market_off")
        _radar("market_off", direction=setup.direction,
               score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
               entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
               smt=setup.smt_pair, pd=setup.pd_array)
        sk = ("market_off",) + _sticky_key(setup.timeframe, setup.symbol, setup.direction, setup.purge_time)
        if sk not in _STICKY_LOGGED:
            _STICKY_LOGGED.add(sk)
            log.info("SKIPPED (MARKET OFF): %s %s %s %s kapali (purge=%s).",
                     setup.symbol, setup.direction, strategy, market, setup.purge_time)
        return None

    can_wait = bool(cisd.confirmed) and (
        not cfg.get("require_c2_closed") or bool(setup.c2_closed)
    )
    if not can_wait:
        backfill_ts = None
    if backfill_ts is not None:
        lim = await _fill_limit_gate(session, setup, strategy, exclude_id=getattr(existing_pending, "id", None))
        if lim is not None:   # 03.12: kota dolmus islemlerle dolu -- dolum yok
            await _delete_pending(session, existing_pending, lim)
            _radar(lim, direction=setup.direction,
                   score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                   entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                   smt=setup.smt_pair, pd=setup.pd_array)
            log.info("FILL BLOCKED (%s): %s %s entry %s", lim.upper(), setup.symbol, setup.direction, cisd.entry_price)
            await _gated(lim)
            return None
    # Bekleyen (waiting) kaydin girisine SON KAPANAN mum dokunduysa bu canli dolumdur;
    # tespit manage'den once calistigi icin backfill dalindan gecer. "Gecmis retest"
    # (BACKFILL FILL) yalniz daha eski mum ya da yeni kayit icin: eskiden hepsi oyle
    # yaziliyor, Engine Report / Dashboard BACKFILL sayisi sisiyordu (26.09: 09-26.09
    # loglarindaki 32 BACKFILL FILL satirinin 6'si gercek gecmis dolum).
    live_fill = (
        backfill_ts is not None
        and existing_pending is not None
        and existing_pending.status == WAITING_STATUS
        and backfill_ts == _last_closed_ltf_ts(df_ltf)
    )
    # WAITING mesaji gitmis (duyurulmus) emir: gecmis dolumu gercek islemdir, "bitmis dogdu" kurali uygulanmaz.
    announced = existing_pending is not None and existing_pending.status == WAITING_STATUS
    # Gecmis retest dogrulandiysa sinyal dogrudan active dogar (entry_filled_time
    # o retest mumudur); aksi halde normal waiting/pending.
    if backfill_ts is not None:
        status = "active"
    else:
        status = WAITING_STATUS if can_wait else PENDING_STATUS
    if existing_pending is not None:
        prev_status = existing_pending.status
        prev_entry = existing_pending.entry_price
        _apply_signal_levels(
            existing_pending, setup, cisd, planned_rr, htf_bias,
            weekly_bias=weekly_bias, status=status,
        )
        signal = existing_pending
        if status != "active" and prev_entry is not None and cisd.entry_price is not None                 and float(prev_entry) != float(cisd.entry_price):
            _ENTRY_MOVED_AT[existing_pending.id] = datetime.now(timezone.utc)
            existing_pending.entry_moved_at = datetime.now(timezone.utc)   # 03.12: restart'ta da bilinsin
        if (
            prev_status == WAITING_STATUS
            and status == PENDING_STATUS
            and cfg.get("require_c2_closed")
            and not setup.c2_closed
        ):
            log.info(
                "DEMOTE WAITING->PENDING (C2 open): %s %s",
                setup.symbol, setup.direction,
            )
        if prev_status != WAITING_STATUS and status == WAITING_STATUS:
            await record_event(
                "new_setup",
                f"MSS onay | {setup.purge_type} purge | Entry {cisd.entry_price} SL {cisd.stop_loss} TP {cisd.take_profit} (RR {planned_rr})",
                symbol=setup.symbol, direction=setup.direction,
                market_type=setup.market_type, level="info", session=session,
            )
            log.info(
                "PROMOTE WAITING: %s %s %s Entry:%s SL:%s TP:%s RR:%.2f model=%s",
                setup.symbol, setup.direction, setup.purge_type,
                cisd.entry_price, cisd.stop_loss, cisd.take_profit, planned_rr,
                getattr(cisd, "entry_model", "cisd"),
            )
        if backfill_ts is not None:
            signal.entry_filled_time = backfill_ts
            await record_event(
                "filled",
                f"Entry {cisd.entry_price} dolduruldu (kapanis retest)" if live_fill
                else f"Entry {cisd.entry_price} gecmis retest ile dolduruldu ({backfill_ts})",
                symbol=setup.symbol, direction=setup.direction,
                market_type=setup.market_type, level="success", session=session,
            )
        await session.commit()
    else:
        swap_id = getattr(setup, "_same_setup_swap", None)
        if swap_id is not None:
            # 02.12 SAME_SETUP_BEST_WINS: kapida skorca gecti; burada RR de belli -- kesin iyiyse zayif kopyanin
            # yerini al, degilse (esit skor + RR geride / kopya bu arada doldu) aynen eski kapi.
            weak = await session.get(Signal, swap_id)
            if (
                weak is not None and weak.status in (PENDING_STATUS, WAITING_STATUS)
                and weak.entry_filled_time is None
                and _same_setup_beats(setup.bias_score, planned_rr, weak)
            ):
                log.info("SAME SETUP SWAP: %s %s skor %s RR %.2f -> #%s %s yerinden edildi (skor %s RR %s).",
                         setup.symbol, setup.direction, setup.bias_score, planned_rr,
                         weak.id, weak.symbol, weak.bias_score, weak.planned_rr)
                await _delete_pending(session, weak, "same_setup_swap")
            else:
                _radar("same_setup", direction=setup.direction,
                       score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                       entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                       smt=setup.smt_pair, pd=setup.pd_array)
                await _gated("same_setup")
                return None
        signal = _build_waiting_signal(
            setup, cisd, planned_rr, htf_bias, weekly_bias=weekly_bias, status=status,
        )
        session.add(signal)
        if status in (WAITING_STATUS, "active"):
            await record_event(
                "new_setup",
                f"{setup.purge_type} purge | Entry {cisd.entry_price} SL {cisd.stop_loss} TP {cisd.take_profit} (RR {planned_rr})",
                symbol=setup.symbol, direction=setup.direction,
                market_type=setup.market_type, level="info", session=session,
            )
        if backfill_ts is not None:
            signal.entry_filled_time = backfill_ts
            await record_event(
                "filled",
                f"Entry {cisd.entry_price} gecmis retest ile dolduruldu ({backfill_ts})",
                symbol=setup.symbol, direction=setup.direction,
                market_type=setup.market_type, level="success", session=session,
            )
        await session.commit()
        log.info(
            "%s: %s %s %s Entry:%s SL:%s TP:%s RR:%.2f model=%s score=%s reclaim=%s",
            "NEW ACTIVE (backfill)" if status == "active"
            else ("NEW WAITING" if status == WAITING_STATUS else "NEW PENDING"),
            setup.symbol, setup.direction, setup.purge_type,
            cisd.entry_price, cisd.stop_loss, cisd.take_profit, planned_rr,
            getattr(cisd, "entry_model", "cisd"), setup.bias_score,
            f"{setup.c2_reclaim:.0f}%" if setup.c2_reclaim is not None else "-",
        )

    _OPEN_SYMBOLS.add((setup.symbol, strategy))
    if status in (WAITING_STATUS, "active"):
        radar_state = "waiting"
    elif cisd.confirmed and cfg.get("require_c2_closed") and not setup.c2_closed:
        radar_state = "c2_open"
    else:
        radar_state = "no_cisd"
    _radar(
        radar_state,
        direction=setup.direction,
        score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
        entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
        smt=setup.smt_pair, pd=setup.pd_array,
        **({"model": "fvg", "journal_base": (base_entry, base_rr, base_model, base_sl)} if runaway is not None else {}),
    )
    if runaway is not None and runaway["moved"]:
        log.info("RUNAWAY FVG: %s %s giris %s (%s) -> FVG %s, SL %s -> %s, RR %.2f (TP yolunun %%%.0f'i dolmadan goruldu).",
                 setup.symbol, setup.direction, base_entry, base_model, cisd.entry_price, base_sl, cisd.stop_loss,
                 planned_rr or 0.0, RUNAWAY_SWITCH_FRAC * 100)
        if existing_pending is not None and signal.status == WAITING_STATUS:
            await _notify_entry_moved(signal)
    elif fvg_pending and runaway is None and signal.status == WAITING_STATUS:
        log.info("RUNAWAY FVG BIRAKILDI: %s %s emir motorun girisine dondu: %s, RR %.2f",
                 setup.symbol, setup.direction, cisd.entry_price, planned_rr or 0.0)
        await _notify_entry_moved(signal)

    if backfill_ts is not None:
        if live_fill:
            log.info(
                "FILLED: %s %s entry %s (closed bar, tespit)",
                setup.symbol, setup.direction, cisd.entry_price,
            )
        else:
            log.info(
                "BACKFILL FILL: %s %s entry %s @ %s (gecmis retest, ihlal=%s)",
                setup.symbol, setup.direction, cisd.entry_price, backfill_ts, breach_ts,
            )
        if DONE_BEFORE_SIGNAL_SKIP and not announced:
            # 09.12: once Telegram'siz yeniden oynat; islem kayittan once bittiyse sinyal yok (SUI 1D #342).
            tok = _TG_MUTED.set(True)
            try:
                await _replay_after_fill(session, setup.symbol, df_ltf, backfill_ts, strategy)
            finally:
                _TG_MUTED.reset(tok)
            try:
                await session.refresh(signal)
            except Exception:            # yeniden oynatmada silindiyse (olagan disi) -- acilacak sinyal yok
                return None
            if signal.result is not None or signal.status != "active":
                log.info(
                    "SKIPPED (DONE BEFORE SIGNAL): %s %s entry %s dolum %s, islem kayittan once bitti (%s %+.2fR).",
                    setup.symbol, setup.direction, cisd.entry_price, backfill_ts,
                    signal.exit_reason or signal.result, float(signal.rr_value or 0.0),
                )
                await _delete_pending(session, signal, "stale")
                _radar("stale", direction=setup.direction,
                       score=setup.bias_score, bias=htf_bias, weekly_bias=weekly_bias, rr=planned_rr,
                       entry=cisd.entry_price, sl=cisd.stop_loss, tp=cisd.take_profit,
                       smt=setup.smt_pair, pd=setup.pd_array)
                await _gated("stale")
                return None
            if tg_configured():
                try:
                    mid = await send_signal_active(signal)
                    if mid:
                        signal.tg_message_id = mid
                        await session.commit()
                except Exception:
                    log.warning("telegram send failed for %s", signal.symbol)
            backfill_ts = None          # yeniden oynatma yapildi; asagidaki eski yol atlanir
    if backfill_ts is not None:
        if tg_configured():
            try:
                mid = await send_signal_active(signal)
                if mid:
                    signal.tg_message_id = mid
                    await session.commit()
            except Exception:
                log.warning("telegram send failed for %s", signal.symbol)
        # Fill ile simdi arasindaki TP/SL/BE/trail'i yakala.
        await _replay_after_fill(session, setup.symbol, df_ltf, backfill_ts, strategy)

    # 1D POTANSIYEL zinciri 29.09'dan beri kapali (POTENTIAL_NOTICES_ENABLED).
    if POTENTIAL_NOTICES_ENABLED and strategy == STRATEGY_1D and status != "active" and cisd.confirmed:
        await _notify_potential_1d(session, signal, cfg)
    # waiting_entry olan sinyal Telegram'a bir kez bildirilir (27.09 4H/1H, 29.09'dan beri tum
    # stratejiler -- kullanici istegi, BCH 4H #128 gibi dolmayan sinyalleri de takip edebilsin).
    # ACTIVE ve IPTAL `tg_potential_id` uzerinden bu mesaja reply olur.
    elif signal.status == WAITING_STATUS:
        await _notify_waiting(session, signal)

    return signal


async def _notify_entry_moved(sig: Signal) -> None:
    """Bekleyen emir geride kalan FVG'ye gecti (03.12) -- WAITING mesajina reply."""
    try:
        if tg_configured() and sig.tg_potential_id:
            await send_signal_entry_moved(sig, reply_to=int(sig.tg_potential_id))
    except Exception:
        log.warning("entry moved notify failed for %s", getattr(sig, "symbol", "?"))


# 09.12 (kullanici): WAITING mesaji gitmez -- dolum artik girise degdigi an (FILL_ON_TOUCH), ACTIVE aninda geliyor,
# bekleyen sinyaller kalabalik yapmasin. Mesaj id'si olmadigi icin dolmadan silinme (CANCELLED) ve ENTRY MOVED da gitmez.
# Setup'in potansiyel zinciri mesaj attiysa (POTENTIAL ACTIVE) ACTIVE / sonuc o mesaja reply olur. True = eski davranis.
WAITING_MESSAGE = False


async def _notify_waiting(session: AsyncSession, sig: Signal) -> None:
    """waiting_entry bildirimi (tum stratejiler) -- sinyal basina bir kez (`tg_potential_id` / `_state`)."""
    try:
        if sig.tg_potential_id or getattr(sig, "tg_potential_state", None) == "waiting":
            return
        # Setup daha once kapida elendigi icin POTANSIYEL bildirildiyse (24.10, 1D/1W) WAITING ona
        # reply olur ve zincir sinyale gecer: sonraki ELENDI / IPTAL bu mesajdan devam eder.
        notice = None
        if sig.timeframe in GATED_NOTICE_STRATEGIES and sig.purge_time is not None:
            try:   # zincir aramasi bozulsa da WAITING mesaji gitsin
                notice = await _get_potential_notice(
                    session, sig.timeframe, sig.symbol, sig.direction, sig.purge_time,
                )
            except Exception:
                log.warning("potential notice lookup failed for %s", sig.symbol)
            if notice is not None and notice.cancelled:
                notice = None
        if not tg_configured() or not WAITING_MESSAGE:
            # /potential-signals durumu Telegram'a bagli olmasin.
            dirty = False
            if notice is not None and notice.state != "signal":
                notice.state = "signal"
                notice.updated_at = datetime.now(timezone.utc)
                dirty = True
            if tg_configured() and notice is not None and notice.tg_message_id:
                sig.tg_potential_id = int(notice.tg_message_id)   # ACTIVE zincirin mesajina reply
                dirty = True
            if dirty:
                await session.commit()
            return
        reply_to = int(notice.tg_message_id) if (notice is not None and notice.tg_message_id) else None
        mid = await send_signal_waiting(sig, reply_to=reply_to)
        if not mid:
            return
        sig.tg_potential_id = mid
        sig.tg_potential_state = "waiting"
        if notice is not None:
            notice.tg_message_id = mid
            notice.state = "signal"
            notice.updated_at = datetime.now(timezone.utc)
        await session.commit()
        log.info("WAITING NOTICE: %s %s %s (mid=%s)", sig.timeframe, sig.symbol, sig.direction, mid)
    except Exception:
        log.exception("waiting notify failed for %s", getattr(sig, "symbol", "?"))


# ──────────────────── Fiyat guncellemesi yonetimi ────────────────────


async def manage_symbol_on_price(
    session: AsyncSession,
    display_symbol: str,
    high: float,
    low: float,
    close: float,
    ts: datetime | None = None,
    *,
    candle_ts: datetime | None = None,
    timeframe: str = STRATEGY_4H,
    avg_ltf_range: float | None = None,
    bar_closed: bool = False,
) -> dict:
    """Bir sembol+timeframe icin bekleyen giris dolumu + aktif TP/SL/breakeven.

    `candle_ts`: degerlendirilen LTF mumunun acilis zamani. Waiting fill/missed
    icin zorunlu; CISD onay mumundan sonraki mumlar haricinde fill yapilmaz.
    `bar_closed`: kapanmis LTF mumu mu. 09.12'den beri (FILL_ON_TOUCH) forming mumda da fill;
    False iken eski kural (yalniz kapanmis mumda).
    `ts`: olay zamani (fill/duration kaydi); yoksa utcnow.
    `timeframe`: '4h'→15m, '1d'→1h, '1h'→5m.
    """
    result = {"activated": [], "closed": [], "breakeven": [], "cancelled": []}
    now = _as_utc(ts) or datetime.now(timezone.utc)
    bar_ts = _as_utc(candle_ts)

    rows = await session.execute(
        select(Signal).where(
            Signal.symbol == display_symbol,
            Signal.timeframe == timeframe,
            Signal.status.in_(list(OPEN_STATUSES)),
        )
    )
    signals = rows.scalars().all()
    if not signals:
        _OPEN_SYMBOLS.discard((display_symbol, timeframe))
        return result

    changed = False
    activated: list[Signal] = []
    finished: list[Signal] = []  # TP/SL/BE kapanan sinyaller (sonuc reply'i icin)
    partial_taken: list[Signal] = []  # kismi kar alinanlar (Telegram bildirimi)
    mgmt_ltf = STRATEGY_CFG.get(timeframe, STRATEGY_CFG[STRATEGY_4H])["ltf"]

    for sig in signals:
        try:
            # reconcile bekleyen sinyali cisd_time'dan itibaren REST mumlariyla
            # yeniden oynatir. Yas kontrolu yokken kayit olusmadan KAPANMIS mumlar
            # sinyali doldurup trail/TP ile kapatiyordu (BTC 1D #26, SUI 4H #8).
            # Gecmis retest'in tek gecerli yolu olusturma anindaki pencereli
            # backfill'dir; burada yalnizca kayittan sonraki mumlar sayilir.
            if sig.status in (PENDING_STATUS, WAITING_STATUS) and (
                _bar_closed_before(bar_ts, sig.created_at, mgmt_ltf)
                or _bar_closed_before(bar_ts, _ENTRY_MOVED_AT.get(sig.id) or sig.entry_moved_at, mgmt_ltf)
            ):
                continue
            if sig.status == PENDING_STATUS:
                if (
                    REQUIRE_CRT_MID_INVALIDATION
                    and bar_closed
                    and sig.entry_price is not None
                    and sig.invalidation_level is not None
                    and check_signal_invalidation(
                        float(close), sig.direction,
                        float(sig.invalidation_level), float(sig.entry_price),
                    )
                ):
                    await record_event(
                        "cancelled",
                        f"MSS oncesi CRT %60 close ({sig.invalidation_level})",
                        symbol=sig.symbol, direction=sig.direction,
                        market_type=sig.market_type, level="warning", session=session,
                    )
                    _set_radar(
                        sig.symbol, sig.market_type, "invalidated",
                        direction=sig.direction, score=sig.bias_score,
                        bias=sig.htf_bias, weekly_bias=sig.weekly_bias,
                        entry=sig.entry_price,
                        sl=sig.stop_loss, tp=sig.take_profit,
                        c1=_near_c1(sig.direction, sig.key_level_low, sig.key_level_high),
                        smt=sig.smt_pair, pd=sig.pd_array,
                        c2_closed=sig.c2_closed,
                        purge_time=sig.purge_time, crt_bar_time=sig.crt_bar_time,
                        strategy=sig.timeframe or timeframe,
                    )
                    _note_deleted(sig, "invalidated")
                    await session.delete(sig)
                    changed = True
                    result["cancelled"].append(sig.symbol)
                    log.info(
                        "PENDING INVALIDATED (CRT 60%% close): %s %s @%s.",
                        sig.symbol, sig.direction, sig.invalidation_level,
                    )
                    continue
                if (
                    sig.take_profit is not None
                    and _hits_tp(sig.direction, high, low, float(sig.take_profit))
                ):
                    await record_event(
                        "cancelled", "MSS oncesi TP'ye ulasildi, firsat kacti",
                        symbol=sig.symbol, direction=sig.direction,
                        market_type=sig.market_type, level="warning", session=session,
                    )
                    _set_radar(
                        sig.symbol, sig.market_type, "missed",
                        direction=sig.direction, score=sig.bias_score,
                        bias=sig.htf_bias, weekly_bias=sig.weekly_bias,
                        entry=sig.entry_price,
                        sl=sig.stop_loss, tp=sig.take_profit,
                        c1=_near_c1(sig.direction, sig.key_level_low, sig.key_level_high),
                        smt=sig.smt_pair, pd=sig.pd_array,
                        c2_closed=sig.c2_closed,
                        purge_time=sig.purge_time, crt_bar_time=sig.crt_bar_time,
                        strategy=sig.timeframe or timeframe,
                    )
                    _note_deleted(sig, "past_tp")
                    await session.delete(sig)
                    changed = True
                    result["cancelled"].append(sig.symbol)
                    log.info("PENDING MISSED (TP): %s %s silindi.", sig.symbol, sig.direction)
                    continue
                continue

            if sig.status == WAITING_STATUS:
                if sig.entry_price is None or sig.take_profit is None:
                    continue
                # Onay mumunda (veya onceki mumlarda) wick ile fill/missed YASAK.
                if not _is_post_cisd_candle(bar_ts, sig.cisd_time):
                    continue
                sl_lvl = (
                    float(sig.initial_stop_loss)
                    if sig.initial_stop_loss is not None
                    else (float(sig.stop_loss) if sig.stop_loss is not None else None)
                )
                mgmt_cfg = STRATEGY_CFG.get(timeframe, STRATEGY_CFG[STRATEGY_4H])
                # Emir bu mumda canli miydi? require_c2_closed'da mum C2 kapanisindan sonra acilmali (asagidaki dolum kurali).
                order_live = True
                if mgmt_cfg.get("require_c2_closed"):
                    c2_open = _as_utc(sig.purge_time)
                    order_live = bool(sig.c2_closed) and not (
                        c2_open is not None and bar_ts is not None
                        and bar_ts < c2_open + timedelta(hours=float(mgmt_cfg["c2_hours"]))
                    )
                sl_hit = sl_lvl is not None and _hits_sl(sig.direction, high, low, sl_lvl)
                # 09.12 FILL_ON_TOUCH: SL giristen otede -- fiyat SL'ye giderken girisi gecti, canli limit emri doldu ve stop
                # oldu (-1R). Asagida dolum yoluna duser, dolum mumunda yalniz SL -> kayip. Emir canli degilse eski silme.
                if sl_hit and not (FILL_ON_TOUCH and order_live):
                    await record_event(
                        "cancelled", "Entry dolmadan SL gecildi",
                        symbol=sig.symbol, direction=sig.direction,
                        market_type=sig.market_type, level="warning", session=session,
                    )
                    _set_radar(
                        sig.symbol, sig.market_type, "past_sl",
                        direction=sig.direction, score=sig.bias_score,
                        bias=sig.htf_bias, weekly_bias=sig.weekly_bias,
                        entry=sig.entry_price,
                        sl=sig.stop_loss, tp=sig.take_profit,
                        c1=_near_c1(sig.direction, sig.key_level_low, sig.key_level_high),
                        smt=sig.smt_pair, pd=sig.pd_array,
                        c2_closed=sig.c2_closed,
                        purge_time=sig.purge_time, crt_bar_time=sig.crt_bar_time,
                        strategy=sig.timeframe or timeframe,
                    )
                    _note_deleted(sig, "past_sl")
                    await session.delete(sig)
                    changed = True
                    result["cancelled"].append(sig.symbol)
                    log.info(
                        "PAST SL: %s %s waiting removed @%s.",
                        sig.symbol, sig.direction, sl_lvl,
                    )
                    continue
                ev = "fill" if sl_hit else _waiting_event(
                    sig.direction, high, low,
                    float(sig.entry_price), float(sig.take_profit),
                    invalidation_level=(
                        float(sig.invalidation_level)
                        if sig.invalidation_level is not None else None
                    ),
                    close=close,
                    bar_closed=bar_closed,
                    near_tp=not _runaway_on(sig.timeframe or timeframe),
                )
                if ev == "invalidated":
                    await record_event(
                        "cancelled",
                        f"Entry dolmadan CRT %60 ({sig.invalidation_level}) gecildi",
                        symbol=sig.symbol, direction=sig.direction,
                        market_type=sig.market_type, level="warning", session=session,
                    )
                    _set_radar(
                        sig.symbol, sig.market_type, "invalidated",
                        direction=sig.direction, score=sig.bias_score,
                        bias=sig.htf_bias, weekly_bias=sig.weekly_bias,
                        entry=sig.entry_price,
                        sl=sig.stop_loss, tp=sig.take_profit,
                        c1=_near_c1(sig.direction, sig.key_level_low, sig.key_level_high),
                        smt=sig.smt_pair, pd=sig.pd_array,
                        c2_closed=sig.c2_closed,
                        purge_time=sig.purge_time, crt_bar_time=sig.crt_bar_time,
                        strategy=sig.timeframe or timeframe,
                    )
                    _note_deleted(sig, "invalidated")
                    await session.delete(sig)
                    changed = True
                    result["cancelled"].append(sig.symbol)
                    log.info(
                        "INVALIDATED (CRT 60%%): %s %s waiting entry removed @%s.",
                        sig.symbol, sig.direction, sig.invalidation_level,
                    )
                    continue
                if ev in ("missed", "near_tp"):
                    gate = "past_tp" if ev == "missed" else "near_tp"
                    await record_event(
                        "cancelled",
                        "Entry (CISD) dolmadan TP'ye ulasildi, firsat kacti" if ev == "missed" else
                        f"Entry dolmadan TP yolunun %{PREFILL_TP_CANCEL_FRAC * 100:.0f}'i goruldu, firsat kacti",
                        symbol=sig.symbol, direction=sig.direction,
                        market_type=sig.market_type, level="warning", session=session,
                    )
                    # Radar'i guncelle: waiting (sinyal acildi) durumunda takili
                    # kalmasin; firsat kacti olarak isaretle.
                    _set_radar(
                        sig.symbol, sig.market_type, "missed",
                        direction=sig.direction, score=sig.bias_score,
                        bias=sig.htf_bias, weekly_bias=sig.weekly_bias,
                        entry=sig.entry_price,
                        sl=sig.stop_loss, tp=sig.take_profit,
                        c1=_near_c1(sig.direction, sig.key_level_low, sig.key_level_high),
                        smt=sig.smt_pair, pd=sig.pd_array,
                        c2_closed=sig.c2_closed,
                        purge_time=sig.purge_time, crt_bar_time=sig.crt_bar_time,
                        strategy=sig.timeframe or timeframe, reason=gate,
                    )
                    _note_deleted(sig, gate)
                    await session.delete(sig)
                    changed = True
                    result["cancelled"].append(sig.symbol)
                    log.info("MISSED (%s): %s %s waiting entry removed.",
                             "TP BEFORE FILL" if ev == "missed" else "NEAR TP BEFORE FILL", sig.symbol, sig.direction)
                    continue
                # Fill eskiden yalnizca kapanmis LTF mumunda; 09.12'den beri girise degdigi an (FILL_ON_TOUCH).
                if ev == "fill" and not bar_closed and not FILL_ON_TOUCH:
                    continue
                if ev == "fill" and mgmt_cfg.get("require_c2_closed"):
                    if not sig.c2_closed:
                        continue
                    # Sinyalin SIMDIKI c2_closed bayragi yetmez: pending -> waiting
                    # terfisinden sonra reconcile, C2 kapanmadan ONCEKI retest
                    # mumunu yeniden oynatip fill yapabiliyordu (BTC 1D #26:
                    # 11:00 retest, C2 00:00'da kapandi). Mum C2 kapanisindan once
                    # aciliyorsa emir o an canli degildi.
                    c2_open = _as_utc(sig.purge_time)
                    if c2_open is not None and bar_ts is not None and bar_ts < (
                        c2_open + timedelta(hours=float(mgmt_cfg["c2_hours"]))
                    ):
                        continue
                if ev == "fill":
                    lim = await _fill_limit_gate(session, sig, sig.timeframe or timeframe, exclude_id=sig.id)
                    if lim is not None:   # 03.12: kota dolmus islemlerle dolu -- bekleyen iptal
                        await record_event(
                            "cancelled", "Entry'ye gelindi ama limit dolu "
                            + {"same_setup": "(ayni setup baska coinlerde islemde)", "corr_open": "(korele parite islemde)"}.get(
                                lim, "(ayni yon kume limiti)"),
                            symbol=sig.symbol, direction=sig.direction,
                            market_type=sig.market_type, level="warning", session=session,
                        )
                        _set_radar(
                            sig.symbol, sig.market_type, lim,
                            direction=sig.direction, score=sig.bias_score,
                            bias=sig.htf_bias, weekly_bias=sig.weekly_bias,
                            entry=sig.entry_price,
                            sl=sig.stop_loss, tp=sig.take_profit,
                            c1=_near_c1(sig.direction, sig.key_level_low, sig.key_level_high),
                            smt=sig.smt_pair, pd=sig.pd_array,
                            c2_closed=sig.c2_closed,
                            purge_time=sig.purge_time, crt_bar_time=sig.crt_bar_time,
                            strategy=sig.timeframe or timeframe,
                        )
                        _note_deleted(sig, lim)
                        await session.delete(sig)
                        changed = True
                        result["cancelled"].append(sig.symbol)
                        log.info("FILL BLOCKED (%s): %s %s waiting entry removed.", lim.upper(), sig.symbol, sig.direction)
                        continue
                    sig.status = "active"
                    # Dolum mumunun ACILIS zamani (her dolum yolunda ayni; on_fill_bar buna bakar). Forming yolunda
                    # `ts` verilmez -- duvar saati yazilsaydi sonraki mum da "dolum mumu" sayilirdi.
                    sig.entry_filled_time = bar_ts or now
                    changed = True
                    activated.append(sig)
                    result["activated"].append(sig)
                    await record_event(
                        "filled",
                        f"Entry {sig.entry_price} dolduruldu (kapanis retest)" if bar_closed
                        else f"Entry {sig.entry_price} dolduruldu (canli dokunus)",
                        symbol=sig.symbol, direction=sig.direction,
                        market_type=sig.market_type, level="success", session=session,
                    )
                    log.info("FILLED: %s %s entry %s (%s)%s", sig.symbol, sig.direction, sig.entry_price,
                             "closed bar" if bar_closed else "live touch",
                             " + SL ayni mumda" if sl_hit else "")
                    # continue YOK: active dalina duser, ama dolum mumunda yalnizca
                    # SL degerlendirilir (on_fill_bar); TP bir sonraki mumda.
                else:
                    continue  # hala waiting, aktif degil

            # active (bu cagride yeni fill olan sinyaller de burada degerlendirilir)
            if None in (sig.take_profit, sig.stop_loss, sig.entry_price):
                continue

            entry = float(sig.entry_price)
            tp = float(sig.take_profit)
            if sig.initial_stop_loss is None:
                sig.initial_stop_loss = float(sig.stop_loss)
                changed = True
            initial_sl = float(sig.initial_stop_loss)
            risk = _risk_from_stops(entry, initial_sl)
            if risk <= 0:
                continue

            # Dolum mumu (entry_filled_time her yolda mumun acilis zamani): mum ici
            # sira bilinmez. SHORT limitte mumun LOW'u, LONG'da HIGH'i emir dolmadan
            # ONCE olmus olabilir. BCH 4H #47 (14.09): 12:45 mumu 221.64'ten acilip
            # 221.62'yi gordu, sonra 224.09'a cikip 223.86'dan doldu; motor 221.62'yi
            # kismi kar sayip islemi +0.91R BE kapatti, fiyat dolumdan sonra o seviyeye
            # hic donmedi. Bu mumda yalnizca orijinal SL; TP / BE / kismi kar / trail /
            # MFE bir sonraki mumdan baslar (Setup Journal'daki ayni-mum kurali).
            fill_at = _as_utc(sig.entry_filled_time)
            on_fill_bar = bar_ts is not None and fill_at is not None and bar_ts <= fill_at

            # MFE guncelle (trail icin)
            if not on_fill_bar:
                sig.mfe_price = _update_mfe(sig.direction, sig.mfe_price, entry, high, low)

            event: str | None = None

            # Cekilmis (BE/trail) stop, DEVREYE GIRDIGI ANDAN ONCEKI mumlara
            # uygulanamaz. reconcile fill aninden itibaren gecmisi tekrar
            # oynatiyor ve stop o sirada zaten entry'ye cekilmis oluyor; fill
            # mumunun kendi low'u ise LONG'da dogal olarak entry'nin ALTINDA
            # (limit emri oradan doldu). ARB 09.09.2026: fill 06:45 mumu
            # low=0.16419 < entry=0.1646 -> "breakeven", oysa fiyat 09:00'da
            # TP'yi (0.17019) vurup +5.6R'ye gitmisti.
            # Eski kayitlarda kolon bos; o zaman fill ani taban alinir.
            armed_at = _as_utc(getattr(sig, "protection_armed_time", None)) or _as_utc(
                sig.entry_filled_time
            )
            protection_applies = (
                bar_ts is None or armed_at is None or bar_ts > armed_at
            )
            # Bu mumda gecerli stop: koruma henuz devrede degilse orijinal SL.
            effective_sl = float(sig.stop_loss) if protection_applies else initial_sl

            def _classify_sl_hit() -> str:
                if protection_applies and (sig.partial_hit or sig.trail_active):
                    rr_exit = _rr_at_exit(sig.direction, entry, float(sig.stop_loss), risk)
                    return "hit_be" if rr_exit <= 0.05 else "hit_trail"
                return "hit_sl"

            # Trail/BE SL, forming mumun ARM ONCESI iğnesiyle kapanmasin
            # (UNI: 16:15 bar low 7.05 iken fiyat 7.40 TP'ye gitti).
            # NZDUSD: MFE'yi yapan 1s mumu ayni anda trail SL'yi iğneledi.
            # 09.12 (kullanici, DOT 1D #353): yalniz TRAIL'de. BE stopu (partial_hit) oluşan mumda da anında
            # kontrol edilir -- `protection_applies` zaten BE'yi acan mumdan SONRA acilan mumu ister, yani oluşan
            # mumun butun fiyati BE'den sonra. Eskiden BE ancak LTF mum kapanisinda kontrol ediliyordu: fiyat
            # girise donup ustune gecse de islem 1D'de bir saate kadar acik kaliyordu (BingX stopu aninda vurur).
            stale_trail_wick = (
                protection_applies
                and bool(sig.trail_active)
                and not bar_closed
            )
            skip_trail_same_bar = (
                protection_applies
                and (bool(sig.partial_hit) or bool(sig.trail_active))
                and _bar_holds_mfe(sig.direction, sig.mfe_price, high, low)
            )

            # Once mevcut SL/TP ile cikis (stop'u degistirmeden once)
            if on_fill_bar:
                # Temkinli: dolum mumunda TP ve SL birlikte gorulse de kayip.
                if _hits_sl(sig.direction, high, low, initial_sl):
                    event = "hit_sl"
            elif _hits_tp(sig.direction, high, low, tp):
                event = "hit_tp"
            elif (
                not stale_trail_wick
                and not skip_trail_same_bar
                and _hits_sl(sig.direction, high, low, effective_sl)
            ):
                event = _classify_sl_hit()
            else:
                # Bu mumda sikisan trail SL, ayni mumun karsi fitiliyle
                # hemen "trail exit" yazmasin; cikis eski SL ile degerlendirilir.
                sl_this_bar = effective_sl

                # BE ve trail esikleri STRATEGY_CFG'den. Her ikisi de TP yolunun
                # bir kesri (be/trail_arm_tp_fraction) VEYA sabit R kati
                # (be/trail_arm_r) ile acilabilir; ikisi de tanimliysa hangisi
                # once gelirse. Sabit R, yuksek RR'li islemde yolun cok
                # basinda tetikler; TP kesri hedefe gore olceklenir.
                prot = STRATEGY_CFG.get(
                    sig.timeframe or timeframe, STRATEGY_CFG[STRATEGY_4H],
                )
                be_r = prot.get("be_arm_r")
                be_frac = prot.get("be_arm_tp_fraction")
                trail_frac = prot.get("trail_arm_tp_fraction", TRAIL_ARM_TP_FRACTION)
                trail_frac = float(trail_frac) if trail_frac is not None else None  # None = trail kapali
                partial_frac = prot.get("partial_close_fraction")
                trail_r = prot.get("trail_arm_r")
                if be_r or be_frac:
                    # 22.11 (kullanici karari, 4H): BE tetigi ile kismi kar AYRILDI. BE = TP yolunun
                    # `be_arm_tp_fraction`'i ya da +`be_arm_r`R, hangisi once; kismi kar yalniz TP yolunun
                    # `be_arm_tp_fraction`'inde (be_frac yoksa BE seviyesinde -- eski davranis). Gerekce: 4H'te
                    # 54 SL'nin 13'u once >= +1R gordu, TP %50'sine varmadan dondu (IZLEME "4H FX girisi").
                    frac_lvl = (
                        _tp_path_level(sig.direction, entry, tp, float(be_frac)) if be_frac else None
                    )
                    frac_hit = frac_lvl is not None and _hits_level(
                        sig.direction, high, low, frac_lvl, favorable=True,
                    )
                    be_lvl = None
                    be_why = ""
                    if not sig.partial_hit:
                        if frac_hit:
                            be_lvl, be_why = frac_lvl, f"TP yolunun %{int(float(be_frac) * 100)}'i"
                        elif be_r:
                            lvl = _r_price_level(sig.direction, entry, risk, float(be_r))
                            if _hits_level(sig.direction, high, low, lvl, favorable=True):
                                be_lvl, be_why = lvl, f"+{be_r}R"
                        if be_lvl is not None:
                            sig.partial_hit = True
                            sig.stop_loss = entry
                            # Bu andan ONCEKI mumlar cekilmis stopa tabi degil.
                            sig.protection_armed_time = bar_ts or now
                            changed = True
                    # 22.11: `reached_50pct` = TP yolunun `be_frac`'i (kismi kar seviyesi) bu mumda ya da once goruldu --
                    # kismi kar kapaliyken "alinsaydi" olcumu (scripts/partial_vs_be.py). TP mumunda set edilmez: motor da
                    # o mumda kismi kar almazdi. be_frac yoksa eski anlam (BE acildi).
                    if (frac_hit or (not be_frac and be_lvl is not None)) and not sig.reached_50pct:
                        sig.reached_50pct = True
                        changed = True
                    part_lvl = frac_lvl if be_frac else be_lvl
                    part_hit = frac_hit if be_frac else be_lvl is not None
                    partial_txt = ""
                    if partial_frac and sig.partial_size is None and sig.partial_hit and part_hit:
                        # Kismi kar: pozisyonun `partial_frac` kadari (limit TP gibi) kapatilir;
                        # kalan kisim SL=entry ile devam.
                        sig.partial_size = float(partial_frac)
                        sig.partial_price = round(float(part_lvl), 8)
                        sig.partial_rr = round(
                            _rr_at_exit(sig.direction, entry, float(part_lvl), risk), 4,
                        )
                        sig.partial_time = bar_ts or now
                        partial_taken.append(sig)
                        partial_txt = (
                            f" + %{int(sig.partial_size * 100)} kar alindi"
                            f" (+{sig.partial_size * sig.partial_rr:.2f}R)"
                        )
                        changed = True
                    if be_lvl is not None:
                        await record_event(
                            "be_arm",
                            f"BE acildi @{be_why} ({be_lvl}) SL->entry{partial_txt}",
                            symbol=sig.symbol, direction=sig.direction,
                            market_type=sig.market_type, level="info", session=session,
                        )
                        log.info(
                            "BE ARM: %s %s @%s level=%s",
                            sig.symbol, sig.direction, be_why, be_lvl,
                        )
                    elif partial_txt:
                        await record_event(
                            "be_arm",
                            f"Kismi kar @TP yolunun %{int(float(be_frac) * 100)}'i ({part_lvl}){partial_txt}",
                            symbol=sig.symbol, direction=sig.direction,
                            market_type=sig.market_type, level="info", session=session,
                        )
                    if partial_txt:
                        log.info(
                            "PARTIAL: %s %s %.0f%% @%s (+%.2fR)",
                            sig.symbol, sig.direction, sig.partial_size * 100,
                            sig.partial_price, sig.partial_rr,
                        )
                if not sig.trail_active and (trail_frac is not None or trail_r):
                    arm_lvl = (
                        _trail_arm_level(sig.direction, entry, tp, trail_frac)
                        if trail_frac is not None else None
                    )
                    hit_frac = arm_lvl is not None and _hits_level(
                        sig.direction, high, low, arm_lvl, favorable=True,
                    )
                    hit_r = False
                    if trail_r:
                        r_lvl = _r_price_level(sig.direction, entry, risk, float(trail_r))
                        hit_r = _hits_level(
                            sig.direction, high, low, r_lvl, favorable=True,
                        )
                    if hit_frac or hit_r:
                        if not sig.partial_hit:
                            sig.partial_hit = True
                            sig.reached_50pct = True
                            sig.stop_loss = entry
                        sig.trail_active = True
                        if sig.protection_armed_time is None:
                            sig.protection_armed_time = bar_ts or now
                        changed = True
                        await record_event(
                            "trail_arm",
                            f"Trail acildi @{arm_lvl} (TP yolunun %{int((trail_frac or 0) * 100)}s"
                            + (f" veya +{trail_r}R" if trail_r else "")
                            + f") | min {TRAIL_OFFSET_R}R / {TRAIL_RANGE_MULT}x LTF range",
                            symbol=sig.symbol, direction=sig.direction,
                            market_type=sig.market_type, level="info", session=session,
                        )
                        log.info(
                            "TRAIL ARM: %s %s level=%s offset=%.2fR",
                            sig.symbol, sig.direction, arm_lvl, TRAIL_OFFSET_R,
                        )

                # Trail: MFE arkasindan SL sikistir (entry'den geriye gitmez)
                if sig.trail_active and sig.mfe_price is not None:
                    new_sl = _trail_stop(
                        sig.direction, float(sig.mfe_price), entry, risk,
                        avg_ltf_range=avg_ltf_range,
                    )
                    cur_sl = float(sig.stop_loss)
                    tighter = (
                        new_sl > cur_sl if sig.direction == "LONG" else new_sl < cur_sl
                    )
                    if tighter:
                        sig.stop_loss = round(new_sl, 8)
                        changed = True
                        log.info(
                            "TRAIL: %s %s SL->%s (mfe=%s)",
                            sig.symbol, sig.direction, sig.stop_loss, sig.mfe_price,
                        )

                # Ayni mumda TP veya (trail oncesi) mevcut SL.
                # Yeni trail SL bir sonraki LTF mumunda gecerli olur.
                # Bu cagrida arm olduysa MFE mumu karsi iğne ile kesilmesin.
                if (sig.partial_hit or sig.trail_active) and _bar_holds_mfe(
                    sig.direction, sig.mfe_price, high, low,
                ):
                    skip_trail_same_bar = True
                if _hits_tp(sig.direction, high, low, tp):
                    event = "hit_tp"
                elif (
                    not stale_trail_wick
                    and not skip_trail_same_bar
                    and _hits_sl(sig.direction, high, low, sl_this_bar)
                ):
                    event = _classify_sl_hit()

            if event:
                if event == "hit_tp":
                    sig.status = "expired"
                    sig.result = "win"
                    sig.rr_value = round(
                        _blend_partial_rr(sig, _planned_rr(entry, initial_sl, tp), bar_ts), 2,
                    )
                    sig.exit_reason = "tp"
                    result["closed"].append({"symbol": sig.symbol, "result": "win"})
                    await record_event(
                        "closed_win", f"TP {sig.take_profit} vuruldu (+{sig.rr_value}R)",
                        symbol=sig.symbol, direction=sig.direction,
                        market_type=sig.market_type, level="success", session=session,
                    )
                elif event == "hit_trail":
                    sig.status = "expired"
                    sig.result = "win"
                    sig.rr_value = round(_blend_partial_rr(
                        sig, _rr_at_exit(sig.direction, entry, float(sig.stop_loss), risk), bar_ts,
                    ), 2)
                    sig.exit_reason = "trail"
                    result["closed"].append({"symbol": sig.symbol, "result": "win"})
                    await record_event(
                        "closed_win",
                        f"Trail SL {sig.stop_loss} (+{sig.rr_value}R, partial={bool(sig.partial_hit)})",
                        symbol=sig.symbol, direction=sig.direction,
                        market_type=sig.market_type, level="success", session=session,
                    )
                elif event == "hit_be":
                    be_rr = round(_blend_partial_rr(sig, 0.0, bar_ts), 2)
                    sig.rr_value = be_rr
                    sig.exit_reason = "be"
                    if be_rr > 0:
                        # Kismi kar alinmis: kalan yari giriste kapandi ama islem
                        # toplamda karda. `result` R'nin isaretine gore yazilir
                        # (istatistikler), "BE oldu" bilgisi exit_reason'da durur.
                        sig.status = "expired"
                        sig.result = "win"
                        result["closed"].append({"symbol": sig.symbol, "result": "win"})
                        await record_event(
                            "closed_win",
                            f"Kalan kisim BE (entry {sig.entry_price}), kismi kar ile +{be_rr}R",
                            symbol=sig.symbol, direction=sig.direction,
                            market_type=sig.market_type, level="success", session=session,
                        )
                    else:
                        sig.status = "breakeven"
                        sig.result = "breakeven"
                        result["breakeven"].append(sig.symbol)
                        await record_event(
                            "breakeven", f"Breakeven / trail floor (entry {sig.entry_price})",
                            symbol=sig.symbol, direction=sig.direction,
                            market_type=sig.market_type, level="info", session=session,
                        )
                else:  # hit_sl
                    sig.status = "expired"
                    sig.result = "loss"
                    sig.rr_value = -1.0
                    sig.exit_reason = "sl"
                    result["closed"].append({"symbol": sig.symbol, "result": "loss"})
                    await record_event(
                        "closed_loss", f"SL {sig.stop_loss} vuruldu (-1R)",
                        symbol=sig.symbol, direction=sig.direction,
                        market_type=sig.market_type, level="error", session=session,
                    )

                ref_time = sig.entry_filled_time or sig.cisd_time
                if ref_time:
                    if ref_time.tzinfo is None:
                        ref_time = ref_time.replace(tzinfo=timezone.utc)
                    sig.duration_hours = round((now - ref_time).total_seconds() / 3600, 1)
                sig.closed_at = now
                changed = True
                finished.append(sig)
                # Cikisin HANGI mumda ve hangi seviyede oldugu + o ana kadarki
                # MFE. Bunlar olmadan "neden BE yazdi?" sorusu logdan
                # cevaplanamiyor, mum verisi cekmek gerekiyordu (ARB 09.09).
                mfe_r = (
                    _rr_at_exit(sig.direction, entry, float(sig.mfe_price), risk)
                    if sig.mfe_price is not None else None
                )
                log.info(
                    "CLOSED (%s): %s %s RR %.2f | bar=%s H=%s L=%s | sl=%s tp=%s "
                    "mfe=%s(%s) armed=%s",
                    event.upper(), sig.symbol, sig.direction, sig.rr_value or 0.0,
                    bar_ts, high, low, sig.stop_loss, sig.take_profit,
                    sig.mfe_price,
                    f"{mfe_r:+.2f}R" if mfe_r is not None else "-",
                    sig.protection_armed_time,
                )

        except Exception as e:
            log.warning("manage failed for %s: %s", display_symbol, e)

    if changed:
        await session.commit()
        if tg_configured() and not _TG_MUTED.get():
            tg_changed = False
            # Aktif olan sinyaller: mesaji gonder, message_id'yi sakla (reply icin).
            for sig in activated:
                try:
                    mid = await send_signal_active(sig)
                    if mid:
                        sig.tg_message_id = mid
                        tg_changed = True
                except Exception:
                    log.warning("telegram send failed for %s", sig.symbol)
            # Kismi kar: aktif sinyal mesajina reply (kapanis mesajindan once).
            for sig in partial_taken:
                try:
                    await send_signal_partial(sig)
                except Exception:
                    log.warning("telegram partial send failed for %s", sig.symbol)
            # Kapanan sinyaller: sonucu aktif sinyal mesajina reply olarak gonder.
            for sig in finished:
                try:
                    await send_signal_result(sig)
                except Exception:
                    log.warning("telegram result send failed for %s", sig.symbol)
            if tg_changed:
                await session.commit()

    await _sync_open_symbol(session, display_symbol, timeframe=timeframe)
    return result


# ──────────────────── Hafta kapanisi (kripto-disi) ────────────────────


def _last_close_from_store(store: object | None, bingx_symbol: str, timeframe: str) -> float | None:
    """Haftanin son canli kapanis fiyati. Olu seans barlari store'a yazilmiyor."""
    if store is None:
        return None
    cfg = STRATEGY_CFG.get(timeframe, STRATEGY_CFG[STRATEGY_4H])
    for tf in (cfg["ltf"], "1h", cfg["htf"]):
        try:
            df = store.get_df(bingx_symbol, tf)
        except Exception:
            continue
        if df is not None and not df.empty:
            return float(df.iloc[-1]["close"])
    return None


async def close_session_positions(
    session: AsyncSession,
    store: object | None = None,
) -> dict:
    """Cuma 17:00 NY: kripto-disi acik islemleri duzlestir.

    Gercek FX piyasasi hafta sonu kapali; pozisyonu tasimak Pazar acilisindaki
    gap riskini almak demektir (gap SL'nin otesinden acarsa gerceklesen kayip
    -1R'den buyuk olur ve motor bunu olcemez). Bu yuzden:

    - **Acik islemler** haftanin son fiyatiyla kapatilir; `exit_reason`
      `week_close`, `result` R'nin isaretine gore yazilir.
    - **Dolmamis setuplar** iptal edilir - aksi halde Pazartesi gap'i entry'nin
      cok otesinde "dolmus" sayilabilirdi. CRT Pazartesi hala gecerliyse setup
      zaten yeniden dogar.

    Kripto etkilenmez (7/24 islem gorur).
    """
    result: dict = {"closed": [], "cancelled": []}
    rows = await session.execute(
        select(Signal).where(Signal.status.in_(list(OPEN_STATUSES)))
    )
    signals = rows.scalars().all()
    if not signals:
        return result

    now = datetime.now(timezone.utc)
    finished: list[Signal] = []
    changed = False

    for sig in signals:
        try:
            bingx_symbol, _ = from_display_symbol(sig.symbol)
        except Exception:
            continue
        if not is_session_symbol(bingx_symbol):
            continue

        tf = sig.timeframe or STRATEGY_4H

        if sig.status != "active":
            _set_radar(
                sig.symbol, sig.market_type, "week_close",
                direction=sig.direction, score=sig.bias_score,
                bias=sig.htf_bias, weekly_bias=sig.weekly_bias,
                entry=sig.entry_price, sl=sig.stop_loss, tp=sig.take_profit,
                c1=_near_c1(sig.direction, sig.key_level_low, sig.key_level_high),
                smt=sig.smt_pair, pd=sig.pd_array, c2_closed=sig.c2_closed,
                purge_time=sig.purge_time, crt_bar_time=sig.crt_bar_time,
                strategy=tf,
            )
            await record_event(
                "cancelled", "Hafta kapanisi: dolmamis setup iptal edildi",
                symbol=sig.symbol, direction=sig.direction,
                market_type=sig.market_type, level="info", session=session,
            )
            _note_deleted(sig, "week_close")
            await session.delete(sig)
            changed = True
            result["cancelled"].append(sig.symbol)
            log.info("WEEK CLOSE (CANCEL): %s %s %s waiting entry removed.",
                     sig.symbol, sig.direction, tf)
            continue

        exit_price = _last_close_from_store(store, bingx_symbol, tf)
        if exit_price is None:
            log.warning("WEEK CLOSE: %s icin cikis fiyati yok, pozisyon acik birakildi.",
                        sig.symbol)
            continue

        entry = float(sig.entry_price or 0.0)
        initial_sl = float(
            sig.initial_stop_loss if sig.initial_stop_loss is not None else (sig.stop_loss or 0.0)
        )
        risk = _risk_from_stops(entry, initial_sl)
        if not risk:
            log.warning("WEEK CLOSE: %s risk hesaplanamadi, atlandi.", sig.symbol)
            continue

        rr = round(_blend_partial_rr(sig, _rr_at_exit(sig.direction, entry, exit_price, risk)), 2)
        # `result` R'nin isaretine gore yazilir ki dashboard/analytics bozulmasin;
        # "nasil cikildi" bilgisi exit_reason'da durur.
        if rr > 0:
            sig.status, sig.result = "expired", "win"
        elif rr < 0:
            sig.status, sig.result = "expired", "loss"
        else:
            sig.status, sig.result = "breakeven", "breakeven"
        sig.rr_value = rr
        sig.exit_reason = "week_close"

        ref_time = _as_utc(sig.entry_filled_time or sig.cisd_time)
        if ref_time:
            sig.duration_hours = round((now - ref_time).total_seconds() / 3600, 1)
        sig.closed_at = now

        finished.append(sig)
        changed = True
        result["closed"].append({"symbol": sig.symbol, "result": sig.result})
        await record_event(
            "closed_win" if rr > 0 else ("closed_loss" if rr < 0 else "breakeven"),
            f"Hafta kapanisi: {exit_price} ile duzlestirildi ({rr:+}R)",
            symbol=sig.symbol, direction=sig.direction,
            market_type=sig.market_type,
            level="success" if rr > 0 else ("error" if rr < 0 else "info"),
            session=session,
        )
        log.info("WEEK CLOSE: %s %s %s exit=%s entry=%s R=%+0.2f",
                 sig.symbol, sig.direction, tf, exit_price, entry, rr)

    await _flush_journal_and_potential(session)
    if changed:
        await session.commit()
        if tg_configured():
            for sig in finished:
                try:
                    await send_signal_result(sig)
                except Exception:
                    log.warning("telegram result send failed for %s", sig.symbol)
        await refresh_open_symbols(session)
        log.info("WEEK CLOSE tamamlandi: %d kapatildi, %d iptal edildi.",
                 len(result["closed"]), len(result["cancelled"]))
    return result


# ──────────────────── Acik sinyal REST mutabakati ────────────────────


async def reconcile_open_signals(
    session: AsyncSession,
    store: object | None = None,
) -> dict:
    """Acik (waiting/active) sinyalleri REST/store ile TP/SL/BE mutabik hale getir.

    WS kopuklugunda (ozellikle metal/fx/endeks) fiyat guncellemesi kacinca
    sinyal active'de takili kalabiliyor. Bakim dongusu bu guvenlik agini calistirir.
    """
    await refresh_open_symbols(session)
    result = {"activated": [], "closed": [], "breakeven": [], "cancelled": []}
    if not _OPEN_SYMBOLS:
        return result

    import httpx

    from app.config import BINGX_REST_BASE

    rows = await session.execute(
        select(Signal).where(Signal.status.in_(list(OPEN_STATUSES)))
    )
    signals = rows.scalars().all()
    by_symbol: dict[str, list[Signal]] = {}
    for sig in signals:
        by_symbol.setdefault(sig.symbol, []).append(sig)

    client = httpx.AsyncClient(base_url=BINGX_REST_BASE, timeout=15.0)
    try:
        for display_symbol, sigs in by_symbol.items():
            try:
                by_tf: dict[str, list[Signal]] = {}
                for s in sigs:
                    by_tf.setdefault(s.timeframe or STRATEGY_4H, []).append(s)
                for tf, tf_sigs in by_tf.items():
                    ltf = STRATEGY_CFG.get(tf, STRATEGY_CFG[STRATEGY_4H])["ltf"]
                    bingx_symbol, _ = from_display_symbol(display_symbol)
                    df = None
                    if store is not None:
                        try:
                            df = store.get_df(bingx_symbol, ltf)
                        except Exception:
                            df = None
                    if ltf == "4h" and is_session_symbol(bingx_symbol):
                        # 1W seans: ham BingX 4H UTC'ye hizali, motorun 4H'i NY anchor'ina --
                        # REST 1H'ten ayni kovalar sentezlenir (olu seans da elenir).
                        rest_df = fx_session.resample_from_1h(
                            await fetch_ohlcv(bingx_symbol, "1h", limit=200, client=client),
                            "4h", bingx_symbol,
                        )
                    else:
                        rest_df = await fetch_ohlcv(bingx_symbol, ltf, limit=50, client=client)
                    if rest_df is not None and not rest_df.empty:
                        # REST ham seriyi dondurur: seans sembollerinde olu
                        # seans barlari geri sizmasin (hafta sonu wick'i acik
                        # islemi yanlis kapatir).
                        if is_session_symbol(bingx_symbol):
                            rest_df = fx_session.drop_dead_session(rest_df, bingx_symbol)
                        if not rest_df.empty:
                            df = rest_df
                    if df is None or df.empty:
                        continue

                    starts: list[datetime] = []
                    for s in tf_sigs:
                        t = s.entry_filled_time or s.cisd_time or s.created_at
                        t = _as_utc(t)
                        if t is not None:
                            starts.append(t)
                    subset = df
                    if starts:
                        min_start = min(starts)
                        subset = df[df.index > min_start] if any(
                            s.status == WAITING_STATUS and s.entry_filled_time is None for s in tf_sigs
                        ) else df[df.index >= min_start]
                    if subset.empty:
                        subset = df.tail(1)

                    for idx, row in subset.iterrows():
                        bar_ts = idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else idx
                        if getattr(bar_ts, "tzinfo", None) is None:
                            bar_ts = bar_ts.replace(tzinfo=timezone.utc)
                        is_last = idx == subset.index[-1]
                        m = await manage_symbol_on_price(
                            session,
                            display_symbol,
                            float(row["high"]),
                            float(row["low"]),
                            float(row["close"]),
                            ts=bar_ts,
                            candle_ts=bar_ts,
                            timeframe=tf,
                            avg_ltf_range=_avg_ltf_range(df),
                            bar_closed=not is_last,
                        )
                        result["activated"].extend(m["activated"])
                        result["closed"].extend(m["closed"])
                        result["breakeven"].extend(m["breakeven"])
                        result["cancelled"].extend(m.get("cancelled", []))
                        if not has_open_symbol(display_symbol, timeframe=tf):
                            break
            except Exception as e:
                log.warning("reconcile failed for %s: %s", display_symbol, e)
    finally:
        await client.aclose()

    if result["closed"] or result["breakeven"] or result["cancelled"] or result["activated"]:
        log.info(
            "Reconcile: %d activated, %d closed, %d breakeven, %d cancelled",
            len(result["activated"]), len(result["closed"]),
            len(result["breakeven"]), len(result["cancelled"]),
        )
    return result


# ──────────────────── Dolum oncesi kosu (29.09, TODO 5q) ────────────────────

PREFILL_LOOKBACK = timedelta(days=3)   # dolumdan sonra en fazla bu kadar sure olculmeye calisilir


def _prefill_run(direction: str, entry: float, tp: float, df_closed, start, fill) -> tuple[float, int] | None:
    """[start, fill) araligindaki KAPALI LTF mumlarinda TP yolunda en uzak nokta (0 = entry, 1 = TP).

    Dolum mumu haric (mum ici sira bilinmez -- Journal `prefill.f_max` ile ayni kural). Dolum mumu henuz
    seride yoksa None (sonraki kapanista tekrar denenir). Ikinci deger: pencerenin basi seride mi (1/0).
    """
    if df_closed is None or df_closed.empty or start is None or fill is None:
        return None
    idx = df_closed.index if df_closed.index.tz is not None else df_closed.index.tz_localize("UTC")
    if idx[-1] < fill:
        return None
    path = abs(tp - entry)
    if path <= 0:
        return None
    mask = (idx >= start) & (idx < fill)
    long = direction == "LONG"
    if not mask.any():
        run = 0.0
    elif long:
        run = (float(df_closed["high"].to_numpy()[mask].max()) - entry) / path
    else:
        run = (entry - float(df_closed["low"].to_numpy()[mask].min())) / path
    return round(max(0.0, run), 4), int(idx[0] <= start)


async def _measure_prefill_runs(session, display_symbol: str, strategy: str, df_ltf) -> None:
    """Dolmus ve kosusu henuz olculmemis sinyaller (acik ya da kapanmis) icin `prefill_run` yaz. Yalniz olcum."""
    try:
        cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - PREFILL_LOOKBACK
        sigs = (await session.execute(select(Signal).where(
            Signal.symbol == display_symbol, Signal.timeframe == strategy,
            Signal.entry_filled_time.is_not(None), Signal.entry_filled_time >= cutoff,
            Signal.prefill_run.is_(None),
            func.coalesce(Signal.entry_model, "cisd") != "fvg",   # 03.12: kacan setup girisi tanim geregi >= %50 kosmus
        ))).scalars().all()
        if not sigs or df_ltf is None or len(df_ltf) < 2:
            return
        closed = df_ltf.sort_index().iloc[:-1]
        changed = False
        for sig in sigs:
            if None in (sig.entry_price, sig.take_profit):
                continue
            res = _prefill_run(
                sig.direction, float(sig.entry_price), float(sig.take_profit), closed,
                _as_utc(sig.cisd_time) or _as_utc(sig.created_at), _as_utc(sig.entry_filled_time),
            )
            if res is None:
                continue
            sig.prefill_run, sig.prefill_cov = res
            changed = True
        if changed:
            await session.commit()
    except Exception:
        log.exception("prefill run measure failed for %s %s", display_symbol, strategy)


# ──────────────────── WS olay isleyicileri ────────────────────


def _journal_bingx(display_symbol: str) -> str:
    return from_display_symbol(display_symbol)[0]


async def on_candle_closed(bingx_symbol: str, timeframe: str, store: object) -> None:
    """BingX WS: bir mum kapandiginda cagrilir.

    4H-15M: 4h/15m kapanisi → 4H CRT + 15M CISD.
    1D-1H: 1d/1h kapanisi → 1D CRT + 1H CISD.
    1W-4H: 4h/1d kapanisi → 1W CRT + 4H CISD (BTC/ETH + FX/metal/endeks/petrol). 4h burada
           hem 4H stratejisinin HTF'si hem 1W'nin LTF'sidir.
    1H-5M: 28.09'dan beri kapali (get_h1_symbols_flat bos).
    Tum veriler store'dan okunur; REST'e gidilmez.
    """
    strategies: list[str] = []
    if timeframe in ("4h", "15m"):
        strategies.append(STRATEGY_4H)
    if timeframe in ("1d", "1h"):
        strategies.append(STRATEGY_1D)
    if timeframe in ("4h", "1d") and is_w1_symbol(bingx_symbol):
        strategies.append(STRATEGY_1W)
    if timeframe in ("1h", "5m") and bingx_symbol in get_h1_symbols_flat():
        strategies.append(STRATEGY_1H)
    # 29.11 (kullanici): S/D stratejisi komple kapatildi -- olcum de yok.
    # if timeframe == "5m" and not strategies:
        # # S/D 1H olcumu 5m ile (03.11, SD_5M_ENABLED): yalniz Journal izleme (limit + CHOCH kollari); tespit 1h kapanisinda.
        # try:
            # df5 = store.get_df(bingx_symbol, "5m")
            # if df5 is not None and len(df5) >= 2:
                # jb = df5.iloc[-2]
                # for sd_strategy in ("sd1h", "sd15m"):
                    # journal.track_bar(sd_strategy, to_display_symbol(bingx_symbol), jb.name, float(jb["high"]),
                                      # float(jb["low"]), float(jb["close"]))
                # async with async_session() as session:
                    # await _flush_journal_and_potential(session)
        # except Exception:
            # log.exception("sd1h 5m track failed for %s", bingx_symbol)
        # return
    if not strategies:
        return
    try:
        frames = await _load_frames(bingx_symbol, store)
        display_symbol = to_display_symbol(bingx_symbol)
        ltf_strategy = {
            "15m": STRATEGY_4H,
            "1h": STRATEGY_1D,
            "4h": STRATEGY_1W,
            "5m": STRATEGY_1H,
        }.get(timeframe)
        if ltf_strategy not in strategies:
            ltf_strategy = None  # ör. 4h kapanisi 1W evreni disindaki altcoinde
        async with async_session() as session:
            await journal.ensure_loaded(session, store, _journal_bingx)
            for strategy in strategies:
                if strategy not in ENABLED_STRATEGIES:
                    # 22.11: 1W kapali -- tespit yok (yeni setup / sinyal / potansiyel zincir dogmaz); listede kalir ki
                    # 4h LTF'si acik 1W Journal satirlarini ve zincirlerini sonuclandirmaya devam etsin (asagi, ltf_strategy).
                    continue
                await detect_and_create_waiting(
                    session, bingx_symbol, frames, store=store, strategy=strategy,
                )
            # 29.11 (kullanici): S/D stratejisi komple kapatildi -- olcum de yok.
            # # Supply / Demand (03.11, olcum modu): 4H kapanisinda bolge tespiti, 15m kapanisinda Journal izleme.
            # if timeframe == "4h":
                # from app import sd_scanner
                # sd_scanner.evaluate_symbol(bingx_symbol, frames)
            # if timeframe == "1h":   # 1H bolge (altcoinsiz: 1h akisi yalniz 1D evreninde)
                # from app import sd_scanner
                # sd_scanner.evaluate_symbol(bingx_symbol, frames, strategy="sd1h")
            # if timeframe == "15m" and is_w1_symbol(bingx_symbol):   # 15m bolge (03.11): 1D evreni, 5m izleme
                # from app import sd_scanner
                # sd_scanner.evaluate_symbol(bingx_symbol, frames, strategy="sd15m")
            if ltf_strategy and has_open_symbol(display_symbol, timeframe=ltf_strategy):
                df_ltf = store.get_df(bingx_symbol, timeframe)
                if df_ltf is not None and len(df_ltf) >= 2:
                    closed = df_ltf.iloc[-2]
                    bar_ts = closed.name.to_pydatetime()
                    if getattr(bar_ts, "tzinfo", None) is None:
                        bar_ts = bar_ts.replace(tzinfo=timezone.utc)
                    await manage_symbol_on_price(
                        session, display_symbol,
                        float(closed["high"]), float(closed["low"]), float(closed["close"]),
                        ts=bar_ts, candle_ts=bar_ts,
                        timeframe=ltf_strategy,
                        avg_ltf_range=_avg_ltf_range(df_ltf),
                        bar_closed=True,
                    )
            # Dolum oncesi kosu (29.09): dolmus sinyallerin CISD onayi -> dolum arasi TP yonlu kosusu.
            if ltf_strategy:
                await _measure_prefill_runs(session, display_symbol, ltf_strategy, store.get_df(bingx_symbol, timeframe))
            # Setup Journal sonuc izleme: kapanan LTF mumu (sinyal olsun olmasin).
            if ltf_strategy:
                df_bar = store.get_df(bingx_symbol, timeframe)
                if df_bar is not None and len(df_bar) >= 2:
                    jb = df_bar.iloc[-2]
                    journal.track_bar(ltf_strategy, display_symbol, jb.name, float(jb["high"]), float(jb["low"]),
                                      float(jb["close"]))
                    # 11.11: 1D / 1W potansiyel zincirinin fiyat takibi (mesajdaki seviyelerle)
                    await _track_potential_bar(session, ltf_strategy, display_symbol, df_bar)
                    # 29.11: S/D kapatildi -- 15m Journal izlemesi yok.
                    # if timeframe == "15m":
                        # # sd1h: sembolun 5m serisi varsa 15m ile IKINCI kez izlenmez (5m kapanisi yukarida).
                        # df5 = store.get_df(bingx_symbol, "5m")
                        # sd_list = ["sd"] if df5 is not None and len(df5) else ["sd", "sd1h", "sd15m"]
                        # for sd_strategy in sd_list:
                            # journal.track_bar(sd_strategy, display_symbol, jb.name, float(jb["high"]), float(jb["low"]),
                                              # float(jb["close"]))
            await _flush_journal_and_potential(session)
    except Exception:
        log.exception("on_candle_closed failed for %s %s", bingx_symbol, timeframe)


async def on_price_update(
    bingx_symbol: str,
    candle: dict,
    store: object,
    ltf: str = "15m",
) -> None:
    """BingX WS: forming mum guncellemesi -- bekleyen emrin dolumu (09.12, FILL_ON_TOUCH) + aktif TP/SL/BE."""
    display_symbol = to_display_symbol(bingx_symbol)
    if ltf == "5m":
        strategies = [STRATEGY_1H]
    elif ltf == "1h":
        # 1W'nin LTF'si 4h ama forming 4h mesaji yok (seansta 1H'ten sentez): aktif 1W islemin
        # TP/SL/BE'si 1h forming mumlariyla izlenir -- fiyat ayni, yalniz daha sik.
        strategies = [STRATEGY_1D, STRATEGY_1W]
    else:
        strategies = [STRATEGY_4H]
    strategies = [
        s_ for s_ in strategies
        if s_ in STRATEGY_CFG and has_open_symbol(display_symbol, timeframe=s_)
    ]
    for strategy in strategies:
        await _manage_forming(bingx_symbol, display_symbol, candle, store, ltf, strategy)


async def _manage_forming(
    bingx_symbol: str,
    display_symbol: str,
    candle: dict,
    store: object,
    ltf: str,
    strategy: str,
) -> None:
    try:
        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])
        candle_ts = None
        if candle.get("ts_ms") is not None:
            candle_ts = datetime.fromtimestamp(int(candle["ts_ms"]) / 1000, tz=timezone.utc)
        avg_range = None
        if store is not None:
            try:
                avg_range = _avg_ltf_range(store.get_df(bingx_symbol, STRATEGY_CFG[strategy]["ltf"]))
            except Exception:
                avg_range = None
        async with async_session() as session:
            await manage_symbol_on_price(
                session, display_symbol, high, low, close,
                candle_ts=candle_ts,
                timeframe=strategy,
                avg_ltf_range=avg_range,
                bar_closed=False,
            )
            await _flush_journal_and_potential(session)
    except Exception:
        log.exception("on_price_update failed for %s", bingx_symbol)


# ──────────────────── Manuel tarama / REST mutabakati ────────────────────


async def run_scan(
    session: AsyncSession,
    timeframe: str = "all",
    market_types: list[str] | None = None,
    source: str = "manual",
    store: object | None = None,
) -> dict:
    """Tum aktif semboller icin REST (veya store) ile tek seferlik tarama/mutabakat.

    WS gercek zamanli calisirken bu, manuel tetikleme ve guvenlik agi gorevindedir.
    """
    if timeframe in (None, "", "all", "both"):
        strategies = list(ENABLED_STRATEGIES)
    elif timeframe in ENABLED_STRATEGIES:
        strategies = [timeframe]
    elif timeframe in STRATEGY_CFG:
        strategies = []   # 22.11: kapali strateji (1W) -- manuel tarama da yapmaz
    else:
        strategies = [STRATEGY_4H]

    started_at = datetime.now(timezone.utc)
    result = {"new_setups": [], "activated": [], "closed": [], "breakeven": []}

    import httpx

    from app.config import BINGX_REST_BASE

    client = httpx.AsyncClient(base_url=BINGX_REST_BASE, timeout=15.0) if store is None else None
    try:
        await refresh_open_symbols(session)
        await journal.ensure_loaded(session, store, _journal_bingx)

        for strategy in strategies:
            cfg = STRATEGY_CFG[strategy]
            if strategy == STRATEGY_4H:
                markets = get_active_markets()
            elif strategy == STRATEGY_1D:
                markets = get_d1h_markets()
            elif strategy == STRATEGY_1W:
                markets = get_w1_markets()
            else:
                markets = get_h1_markets()
            scan_markets = list(markets.keys()) if market_types is None else [
                m for m in market_types if m in markets
            ]
            for market in scan_markets:
                for bingx_symbol in markets.get(market, []):
                    try:
                        frames = await _load_frames(bingx_symbol, store, client=client)

                        created = await detect_and_create_waiting(
                            session, bingx_symbol, frames, store=store, client=client,
                            strategy=strategy,
                        )
                        if created is not None:
                            result["new_setups"].append(created)
                        # 29.11 (kullanici): S/D stratejisi komple kapatildi -- run_scan olcumu de yok.
                        # if strategy == STRATEGY_4H:
                            # # Supply / Demand olcumu (03.11): 4H evreniyle ayni semboller, sinyal yok.
                            # from app import sd_scanner
                            # sd_scanner.evaluate_symbol(bingx_symbol, frames)
                        # elif strategy == STRATEGY_1D:
                            # from app import sd_scanner
                            # sd_scanner.evaluate_symbol(bingx_symbol, frames, strategy="sd1h")
                            # if is_w1_symbol(bingx_symbol):
                                # # 22.11 (kullanici): 15m S/D altcoinsiz -- 11.11'de 1D'ye altcoin eklenince bu yol onlari da
                                # # tariyordu (canli 15m yolu is_w1_symbol ile zaten eliyordu). Altcoin 15m: 141 islem +3.2R.
                                # sd_scanner.evaluate_symbol(bingx_symbol, frames, strategy="sd15m")

                        df_ltf = frames.get(cfg["ltf"])
                        display_symbol = to_display_symbol(bingx_symbol)
                        if df_ltf is not None and not df_ltf.empty and has_open_symbol(
                            display_symbol, timeframe=strategy,
                        ):
                            last = df_ltf.iloc[-1]
                            bar_ts = last.name.to_pydatetime()
                            if getattr(bar_ts, "tzinfo", None) is None:
                                bar_ts = bar_ts.replace(tzinfo=timezone.utc)
                            m = await manage_symbol_on_price(
                                session,
                                display_symbol,
                                float(last["high"]),
                                float(last["low"]),
                                float(last["close"]),
                                candle_ts=bar_ts,
                                timeframe=strategy,
                                avg_ltf_range=_avg_ltf_range(df_ltf),
                            )
                            result["activated"].extend(m["activated"])
                            result["closed"].extend(m["closed"])
                            result["breakeven"].extend(m["breakeven"])
                    except Exception as e:
                        disp = to_display_symbol(bingx_symbol)
                        if (strategy, disp) not in _RADAR:
                            _set_radar(disp, market_of(bingx_symbol), "no_data", strategy=strategy)
                        log.warning("scan failed for %s %s: %s", strategy, bingx_symbol, e)
                    await asyncio.sleep(0)

        await _flush_journal_and_potential(session)
        log.info(
            "Scan complete - %d waiting, %d activated, %d closed, %d breakeven.",
            len(result["new_setups"]), len(result["activated"]),
            len(result["closed"]), len(result["breakeven"]),
        )
        # Yalnizca manuel taramada tek bir ozet olay yazilir.
        # Periyodik REST mutabakati (scheduler) icin ozet log YAZILMAZ;
        # gercek durum degisiklikleri zaten olay bazli loglanir.
        if source == "manual":
            duration = round((datetime.now(timezone.utc) - started_at).total_seconds(), 2)
            await record_event(
                "scan",
                (f"Manuel tarama: {len(result['new_setups'])} yeni, "
                 f"{len(result['activated'])} dolan, {len(result['closed'])} kapanan, "
                 f"{len(result['breakeven'])} BE ({duration}s)"),
                level="info",
            )

    except Exception as exc:
        try:
            await session.rollback()
        except Exception:
            pass
        await record_event("error", f"Tarama hatasi: {exc}", level="error")
        raise
    finally:
        if client is not None:
            await client.aclose()

    return result
