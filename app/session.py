"""FX/metal/endeks/petrol seans takvimi ve NY-hizali mum sentezi.

BingX'in NC* sentetik kontratlari kripto gibi 7/24 islem gorur ve mumlari UTC
gece yarisina hizalidir. Gercek piyasa ise seansli ve broker/TradingView mumlari
seans acilisina hizalidir. Aradaki fark CRT'yi dogrudan bozar: C1/C2 bambaska
araliklar olur ve SL (`purge_extreme`) yanlis yere duser (XAU'da olculen fark
8-13 puan).

**Iki ayri seans takvimi var** (18.09.2026, ham 1H verisiyle olculdu; olcum
betikleri `tmp/tmp_session_anchor_probe*.py`):

- **Spot FX** (18 parite): gun donumu 17:00 NY. BingX bu paritelerde hafta sonu
  hic mum uretmiyor; son Cuma bari 20:00 UTC (21:00'de kapanir = 17:00 NY) ve
  hafta ici 21:00 UTC'de aktivite cukuru yok - interbank gunu kesintisiz.
- **CME urunleri** (XAUUSD, XAGUSD, US100, US500, OILWTI, OILBRENT): gun donumu
  **18:00 NY = 17:00 Chicago**. Pazar 22:00 UTC'de aktivite tabanin %110-184'une
  sicriyor (21:00'de %45-96) ve hafta ici her gun 21:00-22:00 UTC gunun en olu
  saati - CME'nin gunluk bakim arasi. TSI'de kovalar 01-05-09-13-17-21.

Cuma kapanisi ikisinde de ayni an: CME Cuma 16:00 Chicago = 17:00 NY = 21:00
UTC'de kapanir. Bu yuzden `is_week_close_bar` ve olu seansin Cuma dali sembole
bagli degildir; degisen yalnizca **kova anchor'i** ve olu seansin **Pazar** dali.

CME'nin gunluk 21:00-22:00 UTC arasi olu sayilmaz: BingX'in kontrati o saatte de
gercek fiyat basiyor (tabanin %37-54'u) ve 18:00 NY anchor'i o bari zaten biten
gunun son kovasina yaziyor.

Bu modul iki isi yapar:

1. **Olu seans elemesi** - Cuma 17:00 NY -> Pazar (17:00 | 18:00) NY
   arasindaki barlari atar. BingX o pencerede de fiyat uretir ama hacim yoktur: XAU 1D serisinin
   %28'i bu sahte barlardan olusuyordu ve 17'sinin 8'i onceki gunun H/L'sini
   asarak purge/swing tespitini tetikliyordu.
2. **Seans-hizali sentez** - 1H barlarini sembolun anchor'ina (17:00 ya da
   18:00 NY) hizali 4H ve 1D mumlarina cevirir.

Sentez kayipsizdir: NY ofseti tam saat oldugu icin (UTC-4/-5) 1H sinirlari
4H/1D sinirlarina tam oturur, hicbir mum ikiye bolunmez. Mevcut UTC anchor'inda
sentezleyip BingX'in kendi 4H'i ile karsilastirdik: 198/198 mum birebir esit
(09.09.2026).

Kolaylik: ABD yaz saati gecisleri Pazar 02:00 NY'de, yani **olu seansin
icinde** olur. Dolayisiyla bir islem haftasi boyunca NY ofseti hic degismez ve
hafta ici DST belirsizligi diye bir sorun yoktur.
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")

# Seansin gun donumu (NY yerel saati): kova sinirini ve Pazar acilisini belirler.
SESSION_HOUR = 17       # spot FX: 17:00 NY (interbank konvansiyonu)
CME_SESSION_HOUR = 18   # CME urunleri: 18:00 NY = 17:00 Chicago

# 30.11 (kullanici: "BingX'e uysun"; GBPJPY 1D 08.11): BingX spot FX'i Pazar 17:00 NY'den ONCE acar -- ilk bar
# 18:00-19:00 UTC (kisin 13:00-14:00 NY, yazin 15:00 NY), hacim hafta ici saatin %30-120'si. Motor bu barlari olu
# sayip atiyordu; 08.11 20:00-21:00 UTC barlari Cuma dibini supurmustu, motor gormedi (LONG yerine SHORT CRT).
# True: spot FX'te Pazar barlari canli; 1D'de haftanin ilk gunune (Pazar 17:00 NY etiketli Pazartesi seansi) yazilir,
# 4H'te kendi kovasinda (Pazar 13:00 NY). CME grubu degismez (BingX 7/24 isletiyor, gercek acilis 18:00 NY'de).
FX_SUNDAY_EARLY_OPEN = True

# CME'de listelenen sembollerin market'leri (bkz. app/exchange.py SYMBOLS_BY_MARKET).
CME_MARKETS = ("metal", "index", "oil")


def session_hour(symbol: str | None = None) -> int:
    """Sembolun gun donumu saati (NY). Sembol verilmezse FX varsayilani.

    `symbol` ham BingX sembolu ("NCCOGOLD2USD-USDT"). Bilinmeyen sembol FX
    sayilir - eski davranis.
    """
    if not symbol:
        return SESSION_HOUR
    try:
        from app.exchange import market_of
        return CME_SESSION_HOUR if market_of(symbol) in CME_MARKETS else SESSION_HOUR
    except Exception:
        return SESSION_HOUR

_OHLC_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
}


# ──────────────────── Olu seans ────────────────────


def _is_dead_ny(ts_ny: pd.Timestamp, open_hour: int = SESSION_HOUR) -> bool:
    """NY yerel saatiyle verilen bar basi olu seansa mi dusuyor?

    Cuma kapanisi her sembolde 17:00 NY (CME de 16:00 Chicago'da kapanir);
    degisen yalnizca Pazar acilisi.
    """
    dow = ts_ny.dayofweek  # Pzt=0 ... Paz=6
    if dow == 4 and ts_ny.hour >= SESSION_HOUR:   # Cuma 17:00 ve sonrasi
        return True
    if dow == 5:                                   # Cumartesi tam gun
        return True
    if dow == 6 and ts_ny.hour < open_hour:        # Pazar acilis oncesi
        # 30.11: spot FX'te BingX'in Pazar barlari canli (FX_SUNDAY_EARLY_OPEN); CME'de olu kalir.
        return not (FX_SUNDAY_EARLY_OPEN and open_hour == SESSION_HOUR)
    return False


def is_dead_session(ts, symbol: str | None = None) -> bool:
    """UTC zaman damgasi olu seansa mi dusuyor? (tekil kontrol)"""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return _is_dead_ny(t.tz_convert(NY), session_hour(symbol))


def drop_dead_session(df: pd.DataFrame, symbol: str | None = None) -> pd.DataFrame:
    """Olu seansa dusen barlari eler. Index UTC olmali."""
    if df is None or df.empty:
        return df
    open_hour = session_hour(symbol)
    idx = _as_utc_index(df.index)
    ny = idx.tz_convert(NY)
    dow = ny.dayofweek
    hour = ny.hour
    sunday_dead = not (FX_SUNDAY_EARLY_OPEN and open_hour == SESSION_HOUR)   # 30.11, _is_dead_ny ile ayni kural
    dead = (
        ((dow == 4) & (hour >= SESSION_HOUR))
        | (dow == 5)
        | ((dow == 6) & (hour < open_hour) & sunday_dead)
    )
    out = df.loc[~dead]
    return out


def is_week_close_bar(ts) -> bool:
    """Bu 1H bari haftanin son canli bari mi? (Cuma 16:00-17:00 NY)

    Cuma kapanisi (kripto-disi acik islemleri duzlestirme) bu bar kapaninca
    tetiklenir; ayni an haftanin son 4H kovasinin da kapanisidir.

    Sembole bagli degil: CME urunleri de Cuma 16:00 Chicago = 17:00 NY'de
    kapanir, yani FX ile ayni an.
    """
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    ny = t.tz_convert(NY)
    return ny.dayofweek == 4 and ny.hour == SESSION_HOUR - 1


def last_week_close(ts) -> pd.Timestamp | None:
    """`ts` anindan onceki (dahil) en son Cuma 17:00 NY kapanisi, UTC olarak.

    FX haftasi bu anda kapanir: acik islemler duzlestirilir, dolmamis setuplar
    silinir (bkz. scanner.close_session_positions). Sembole bagli degil, CME de
    ayni anda kapanir (bkz. is_week_close_bar).
    """
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    ny = t.tz_convert(NY)
    # Bu takvim haftasinin Cuma'si; saat NY yerelinde kurulur (DST gecisi Pazar
    # 02:00'de oldugu icin Cuma 17:00 her zaman tek ve gecerli bir andir).
    friday = (ny.normalize().tz_localize(None)
              - pd.Timedelta(days=int(ny.dayofweek))
              + pd.Timedelta(days=4))
    close = (friday + pd.Timedelta(hours=SESSION_HOUR)).tz_localize(NY)
    if close > t:                       # hafta henuz kapanmadi -> onceki hafta
        close = (friday - pd.Timedelta(days=7)
                 + pd.Timedelta(hours=SESSION_HOUR)).tz_localize(NY)
    return close.tz_convert("UTC")


# ──────────────────── NY-hizali sentez ────────────────────


def _as_utc_index(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    if idx.tz is None:
        return idx.tz_localize("UTC")
    return idx.tz_convert("UTC")


def _local_anchor(local, timeframe: str, open_hour: int):
    """NY DUVAR SAATINDE (tz'siz) kova basi -> UTC. 02.11 duzeltmesi: eskiden saat kaydirmasi tz'li NY zamaninda
    yapiliyordu, yani MUTLAK sureydi; DST gecis Pazarinda (02:00 NY) acilis kovasindan 17/18 saat geri gitmek gecisi
    asiyordu ve kova 1 saat erken (NY 16:00 / CME 17:00) etiketleniyordu (01.11.2026: AUDJPY Pazartesi ilk 4H/1D
    mumu 21:00 UTC, dogrusu 22:00). Gecis hep olu seansta (Pazar 02:00) oldugu icin hafta ici duvar saati = mutlak sure;
    yalniz gecis Pazarinin acilis kovasi degisir. Olu seansta belirsiz / olmayan yerel saat icin ambiguous/nonexistent."""
    shifted = local - pd.Timedelta(hours=open_hour)
    anchor = shifted.normalize() if timeframe == "1d" else shifted.floor(timeframe)
    anchor = anchor + pd.Timedelta(hours=open_hour)
    if timeframe == "1d":
        # 30.11: Pazar acilis oncesi bar (FX_SUNDAY_EARLY_OPEN) Cumartesi seans gunune degil haftanin ilk gunune
        # (Pazar open_hour etiketli kova) yazilir. Olu sayilan barlar (CME) zaten elendigi icin onlara etkisi yok.
        if isinstance(local, pd.DatetimeIndex):
            pre = (local.dayofweek == 6) & (local.hour < open_hour)
            if pre.any():
                anchor = anchor.where(~pre, local.normalize() + pd.Timedelta(hours=open_hour))
        elif local.dayofweek == 6 and local.hour < open_hour:
            anchor = local.normalize() + pd.Timedelta(hours=open_hour)
    if isinstance(anchor, pd.DatetimeIndex):
        amb = np.ones(len(anchor), dtype=bool)
        return anchor.tz_localize(NY, ambiguous=amb, nonexistent="shift_forward").tz_convert("UTC")
    return anchor.tz_localize(NY, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")


def bucket_start(ts, timeframe: str, symbol: str | None = None) -> pd.Timestamp:
    """Verilen anin ait oldugu seans-hizali kovanin baslangici (UTC)."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return _local_anchor(t.tz_convert(NY).tz_localize(None), timeframe, session_hour(symbol))


def ltf_c2_start(purge_time, c2_hours: float | None):
    """C2 mumunun LTF penceresinin BASI (UTC). 30.11: spot FX'in Pazartesi 1D (ve 1W) mumu Pazar 17:00 NY etiketli ama
    Pazar acilis oncesi BingX barlarini da icerir (FX_SUNDAY_EARLY_OPEN) -> pencere haftanin kapanisindan (Cuma 17:00
    NY; arada bar yok) baslar, yoksa C2'nin o barlardaki ucu (GBPJPY 08.11 dibi) LTF'de gorunmez. Diger her mumda etiket.
    Sembol bilinmeden calisir: etiket Pazar 17:00 NY + C2 >= 1 gun yalniz FX seans mumunda olur (kripto 00:00 UTC
    etiketli, CME 18:00 NY, 4H'te acilis oncesi barlar ayri kovada). Bitis her zaman etiket + c2_hours (degismez)."""
    t = pd.Timestamp(purge_time)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    if not FX_SUNDAY_EARLY_OPEN or c2_hours is None or float(c2_hours) < 24:
        return t
    ny = t.tz_convert(NY)
    if ny.dayofweek == 6 and ny.hour == SESSION_HOUR and ny.minute == 0:
        return last_week_close(t - pd.Timedelta(minutes=1))
    return t


def bucket_starts(idx, timeframe: str, symbol: str | None = None) -> pd.DatetimeIndex:
    """`bucket_start`'in vektor hali (30.11): her bar basinin seans-hizali kova basi (UTC)."""
    u = _as_utc_index(idx)
    return _local_anchor(u.tz_convert(NY).tz_localize(None), timeframe, session_hour(symbol))


def resample_from_1h(df1h: pd.DataFrame, timeframe: str,
                     symbol: str | None = None) -> pd.DataFrame:
    """1H barlarindan seans-hizali 4H veya 1D serisi uret.

    Olu seans barlari onceden elenir. Index UTC kalir; yalnizca kova sinirlari
    sembolun anchor'ina (17:00 ya da 18:00 NY) hizalanir.
    """
    if df1h is None or df1h.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    open_hour = session_hour(symbol)
    work = df1h.copy()
    work.index = _as_utc_index(work.index)
    work = drop_dead_session(work, symbol)
    if work.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    # NY duvar saatine cevir, anchor saatini gun basi yapacak sekilde kaydir, kovala (02.11: duvar saatinde, DST).
    work["_bucket"] = _local_anchor(work.index.tz_convert(NY).tz_localize(None), timeframe, open_hour)
    out = work.groupby("_bucket", sort=True).agg(_OHLC_AGG)
    out.index.name = None
    return out


# ──────────────────── ICT islem seanslari (killzone) ────────────────────

# Islemin hangi seansta acildigini gostermek icin (Signals + Paper Trades SESSION sutunu).
# Motor kararina dokunmaz. Saatler **NY yerel** yazilir ki ABD yaz/kis saati kendiliginden
# cozulsun: London 02:00-05:00 NY = TSI yazin 09:00-12:00, kisin 10:00-13:00.
# Araliklar ICT killzone konvansiyonu; aralarda kalan her an "no session".
# (anahtar, etiket, baslangic, bitis) -- dakika cinsinden NY gun ici, bitis haric.
TRADING_SESSIONS = (
    ("asia",     "Asia",     20 * 60,      24 * 60),
    ("london",   "London",    2 * 60,       5 * 60),
    ("ny_am",    "NY AM",     9 * 60 + 30, 11 * 60),
    ("ny_lunch", "NY Lunch", 12 * 60,      13 * 60),
    ("ny_pm",    "NY PM",    13 * 60 + 30, 16 * 60),
)

_TSI = ZoneInfo("Europe/Istanbul")


def _hhmm(minutes: int) -> str:
    return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


def trading_session(dt) -> dict | None:
    """`dt` (naive = UTC) hangi ICT seansina dusuyor?

    Donus: {"key", "label", "hint"} -- `key` seans disinda None. Hafta sonu (Cuma 17:00 NY ->
    Pazar 17:00 NY, FX kapali) seans sayilmaz; Pazar aksami Asia yeni haftanin ilk seansidir.
    `hint` o gunun seans araligini TSI ve NY olarak verir (DST'ye gore kayar).
    """
    if dt is None:
        return None
    from datetime import datetime, timedelta, timezone
    if not isinstance(dt, datetime):
        dt = pd.Timestamp(dt).to_pydatetime()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    ny = dt.astimezone(NY)
    dow, minute = ny.weekday(), ny.hour * 60 + ny.minute
    if dow == 5 or (dow == 4 and ny.hour >= SESSION_HOUR) or (dow == 6 and ny.hour < SESSION_HOUR):
        return {"key": None, "label": "No session", "hint": "Hafta sonu — FX kapalı"}
    day = ny.replace(hour=0, minute=0, second=0, microsecond=0)
    for key, label, start, end in TRADING_SESSIONS:
        if start <= minute < end:
            t0 = (day + timedelta(minutes=start)).astimezone(_TSI)
            t1 = (day + timedelta(minutes=end)).astimezone(_TSI)
            hint = (f"{label} {t0:%H:%M}–{t1:%H:%M} TSİ "
                    f"({_hhmm(start)}–{_hhmm(end)} NY)")
            return {"key": key, "label": label, "hint": hint}
    return {"key": None, "label": "No session", "hint": "Seans dışı (killzone arası)"}
