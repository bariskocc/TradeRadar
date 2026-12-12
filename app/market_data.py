"""BingX WebSocket veri katmani.

- Baslangicta REST ile gecmis mumlari doldurur (bootstrap).
- Kalici WebSocket ile 15m/4h (tum aktif), 1h (1D-1H evreni) ve 5m
  (1H-5M: XAU/EUR/US100/BTC + SMT esleri) kline akisini dinler. Tek baglanti.
- Mum kapanisi (T degisimi) ve forming mum guncellemelerini scanner olaylarina baglar.
- 1D forming bar, 1H mumlarindan birlestirilir (ayri kline_1d aboneligi yok).
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone

import httpx
import pandas as pd
import websockets

from app.config import (
    BINGX_REST_BASE,
    BINGX_WS_URL,
    BOOTSTRAP_LIMITS,
    MAINTENANCE_INTERVAL_SEC,
    SESSION_1H_BARS,
    W1_DAILY_BARS,
    W1_SESSION_1H_BARS,
)
from app.database import async_session
from app.event_log import record_event
from app.exchange import (
    fetch_ohlcv,
    fetch_ohlcv_deep,
    get_active_symbols_flat,
    get_d1h_symbols_flat,
    get_h1_5m_symbols,
    is_session_symbol,
    is_w1_symbol,
    market_of,
    to_display_symbol,
)
from app import bias_journal
from app import scanner
from app import session as fx_session

log = logging.getLogger(__name__)

# Frame basina saklanacak azami mum. Seans sembollerinin 4H/1D serileri 1H'ten
# sentezlendigi icin 1H derin tutulur (60 islem gunu ~ 2016 takvim saati).
_MAX_ROWS_DEFAULT = 500
_MAX_ROWS = {"1h": 2400}
_WS_CORE_TFS = ["15m", "4h"]
_WS_D1H_TFS = ["1h"]
_WS_H1_TFS = ["5m"]
_TF_SUFFIX = {
    "5m": "kline_5m",
    "15m": "kline_15m",
    "4h": "kline_4h",
    "1h": "kline_1h",
}
_SUFFIX_TF = {v: k for k, v in _TF_SUFFIX.items()}
# Forming 1D / seans 4H-1D kovasi her 1H mesajinda yeniden hesaplanir; bunun icin serinin
# yalniz sonu gerekir (bir gun <= 24 1H mum). Eskiden tum seri (binlerce satir) kopyalanip
# taraniyordu -- 15.09 sabah mum kapanislari 47-94 sn gecikti, CPU'nun buyuk kismi buradaydi.
_FORMING_TAIL = 48
# BingX her ~5 sn "Ping" gonderir ve kripto akisi 7/24 surer: bu kadar sure hic mesaj yoksa
# baglanti olu sayilir ve yeniden kurulur (bekci).
_WS_RECV_TIMEOUT_SEC = 60


class MarketDataStore:
    """Symbol x timeframe rolling OHLCV deposu (bellek ici)."""

    def __init__(self) -> None:
        self._frames: dict[tuple[str, str], pd.DataFrame] = {}

    @staticmethod
    def _cap(timeframe: str) -> int:
        return _MAX_ROWS.get(timeframe, _MAX_ROWS_DEFAULT)

    def set_df(self, symbol: str, timeframe: str, df: pd.DataFrame) -> None:
        self._frames[(symbol, timeframe)] = df.tail(self._cap(timeframe)).copy()

    def get_df(self, symbol: str, timeframe: str) -> pd.DataFrame:
        df = self._frames.get((symbol, timeframe))
        if df is None:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        return df

    def upsert_candle(self, symbol: str, timeframe: str, ts_ms: int, candle: dict) -> None:
        key = (symbol, timeframe)
        df = self._frames.get(key)
        idx = pd.to_datetime(int(ts_ms), unit="ms", utc=True)
        row = {
            "open": float(candle["open"]),
            "high": float(candle["high"]),
            "low": float(candle["low"]),
            "close": float(candle["close"]),
            "volume": float(candle.get("volume", 0.0)),
        }
        if df is None or df.empty:
            self._frames[key] = pd.DataFrame([row], index=[idx])
            return
        # Hizli yol (15.09): her WS mesaji bu metottan gecer ve cogu forming (son) mumu gunceller.
        # `df.loc[idx] = dict` mesaj basina ~5 ms suruyordu -- profilde botun surekli CPU'sunun ana
        # kalemi, mum kapanislari dakikalarca gecikti. Son mum: hucre bazli yazim; yeni mum: sona
        # tek satir (sort gereksiz). Beklenmeyen durumda (index/dtype) eski yola dus.
        try:
            last = df.index[-1]
            if idx == last and all(df[c].dtype.kind == "f" for c in row if c in df.columns) \
                    and all(c in df.columns for c in row):
                for c, v in row.items():
                    df.iat[-1, df.columns.get_loc(c)] = v
                return
            if idx > last:
                df = pd.concat([df, pd.DataFrame([row], index=[idx], columns=df.columns)])
                cap = self._cap(timeframe)
                if len(df) > cap:
                    df = df.tail(cap)
                self._frames[key] = df
                return
        except (TypeError, ValueError, KeyError):
            pass
        df.loc[idx] = row
        cap = self._cap(timeframe)
        if len(df) > cap:
            df = df.tail(cap)
        df.sort_index(inplace=True)
        self._frames[key] = df


class BingXMarketData:
    def __init__(self) -> None:
        self.store = MarketDataStore()
        self._symbols: list[str] = []
        self._d1h_symbols: list[str] = []
        self._h1_5m_symbols: list[str] = []
        self._last_ts: dict[tuple[str, str], int] = {}
        self._pending_price: dict[tuple[str, str], dict] = {}
        self._closed_queue: asyncio.Queue = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._running = False
        self._connected = False
        self._last_message_at: datetime | None = None
        # Dashboard saglik karti: surec/WS gecmisi (bellekte; restart'ta sifirlanir).
        self._started_at: datetime | None = None
        self._bootstrap_done_at: datetime | None = None
        self._connected_at: datetime | None = None
        self._ws_connects = 0
        self._ws_disconnects = 0
        self._last_disconnect_at: datetime | None = None
        self._last_disconnect_reason: str | None = None
        self._last_1d_day = None
        # Cuma kapanisi (kripto-disi pozisyonlari duzlestirme): haftada bir kez.
        self._week_close_pending = False
        self._week_close_marker: str | None = None
        # Acik WS ve uzerindeki abonelikler: sembol seti degisince (Cumartesi / Pazartesi
        # evren gecisi) baglanti KOPMADAN fark gonderilir (_sync_subscriptions, 28.09).
        self._ws = None
        self._subscribed: set[str] = set()

    # ──────────────── Bootstrap ────────────────

    async def bootstrap(self) -> None:
        self._symbols = get_active_symbols_flat()
        self._d1h_symbols = get_d1h_symbols_flat()
        self._h1_5m_symbols = get_h1_5m_symbols()
        d1h_set = set(self._d1h_symbols)
        h1_5m_set = set(self._h1_5m_symbols)
        log.info(
            "Bootstrap: %d symbol (4H) + %d symbol (1D-1H 1h) + %d symbol (1H-5M 5m)...",
            len(self._symbols), len(self._d1h_symbols), len(self._h1_5m_symbols),
        )
        async with httpx.AsyncClient(base_url=BINGX_REST_BASE, timeout=15.0) as client:
            for sym in self._symbols:
                if is_session_symbol(sym):
                    # FX/metal/endeks/petrol: 4H ve 1D BingX'ten cekilmez,
                    # 1H'ten NY-hizali sentezlenir (bkz. app/session.py).
                    await self._bootstrap_session_symbol(sym, client)
                    continue
                for tf in _WS_CORE_TFS:
                    df = await fetch_ohlcv(sym, tf, limit=BOOTSTRAP_LIMITS[tf], client=client)
                    if not df.empty:
                        self.store.set_df(sym, tf, df)
                        last_ms = int(df.index[-1].value // 1_000_000)
                        self._last_ts[(sym, tf)] = last_ms
                # 1D (HTF bias + 1D CRT): WS ile akmiyor; store'da tutulur, gunluk yenilenir.
                try:
                    await self._bootstrap_crypto_1d(sym, client)
                except Exception as e:
                    log.warning("1D bootstrap basarisiz %s: %s", sym, e)
                if sym in d1h_set:
                    try:
                        df1h = await fetch_ohlcv(sym, "1h", limit=BOOTSTRAP_LIMITS["1h"], client=client)
                        if not df1h.empty:
                            self.store.set_df(sym, "1h", df1h)
                            last_ms = int(df1h.index[-1].value // 1_000_000)
                            self._last_ts[(sym, "1h")] = last_ms
                            self._rebuild_forming_1d(sym)
                    except Exception as e:
                        log.warning("1H bootstrap basarisiz %s: %s", sym, e)
            # 4H evreninde olmayan 1D-1H pariteleri (FX/XAG/oil/index)
            fourh_set = set(self._symbols)
            for sym in self._d1h_symbols:
                if sym not in fourh_set:
                    if is_session_symbol(sym):
                        await self._bootstrap_session_symbol(sym, client, with_ltf=False)
                        continue
                    try:
                        await self._bootstrap_crypto_1d(sym, client)
                    except Exception as e:
                        log.warning("1D bootstrap basarisiz %s: %s", sym, e)
                    try:
                        df1h = await fetch_ohlcv(sym, "1h", limit=BOOTSTRAP_LIMITS["1h"], client=client)
                        if not df1h.empty:
                            self.store.set_df(sym, "1h", df1h)
                            last_ms = int(df1h.index[-1].value // 1_000_000)
                            self._last_ts[(sym, "1h")] = last_ms
                            self._rebuild_forming_1d(sym)
                    except Exception as e:
                        log.warning("1H bootstrap basarisiz %s: %s", sym, e)
            for sym in self._h1_5m_symbols:
                if sym in h1_5m_set:
                    try:
                        df5m = await fetch_ohlcv(sym, "5m", limit=BOOTSTRAP_LIMITS["5m"], client=client)
                        if not df5m.empty:
                            last_ms = int(df5m.index[-1].value // 1_000_000)
                            if is_session_symbol(sym):
                                df5m = fx_session.drop_dead_session(df5m, sym)
                            self.store.set_df(sym, "5m", df5m)
                            self._last_ts[(sym, "5m")] = last_ms
                    except Exception as e:
                        log.warning("5M bootstrap basarisiz %s: %s", sym, e)
        self._last_1d_day = datetime.now(timezone.utc).date()
        log.info("Bootstrap tamamlandi.")
        self._bootstrap_done_at = datetime.now(timezone.utc)

    async def _bootstrap_crypto_1d(self, sym: str, client) -> None:
        """Kripto 1D bootstrap'i. 1W evreninde (BTC/ETH) ayni istek uzun cekilir (ek istek yok):
        tamami "1d_deep"e (haftalik HTF + aylik bias), son BOOTSTRAP_LIMITS["1d"] bari "1d"ye --
        1D bias/PD hesaplari eskisiyle ayni uzunlukta seri gorur.
        """
        w1 = is_w1_symbol(sym)
        limit = max(W1_DAILY_BARS, BOOTSTRAP_LIMITS["1d"]) if w1 else BOOTSTRAP_LIMITS["1d"]
        df1d = await fetch_ohlcv(sym, "1d", limit=limit, client=client)
        if df1d.empty:
            return
        if w1:
            self.store.set_df(sym, "1d_deep", df1d)
        self.store.set_df(sym, "1d", df1d.tail(BOOTSTRAP_LIMITS["1d"]))

    async def _bootstrap_session_symbol(self, sym: str, client, with_ltf: bool = True) -> None:
        """FX/metal/endeks/petrol bootstrap'i.

        4H ve 1D BingX'ten CEKILMEZ: BingX'in mumlari UTC gece yarisina hizali,
        gercek FX mumu ise 17:00 NY'ye. Ikisi de derin 1H serisinden NY-hizali
        sentezlenir ve olu seans barlari elenir.

        Spot FX olu seansta (Cuma 17:00 NY sonrasi) HIC istenmez (29.09): BingX onlari durdurur
        (109415) ve 15 dk'da 10'dan fazla hatali istek IP'yi kilitler (109429; 13.09'da oldu,
        19.09 00:34 restart'i bir saatte 42 hatali istek atti). Evren Cumartesi 00:00 UTC FX'i
        zaten dusuruyor; bu yalniz o aradaki restart'i korur. Metal/endeks/petrol hafta sonu da
        veri veriyor, dokunulmaz.
        """
        if market_of(sym) == "fx" and fx_session.is_dead_session(datetime.now(timezone.utc), sym):
            log.info("Seans bootstrap atlandi (FX kapali, BingX duraklamasi): %s", sym)
            return
        if with_ltf:
            try:
                df15 = await fetch_ohlcv(sym, "15m", limit=BOOTSTRAP_LIMITS["15m"], client=client)
                if not df15.empty:
                    # _last_ts WS surekliligini takip eder: filtreden ONCEKI son bar.
                    self._last_ts[(sym, "15m")] = int(df15.index[-1].value // 1_000_000)
                    self.store.set_df(sym, "15m", fx_session.drop_dead_session(df15, sym))
            except Exception as e:
                log.warning("15M bootstrap basarisiz %s: %s", sym, e)
        try:
            # 1W: uzun 1D gecmisi yalniz ilk bootstrap'ta (store'da yoksa) -- Pazartesi evren
            # gecisindeki yeniden bootstrap'lar eski sayfa sayisiyla calisir; kisa seri "1d_deep"
            # ile birlestirilerek uzar (scanner._w1_daily).
            deep = is_w1_symbol(sym) and self.store.get_df(sym, "1d_deep").empty
            bars = max(W1_SESSION_1H_BARS, SESSION_1H_BARS) if deep else SESSION_1H_BARS
            df1h = await fetch_ohlcv_deep(sym, "1h", bars=bars, client=client)
            if df1h.empty:
                log.warning("1H derin bootstrap bos dondu: %s", sym)
                return
            if df1h.attrs.get("deep_partial"):
                # 29.11: yarim seri (son sayfa hata) gunler once biter; WS uzerine yeni mum ekleyince bosluk kalir.
                # Bos donmus gibi davran: store'da seri varsa (evren gecisi) o kalir, yoksa sembol gunluk yenilemeye
                # kadar veri bekler -- bosluklu seriyle yanlis bias / sahte C1-C2 uretmektense.
                log.warning("1H derin bootstrap yarim kaldi, kullanilmadi: %s", sym)
                return
            if deep:
                d1 = fx_session.resample_from_1h(df1h, "1d", sym)
                if not d1.empty:
                    self.store.set_df(sym, "1d_deep", d1)
                df1h = df1h.tail(SESSION_1H_BARS)
            self._last_ts[(sym, "1h")] = int(df1h.index[-1].value // 1_000_000)   # filtreden ONCEKI son bar
            self._set_session_1h(sym, df1h)
            self._rebuild_session_htf(sym, full=True)
        except Exception as e:
            log.warning("Seans bootstrap basarisiz %s: %s", sym, e)

    def _set_session_1h(self, sym: str, df1h: pd.DataFrame) -> None:
        """Seans sembolunun REST 1H serisini store'a yaz: olu seans (hafta sonu) barlari ELENIR (09.12).

        Eskiden ham yaziliyordu: 4H/1D sentezi onlari zaten atiyordu ama 1D stratejisi 1H'i LTF olarak dogrudan
        okuyor -- sakin hafta sonu barlari 20 mumluk ortalama araligi kucultup `cisd_disp`'i (1D "CISD guclu" +1),
        dar stop kapisini ve IFVG gurultu filtresini bozuyor, CISD blogu hafta sonu barinda duruyordu (XAG 1D #343
        skor 7, temiz seriyle 6; tmp/tmp_wkend_ltf_effect.py). WS olu bari zaten yazmaz, 15m bootstrap da eliyordu.
        Elenen barlar yalniz olcum icin "1h_wkend"te (`scanner._weekend_beyond_features`)."""
        live = fx_session.drop_dead_session(df1h, sym)
        self.store.set_df(sym, "1h", live)
        self.store.set_df(sym, "1h_wkend", df1h.loc[~df1h.index.isin(live.index)])

    def _rebuild_session_htf(self, symbol: str, full: bool = False) -> None:
        """Seans sembolunun 4H/1D serilerini 1H'ten NY-hizali uret.

        `full=True` (bootstrap) tum seriyi bastan kurar. Aksi halde yalnizca
        icinde bulunulan forming kova yeniden hesaplanir: bu metot 1H akisinda
        her mesajda cagriliyor, tum seriyi resample etmek pahali olurdu.
        """
        df1h = self.store.get_df(symbol, "1h")
        if df1h is None or df1h.empty:
            return

        if full:
            for tf in ("4h", "1d"):
                out = fx_session.resample_from_1h(df1h, tf, symbol)
                if not out.empty:
                    self.store.set_df(symbol, tf, out)
            return

        last_ts = df1h.index[-1]
        if fx_session.is_dead_session(last_ts, symbol):
            return  # piyasa kapali: HTF mumu ilerlemez
        recent = df1h.iloc[-_FORMING_TAIL:]
        for tf in ("4h", "1d"):
            start = fx_session.bucket_start(last_ts, tf, symbol)
            # 30.11: kovanin uyeleri etiketten ONCE baslayabilir (Pazar acilis oncesi FX barlari Pazartesi 1D'sine
            # yazilir) -- "index >= start" onlari dusururdu. Uyelik bar basina kova atamasiyla; pencerenin ilk bari
            # da bu kovadaysa kova pencereden once basliyor olabilir -> tum seri.
            src = recent
            b = fx_session.bucket_starts(src.index, tf, symbol)
            if len(b) and b[0] == start:
                src = df1h
                b = fx_session.bucket_starts(src.index, tf, symbol)
            bars = fx_session.drop_dead_session(src[b == start], symbol)
            if bars.empty:
                continue
            row = {
                "open": float(bars.iloc[0]["open"]),
                "high": float(bars["high"].max()),
                "low": float(bars["low"].min()),
                "close": float(bars.iloc[-1]["close"]),
                "volume": float(bars["volume"].sum()),
            }
            self.store.upsert_candle(symbol, tf, int(start.value // 1_000_000), row)

    def _rebuild_forming_1d(self, symbol: str) -> None:
        """Ayni UTC gununun 1H mumlarindan forming 1D bari guncelle.

        Seans sembollerinde bunun yerine NY-hizali 4H+1D sentezi calisir.
        """
        if is_session_symbol(symbol):
            self._rebuild_session_htf(symbol)
            return
        df1h = self.store.get_df(symbol, "1h")
        if df1h is None or df1h.empty:
            return
        # Store sirali (upsert_candle sort_index); ayni UTC gunu en fazla 24 mum -> son _FORMING_TAIL yeter.
        df_work = df1h.iloc[-_FORMING_TAIL:].copy()
        idx = df_work.index
        if getattr(idx, "tz", None) is None:
            df_work.index = idx.tz_localize("UTC")
        else:
            df_work.index = idx.tz_convert("UTC")
        day_start = df_work.index[-1].normalize()
        day_bars = df_work[df_work.index.normalize() == day_start]
        if day_bars.empty:
            return
        row = {
            "open": float(day_bars.iloc[0]["open"]),
            "high": float(day_bars["high"].max()),
            "low": float(day_bars["low"].min()),
            "close": float(day_bars.iloc[-1]["close"]),
            "volume": float(day_bars["volume"].sum()),
        }
        day_ms = int(day_start.value // 1_000_000)
        self.store.upsert_candle(symbol, "1d", day_ms, row)

    def _sync_1d_from_4h(self, symbol: str, prev_dt: pd.Timestamp, now_dt: pd.Timestamp | None = None) -> None:
        """Kapanan 4H barinin gununu (ve yeni barin gununu) 4H serisinden yeniden kur.

        1H akisi olmayan kripto (4H evreni altcoinleri) icin. Onlarin 1D serisi yalniz REST'ten,
        GUNDE BIR KEZ (gun donumunden sonraki ilk bakim turunda) yenileniyordu: o anda bugunun
        mumu yalniz ilk dakikalari tasiyor ve gun boyu oyle kaliyordu. Ertesi 00:00 4H
        taramasinda `_drop_forming_daily` o mumu zamana gore "kapanmis" sayiyor, 1D bias ve
        PDH/PDL bu yarim mumla hesaplaniyordu -- 24.09 olcumu: gun donumu degerlendirmelerinin
        %18'i yanlis bias (`scripts/bias_fidelity_stat.py`, IZLEME.md "1D bias hesap dogrulugu").

        4H barlari UTC'ye hizali oldugu icin gunluk bar kayipsiz cikar (seans sentezinde ayni
        yontem 198/198 birebir). Gun eksiksiz degilse (ilk 4H bari gun basinda degil ya da kapali
        gunde 6 bar yok) satira DOKUNULMAZ -- yanlis acilis/uc yazmaktansa eski hali kalsin.

        `now_dt` (03.10): 15m kapanisindan cagrildiginda yeni 4H bari henuz store'da olmayabilir; gunun
        kapandigina serinin son bari degil `now_dt` da karar verir (kapali gunde yine 6 bar sart).
        """
        if not self.store.get_df(symbol, "1h").empty:
            return  # 1H akisi var: `_rebuild_forming_1d` zaten her mesajda guncelliyor
        df4 = self.store.get_df(symbol, "4h")
        if df4 is None or df4.empty:
            return
        tail = df4.iloc[-_FORMING_TAIL:]
        idx = tail.index
        idx = idx.tz_localize("UTC") if getattr(idx, "tz", None) is None else idx.tz_convert("UTC")
        days = idx.normalize()
        prev_day = pd.Timestamp(prev_dt).tz_convert("UTC").normalize()
        for day_start in sorted({prev_day, days[-1]}):
            mask = days == day_start
            bars = tail[mask]
            if bars.empty or idx[mask][0] != day_start:
                continue
            last = idx[-1] if now_dt is None else max(idx[-1], pd.Timestamp(now_dt).tz_convert("UTC"))
            day_closed = day_start + pd.Timedelta(days=1) <= last
            if day_closed and len(bars) != 6:
                log.debug("1D<-4H atlandi %s %s: %d bar", symbol, day_start.date(), len(bars))
                continue
            row = {
                "open": float(bars.iloc[0]["open"]),
                "high": float(bars["high"].max()),
                "low": float(bars["low"].min()),
                "close": float(bars.iloc[-1]["close"]),
                "volume": float(bars["volume"].sum()),
            }
            self.store.upsert_candle(symbol, "1d", int(day_start.value // 1_000_000), row)

    async def _refresh_1d(self) -> None:
        """Gunluk (1D) veriyi yeniden cek (gunde bir kez).

        Seans sembolleri haric: onlarin 1D serisi 1H akisindan sentezleniyor,
        yani kendi kendini uzatiyor. Onlar icin REST yalnizca WS kacagini
        onarmak uzere 1H serisini tazeler.
        """
        all_syms = list(dict.fromkeys([*self._symbols, *self._d1h_symbols]))
        rest_syms = [s for s in all_syms if not is_session_symbol(s)]
        sess_syms = [s for s in all_syms if is_session_symbol(s)]
        async with httpx.AsyncClient(base_url=BINGX_REST_BASE, timeout=15.0) as client:
            for sym in rest_syms:
                try:
                    df1d = await fetch_ohlcv(sym, "1d", limit=BOOTSTRAP_LIMITS["1d"], client=client)
                    if not df1d.empty:
                        self.store.set_df(sym, "1d", df1d)
                except Exception as e:
                    log.warning("1D yenileme basarisiz %s: %s", sym, e)
            for sym in sess_syms:
                try:
                    df1h = await fetch_ohlcv_deep(sym, "1h", bars=SESSION_1H_BARS, client=client)
                    if df1h.attrs.get("deep_partial"):
                        # 29.11 (US100 26.11): yarim seri store'daki saglam serinin YERINE yazilmaz -- WS'nin
                        # tuttugu seri kalir, onarim ertesi gunun yenilemesine.
                        log.warning("Seans 1H yenileme yarim kaldi, eski seri korundu: %s", sym)
                    elif not df1h.empty:
                        self._set_session_1h(sym, df1h)   # 09.12: olu seans barlari elenir
                        self._rebuild_session_htf(sym, full=True)
                except Exception as e:
                    log.warning("Seans 1H yenileme basarisiz %s: %s", sym, e)
        self._last_1d_day = datetime.now(timezone.utc).date()
        log.info("1D veri yenilendi (%d REST + %d seans sentezi).",
                 len(rest_syms), len(sess_syms))

    # ──────────────── WS yasam dongusu ────────────────

    async def start(self) -> None:
        self._running = True
        self._started_at = datetime.now(timezone.utc)
        await self.bootstrap()
        self._tasks = [
            asyncio.create_task(self._ws_loop(), name="bingx-ws"),
            asyncio.create_task(self._processor_loop(), name="bingx-processor"),
        ]
        if MAINTENANCE_INTERVAL_SEC > 0:
            self._tasks.append(asyncio.create_task(self._maintenance_loop(), name="bingx-maintenance"))

    async def stop(self) -> None:
        self._running = False
        if self._connected:
            await record_event(
                "ws_disconnect",
                "Uygulama kapaniyor, BingX WS baglantisi kapatildi.",
                level="info",
            )
        self._connected = False
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []

    async def _ws_loop(self) -> None:
        while self._running:
            try:
                async with websockets.connect(BINGX_WS_URL, max_size=None, ping_interval=None) as ws:
                    self._connected = True
                    self._connected_at = datetime.now(timezone.utc)
                    self._ws_connects += 1
                    self._ws = ws
                    await self._subscribe_all(ws)
                    log.info(
                        "BingX WS baglandi, %d sembol (4H) + %d (1h) + %d (5m).",
                        len(self._symbols), len(self._d1h_symbols), len(self._h1_5m_symbols),
                    )
                    await record_event(
                        "ws_connect",
                        (
                            f"BingX WS baglandi - {len(self._symbols)} sembol / "
                            f"{self._subscription_count()} abonelik "
                            f"(+{len(self._d1h_symbols)} x 1h, +{len(self._h1_5m_symbols)} x 5m)"
                        ),
                        level="success",
                    )
                    # Kopukluk sirasinda kacan TP/SL/BE icin hemen mutabakat.
                    try:
                        async with async_session() as session:
                            await scanner.reconcile_open_signals(session, store=self.store)
                    except Exception:
                        log.exception("post-reconnect reconcile failed")
                    while self._running:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=_WS_RECV_TIMEOUT_SEC)
                        except TimeoutError:
                            # Yari acik baglanti: ag degisince (Wi-Fi -> Ethernet, bekleme) TCP
                            # "Established" kalir ama veri gelmez; ping_interval=None oldugu icin
                            # recv sonsuza kadar bekliyordu (15.09 09:59, 00:36). Kopar ve yeniden baglan.
                            raise ConnectionError(
                                f"{_WS_RECV_TIMEOUT_SEC} sn veri yok (yari acik baglanti)"
                            ) from None
                        await self._handle_raw(ws, raw)
            except asyncio.CancelledError:
                self._ws = None
                break
            except Exception as e:
                self._ws = None
                self._connected = False
                self._ws_disconnects += 1
                self._last_disconnect_at = datetime.now(timezone.utc)
                self._last_disconnect_reason = str(e)[:160]
                log.warning("BingX WS koptu (%s). 5 sn sonra yeniden baglanilacak.", e)
                if self._running:
                    await record_event(
                        "ws_disconnect",
                        f"BingX WS koptu: {e}. 5 sn sonra yeniden baglanilacak.",
                        level="warning",
                    )
                await asyncio.sleep(5)
        self._connected = False

    def _core_tfs_for(self, symbol: str) -> list[str]:
        """Seans sembollerinde 4H aboneligi yok - seri 1H'ten sentezleniyor."""
        if is_session_symbol(symbol):
            return [tf for tf in _WS_CORE_TFS if tf != "4h"]
        return _WS_CORE_TFS

    def _subscription_count(self) -> int:
        return (
            sum(len(self._core_tfs_for(s)) for s in self._symbols)
            + len(self._d1h_symbols) * len(_WS_D1H_TFS)
            + len(self._h1_5m_symbols) * len(_WS_H1_TFS)
        )

    def _topics(self) -> list[str]:
        """Guncel sembol setinin WS abonelikleri (`dataType`), gonderim sirasiyla."""
        out: list[str] = []
        for sym in self._symbols:
            out.extend(f"{sym}@{_TF_SUFFIX[tf]}" for tf in self._core_tfs_for(sym))
        for sym in self._d1h_symbols:
            out.extend(f"{sym}@{_TF_SUFFIX[tf]}" for tf in _WS_D1H_TFS)
        for sym in self._h1_5m_symbols:
            out.extend(f"{sym}@{_TF_SUFFIX[tf]}" for tf in _WS_H1_TFS)
        return list(dict.fromkeys(out))

    async def _send_topics(self, ws, topics, req: str) -> None:
        for dt in topics:
            await ws.send(json.dumps({"id": str(uuid.uuid4()), "reqType": req, "dataType": dt}))
            await asyncio.sleep(0.01)

    async def _subscribe_all(self, ws) -> None:
        topics = self._topics()
        await self._send_topics(ws, topics, "sub")
        self._subscribed = set(topics)

    async def _sync_subscriptions(self) -> None:
        """Sembol seti degisti: acik baglantiya eksik abonelikleri gonder, fazlalari kaldir.

        28.09: eskiden abonelik yalniz baglanirken gidiyordu. Pazartesi evren gecisinde bootstrap
        seriyi yukluyor ama FX/metal/endeks/petrol mumlari hic gelmiyordu -- BingX baglantiyi
        kendiliginden koparana kadar (onceki haftalar sans eseri birkac saatte) motor bu sembollerde
        kordu; 27.09 19:17'den beri kopmayan baglantida 28.09 03:18'den itibaren hic veri yok.
        Baglanti yoksa bir sey yapma: yeniden baglanma zaten tum seti abone eder.
        """
        ws = self._ws
        if ws is None or not self._connected:
            return
        want = self._topics()
        add = [t for t in want if t not in self._subscribed]
        drop = sorted(self._subscribed - set(want))
        if not add and not drop:
            return
        try:
            await self._send_topics(ws, drop, "unsub")
            await self._send_topics(ws, add, "sub")
            self._subscribed = set(want)
            log.info("WS abonelikleri guncellendi: +%d / -%d (toplam %d).", len(add), len(drop), len(want))
        except Exception as e:
            # Gonderim yarida kaldiysa baglanti muhtemelen olu: kopar, yeniden baglanma hepsini abone eder.
            log.warning("WS abonelik guncellemesi basarisiz (%s); baglanti yenilenecek.", e)
            try:
                await ws.close()
            except Exception:
                pass

    async def _handle_raw(self, ws, raw) -> None:
        if isinstance(raw, (bytes, bytearray)):
            try:
                text = gzip.decompress(raw).decode("utf-8")
            except Exception:
                return
        else:
            text = raw

        if text == "Ping":
            await ws.send("Pong")
            return

        self._last_message_at = datetime.now(timezone.utc)
        try:
            payload = json.loads(text)
        except Exception:
            return

        data_type = payload.get("dataType") or ""
        data = payload.get("data")
        if not data_type or not data:
            return

        try:
            symbol, suffix = data_type.split("@", 1)
        except ValueError:
            return
        tf = _SUFFIX_TF.get(suffix)
        if tf is None:
            return

        item = data[0] if isinstance(data, list) else data
        candle = {
            "open": item["o"],
            "high": item["h"],
            "low": item["l"],
            "close": item["c"],
            "volume": item.get("v", 0.0),
        }
        ts_ms = int(item["T"])

        session_sym = is_session_symbol(symbol)
        cur_dt = pd.to_datetime(ts_ms, unit="ms", utc=True)
        # Olu seansta BingX fiyat uretmeye devam eder ama piyasa kapalidir:
        # ne seriye yazilir ne de TP/SL takibine beslenir.
        bar_dead = session_sym and fx_session.is_dead_session(cur_dt, symbol)

        if not bar_dead:
            self.store.upsert_candle(symbol, tf, ts_ms, candle)
            if tf == "1h":
                self._rebuild_forming_1d(symbol)

        key = (symbol, tf)
        prev_ts = self._last_ts.get(key)
        if prev_ts is not None and ts_ms > prev_ts:
            # Onceki mum kapandi.
            prev_dt = pd.to_datetime(prev_ts, unit="ms", utc=True)
            prev_dead = session_sym and fx_session.is_dead_session(prev_dt, symbol)
            if tf == "4h" and not session_sym:
                # Kapanis olayi kuyruga girmeden ONCE: 00:00 taramasi dunun tam mumunu gorsun.
                self._sync_1d_from_4h(symbol, prev_dt)
            elif tf == "15m" and not session_sym and prev_dt.normalize() != cur_dt.normalize():
                # 03.10: 15m ve 4h ayri akislar; 00:00'da 15m'in yeni mesaji 4h'inkinden ONCE gelirse 15m
                # kapanisi 4H stratejisini 4H senkronundan once tetikliyordu -> dunun eksik 1D mumuyla bias
                # (XLM 27.09 00:00:13, ONDO 01.10 00:00:12: once NEUTRAL, saniyeler sonra BULLISH). O anda
                # store'daki 20:00 4H bari son WS degerlerini tasiyor; 4h kapanis mesaji gelince kesinlesir.
                self._sync_1d_from_4h(symbol, prev_dt, now_dt=cur_dt)
            if not prev_dead:
                await self._closed_queue.put((symbol, tf))
            if tf == "1h" and session_sym:
                if not prev_dead:
                    # Sentezlenmis HTF: kapanan 1H bari bir kovayi bitirdi mi?
                    for htf in ("4h", "1d"):
                        if (fx_session.bucket_start(prev_dt, htf, symbol)
                                != fx_session.bucket_start(cur_dt, htf, symbol)):
                            await self._closed_queue.put((symbol, htf))
                    if fx_session.is_week_close_bar(prev_dt):
                        marker = prev_dt.strftime("%G-W%V")
                        if self._week_close_marker != marker:
                            self._week_close_marker = marker
                            self._week_close_pending = True
            elif tf == "1h":
                prev_day = datetime.fromtimestamp(prev_ts / 1000, tz=timezone.utc).date()
                new_day = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).date()
                if new_day > prev_day:
                    await self._closed_queue.put((symbol, "1d"))
        if prev_ts is None or ts_ms >= prev_ts:
            self._last_ts[key] = ts_ms

        # Intrabar fill/TP-SL: 15m -> 4H, 1h -> 1D, 5m -> 1H.
        if tf in ("15m", "1h", "5m") and not bar_dead:
            self._pending_price[(symbol, tf)] = {**candle, "ts_ms": ts_ms, "ltf": tf}

    async def _processor_loop(self) -> None:
        while self._running:
            try:
                # Once kapanan mumlar (setup tespiti).
                while not self._closed_queue.empty():
                    symbol, tf = self._closed_queue.get_nowait()
                    await scanner.on_candle_closed(symbol, tf, self.store)
                    # 09.12 (kullanici): CHS kapatildi -- "kullanmayacagiz". Olcum de yok; kod duruyor (app/chs_*.py).
                    # if tf == "15m":
                    #     # CHS (06.12): CHoCH + sweep + FVG olcumu -- arka plan gorevi, sinyal/Telegram yok
                    #     try:
                    #         from app import chs_scanner
                    #         chs_scanner.schedule(symbol, self.store)
                    #     except Exception:
                    #         log.exception("CHS zamanlama hatasi %s", symbol)
                    await asyncio.sleep(0)

                # Cuma 17:00 NY: kripto-disi acik islemleri kapat, bekleyenleri
                # iptal et. Pozisyon hafta sonuna sarkmasin (Pazar acilisindaki
                # gap SL'yi asabilir).
                if self._week_close_pending:
                    self._week_close_pending = False
                    try:
                        async with async_session() as db:
                            await scanner.close_session_positions(db, self.store)
                    except Exception:
                        log.exception("Cuma kapanisi basarisiz")
                    # 29.11 (kullanici): S/D stratejisi komple kapatildi -- S/D Cuma kapanisi yok.
                    # try:
                        # # S/D olcumu (05.11): dolmus kripto disi kollar da haftanin son fiyatiyla kapanir
                        # from app import sd_scanner, setup_journal
                        # if sd_scanner.week_close(self.store):
                            # async with async_session() as db:
                                # await setup_journal.flush(db)
                    # except Exception:
                        # log.exception("S/D Cuma kapanisi basarisiz")

                # Sonra forming fiyat guncellemeleri (coalesced).
                if self._pending_price:
                    pending = self._pending_price
                    self._pending_price = {}
                    for (symbol, ltf), candle in pending.items():
                        await scanner.on_price_update(symbol, candle, self.store, ltf=ltf)
                        await asyncio.sleep(0)

                await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                break
            except Exception:
                log.exception("processor loop error")
                await asyncio.sleep(1)

    async def _maintenance_loop(self) -> None:
        """Bakim dongusu.

        - Startup'tan ~10 sn sonra tek seferlik tarama (radar/gecmis setuplari).
        - Aktif sembol seti degisirse (haftaici<->haftasonu) yeniden bootstrap.
        - Gun degisince 1D veriyi yenile.
        - Her dongude acik sinyaller icin REST TP/SL/BE mutabakati (WS kacagina
          karsi guvenlik agi; metal/fx gibi seansli piyasalar icin kritik).
        Yeni setup tespiti WS olaylariyla (15m/4h kapanis) calisir.
        """
        warmup = True
        while self._running:
            try:
                await asyncio.sleep(10 if warmup else MAINTENANCE_INTERVAL_SEC)

                # Aktif sembol seti degistiyse yeniden bootstrap + abonelik.
                current = get_active_symbols_flat()
                current_d1h = get_d1h_symbols_flat()
                current_h1 = get_h1_5m_symbols()
                if (
                    set(current) != set(self._symbols)
                    or set(current_d1h) != set(self._d1h_symbols)
                    or set(current_h1) != set(self._h1_5m_symbols)
                ):
                    log.info("Aktif sembol seti degisti; bootstrap + yeniden abonelik.")
                    self._symbols = current
                    self._d1h_symbols = current_d1h
                    self._h1_5m_symbols = current_h1
                    day_before = self._last_1d_day
                    await self.bootstrap()
                    await self._sync_subscriptions()
                    # bootstrap _last_1d_day'i bugune ceker: gun de donduyse asagidaki gun
                    # donumu dali bugun hic calismaz, karne satiri bir gun gecikirdi
                    # (Cumartesi / Pazartesi 00:00 UTC evren degisimi, 26.09).
                    if day_before is not None and day_before != self._last_1d_day:
                        await self._refresh_bias_journal()
                else:
                    # Gun degistiyse yalnizca 1D veriyi yenile.
                    today = datetime.now(timezone.utc).date()
                    if self._last_1d_day is None or today != self._last_1d_day:
                        await self._refresh_1d()
                        # Gun kapandi: bias tahmin karnesine yeni satir + eskilerin ileri
                        # hareketi (fwd_*) dolar. Olcum; motor karari degismez.
                        await self._refresh_bias_journal()

                if warmup:
                    warmup = False
                    async with async_session() as session:
                        await scanner.run_scan(session, source="scheduler", store=self.store)
                    # Acilista bir kez: store'daki 1D gecmisi kadar karne dolar (replay degil,
                    # saf fonksiyonun elde duran seriye uygulanmasi) -- olcum gunlerce beklemesin.
                    await self._refresh_bias_journal()
                else:
                    # WS kacagina karsi acik sinyal mutabakati.
                    async with async_session() as session:
                        await scanner.reconcile_open_signals(session, store=self.store)
            except asyncio.CancelledError:
                break
            except Exception:
                log.exception("maintenance loop error")

    async def _refresh_bias_journal(self) -> None:
        """1D bias karnesini tazele (idempotent upsert; hatasi akisi bozmaz)."""
        try:
            symbols = [(s, to_display_symbol(s), market_of(s)) for s in self._symbols]
            async with async_session() as session:
                await bias_journal.refresh(session, self.store, symbols)
        except Exception:
            log.exception("bias journal refresh failed")

    # ──────────────── Durum ────────────────

    def _subscription_breakdown(self) -> dict:
        """Abonelikler tek WS baglantisinda paylasilir; stratejiye bolunemez.

        `1h` akisi ayni anda uc ise yariyor: 1D-1H'in LTF'si, 1H-5M'in HTF'si ve
        seans sembollerinin 4H/1D sentezi. Tek bir stratejiye yazmak cift sayim
        olurdu; bu yuzden kirilim akis bazinda verilir.
        """
        crypto_4h = [s for s in self._symbols if not is_session_symbol(s)]
        session_4h = [s for s in self._symbols if is_session_symbol(s)]
        return {
            "15m": len(self._symbols),
            "4h": len(crypto_4h),
            "1h": len(self._d1h_symbols),
            "5m": len(self._h1_5m_symbols),
            "session_symbols": len(session_4h),
        }

    def status(self) -> dict:
        return {
            "running": self._running,
            "connected": self._connected,
            "symbol_count": len(self._symbols),
            "d1h_symbol_count": len(self._d1h_symbols),
            "h1_symbol_count": len(self._h1_5m_symbols),
            "subscription_count": self._subscription_count(),
            "subscription_breakdown": self._subscription_breakdown(),
            "last_message_at": (
                self._last_message_at.astimezone(timezone(timedelta(hours=3))).strftime("%Y-%m-%d %H:%M:%S UTC+3")
                if self._last_message_at else None
            ),
            # Dashboard saglik karti (UTC aware datetime; UI TSI'ye cevirir).
            "last_message_dt": self._last_message_at,
            "started_at": self._started_at,
            "bootstrap_done_at": self._bootstrap_done_at,
            "connected_at": self._connected_at,
            "ws_connects": self._ws_connects,
            "ws_disconnects": self._ws_disconnects,
            "last_disconnect_at": self._last_disconnect_at,
            "last_disconnect_reason": self._last_disconnect_reason,
        }


# Global instance (main.py lifespan tarafindan yonetilir)
market_data = BingXMarketData()
