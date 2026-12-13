"""Piyasa veri katmani - BingX OHLCV cekimi (REST bootstrap + WS icin sembol haritasi).

Tek kaynak: BingX USDT-M Perpetual Swap.
  - Kripto:  BTC-USDT, ETH-USDT, ...
  - Metal:   NCCOGOLD2USD (XAUUSD), NCCOXAG2USD (XAGUSD)
  - Petrol:  NCCO1OILWTI2USD (OILWTI), NCCO1OILBRENT2USD (OILBRENT)
  - Endeks:  NCSINASDAQ1002USD (US100), NCSISP5002USD (US500)
  - Forex:   NCFXEUR2USD (EURUSD), ...

Forex/endeks/metal/petrol enstrumanlari piyasa saatlerine tabidir; seans disinda
veri gelmeyebilir. Hafta sonu yalnizca kripto aktiftir.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

import httpx
import pandas as pd

from app.config import BINGX_REST_BASE, H1_5M_ENABLED, SD_5M_ENABLED

log = logging.getLogger(__name__)

# ──────────────────── Sembol listeleri (BingX) ────────────────────

# Kripto listesi 7 gun (haftaici + haftasonu) aktiftir.
_CRYPTO: list[str] = [
    # ── Ust sira (piyasa degeri + hacim liderleri) ──
    "BTC-USDT", "ETH-USDT",
    "BNB-USDT", "SOL-USDT", "XRP-USDT", "TRX-USDT", "DOGE-USDT",
    "HYPE-USDT", "ADA-USDT",
    # ── Layer-1 / Layer-2 ──
    "AVAX-USDT", "DOT-USDT", "LTC-USDT", "BCH-USDT", "ATOM-USDT",
    "XLM-USDT", "APT-USDT", "ARB-USDT", "OP-USDT", "SUI-USDT",
    "NEAR-USDT", "SEI-USDT", "TIA-USDT", "ETC-USDT",
    "KAS-USDT", "HBAR-USDT", "ICP-USDT",
    "STRK-USDT", "STX-USDT", "CFX-USDT",   # 13.12 (kullanici): BingX hacim ilk 45'i
    # ── DeFi / RWA / altyapi ──
    "LINK-USDT", "UNI-USDT", "AAVE-USDT", "ENA-USDT", "ONDO-USDT",
    "PENDLE-USDT", "LDO-USDT", "CRV-USDT", "INJ-USDT",
    "RUNE-USDT", "FIL-USDT", "JUP-USDT",
    "DYDX-USDT", "JTO-USDT",   # 13.12: JTO eklendi
    # 13.12 (kullanici): POL cikacak -- BingX hacmi 551 kontratta 424. (~0.1M $/gun). Acik 1D sinyali (#388), demo emri ve
    # dolmus potansiyel zinciri kapaninca sil (listeden cikan sembolun veri akisi kesilir, acik kayitlar askida kalir).
    "POL-USDT",
    # ── AI ──
    "TAO-USDT", "FET-USDT", "RENDER-USDT", "WLD-USDT",
    # ── Gizlilik ──
    "ZEC-USDT", "XMR-USDT",
    # ── Meme ──
    "1000PEPE-USDT", "FLOKI-USDT", "WIF-USDT", "1000BONK-USDT",   # 13.12: FLOKI / WIF / 1000BONK eklendi
]

# 1D-1H CRT: kripto BTC + ETH; 11.11'den beri (kullanici karari: 1D'de sinyal cok az) 4H'in altcoinleri de
# (`D1_ALTS_ENABLED`). 1W-4H ve S/D 1H / 15m evreni ESKI liste (BTC/ETH + kripto-disi) kalir -- `get_w1_*`.
_D1H_CRYPTO: list[str] = ["BTC-USDT", "ETH-USDT"]
D1_ALTS_ENABLED = True

SYMBOLS_BY_MARKET: dict[str, list[str]] = {
    "crypto": _CRYPTO,
    "metal": [
        "NCCOGOLD2USD-USDT",       # Gold  (XAUUSD)
        "NCCOXAG2USD-USDT",        # Silver (XAGUSD)
    ],
    "oil": [
        "NCCO1OILWTI2USD-USDT",    # WTI Crude (OILWTI)
        "NCCO1OILBRENT2USD-USDT",  # Brent Crude (OILBRENT)
    ],
    "index": [
        "NCSINASDAQ1002USD-USDT",  # Nasdaq 100 (US100)
        "NCSISP5002USD-USDT",      # S&P 500 (US500)
    ],
    "fx": [
        "NCFXEUR2USD-USDT",        # EURUSD
        "NCFXGBP2USD-USDT",        # GBPUSD
        "NCFXUSD2JPY-USDT",        # USDJPY
        "NCFXAUD2USD-USDT",        # AUDUSD
        "NCFXUSD2CAD-USDT",        # USDCAD
        "NCFXUSD2CHF-USDT",        # USDCHF
        "NCFXNZD2USD-USDT",        # NZDUSD
        "NCFXEUR2JPY-USDT",        # EURJPY
        "NCFXGBP2JPY-USDT",        # GBPJPY
        "NCFXAUD2JPY-USDT",        # AUDJPY
        "NCFXCAD2JPY-USDT",        # CADJPY
        "NCFXNZD2JPY-USDT",        # NZDJPY
        "NCFXEUR2GBP-USDT",        # EURGBP
        "NCFXEUR2CHF-USDT",        # EURCHF
        "NCFXEUR2CAD-USDT",        # EURCAD
        "NCFXGBP2AUD-USDT",        # GBPAUD
        "NCFXGBP2CHF-USDT",        # GBPCHF
        "NCFXNZD2CAD-USDT",        # NZDCAD
        # 30.10 eklendi (kullanici): BingX'te olup izlenmeyen kroslar.
        # AUDCAD/AUDNZD/AUDCHF/EURAUD/NZDCHF BingX'te yok.
        "NCFXGBP2CAD-USDT",        # GBPCAD
        "NCFXGBP2NZD-USDT",        # GBPNZD
        "NCFXEUR2NZD-USDT",        # EURNZD
        "NCFXCHF2JPY-USDT",        # CHFJPY
    ],
}
_CRYPTO_SYMBOL_SET = set(_CRYPTO)

# BingX ham sembol → temiz gosterim adi (DB/UI)
# NOT: 1000x carpanli meme kontratlari (1000PEPE/1000SHIB/1000BONK) BingX
# vadelide bu adlarla islem gorur; ozel eslemesi YOKTUR ki gosterimde de
# gercek vadeli ticker korunsun (or. "1000PEPEUSDT.P"). Spot adiyla
# ("PEPEUSDT") gosterilirse vadelide olmayan bir sembolle karistirilir.
DISPLAY_NAMES: dict[str, str] = {
    # Metal
    "NCCOGOLD2USD-USDT": "XAUUSD",
    "NCCOXAG2USD-USDT": "XAGUSD",
    # Petrol
    "NCCO1OILWTI2USD-USDT": "OILWTI",
    "NCCO1OILBRENT2USD-USDT": "OILBRENT",
    # Endeks
    "NCSINASDAQ1002USD-USDT": "US100",
    "NCSISP5002USD-USDT": "US500",
    # Forex
    "NCFXEUR2USD-USDT": "EURUSD",
    "NCFXGBP2USD-USDT": "GBPUSD",
    "NCFXUSD2JPY-USDT": "USDJPY",
    "NCFXAUD2USD-USDT": "AUDUSD",
    "NCFXUSD2CAD-USDT": "USDCAD",
    "NCFXUSD2CHF-USDT": "USDCHF",
    "NCFXNZD2USD-USDT": "NZDUSD",
    "NCFXEUR2JPY-USDT": "EURJPY",
    "NCFXGBP2JPY-USDT": "GBPJPY",
    "NCFXAUD2JPY-USDT": "AUDJPY",
    "NCFXCAD2JPY-USDT": "CADJPY",
    "NCFXNZD2JPY-USDT": "NZDJPY",
    "NCFXEUR2GBP-USDT": "EURGBP",
    "NCFXEUR2CHF-USDT": "EURCHF",
    "NCFXEUR2CAD-USDT": "EURCAD",
    "NCFXGBP2AUD-USDT": "GBPAUD",
    "NCFXGBP2CHF-USDT": "GBPCHF",
    "NCFXNZD2CAD-USDT": "NZDCAD",
    "NCFXGBP2CAD-USDT": "GBPCAD",
    "NCFXGBP2NZD-USDT": "GBPNZD",
    "NCFXEUR2NZD-USDT": "EURNZD",
    "NCFXCHF2JPY-USDT": "CHFJPY",
}

# Her sembolun ait oldugu market
MARKET_BY_SYMBOL: dict[str, str] = {}
for _market, _symbols in SYMBOLS_BY_MARKET.items():
    for _sym in _symbols:
        MARKET_BY_SYMBOL[_sym] = _market


# ──────────────────── SMT korelasyon haritasi ────────────────────
# SMT (Smart Money Technique) divergence icin POZITIF korele parite ciftleri.
# Ikisi de ayni yone hareket etmesi beklenir; biri yeni tepe/dip yaparken
# digeri yapamiyorsa divergence vardir. Asagidaki ciftler cift yonlu
# (a->b ve b->a). Kripto: BTC <-> ETH ozel cift; DIGER TUM ALTLAR -> BTC
# (bkz. correlated_symbol). Alt->BTC eslemesi BTC'nin ETH referansini
# ezmemek icin tek yonlu tutulur.
_SMT_BTC = "BTC-USDT"
_SMT_PAIRS: list[tuple[str, str]] = [
    (_SMT_BTC, "ETH-USDT"),                                # kripto majors
    ("NCSINASDAQ1002USD-USDT", "NCSISP5002USD-USDT"),      # US100 <-> US500
    ("NCCO1OILWTI2USD-USDT", "NCCO1OILBRENT2USD-USDT"),    # OILWTI <-> OILBRENT
    ("NCCOGOLD2USD-USDT", "NCCOXAG2USD-USDT"),             # XAUUSD <-> XAGUSD
    ("NCFXEUR2USD-USDT", "NCFXGBP2USD-USDT"),              # EURUSD <-> GBPUSD
    ("NCFXAUD2USD-USDT", "NCFXNZD2USD-USDT"),              # AUDUSD <-> NZDUSD
    ("NCFXEUR2JPY-USDT", "NCFXGBP2JPY-USDT"),              # EURJPY <-> GBPJPY
    ("NCFXAUD2JPY-USDT", "NCFXNZD2JPY-USDT"),              # AUDJPY <-> NZDJPY (risk-on JPY)
    ("NCFXUSD2JPY-USDT", "NCFXUSD2CHF-USDT"),              # USDJPY <-> USDCHF (USD gucu)
    ("NCFXEUR2CHF-USDT", "NCFXGBP2CHF-USDT"),              # EURCHF <-> GBPCHF (CHF quote)
    ("NCFXEUR2NZD-USDT", "NCFXGBP2NZD-USDT"),              # EURNZD <-> GBPNZD (NZD quote, 30.10)
    ("NCFXEUR2CAD-USDT", "NCFXGBP2CAD-USDT"),              # EURCAD <-> GBPCAD (CAD quote, 30.10)
]

SMT_CORRELATION: dict[str, str] = {}
for _a, _b in _SMT_PAIRS:
    SMT_CORRELATION[_a] = _b
    SMT_CORRELATION[_b] = _a


def correlated_symbol(bingx_symbol: str) -> str | None:
    """SMT icin korele parite.

    - Acik ciftler (BTC<->ETH, FX/metal/endeks/petrol): SMT_CORRELATION
    - Diger tum kripto altlar: BTC (tek yon; BTC tarafinda ETH kalir)
    - Eslesme yoksa None
    """
    if bingx_symbol in SMT_CORRELATION:
        return SMT_CORRELATION[bingx_symbol]
    if bingx_symbol in _CRYPTO_SYMBOL_SET and bingx_symbol != _SMT_BTC:
        return _SMT_BTC
    return None


def to_display_symbol(raw_symbol: str) -> str:
    """BingX ham sembolunu DB/UI adina cevir."""
    if raw_symbol in DISPLAY_NAMES:
        display = DISPLAY_NAMES[raw_symbol]
    else:
        # Kripto: "BTC-USDT" → "BTCUSDT"
        display = raw_symbol.replace("-", "")
    # Kripto perpetual pariteleri UI/DB'de ".P" ile gosterilir.
    if raw_symbol in _CRYPTO_SYMBOL_SET and not display.endswith(".P"):
        display = f"{display}.P"
    return display


# DB'deki temiz isimden → (BingX sembolu, market) geri donus
_REVERSE_DISPLAY: dict[str, tuple[str, str]] = {}
for _market, _symbols in SYMBOLS_BY_MARKET.items():
    for _sym in _symbols:
        _REVERSE_DISPLAY[to_display_symbol(_sym)] = (_sym, _market)


def from_display_symbol(db_symbol: str) -> tuple[str, str]:
    """DB sembolunden (bingx_symbol, market) dondur."""
    if db_symbol in _REVERSE_DISPLAY:
        return _REVERSE_DISPLAY[db_symbol]
    # Bilinmeyen kripto: "BTCUSDT.P" → "BTC-USDT"
    normalized = db_symbol.upper().strip()
    if normalized.endswith(".P"):
        normalized = normalized[:-2]
    if normalized.endswith("USDT"):
        base = normalized[:-4]
        return f"{base}-USDT", "crypto"
    return normalized, "crypto"


def market_of(bingx_symbol: str) -> str:
    return MARKET_BY_SYMBOL.get(bingx_symbol, "crypto")


# ──────────────────── Gun bazli aktif market secimi ────────────────────


def is_weekend() -> bool:
    return datetime.now(timezone.utc).weekday() >= 5


def get_active_markets() -> dict[str, list[str]]:
    """4H-15M evreni: kripto (7 gun) + tum global marketler (haftaici).

    Global pariteler once 4H'te kapaliydi: BingX'in 4H mumlari UTC gece
    yarisina hizali, gercek FX mumu ise 17:00 NY'ye. Artik bu semboller icin
    4H serisi 1H'ten NY-hizali sentezleniyor (`app/session.py`), o yuzden
    hepsi acik.
    """
    active: dict[str, list[str]] = {"crypto": _CRYPTO}
    if not is_weekend():
        active["metal"] = SYMBOLS_BY_MARKET["metal"]
        active["oil"] = SYMBOLS_BY_MARKET["oil"]
        active["index"] = SYMBOLS_BY_MARKET["index"]
        active["fx"] = SYMBOLS_BY_MARKET["fx"]
    return active


def get_active_symbols_flat() -> list[str]:
    """Gun bazli aktif tum BingX sembollerini tek listede dondur."""
    result: list[str] = []
    for syms in get_active_markets().values():
        result.extend(syms)
    return result


def _d1h_crypto() -> list[str]:
    """1D kripto listesi: BTC + ETH, 11.11'den beri + 4H altcoinleri (sira korunur, tekrar yok)."""
    if not D1_ALTS_ENABLED:
        return list(_D1H_CRYPTO)
    return list(dict.fromkeys(_D1H_CRYPTO + list(SYMBOLS_BY_MARKET["crypto"])))


def get_d1h_markets() -> dict[str, list[str]]:
    """1D-1H CRT evreni: kripto BTC+ETH + (11.11) altcoinler; global marketler 4H ile ayni.

    Hafta sonu yalnizca kripto (FX/metal/endeks/petrol kapali).
    """
    active: dict[str, list[str]] = {"crypto": _d1h_crypto()}
    if not is_weekend():
        active["metal"] = SYMBOLS_BY_MARKET["metal"]
        active["oil"] = SYMBOLS_BY_MARKET["oil"]
        active["index"] = SYMBOLS_BY_MARKET["index"]
        active["fx"] = SYMBOLS_BY_MARKET["fx"]
    return active


def get_d1h_symbols_flat() -> list[str]:
    """1D-1H CRT icin gun bazli BingX sembolleri."""
    result: list[str] = []
    for syms in get_d1h_markets().values():
        result.extend(syms)
    return result


_W1_ALL: set[str] = set(_D1H_CRYPTO)
for _m in ("metal", "oil", "index", "fx"):
    _W1_ALL.update(SYMBOLS_BY_MARKET[_m])
_D1H_ALL: set[str] = set(_W1_ALL) | (set(SYMBOLS_BY_MARKET["crypto"]) if D1_ALTS_ENABLED else set())


def is_d1h_symbol(bingx_symbol: str) -> bool:
    return bingx_symbol in _D1H_ALL


def is_d1_alt(bingx_symbol: str) -> bool:
    """11.11: 1D'ye eklenen altcoin (BTC/ETH ve kripto-disi degil)."""
    return bingx_symbol in _D1H_ALL and bingx_symbol not in _W1_ALL


# 1W-4H evreni (28.09): BTC/ETH + FX/metal/endeks/petrol, altcoin yok. 11.11'e kadar 1D-1H ile ayniydi (alias);
# 1D altcoinleri alinca ayrildi -- 1W ve S/D 1H / 15m (is_w1_symbol, get_h1_5m_symbols) bu listede kalir.
def get_w1_markets() -> dict[str, list[str]]:
    active: dict[str, list[str]] = {"crypto": list(_D1H_CRYPTO)}
    if not is_weekend():
        for m in ("metal", "oil", "index", "fx"):
            active[m] = SYMBOLS_BY_MARKET[m]
    return active


def get_w1_symbols_flat() -> list[str]:
    out: list[str] = []
    for syms in get_w1_markets().values():
        out.extend(syms)
    return out


def is_w1_symbol(bingx_symbol: str) -> bool:
    return bingx_symbol in _W1_ALL


# Kripto-disi (FX/metal/endeks/petrol) semboller: gercek piyasa seansina tabi,
# BingX'in 7/24 sentetik kontratindan farkli. HTF mumlari 1H'ten NY-hizali
# sentezlenir ve olu seans (Cuma 17:00 -> Pazar 17:00 NY) barlari elenir.
_SESSION_SYMBOLS: set[str] = set()
for _m in ("metal", "oil", "index", "fx"):
    _SESSION_SYMBOLS.update(SYMBOLS_BY_MARKET[_m])


def is_session_symbol(bingx_symbol: str) -> bool:
    """Sembol FX seans takvimine tabi mi? (kripto degil)"""
    return bingx_symbol in _SESSION_SYMBOLS


def session_symbols() -> list[str]:
    """Seans takvimine tabi tum semboller (gun/evren farketmeksizin)."""
    return sorted(_SESSION_SYMBOLS)


# 1H-5M CRT: XAU, EURUSD, Nasdaq (US100), BTC.
# SMT esleri CRT degil; 5M abone edilir (XAG, GBPUSD, US500, ETH).
_H1_CRT: list[str] = [
    "NCCOGOLD2USD-USDT",       # XAUUSD
    "NCFXEUR2USD-USDT",        # EURUSD
    "NCSINASDAQ1002USD-USDT",  # US100
    "BTC-USDT",
]
_H1_CRT_SET = set(_H1_CRT)
_H1_SMT_EXTRA: list[str] = [
    "NCCOXAG2USD-USDT",        # XAU SMT
    "NCFXGBP2USD-USDT",        # EUR SMT
    "NCSISP5002USD-USDT",      # US100 SMT
    "ETH-USDT",                # BTC SMT
]


def _h1_open_now(bingx_symbol: str) -> bool:
    """FX/metal/endeks hafta sonu kapali; kripto 7 gun."""
    if not is_weekend():
        return True
    return MARKET_BY_SYMBOL.get(bingx_symbol, "crypto") == "crypto"


def get_h1_symbols_flat() -> list[str]:
    """1H-5M CRT evreni. Hafta sonu yalnizca BTC. Strateji kapaliyken (28.09) bos."""
    if not H1_5M_ENABLED:
        return []
    return [s for s in _H1_CRT if _h1_open_now(s)]


def get_h1_5m_symbols() -> list[str]:
    """5M WS/bootstrap: CRT + SMT esleri. Hafta sonu BTC+ETH. Strateji kapaliyken bos.

    03.11: 1H CRT kapaliyken S/D 1H olcumu icin 1D evreni (SD_5M_ENABLED) -- liste 1h ile ayni, olu seans / hafta sonu
    kurallari `get_d1h_markets`'ten gelir (spot FX'e olu seansta istek atilmaz)."""
    if not H1_5M_ENABLED:
        return list(get_w1_symbols_flat()) if SD_5M_ENABLED else []   # 11.11: 1D'nin altcoinleri S/D 1H'ye girmez
    out: list[str] = []
    seen: set[str] = set()
    for s in _H1_CRT + _H1_SMT_EXTRA:
        if not _h1_open_now(s) or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def is_h1_symbol(bingx_symbol: str) -> bool:
    return bingx_symbol in _H1_CRT_SET


def get_h1_markets() -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for s in get_h1_symbols_flat():
        result.setdefault(market_of(s), []).append(s)
    return result


# ──────────────────── Timeframe eslemesi ────────────────────

# Uygulama timeframe'i → BingX interval (native destekli)
_TIMEFRAME_MAP: dict[str, str] = {
    "5m": "5m",
    "15m": "15m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}


def to_bingx_interval(timeframe: str) -> str:
    if timeframe not in _TIMEFRAME_MAP:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    return _TIMEFRAME_MAP[timeframe]


# ──────────────────── OHLCV (REST bootstrap) ────────────────────

_KLINES_PATH = "/openApi/swap/v3/quote/klines"


def _klines_to_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    records = []
    for r in rows:
        records.append({
            "timestamp": pd.to_datetime(int(r["time"]), unit="ms", utc=True),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r.get("volume", 0.0)),
        })
    df = pd.DataFrame(records)
    df.set_index("timestamp", inplace=True)
    df.sort_index(inplace=True)
    # Ayni timestamp tekrar gelirse sonuncuyu koru.
    df = df[~df.index.duplicated(keep="last")]
    return df


# 21.10: hiz siniri kodlari -- yalniz bunlar bekleyip tekrar denenir (hatali istek degil, "yavasla").
_RATE_LIMIT_CODES = (100410,)
_RATE_LIMIT_BACKOFF_SEC = (3.0, 8.0)


async def fetch_ohlcv(
    symbol: str,
    timeframe: str = "4h",
    limit: int = 50,
    since_ms: int | None = None,
    client: httpx.AsyncClient | None = None,
) -> pd.DataFrame:
    """BingX REST ile OHLCV cek (bootstrap / reconciliation icin).

    `symbol` BingX ham sembolu (or. "BTC-USDT", "NCFXEUR2USD-USDT").
    """
    interval = to_bingx_interval(timeframe)
    params: dict[str, object] = {
        "symbol": symbol,
        "interval": interval,
        "limit": max(1, min(int(limit), 1000)),
    }
    if since_ms is not None:
        params["startTime"] = int(since_ms)

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(base_url=BINGX_REST_BASE, timeout=15.0)
    try:
        for attempt in range(len(_RATE_LIMIT_BACKOFF_SEC) + 1):
            try:
                resp = await client.get(_KLINES_PATH, params=params)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as e:
                log.warning("BingX kline fetch failed for %s %s: %s", symbol, timeframe, e)
                return _error_frame("http")
            code = payload.get("code")
            if code in _RATE_LIMIT_CODES and attempt < len(_RATE_LIMIT_BACKOFF_SEC):
                # 21.10: 100410 = hiz siniri ("请稍后重试", sonra tekrar dene). Restart bootstrap'inda 26 istek
                # bununla bos dondu ve tekrar denenmedigi icin 9 sembol "veri yok" kaldi (1D bos kalan bias'i
                # sessizce bozar). Bekleyip tekrar: IP kilidi (109429) 109415 hatalarini sayiyor, bunu degil.
                wait = _RATE_LIMIT_BACKOFF_SEC[attempt]
                log.info("BingX hiz siniri %s for %s %s -- %.0f sn sonra tekrar (%d)",
                         code, symbol, timeframe, wait, attempt + 1)
                await asyncio.sleep(wait)
                continue
            break
    finally:
        if owns_client:
            await client.aclose()

    if payload.get("code") not in (0, None):
        log.warning("BingX kline error %s for %s %s: %s",
                    payload.get("code"), symbol, timeframe, payload.get("msg"))
        return _error_frame(payload.get("code"))

    rows = payload.get("data") or []
    df = _klines_to_df(rows)
    if limit > 0 and not df.empty:
        df = df.tail(limit)
    return df


def _error_frame(code) -> pd.DataFrame:
    """Hata donusu: bos DataFrame + `attrs["bingx_error"]` -- "pencerede veri yok" ile ayrilsin (29.09).

    Ayrim sart: BingX 15 dk'da 10'dan fazla HATALI istekte IP'yi kilitliyor (109429, mesaj: "over 10
    error code:109415 requests within 900000 ms"), yani hatali istegi tekrarlamak hacimden tehlikeli.
    """
    df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df.attrs["bingx_error"] = code
    return df


_TF_MS = {
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}


async def fetch_ohlcv_deep(
    symbol: str,
    timeframe: str = "1h",
    bars: int = 2100,
    client: httpx.AsyncClient | None = None,
) -> pd.DataFrame:
    """Sayfalayarak derin gecmis cek; tek istek 1000 mumla sinirli.

    Seans sembollerinin 1D serisi 1H'ten sentezlendigi icin gerekli: olu seans
    elendikten sonra 1000 saatlik tek istek yalnizca ~30 islem gunu veriyor,
    oysa `BOOTSTRAP_LIMITS["1d"]` 60 gun istiyor.
    """
    step_ms = _TF_MS.get(timeframe)
    if step_ms is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(base_url=BINGX_REST_BASE, timeout=15.0)
    try:
        end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        cursor = end_ms - int(bars) * step_ms
        frames: list[pd.DataFrame] = []
        partial_err = None   # veri geldikten SONRA hatali sayfa -> seri yarim (29.11)
        # Sonsuz donguye karsi tavan: her sayfa en az 1 mum ilerlemek zorunda.
        for _ in range(int(bars // 1000) + 3):
            if cursor >= end_ms:
                break
            page = await fetch_ohlcv(symbol, timeframe, limit=1000,
                                     since_ms=cursor, client=client)
            if page.empty:
                # Veri geldikten sonra bos sayfa ya da HATA (hafta sonu duraklamasi 109415, IP siniri,
                # ag): eskisi gibi dur -- hatali istegi tekrarlamak IP kilidini tetikler (`_error_frame`).
                if frames or page.attrs.get("bingx_error") is not None:
                    if frames and page.attrs.get("bingx_error") is not None:
                        partial_err = page.attrs.get("bingx_error")
                    break
                # Hatasiz bos ilk sayfa = pencere kontrat listelenmeden once. Eskiden burada da
                # kiriliyordu ve HIC veri donmuyordu: 1W'nin 4400 saatlik ilk bootstrap'inda 6 aydan
                # yeni GBPAUD (09.07) / NZDCAD (02.06) her restart'ta bos kaliyordu (29.09). Atla.
                cursor += 1000 * step_ms
                continue
            frames.append(page)
            last_ms = int(page.index[-1].value // 1_000_000)
            if last_ms <= cursor or last_ms >= end_ms - step_ms:
                break
            cursor = last_ms + step_ms
    finally:
        if owns_client:
            await client.aclose()

    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index().tail(int(bars))
    if partial_err is not None:
        # YARIM SERI (29.11, US100 26.11): sayfalar en eskiden yeniye cekiliyor; sonraki sayfa hata verince elde yalniz
        # ESKI sayfalar kalir (seri gunler once biter). Cagiran bunu store'daki serinin YERINE yazmamali -- 26.11'de
        # `_refresh_1d` yazdi, WS yeni mumlari ekledi, US100'un 1H/4H/1D serisinde 20.11-25.11 bosluk kaldi: bir gun
        # boyunca yanlis 1D bias + bosluk boyunca "ardisik" C1/C2. Isaret: attrs["deep_partial"] + bingx_error.
        df.attrs["deep_partial"] = True
        df.attrs["bingx_error"] = partial_err
        log.warning("Derin cekim yarim kaldi %s %s: %d mum, son %s (hata %s)",
                    symbol, timeframe, len(df), df.index[-1], partial_err)
    return df


def get_all_symbols_flat() -> list[str]:
    """UI'da gosterim icin tum display sembollerini dondur."""
    result = []
    for symbols in SYMBOLS_BY_MARKET.values():
        for sym in symbols:
            result.append(to_display_symbol(sym))
    return result
