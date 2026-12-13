"""BingX USDT-M perpetual emir istemcisi (09.12, kullanici -- TODO 5q). Yalniz app/auto_trader.py kullanir.

Imza (ccxt bingx.py ile dogrulandi; BingX'in resmi dokumani okunamadi -- tmp/tmp_bingx_demo_check.py demo hesapta
her ucu sinar): parametreler + timestamp (ms), anahtar sirasina dizilmis "k=v&..." metni (URL-KODLANMAMIS) uzerinden
HMAC-SHA256 hex; GET/POST/DELETE hepsinde parametreler query string'de (kodlanmis) + "&signature=...", govde bos.
Baslik X-BX-APIKEY. JSON degerli parametreler (stopLoss / takeProfit) ham metinle imzalanir, kodlanarak gonderilir.

Yanit {code, msg, data}; code != 0 hata. Her hata `errors` penceresine yazilir: BingX 15 dk'da 10'dan fazla HATALI
istekte IP'yi kilitliyor (canli veri akisi da durur) -- auto_trader bu sayac esigi gecince islemi kendisi durdurur.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from collections import deque
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

ERROR_WINDOW_SEC = 15 * 60
# 10.12: bilgisayar saati BingX'ten kayinca (uyku / ag degisimi sonrasi) imzali istekler 109400 "timestamp is invalid"
# donuyordu; 5 hata auto trade'i durdurdu, GBPCAD 1D #373 borsaya gitmedi. Zaman damgasi BingX sunucu saatine gore
# (fark 10 dk'da bir ya da 109400'de yeniden olculur) + genis recvWindow.
RECV_WINDOW_MS = 10_000
TIME_SYNC_SEC = 600


class BingXError(Exception):
    def __init__(self, code, msg: str, path: str = ""):
        super().__init__(f"BingX {path} code={code} {msg}")
        self.code = code
        self.msg = msg
        self.path = path


class BingXTradeClient:
    def __init__(self, api_key: str, secret: str, base_url: str, timeout: float = 15.0):
        self.api_key = api_key
        self.secret = secret
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.errors: deque = deque()          # hatali isteklerin zamanlari (monotonic)
        self.requests = 0
        self._specs: dict[str, dict] = {}
        self._specs_at = 0.0
        self.time_offset_ms = 0            # BingX sunucu saati - yerel saat
        self._time_synced_at = None        # monotonic; None = hic olculmedi

    # ── yardimcilar ──
    def recent_errors(self) -> int:
        now = time.monotonic()
        while self.errors and now - self.errors[0] > ERROR_WINDOW_SEC:
            self.errors.popleft()
        return len(self.errors)

    @staticmethod
    def _val(v) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (dict, list)):
            return json.dumps(v, separators=(",", ":"))
        return str(v)

    def _signed_url(self, path: str, params: dict) -> str:
        p = {k: self._val(v) for k, v in params.items() if v is not None}
        p.setdefault("recvWindow", str(RECV_WINDOW_MS))
        p["timestamp"] = str(int(time.time() * 1000) + self.time_offset_ms)
        keys = sorted(p)
        raw = "&".join(f"{k}={p[k]}" for k in keys)
        sig = hmac.new(self.secret.encode(), raw.encode(), hashlib.sha256).hexdigest()
        enc = "&".join(f"{k}={quote(p[k], safe='')}" for k in keys)
        return f"{self.base_url}{path}?{enc}&signature={sig}"

    async def sync_time(self, force: bool = False) -> None:
        """BingX sunucu saati farkini olc (imzasiz, herkese acik uc). Hata sayacina yazmaz; olculemezse eski fark kalir."""
        if not force and self._time_synced_at is not None and time.monotonic() - self._time_synced_at < TIME_SYNC_SEC:
            return
        try:
            t0 = time.time()
            async with httpx.AsyncClient(timeout=self.timeout) as c:
                r = await c.get(f"{self.base_url}/openApi/swap/v2/server/time")
            t1 = time.time()
            server_ms = int(((r.json() or {}).get("data") or {})["serverTime"])
        except Exception as e:
            log.warning("BingX saat olcumu basarisiz: %s: %s", type(e).__name__, e)
            return
        off = server_ms - int((t0 + t1) / 2 * 1000)
        if abs(off - self.time_offset_ms) > 1000:
            log.info("BingX saat farki %+d ms (onceki %+d)", off, self.time_offset_ms)
        self.time_offset_ms = off
        self._time_synced_at = time.monotonic()

    async def _request(self, method: str, path: str, params: dict | None = None, signed: bool = True,
                       _retry: bool = True):
        if signed:
            await self.sync_time()
        url = self._signed_url(path, params or {}) if signed else f"{self.base_url}{path}"
        headers = {"X-BX-APIKEY": self.api_key} if signed else {}
        self.requests += 1
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as c:
                r = await c.request(method, url, headers=headers)
            body = r.json()
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            # Baglanti kurulamadi (DNS / ag yok): istek BingX'e ulasmadi, IP kilidi sayacina yazilmaz
            raise BingXError("http", f"{type(e).__name__}: {e}", path) from e
        except Exception as e:
            self.errors.append(time.monotonic())
            raise BingXError("http", f"{type(e).__name__}: {e}", path) from e
        code = body.get("code") if isinstance(body, dict) else None
        if str(code) != "0":
            msg = (body or {}).get("msg", "") if isinstance(body, dict) else str(body)
            if signed and _retry and "timestamp" in str(msg).lower():
                # Saat kaymis: farki yeniden olc, istegi bir kez tekrarla (hata sayaca yazilmaz)
                await self.sync_time(force=True)
                return await self._request(method, path, params, signed, _retry=False)
            self.errors.append(time.monotonic())
            raise BingXError(code, msg, path)
        return body.get("data")

    # ── herkese acik ──
    async def contract_specs(self, max_age_sec: float = 3600) -> dict[str, dict]:
        """Sembol -> {min_qty, qty_step, qty_prec, price_prec, min_usdt}. Saatte en fazla bir istek."""
        if self._specs and time.monotonic() - self._specs_at < max_age_sec:
            return self._specs
        data = await self._request("GET", "/openApi/swap/v2/quote/contracts", signed=False)
        out = {}
        for c in data or []:
            try:
                qp = int(c.get("quantityPrecision") or 0)
                out[c["symbol"]] = {
                    "min_qty": float(c.get("tradeMinQuantity") or 0),
                    "qty_prec": qp,
                    "qty_step": 10 ** -qp,
                    "price_prec": int(c.get("pricePrecision") or 8),
                    "min_usdt": float(c.get("tradeMinUSDT") or 0),
                    "api_open": bool(c.get("apiStateOpen", True)) if str(c.get("apiStateOpen", "true")).lower() != "false" else False,
                }
            except Exception:
                continue
        self._specs, self._specs_at = out, time.monotonic()
        return out

    # ── hesap ──
    async def balance(self):
        return await self._request("GET", "/openApi/swap/v2/user/balance")

    async def positions(self, symbol: str | None = None) -> list[dict]:
        return await self._request("GET", "/openApi/swap/v2/user/positions", {"symbol": symbol}) or []

    async def open_orders(self, symbol: str | None = None) -> list[dict]:
        data = await self._request("GET", "/openApi/swap/v2/trade/openOrders", {"symbol": symbol})
        if isinstance(data, dict):
            return data.get("orders") or []
        return data or []

    async def get_order(self, symbol: str, order_id: str) -> dict:
        data = await self._request("GET", "/openApi/swap/v2/trade/order", {"symbol": symbol, "orderId": order_id})
        return (data or {}).get("order", data) if isinstance(data, dict) else {}

    async def order_history(self, symbol: str, start_ms: int, end_ms: int | None = None) -> list[dict]:
        data = await self._request("GET", "/openApi/swap/v1/trade/fullOrder",
                                   {"symbol": symbol, "startTime": start_ms, "endTime": end_ms, "limit": 500})
        if isinstance(data, dict):
            return data.get("orders") or []
        return data or []

    async def income(self, symbol: str, income_type: str, start_ms: int, end_ms: int | None = None) -> list[dict]:
        """Hesap hareketleri (13.12): FUNDING_FEE vb.; `income` isaretli (+ alindi / - odendi). Aralik <= 7 gun."""
        data = await self._request("GET", "/openApi/swap/v2/user/income",
                                   {"symbol": symbol, "incomeType": income_type, "startTime": start_ms,
                                    "endTime": end_ms, "limit": 1000})
        return data if isinstance(data, list) else []

    async def position_mode_dual(self) -> bool:
        data = await self._request("GET", "/openApi/swap/v1/positionSide/dual")
        v = (data or {}).get("dualSidePosition") if isinstance(data, dict) else data
        return str(v).lower() == "true"

    async def get_leverage(self, symbol: str) -> dict:
        return await self._request("GET", "/openApi/swap/v2/trade/leverage", {"symbol": symbol}) or {}

    async def set_leverage(self, symbol: str, side: str, leverage: int):
        return await self._request("POST", "/openApi/swap/v2/trade/leverage",
                                   {"symbol": symbol, "side": side, "leverage": int(leverage)})

    async def get_margin_type(self, symbol: str) -> dict:
        return await self._request("GET", "/openApi/swap/v2/trade/marginType", {"symbol": symbol}) or {}

    async def set_margin_isolated(self, symbol: str):
        return await self._request("POST", "/openApi/swap/v2/trade/marginType",
                                   {"symbol": symbol, "marginType": "ISOLATED"})

    # ── emirler ──
    async def place_order(self, **params) -> dict:
        data = await self._request("POST", "/openApi/swap/v2/trade/order", params)
        return (data or {}).get("order", data) if isinstance(data, dict) else {}

    async def cancel_order(self, symbol: str, order_id: str):
        return await self._request("DELETE", "/openApi/swap/v2/trade/order", {"symbol": symbol, "orderId": order_id})

    async def close_symbol_positions(self, symbol: str):
        return await self._request("POST", "/openApi/swap/v2/trade/closeAllPositions", {"symbol": symbol})
