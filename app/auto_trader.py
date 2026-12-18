"""BingX otomatik islem -- uzlastirma dongusu (09.12, kullanici -- TODO 5q).

Motora HIC kanca yok: her AUTO_TRADE_SYNC_SEC'te (30 sn) `signals` tablosundaki 1D sinyalleri borsadaki emir /
pozisyonlarla karsilastirir ve farki kapatir. Restart / kopukluk sonrasi kendiliginden toparlar.

Kurallar (kullanici kararlari 09.12):
- Yalniz AUTO_TRADE_TFS (1d) ve skor >= motorun esigi (13.12'den beri birebir, `min_score_for`; 09.12-13.12 7'ydi). Emir yalniz motor sinyali `waiting_entry`
  iken girilir (limit + bagli SL/TP). Sira PUANA gore (esitlikte RR): yer yoksa daha yuksek puanli sinyal en dusuk puanli
  DOLMAMIS emrin yerini alir (`outranked`, yer acilinca yeniden denenir); acik pozisyon yerinden edilmez.
- Altcoinde ayni setup (TF + yon + C1 + C2 mumu) en fazla `scanner.STRATEGY_CFG[tf]["same_setup_max"]` (1D 1, 17.12'den beri) emir / pozisyon
  (kapanmislar dahil) -- 12.12, kullanici: motorla birebir ayni kural. Kota doluyken yenisi dolmamis en zayif kardesten kesin
  iyiyse (skor, esitlikte RR) onun yerini alir, degilse `same_setup`; dolmus / kapanmis kardes yerinden edilmez. BTC/ETH ve kripto
  disi muaf. (09.12-12.12: anahtar TF + yon + C1, tek emir.)
- Sanal sermaye AUTO_TRADE_CAPITAL ($30) + kapanan islemlerin (PnL - komisyon); risk GUNCEL bakiyenin %3'u.
- En fazla 5 islem (acik pozisyon + bekleyen emir), toplam marj <= bakiyenin %50'si, sembol basina tek islem.
  Sigmayan emir girilmez -> satir `skipped` (no_margin / max_positions / symbol_busy) ve her turda tekrar denenir.
- Izole marj; kaldirac islem basina: likidasyon SL'nin otesinde (1/kaldirac >= stop% + MMR + tampon).
- Motor bekleyen sinyali sildi -> emir iptal. Giris/SL/TP degisti -> iptal + yeniden gir. BE (motor SL'yi girise
  cekti) -> borsadaki SL girise tasinir. Motor `week_close` -> pozisyon market kapatilir.
- Dolum ve cikis BORSANIN gercegi: motor doldu dese de borsada dolmadiysa emir bekler; motor kapanip borsada hala
  dolmamissa iptal. Borsada acik pozisyon motor sinyali silinse de SL/TP'siyle yasar (FX'te Cuma 16:55 NY'de kapatilir).
- 18.12 (kullanici, CFX 1D #411): motor sinyali hic WAITING olmadan AKTIF dogduysa (gecmis dolum / backfill) ya da bot o arada
  calismiyorduysa (durmus / IP whitelist disi) -> MARKET emir + bagli SL/TP, yalniz borsanin anlik fiyatindan RR >= motorun min
  RR'si (2) kaliyorsa, dolumdan sonra en fazla MARKET_LATE_MAX, BE / kismi kar olmamis sinyalde. RR yetmezse `late_rr` ve her turda
  tekrar bakilir (fiyat geri gelirse girer). Yer yoksa (no_margin / max_positions / symbol_busy / same_setup ...) bekleyen
  sinyaldeki gibi her turda tekrar denenir. Boyut market fiyatina gore (risk ayni).
- 15 dk'da 5 hatali istek -> islem kendini durdurur (BingX IP kilidi 10'da; canli veri akisi da ayni IP'de).

Borsadan donen alan adlari ccxt'den; BingX resmi dokumani okunamadi -- tmp/tmp_bingx_demo_check.py demo hesapta
dogrular. Dogrulama (sunucusuz, sahte borsa): tmp/tmp_auto_trade_check.py.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import config
from app.bingx_trade import BingXError, BingXTradeClient
from app.exchange import from_display_symbol, is_session_symbol
from app.models import ExchangeOrder, Signal

log = logging.getLogger(__name__)

MMR = 0.005            # bakim marji orani varsayimi (Faz 0'da borsadan okunacak)
LIQ_BUFFER = 0.003     # likidasyon SL'nin bu kadar otesinde kalsin
DEFAULT_MAX_LEV = 20   # borsa max kaldiraci okunamazsa
MAX_ERRORS = 5         # 15 dk'da bu kadar hatali istek -> dur
RETRY_SKIPS = ("no_margin", "max_positions", "symbol_busy", "replace", "low_score", "outranked", "same_setup", "ip_wait")
MAJORS = ("BTC-USDT", "ETH-USDT")   # ayni yapi kurali yalniz altcoinde
ACTIVE_ROWS = ("pending", "open")
WORKING = "CONTRACT_PRICE"   # SL/TP tetigi son fiyat (motor mumlari son fiyattan)
MARKET_LATE_MAX = timedelta(hours=12)   # 18.12: aktif dogmus sinyale market giris en gec dolumdan bu kadar sonra
MARKET_RETRY_SKIPS = RETRY_SKIPS + ("late_rr",)   # aktif sinyalde market giris bu satirlarda tekrar denenir (yer acilinca da)
FINALIZE_WAIT = timedelta(minutes=10)   # 13.12: cikis emri borsa gecmisinde bu kadar gorunmezse eldekiyle kapat


def _now() -> datetime:
    return datetime.now(timezone.utc)


def net_pnl(r) -> float | None:
    """Borsa net K/Z (13.12): fiyat farki - komisyon (giris + cikis) + funding (isaretli)."""
    if r.pnl_usd is None:
        return None
    return r.pnl_usd - (r.fees_usd or 0.0) + (r.funding_usd or 0.0)


def _naive(dt):
    if dt is None:
        return None
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


@dataclass
class Sizing:
    ok: bool
    reason: str = ""
    qty: float = 0.0
    leverage: int = 0
    margin: float = 0.0
    risk_usd: float = 0.0
    notional: float = 0.0


def size_order(balance: float, risk_pct: float, entry: float, sl: float, spec: dict, max_lev: int) -> Sizing:
    """Saf hesap: miktar (adima asagi yuvarlanir -- risk asla hedefi gecmez), kaldirac, marj."""
    dist = abs(entry - sl)
    if entry <= 0 or dist <= 0 or balance <= 0:
        return Sizing(False, "bad_levels")
    target = balance * risk_pct / 100.0
    step = spec.get("qty_step") or 0.0
    qty = target / dist
    if step > 0:
        qty = math.floor(qty / step + 1e-9) * step
        qty = round(qty, int(spec.get("qty_prec", 8)))
    if qty <= 0 or qty < (spec.get("min_qty") or 0):
        return Sizing(False, "min_size", qty=qty)
    notional = qty * entry
    if notional < (spec.get("min_usdt") or 0):
        return Sizing(False, "min_size", qty=qty, notional=notional)
    stop_frac = dist / entry
    lev_cap = int(1.0 / (stop_frac + MMR + LIQ_BUFFER))
    lev = max(1, min(lev_cap, int(max_lev or DEFAULT_MAX_LEV)))
    return Sizing(True, qty=qty, leverage=lev, margin=notional / lev, risk_usd=qty * dist, notional=notional)


def plan_rr(entry, sl, tp) -> float:
    try:
        return abs(tp - entry) / abs(entry - sl)
    except (TypeError, ZeroDivisionError):
        return 0.0


def rank_of(s: Signal) -> tuple:
    """Emir sirasi: once skor, esitlikte RR (ikisi de yuksek iyi)."""
    return (float(s.bias_score or 0), plan_rr(s.entry_price, s.stop_loss, s.take_profit))


def setup_key_of(s: Signal, bingx_symbol: str) -> str | None:
    """Altcoin ayni setup anahtari: TF | yon | C1 (crt_bar_time) | C2 (purge_time) -- motorun `_same_setup_signal`'i ile
    ayni (12.12; once C2'siz). BTC/ETH ve kripto disi -> None."""
    if (s.market_type or "crypto") != "crypto" or bingx_symbol in MAJORS or s.crt_bar_time is None:
        return None
    c2 = _naive(s.purge_time).isoformat() if s.purge_time is not None else "-"
    return f"{s.timeframe}|{s.direction}|{_naive(s.crt_bar_time).isoformat()}|{c2}"


def same_setup_max(tf: str) -> int:
    """Ayni setup kotasi -- motorla ayni sayi (scanner.STRATEGY_CFG `same_setup_max`)."""
    try:
        from app.scanner import STRATEGY_CFG
        return max(1, int((STRATEGY_CFG.get(tf) or {}).get("same_setup_max", 1)))
    except Exception:
        return 1


def min_score_for(tf: str | None, bingx_symbol: str | None) -> float:
    """Borsaya gitme esigi -- `.env` AUTO_TRADE_MIN_SCORE yoksa motorun kendi sinyal esigi (13.12, birebir)."""
    if config.AUTO_TRADE_MIN_SCORE is not None:
        return float(config.AUTO_TRADE_MIN_SCORE)
    try:
        from app.scanner import STRATEGY_CFG, _min_score_for
        return float(_min_score_for(STRATEGY_CFG.get(tf), tf, bingx_symbol))
    except Exception:
        return 6.0


def _fmt(v: float, prec: int) -> str:
    return f"{v:.{max(0, int(prec))}f}"


def _ny_friday_close_near(now: datetime) -> bool:
    from app.session import NY
    ny = now.astimezone(NY)
    return ny.weekday() == 4 and (ny.hour, ny.minute) >= (16, 55)


class AutoTrader:
    def __init__(self):
        self.client: BingXTradeClient | None = None
        self.paused = False
        self.pause_reason = ""
        self.last_sync: datetime | None = None
        self.last_error = ""
        self.last_summary: dict = {}
        self.exchange_balance = None
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self._dual: bool | None = None
        self._isolated: set[str] = set()
        self._lev_set: dict[tuple, int] = {}
        self._max_lev: dict[str, int] = {}
        self._finalize_wait: dict[int, datetime] = {}   # cikis emri gecmiste gorunmeyen satir -> ilk deneme

    # ── durum ──
    @property
    def configured(self) -> bool:
        return bool(config.BINGX_API_KEY and config.BINGX_API_SECRET)

    @property
    def enabled(self) -> bool:
        return config.AUTO_TRADE_ENABLED and self.configured

    def base_url(self) -> str:
        return config.BINGX_TRADE_BASE_DEMO if config.AUTO_TRADE_DEMO else config.BINGX_TRADE_BASE_LIVE

    def get_client(self) -> BingXTradeClient:
        if self.client is None:
            self.client = BingXTradeClient(config.BINGX_API_KEY, config.BINGX_API_SECRET, self.base_url())
        return self.client

    def pause(self, reason: str):
        if not self.paused:
            log.warning("AUTO TRADE DURDU: %s", reason)
        self.paused, self.pause_reason = True, reason

    def resume(self):
        self.paused, self.pause_reason = False, ""
        log.info("AUTO TRADE DEVAM")

    # ── dongu ──
    async def start(self):
        if not self.enabled or self._task is not None:
            return
        self._task = asyncio.create_task(self._loop(), name="auto-trader")
        log.info("AUTO TRADE basladi (%s, %s, sermaye $%.2f, risk %%%.1f)", "DEMO" if config.AUTO_TRADE_DEMO else "CANLI",
                 ",".join(config.AUTO_TRADE_TFS), config.AUTO_TRADE_CAPITAL, config.AUTO_TRADE_RISK_PCT)

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    async def _loop(self):
        from app.database import async_session
        await asyncio.sleep(60)   # acilista bootstrap REST'iyle yarismasin
        while True:
            try:
                client = self.get_client()
                # 18.12: IP whitelist disi (VPN) -> tur atlanir; IP_PROBE_SEC'te bir tek istekle denenir, izinliyse tur doner
                if not self.paused and (not client.ip_blocked or (client.ip_probe_due() and await client.probe_ip())):
                    async with async_session() as db:
                        await self.sync_once(db, client)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                log.exception("AUTO TRADE senkron hatasi")
            await asyncio.sleep(max(10, config.AUTO_TRADE_SYNC_SEC))

    # ── hesap ──
    @staticmethod
    async def virtual_balance(db: AsyncSession) -> float:
        rows = (await db.execute(select(ExchangeOrder.pnl_usd, ExchangeOrder.fees_usd, ExchangeOrder.funding_usd)
                                 .where(ExchangeOrder.status == "closed"))).all()
        return config.AUTO_TRADE_CAPITAL + sum((p or 0.0) - (f or 0.0) + (fu or 0.0) for p, f, fu in rows)

    @staticmethod
    def _fail(client: BingXTradeClient, reason: str) -> tuple[str, str]:
        """Emir adimi basarisiz: IP whitelist disiysa (VPN) kalici hata degil, IP donunce tekrar denenir."""
        return ("skipped", "ip_wait") if getattr(client, "ip_blocked", False) else ("error", reason)

    async def _guard(self, client: BingXTradeClient) -> bool:
        if getattr(client, "ip_blocked", False):
            return False
        if client.recent_errors() >= MAX_ERRORS:
            self.pause(f"15 dk'da {client.recent_errors()} hatali istek (IP kilidi korumasi)")
            return False
        return True

    async def _call(self, client, coro, row: ExchangeOrder | None = None, what: str = ""):
        try:
            return await coro
        except BingXError as e:
            self.last_error = str(e)
            if row is not None:
                row.last_error = f"{what}: {e.code} {e.msg}"[:300]
            log.warning("AUTO TRADE %s hatasi: %s", what, e)
            await self._guard(client)
            return None

    async def _rekey_once(self, db: AsyncSession) -> None:
        """12.12: setup_key'e C2 girdi -- eski (TF|yon|C1) anahtarli satirlari sinyalinden bir kez yeniden yaz; yoksa
        acik / kapanmis eski kardesler kotada sayilmazdi. Sinyali silinmis satira dokunulmaz."""
        if getattr(self, "_rekeyed", False):
            return
        rows = (await db.execute(select(ExchangeOrder).where(ExchangeOrder.setup_key.is_not(None)))).scalars().all()
        for r in rows:
            if str(r.setup_key).count("|") >= 3:
                continue
            sig = await db.get(Signal, r.signal_id)
            if sig is not None:
                r.setup_key = setup_key_of(sig, r.bingx_symbol)
        await db.commit()
        self._rekeyed = True

    # ── ana tur ──
    async def sync_once(self, db: AsyncSession, client: BingXTradeClient, now: datetime | None = None) -> dict:
        async with self._lock:
            now = now or _now()
            await self._rekey_once(db)
            summary = {"placed": 0, "cancelled": 0, "filled": 0, "closed": 0, "be": 0, "skipped": 0}
            if not await self._guard(client):
                return summary
            if self._dual is None:
                try:
                    self._dual = await client.position_mode_dual()
                except BingXError as e:
                    self.last_error = str(e)
                    await self._guard(client)
                    return summary
            await self._refinance_once(db, client)
            specs = await self._call(client, client.contract_specs(), what="contracts") or {}
            orders = await self._call(client, client.open_orders(), what="openOrders")
            positions = await self._call(client, client.positions(), what="positions")
            if orders is None or positions is None:
                return summary
            open_ids = {str(o.get("orderId")) for o in orders}

            rows = list((await db.execute(select(ExchangeOrder).where(
                ExchangeOrder.status.in_(ACTIVE_ROWS + ("skipped",))))).scalars().all())
            sig_ids = {r.signal_id for r in rows}
            tfs = tuple(config.AUTO_TRADE_TFS)
            sigs = list((await db.execute(select(Signal).where(
                Signal.timeframe.in_(tfs), Signal.status.in_(("waiting_entry", "active"))))).scalars().all())
            sig_by_id = {s.id: s for s in sigs}
            if sig_ids - set(sig_by_id):
                extra = (await db.execute(select(Signal).where(Signal.id.in_(sig_ids - set(sig_by_id))))).scalars().all()
                sig_by_id.update({s.id: s for s in extra})

            for r in rows:
                if r.status == "pending":
                    await self._sync_pending(db, client, r, sig_by_id.get(r.signal_id), open_ids, positions, specs, summary)
                elif r.status == "open":
                    await self._sync_open(db, client, r, sig_by_id.get(r.signal_id), orders, positions, specs, now, summary)

            # Yeni emirler
            known = {r.signal_id: r for r in (await db.execute(select(ExchangeOrder))).scalars().all()}
            for s in sorted(sigs, key=lambda x: (rank_of(x), -((_naive(x.created_at) or datetime.min).timestamp())), reverse=True):
                r = known.get(s.id)
                market = s.status == "active"
                if market:
                    if not self._market_candidate(s, r, now):
                        continue
                elif s.status != "waiting_entry":
                    continue
                elif r is not None and not (r.status == "skipped" and r.skip_reason in RETRY_SKIPS):
                    continue
                if not await self._guard(client):
                    break
                await self._try_place(db, client, s, r, specs, summary, now, market=market)

            # Motor R'si (kapanmis sinyaller)
            for r in (await db.execute(select(ExchangeOrder).where(
                    ExchangeOrder.status == "closed", ExchangeOrder.engine_r.is_(None)))).scalars().all():
                s = sig_by_id.get(r.signal_id) or await db.get(Signal, r.signal_id)
                if s is not None and s.status not in ("waiting_entry", "active", "pending_cisd") and s.rr_value is not None:
                    r.engine_r = float(s.rr_value)

            await db.commit()
            self.last_sync, self.last_summary = now, summary
            return summary

    # ── yeni emir ──
    @staticmethod
    def _market_candidate(s: Signal, r, now: datetime) -> bool:
        """18.12: aktif sinyale market giris adayi mi? Borsada hic emri yok (ya da tekrar denenen skip: IP / RR / yer), dolum taze,
        motor BE / kismi kar almamis."""
        if r is not None and not (r.status == "skipped" and r.skip_reason in MARKET_RETRY_SKIPS):
            return False
        filled = _naive(s.entry_filled_time)
        if filled is None or _naive(now) - filled > MARKET_LATE_MAX:
            return False
        if s.partial_time is not None or s.initial_stop_loss is None or s.stop_loss is None:
            return False
        return abs(s.stop_loss - s.initial_stop_loss) <= abs(s.initial_stop_loss) * 1e-9

    async def _try_place(self, db, client, s: Signal, row, specs, summary, now, market: bool = False):
        bsym, _ = from_display_symbol(s.symbol)
        if row is None:
            row = ExchangeOrder(signal_id=s.id, symbol=s.symbol, bingx_symbol=bsym, timeframe=s.timeframe,
                                direction=s.direction, demo=config.AUTO_TRADE_DEMO, status="skipped", created_at=now)
            db.add(row)

        def skip(reason):
            if row.skip_reason == "outranked" and reason in ("max_positions", "no_margin", "same_setup"):
                reason = "outranked"   # yerinden edilen emir yer bulana kadar bu etiketi korur (karsilastirma sayfasi)
            if row.skip_reason != reason or row.status != "skipped":
                log.info("AUTO SKIP: %s %s #%s %s", s.symbol, s.direction, s.id, reason)
            row.status, row.skip_reason, row.updated_at = "skipped", reason, now
            summary["skipped"] += 1

        row.score = float(s.bias_score) if s.bias_score is not None else None
        row.rr = plan_rr(s.entry_price, s.stop_loss, s.take_profit)
        row.setup_key = setup_key_of(s, bsym)
        if (s.bias_score or 0) < min_score_for(s.timeframe, bsym):
            return skip("low_score")
        spec = specs.get(bsym)
        if spec is None or not spec.get("api_open", True):
            return skip("symbol_missing")
        if s.entry_price is None or s.stop_loss is None or s.take_profit is None:
            return skip("bad_levels")
        active = list((await db.execute(select(ExchangeOrder).where(ExchangeOrder.status.in_(ACTIVE_ROWS)))).scalars().all())
        if any(a.bingx_symbol == bsym for a in active):
            return skip("symbol_busy")
        entry = s.entry_price
        if market:
            if is_session_symbol(bsym) and _ny_friday_close_near(now):
                return skip("late_rr")
            px = await self._call(client, client.ticker_price(bsym), what="price")
            if not px:
                return skip("late_rr")
            from app.scanner import _min_rr_for_market
            sign = 1 if s.direction == "LONG" else -1
            risk, reward = sign * (px - s.stop_loss), sign * (s.take_profit - px)
            rr_now = reward / risk if risk > 0 and reward > 0 else 0.0
            if rr_now < _min_rr_for_market(s.market_type):
                if row.skip_reason != "late_rr":
                    log.info("AUTO MARKET BEKLE: %s %s #%s fiyat %s RR %.2f < %.1f", s.symbol, s.direction, s.id, px,
                             rr_now, _min_rr_for_market(s.market_type))
                return skip("late_rr")
            entry = px
        balance = await self.virtual_balance(db)
        if bsym not in self._max_lev:
            lv = await self._call(client, client.get_leverage(bsym), what="getLeverage") or {}
            key = "maxLongLeverage" if s.direction == "LONG" else "maxShortLeverage"
            try:
                self._max_lev[bsym] = int(float(lv.get(key) or lv.get("maxLeverage") or DEFAULT_MAX_LEV))
            except (TypeError, ValueError):
                self._max_lev[bsym] = DEFAULT_MAX_LEV
        sz = size_order(balance, config.AUTO_TRADE_RISK_PCT, entry, s.stop_loss, spec, self._max_lev[bsym])
        if not sz.ok:
            return skip(sz.reason)
        # Yer: 5 islem + marj siniri. Sigmiyorsa daha dusuk puanli DOLMAMIS emirleri (en dusuk once) yerinden etmeyi planla;
        # once plan, sonra iptal -- plan tutmazsa hicbir emre dokunulmaz.
        cap = balance * config.AUTO_TRADE_MAX_MARGIN_PCT / 100.0
        my_rank = rank_of(s)
        keep, out = list(active), []
        if row.setup_key:
            # 12.12: kota motorla ayni (1D 3; dolmamis + acik + kapanmis kardesler). Doluysa dolmamis en zayif kardes
            # bundan kesin zayifsa yerini al (asagida iptal), degilse same_setup.
            twins = [a for a in active if a.setup_key == row.setup_key]
            done = len((await db.execute(select(ExchangeOrder.id).where(
                ExchangeOrder.setup_key == row.setup_key, ExchangeOrder.status == "closed"))).all())
            if len(twins) + done >= same_setup_max(s.timeframe):
                weak = sorted((a for a in twins if a.status == "pending" and (a.score or 0, a.rr or 0) < my_rank),
                              key=lambda a: (a.score or 0, a.rr or 0))
                if not weak:
                    return skip("same_setup")   # kota dolu: kardesler dolmus/kapanmis ya da puani bundan iyi
                keep.remove(weak[0])
                out.append(weak[0])
        victims = sorted((a for a in keep if a.status == "pending" and (a.score or 0, a.rr or 0) < my_rank),
                         key=lambda a: (a.score or 0, a.rr or 0))
        while len(keep) >= config.AUTO_TRADE_MAX_POSITIONS or sum(a.margin or 0 for a in keep) + sz.margin > cap:
            if not victims:
                return skip("max_positions" if len(keep) >= config.AUTO_TRADE_MAX_POSITIONS else "no_margin")
            v = victims.pop(0)
            keep.remove(v)
            out.append(v)
        for v in out:
            if await self._call(client, client.cancel_order(v.bingx_symbol, v.order_id), v, "outrank cancel") is None:
                return skip("no_margin")
            v.status, v.skip_reason, v.order_id, v.updated_at = "skipped", "outranked", None, now
            summary["cancelled"] += 1
            log.info("AUTO OUTRANK: %s #%s (skor %s) -> yerine %s #%s (skor %s)", v.symbol, v.signal_id, v.score,
                     s.symbol, s.id, s.bias_score)

        side_pos = (s.direction if self._dual else "BOTH")
        if bsym not in self._isolated:
            # once oku: zaten izoleyse yazma (gereksiz istek hata sayacina yazilmasin)
            mt = await self._call(client, client.get_margin_type(bsym), row, "getMarginType") or {}
            if str(mt.get("marginType", "")).upper() != "ISOLATED":
                if await self._call(client, client.set_margin_isolated(bsym), row, "marginType") is None:
                    row.status, row.skip_reason = self._fail(client, "margin_type")
                    return
            self._isolated.add(bsym)
        if self._lev_set.get((bsym, side_pos)) != sz.leverage:
            if await self._call(client, client.set_leverage(bsym, side_pos, sz.leverage), row, "leverage") is None:
                row.status, row.skip_reason = self._fail(client, "leverage")
                return
            self._lev_set[(bsym, side_pos)] = sz.leverage

        pp = spec.get("price_prec", 8)
        cid = f"tr{s.id}t{int(now.timestamp())}"   # yeniden girislerde benzersiz
        side = "BUY" if s.direction == "LONG" else "SELL"
        lim = {} if market else {"price": _fmt(s.entry_price, pp), "timeInForce": "GTC"}
        params = dict(symbol=bsym, side=side, positionSide=side_pos, type="MARKET" if market else "LIMIT",
                      quantity=_fmt(sz.qty, spec.get("qty_prec", 8)), clientOrderId=cid, **lim,
                      stopLoss={"type": "STOP_MARKET", "stopPrice": float(_fmt(s.stop_loss, pp)), "workingType": WORKING},
                      takeProfit={"type": "TAKE_PROFIT_MARKET", "stopPrice": float(_fmt(s.take_profit, pp)), "workingType": WORKING})
        o = await self._call(client, client.place_order(**params), row, "order")
        if o is None:
            row.status, row.skip_reason = self._fail(client, "order")
            return
        row.status, row.skip_reason = "pending", None
        row.order_id = str(o.get("orderId") or "")
        row.client_order_id = cid
        row.entry_price, row.stop_loss, row.initial_stop_loss, row.take_profit = (
            entry, s.stop_loss, s.stop_loss, s.take_profit)
        row.qty, row.leverage, row.margin, row.risk_usd = sz.qty, sz.leverage, sz.margin, sz.risk_usd
        row.balance_at_order, row.last_error, row.updated_at = balance, None, now
        summary["placed"] += 1
        log.info("AUTO ORDER: %s %s #%s %s %s SL %s TP %s qty %s %dx marj $%.2f risk $%.2f", s.symbol, s.direction,
                 s.id, "market" if market else "limit", _fmt(entry, pp), s.stop_loss, s.take_profit, params["quantity"], sz.leverage, sz.margin, sz.risk_usd)

    # ── bekleyen emir ──
    async def _sync_pending(self, db, client, r: ExchangeOrder, s, open_ids, positions, specs, summary):
        now = _now()
        if r.order_id and r.order_id in open_ids:
            reason = None
            if s is None:
                reason = "signal_deleted"
            elif s.status not in ("waiting_entry", "active"):
                reason = "engine_closed_unfilled"
            elif s.status == "waiting_entry" and self._levels_changed(r, s, specs):
                reason = "levels_changed"
            if reason is None:
                return
            if await self._call(client, client.cancel_order(r.bingx_symbol, r.order_id), r, "cancel") is None:
                return
            summary["cancelled"] += 1
            log.info("AUTO CANCEL: %s %s #%s %s", r.symbol, r.direction, r.signal_id, reason)
            if reason == "levels_changed":
                # yeniden gir (ayni satir; yeni turda _try_place yeni seviyelerle girer)
                r.status, r.skip_reason, r.order_id, r.updated_at = "skipped", "replace", None, now
            else:
                r.status, r.exit_reason, r.closed_at, r.updated_at = "cancelled", reason, now, now
            return
        # Emir defterde yok: doldu mu?
        pos = self._find_position(r, positions)
        o = await self._call(client, client.get_order(r.bingx_symbol, r.order_id), r, "order?") if r.order_id else None
        status = str((o or {}).get("status", "")).upper()
        if pos is not None or status in ("FILLED", "PARTIALLY_FILLED"):
            r.status = "open"
            r.fill_price = float((o or {}).get("avgPrice") or (pos or {}).get("avgPrice") or r.entry_price)
            ut = (o or {}).get("updateTime")
            r.filled_at = datetime.fromtimestamp(int(ut) / 1000, timezone.utc) if ut else now
            r.updated_at = now
            summary["filled"] += 1
            log.info("AUTO FILL: %s %s #%s @ %s", r.symbol, r.direction, r.signal_id, r.fill_price)
            if pos is None:   # dolup ayni turda kapanmis olabilir
                await self._finalize(client, r, now, summary)
        elif status in ("CANCELLED", "CANCELED", "EXPIRED"):
            r.status, r.exit_reason, r.closed_at, r.updated_at = "cancelled", "exchange_cancelled", now, now
            log.warning("AUTO: %s #%s emri borsada iptal edilmis", r.symbol, r.signal_id)

    def _levels_changed(self, r, s, specs) -> bool:
        pp = (specs.get(r.bingx_symbol) or {}).get("price_prec", 8)
        tick = 10 ** -pp
        return any(abs((a or 0) - (b or 0)) > tick / 2 for a, b in (
            (r.entry_price, s.entry_price), (r.initial_stop_loss, s.stop_loss), (r.take_profit, s.take_profit)))

    def _find_position(self, r, positions):
        for p in positions or []:
            if p.get("symbol") != r.bingx_symbol:
                continue
            try:
                amt = float(p.get("positionAmt") or 0)
            except (TypeError, ValueError):
                continue
            if amt == 0:
                continue
            ps = str(p.get("positionSide") or "BOTH").upper()
            if ps in ("LONG", "SHORT"):
                if ps == r.direction:
                    return p
            elif (amt > 0) == (r.direction == "LONG"):
                return p
        return None

    # ── acik pozisyon ──
    async def _sync_open(self, db, client, r: ExchangeOrder, s, orders, positions, specs, now, summary):
        pos = self._find_position(r, positions)
        if pos is None:
            await self._finalize(client, r, now, summary)
            return
        self._finalize_wait.pop(r.id, None)
        close_reason = None
        if s is not None and s.status not in ("waiting_entry", "active") and s.exit_reason == "week_close":
            close_reason = "week_close"
        elif is_session_symbol(r.bingx_symbol) and _ny_friday_close_near(now):
            close_reason = "week_close"
        if close_reason:
            if await self._call(client, client.close_symbol_positions(r.bingx_symbol), r, "close") is not None:
                r.exit_reason = close_reason
                log.info("AUTO CLOSE: %s %s #%s %s", r.symbol, r.direction, r.signal_id, close_reason)
            return
        # BE: motor SL'yi girise cekti
        if (s is not None and s.status == "active" and s.stop_loss is not None and s.entry_price is not None
                and abs(s.stop_loss - s.entry_price) <= abs(s.entry_price) * 1e-9 and r.sl_moved_at is None):
            await self._move_sl(client, r, s.stop_loss, orders, specs, now, summary)

    async def _move_sl(self, client, r, new_sl, orders, specs, now, summary):
        spec = specs.get(r.bingx_symbol) or {}
        pp = spec.get("price_prec", 8)
        closing = "SELL" if r.direction == "LONG" else "BUY"
        side_pos = r.direction if self._dual else "BOTH"
        old = [o for o in orders if o.get("symbol") == r.bingx_symbol and str(o.get("type", "")).upper() in ("STOP_MARKET", "STOP")
               and str(o.get("side", "")).upper() == closing
               and (not self._dual or str(o.get("positionSide", "")).upper() == r.direction)]
        placed = await self._call(client, client.place_order(
            symbol=r.bingx_symbol, side=closing, positionSide=side_pos, type="STOP_MARKET",
            # Faz 0b (09.12): hedge modunda closePosition reddedildi ("quantity or stopPrice is must") -> miktar acik
            stopPrice=_fmt(new_sl, pp), quantity=_fmt(r.qty or 0, spec.get("qty_prec", 8)), workingType=WORKING), r, "BE stop")
        if placed is None:
            return
        for o in old:   # yeni stop girildikten SONRA eskisi silinir (arada korumasiz an olmasin)
            await self._call(client, client.cancel_order(r.bingx_symbol, str(o.get("orderId"))), r, "BE eski stop")
        r.stop_loss, r.sl_moved_at, r.updated_at = new_sl, now, now
        summary["be"] += 1
        log.info("AUTO BE: %s %s #%s SL -> %s", r.symbol, r.direction, r.signal_id, new_sl)

    async def _finalize(self, client, r: ExchangeOrder, now, summary, end: datetime | None = None,
                        backfill: bool = False):
        """Pozisyon kapandi: cikis fiyati / komisyon / funding borsanin kayitlarindan.

        13.12 duzeltmeleri: (1) giris emrinin komisyonu emrin kendisinden (get_order) -- fullOrder startTime'i emrin
        ACILIS zamanina gore suzuyor, dolumdan saatler once konan limit emrin komisyonu kaciyordu; (2) funding (8 saatte
        bir) `user/income` FUNDING_FEE'den, isaretli; (3) cikis emri gecmiste henuz gorunmuyorsa (BingX gecikmesi --
        OP #379: 10 sn sonra sorulunca bos, PnL hic yazilmadi) satir acik kalir, sonraki turda tekrar denenir
        (en fazla FINALIZE_WAIT); (4) fullOrder araligi 7 gunu gecemez (109400) -> baslangic kirpilir.
        backfill=True: kapanmis eski satiri yeniden hesapla (durum / closed_at / sayac degismez)."""
        t0 = r.filled_at or r.created_at or (now - timedelta(days=7))
        if t0.tzinfo is None:   # SQLite tz'siz dondurur (UTC)
            t0 = t0.replace(tzinfo=timezone.utc)
        t_end = end or now
        if t_end.tzinfo is None:
            t_end = t_end.replace(tzinfo=timezone.utc)
        start_dt = max(t0 - timedelta(minutes=5), t_end - timedelta(days=6, hours=23))
        start = int(start_dt.timestamp() * 1000)
        end_ms = int(t_end.timestamp() * 1000) if end else None
        hist = await self._call(client, client.order_history(r.bingx_symbol, start, end_ms), r, "fullOrder")
        if hist is None:   # istek hatasi: sonraki turda tekrar
            if not backfill and not self._finalize_give_up(r, now):
                return
            hist = []
        closing = "SELL" if r.direction == "LONG" else "BUY"
        exits, fees, kind = [], 0.0, None
        opening = "BUY" if r.direction == "LONG" else "SELL"
        t_min = int((t0 - timedelta(minutes=1)).timestamp() * 1000)
        for o in hist:
            st = str(o.get("status", "")).upper()
            if st != "FILLED":
                continue
            # Faz 0b (09.12): fullOrder sembolun BUTUN gecmisini verir -- yalniz bu pozisyonun yonu ve dolumdan sonrasi
            if self._dual and str(o.get("positionSide", r.direction)).upper() != r.direction:
                continue
            if str(o.get("orderId")) == str(r.order_id):
                continue   # giris komisyonu asagida emrin kendisinden
            try:
                ut = int(o.get("updateTime") or o.get("time") or 0)
            except (TypeError, ValueError):
                ut = 0
            if ut and ut < t_min or str(o.get("side", "")).upper() == opening:
                continue
            if str(o.get("side", "")).upper() != closing:
                continue
            try:
                fees += abs(float(o.get("commission") or 0))
                exits.append((float(o.get("avgPrice") or 0), float(o.get("executedQty") or 0)))
            except (TypeError, ValueError):
                continue
            kind = str(o.get("type", "")).upper()
        if not exits and not backfill and not self._finalize_give_up(r, now):
            return   # cikis emri henuz gecmiste yok
        self._finalize_wait.pop(r.id, None)
        if r.order_id:
            eo = await self._call(client, client.get_order(r.bingx_symbol, r.order_id), r, "order fee")
            try:
                fees += abs(float((eo or {}).get("commission") or 0))
            except (TypeError, ValueError):
                pass
        inc = await self._call(client, client.income(r.bingx_symbol, "FUNDING_FEE",
                                                     int(max(t0, t_end - timedelta(days=6, hours=23)).timestamp() * 1000),
                                                     end_ms), r, "funding")
        funding = 0.0
        for it in inc or []:
            try:
                funding += float(it.get("income") or 0)
            except (TypeError, ValueError):
                pass
        if exits and sum(q for _, q in exits) > 0:
            q = sum(q for _, q in exits)
            r.exit_price = sum(p * q_ for p, q_ in exits) / q
        sgn = 1 if r.direction == "LONG" else -1
        if r.exit_price and r.fill_price and r.qty:
            r.pnl_usd = sgn * (r.exit_price - r.fill_price) * r.qty
        r.fees_usd = fees
        r.funding_usd = funding if inc is not None else (r.funding_usd if backfill else None)
        if r.exit_reason in (None, "unknown"):
            if kind and kind.startswith("TAKE_PROFIT"):
                r.exit_reason = "tp"
            elif kind and kind.startswith("STOP"):
                r.exit_reason = "be" if r.sl_moved_at else "sl"
            else:
                r.exit_reason = "manual" if exits else "unknown"
        net = net_pnl(r)
        if net is not None and r.risk_usd:
            r.r_exchange = net / r.risk_usd
        if not backfill:
            r.status, r.closed_at = "closed", now
            summary["closed"] += 1
        r.updated_at = now
        log.info("AUTO CLOSED%s: %s %s #%s %s exit %s PnL $%s fee $%.4f funding $%.4f R %s",
                 " (yeniden hesap)" if backfill else "", r.symbol, r.direction, r.signal_id,
                 r.exit_reason, r.exit_price, None if r.pnl_usd is None else round(r.pnl_usd, 4), r.fees_usd or 0.0,
                 r.funding_usd or 0.0, None if r.r_exchange is None else round(r.r_exchange, 2))

    def _finalize_give_up(self, r: ExchangeOrder, now) -> bool:
        """Cikis emri gecmiste yoksa ilk gorulmeden FINALIZE_WAIT sonra eldekiyle kapat."""
        first = self._finalize_wait.setdefault(r.id, now)
        return now - first >= FINALIZE_WAIT

    async def _refinance_once(self, db: AsyncSession, client) -> None:
        """13.12: funding'den ve giris komisyonundan once kapanmis satirlari (funding_usd NULL) bir kez yeniden hesapla."""
        if getattr(self, "_refinanced", False):
            return
        rows = (await db.execute(select(ExchangeOrder).where(
            ExchangeOrder.status == "closed", ExchangeOrder.fill_price.is_not(None),
            ExchangeOrder.funding_usd.is_(None)))).scalars().all()
        for r in rows:
            if not await self._guard(client):
                return
            c_at = r.closed_at.replace(tzinfo=timezone.utc) if r.closed_at.tzinfo is None else r.closed_at
            await self._finalize(client, r, _now(), {}, end=c_at + timedelta(minutes=30), backfill=True)
        await db.commit()
        self._refinanced = True

    # ── sayfa ──
    async def status(self, db: AsyncSession) -> dict:
        rows = list((await db.execute(select(ExchangeOrder).order_by(ExchangeOrder.id.desc()))).scalars().all())
        bal = await self.virtual_balance(db)
        active = [r for r in rows if r.status in ACTIVE_ROWS]
        closed = [r for r in rows if r.status == "closed"]
        c = self.client
        return {
            "configured": self.configured, "enabled": self.enabled, "flag": config.AUTO_TRADE_ENABLED,
            "demo": config.AUTO_TRADE_DEMO, "running": self._task is not None and not self._task.done(),
            "paused": self.paused, "pause_reason": self.pause_reason,
            "ip_blocked": bool(c and c.ip_blocked), "ip_blocked_ip": c.ip_blocked_ip if c else "",
            "ip_blocked_since": c.ip_blocked_since if c else None,
            "last_sync": self.last_sync, "last_error": self.last_error, "last_summary": self.last_summary,
            "errors_15m": c.recent_errors() if c else 0, "requests": c.requests if c else 0,
            "capital": config.AUTO_TRADE_CAPITAL, "risk_pct": config.AUTO_TRADE_RISK_PCT, "min_score": min_score_for((config.AUTO_TRADE_TFS or ("1d",))[0], None),
            "max_positions": config.AUTO_TRADE_MAX_POSITIONS, "max_margin_pct": config.AUTO_TRADE_MAX_MARGIN_PCT,
            "tfs": ",".join(config.AUTO_TRADE_TFS), "balance": bal,
            "margin_used": sum(r.margin or 0 for r in active), "margin_cap": bal * config.AUTO_TRADE_MAX_MARGIN_PCT / 100,
            "risk_next": bal * config.AUTO_TRADE_RISK_PCT / 100,
            "n_active": len(active), "n_closed": len(closed),
            "pnl_total": sum(net_pnl(r) or 0 for r in closed),
            "fees_total": sum(r.fees_usd or 0 for r in closed),
            "funding_total": sum(r.funding_usd or 0 for r in closed),
            "wins": sum(1 for r in closed if (r.r_exchange or 0) > 0.05),
            "losses": sum(1 for r in closed if (r.r_exchange or 0) < -0.05),
            "r_exchange": sum(r.r_exchange or 0 for r in closed),
            "r_engine": sum(r.engine_r or 0 for r in closed if r.engine_r is not None),
            "rows": rows, "exchange_balance": self.exchange_balance,
        }

    async def compare(self, db: AsyncSession, days: int | None = None) -> dict:
        """Bot vs BingX (09.12, kullanici): otomatik islem basladigindan beri her AUTO_TRADE_TFS sinyali -- motorda ne oldu,
        borsada ne oldu. Baslangic = ilk exchange_orders satiri. Motorun sildigi sinyal yalniz borsa satiri varsa gorunur."""
        first = (await db.execute(select(ExchangeOrder.created_at).order_by(ExchangeOrder.created_at).limit(1))).scalar()
        out = {"start": first, "rows": [], "days": days}
        if first is None:
            return out
        since = _naive(first)
        if days:
            since = max(since, _naive(_now()) - timedelta(days=days))
        sigs = list((await db.execute(select(Signal).where(Signal.timeframe.in_(tuple(config.AUTO_TRADE_TFS)),
                                                            Signal.created_at >= since))).scalars().all())
        ex = {r.signal_id: r for r in (await db.execute(select(ExchangeOrder))).scalars().all()}
        sig_by = {x.id: x for x in sigs}
        # baslangictan once dogup sonra borsaya giden sinyaller de (satiri pencerede olan); motorun sildigi -> None
        late = [sid for sid, r in ex.items() if sid not in sig_by and _naive(r.created_at) and _naive(r.created_at) >= since]
        if late:
            sig_by.update({x.id: x for x in (await db.execute(select(Signal).where(Signal.id.in_(late)))).scalars().all()})
        for sid in late:
            sig_by.setdefault(sid, None)
        rows = []
        for sid, sg in sig_by.items():
            r = ex.get(sid)
            e_filled = bool(sg is not None and sg.entry_filled_time is not None)   # silinen sinyal: motor doldurmamis
            e_closed = sg is not None and sg.status not in ("waiting_entry", "active", "pending_cisd")
            x_filled = r is not None and r.fill_price is not None
            x_placed = r is not None and r.status in ("pending", "open", "closed", "cancelled")   # emir borsaya gitti
            if e_filled and x_filled:
                match = "both"
            elif e_filled:
                match = "engine_only"
            elif x_filled:
                match = "exchange_only"
            else:
                match = "none"
            rows.append({
                "sid": sid, "sig": sg, "ex": r, "symbol": (sg.symbol if sg else r.symbol),
                "direction": (sg.direction if sg else r.direction),
                "score": (sg.bias_score if sg else (r.score if r else None)),
                "created": (sg.created_at if sg else r.created_at),
                "e_state": ("deleted" if sg is None else ("closed" if e_closed else sg.status)),
                "e_filled": e_filled, "e_r": (sg.rr_value if e_closed and sg is not None else None),
                "e_result": (sg.exit_reason or sg.result) if e_closed and sg is not None else None,
                "x_placed": x_placed, "x_filled": x_filled, "match": match,
                "x_r": r.r_exchange if r else None,
                "x_reason": (r.skip_reason or r.exit_reason) if r else "no_order",
            })
        rows.sort(key=lambda x: _naive(x["created"]) or datetime.min, reverse=True)
        n = len(rows)
        placed = [x for x in rows if x["x_placed"]]
        both = [x for x in rows if x["match"] == "both"]
        reasons: dict[str, int] = {}
        for x in rows:
            if not x["x_placed"]:
                reasons[x["x_reason"] or "?"] = reasons.get(x["x_reason"] or "?", 0) + 1
        def rs(xs, key):
            v = [x[key] for x in xs if x[key] is not None]
            return (sum(v), len(v))
        out.update(rows=rows, since=since, n=n, n_placed=len(placed),
                   n_e_filled=sum(1 for x in rows if x["e_filled"]), n_x_filled=sum(1 for x in rows if x["x_filled"]),
                   n_both=len(both), n_engine_only=sum(1 for x in rows if x["match"] == "engine_only"),
                   n_exchange_only=sum(1 for x in rows if x["match"] == "exchange_only"),
                   reasons=sorted(reasons.items(), key=lambda kv: -kv[1]),
                   r_engine_all=rs(rows, "e_r"), r_engine_placed=rs(placed, "e_r"), r_exchange=rs(rows, "x_r"),
                   r_both_engine=rs(both, "e_r"), r_both_exchange=rs(both, "x_r"))
        return out

    async def test_connection(self) -> dict:
        """Sayfadaki "Baglanti testi": bakiye + pozisyon modu (2 imzali istek)."""
        if not self.configured:
            return {"ok": False, "msg": ".env'de BINGX_API_KEY / BINGX_API_SECRET yok"}
        c = self.get_client()
        try:
            bal = await c.balance()
            dual = await c.position_mode_dual()
        except BingXError as e:
            return {"ok": False, "msg": f"{e.code} {e.msg}"}
        b = bal.get("balance", bal) if isinstance(bal, dict) else bal
        self.exchange_balance = b
        self._dual = dual
        return {"ok": True, "msg": "OK", "balance": b, "dual": dual}


trader = AutoTrader()
