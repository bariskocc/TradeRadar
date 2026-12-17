"""Izleme konularinin kaydi -- /izleme sayfasinin veri kaynagi.

IZLEME.md gerekce dosyasi olarak kalir (1000+ satir duz yazi, gitignore'lu); bu modul onun
INDEKSI: her basligin **statusu**, **tetikleyicisi** ve markdown'in veremedigi tek sey olan
**canli ilerlemesi** (tetige ne kadar kaldi). Sayfa detay metnini yine IZLEME.md'den okur --
prosa tek yerde kalsin diye. Eslesme `md` alanindaki BASLIK METNI uzerinden yapilir.

Yeni izleme basligi acarken iki yere birden yaz:
  1. IZLEME.md -> gerekce, olcum, karar kurali, sinirlar (uzun hali)
  2. buraya    -> bir WatchItem satiri (status + tetik + varsa ilerleme fonksiyonu)
Baslik metnini sonradan degistirirsen `md` alanini da guncelle; sayfa eslesmeyen basligi
"detay bulunamadi" diye gosterir, sessizce yanlis metin basmaz.

Karar verilip bir baslik kapandiginda: `status="done"` + `result` (tek cumle sonuc) yaz.
Kapanmis basliklar sayfada AYRI tabloda durur, acik olanlarla karismaz.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Awaitable, Callable, Optional

from markupsafe import Markup
from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import BiasJournal, PotentialNotice, SetupJournal, Signal
from app.setup_journal import PRE_SETUP_STAGES

IZLEME_PATH = Path(__file__).resolve().parent.parent / "IZLEME.md"

# Statu -> (etiket, renk sinifi). "action" statusu registry'de yazilmaz; tetigi dolan
# acik baslik sayfada kendiliginden oraya tasinir.
STATUS_META = {
    "open": ("İzleniyor", "text-accent-blue", "bg-accent-blue/10"),
    "done": ("Karara bağlandı", "text-gray-400", "bg-dark-700"),
}


# Onem = maddenin cevabi motoru/parayi ne kadar degistirebilir (kullanici istegi 21.09:
# "onemsizler alt siralarda olsun"). Tetige yakinlik ikincil anahtar oldu -- bir bilgi maddesi
# tetigi dolu diye bir kural maddesinin ustune cikmasin.
#   1 = bir KURALI degistirebilir (giris/stop/kapi/skor) ya da para dogrudan etkilenir
#   2 = dogrulama: canliya alinmis bir degisiklik tuttu mu, kapi ne eliyor
#   3 = bilgi / saglik / bildirim ergonomisi -- motor karari degismez
ONEM_META: dict[int, tuple[str, str]] = {
    # 0 (01.10, kullanici): 21 acik madde "Yuksek"ti, sira bir sey soylemiyordu. Cok yuksek = kullanicinin
    # actigi VE canli bir kurali degistirebilecek madde (cogu orneklemi dolmus). Az tut -- hepsi cok yuksekse yine ayni sorun.
    0: ("Çok yüksek", "text-accent-red font-bold"),
    1: ("Yüksek", "text-accent-yellow"),
    2: ("Orta", "text-accent-blue"),
    3: ("Düşük", "text-gray-500"),
}


@dataclass
class Bar:
    """Tek bir ilerleme cubugu: 'LONG 15/30' gibi."""
    label: str
    current: int
    target: int

    @property
    def pct(self) -> int:
        if self.target <= 0:
            return 100
        return max(0, min(100, round(self.current / self.target * 100)))

    @property
    def ready(self) -> bool:
        return self.current >= self.target


@dataclass
class Progress:
    bars: list[Bar] = field(default_factory=list)
    due: Optional[date] = None          # takvime bagli basliklar (⏰ tarih)
    note: str = ""                      # serbest bilgi satiri (ort. R, sayac vb.)
    # Tetik "TARIH YA DA ORNEKLEM" (trigger metninde "ya da"): hangisi once dolarsa. 28.09'a kadar
    # yoktu; 7 madde "ya da" yazdigi halde VE ile degerlendiriliyor, ornegi dolan madde 03.10'u bekliyordu.
    either: bool = False
    # 22.10: surekli izleme maddesinin tablosu (ör. strateji x TP/SL). Ilk satir baslik; cubuk/tetik degildir.
    table: list[list[str]] = field(default_factory=list)

    @property
    def days_left(self) -> Optional[int]:
        if not self.due:
            return None
        return (self.due - datetime.now(timezone.utc).date()).days

    @property
    def ready(self) -> bool:
        """Tetik doldu mu: TUM cubuklar dolmali ve (varsa) tarih gelmis olmali.

        `either`: tarih gelmesi YA DA butun cubuklarin dolmasi yeter.
        """
        if self.either:
            date_ok = self.due is not None and (self.days_left or 0) <= 0
            bars_ok = bool(self.bars) and all(b.ready for b in self.bars)
            return date_ok or bars_ok
        if self.due is not None and (self.days_left or 0) > 0:
            return False
        if self.bars:
            return all(b.ready for b in self.bars)
        return self.due is not None


@dataclass
class WatchItem:
    key: str
    title: str
    status: str                 # "open" | "done"
    started: str                # "09.09" gibi
    trigger: str                # ne olursa bu basliga donulecek
    md: str                     # IZLEME.md'deki BASLIK METNI (## isareti olmadan)
    measure: str = ""           # calistirilacak komut / bakilacak sayfa
    result: str = ""            # status="done" ise tek cumle sonuc
    onem: int = 2               # 0 cok yuksek / 1 yuksek / 2 orta / 3 dusuk -- ONEM_META, siralamanin BIRINCIL anahtari
    pinned: bool = False        # kullanici "en uste" dedi (29.09): kumesinin basinda, onemden bile once
    pin_order: int = 9          # 03.10: sabitlenenler arasi sira (kucuk once); bias en onemli konu -> 0
    continuous: bool = False    # 22.10: tetigi yok, kapanmaz (sistem takibi) -- kartta "%" yerine "sürekli"
    group: str = "crt"          # 03.11 (kullanici): S/D maddeleri ayri sayfada (/sd-izleme), CRT'yle karismasin
    progress_fn: Optional[Callable[[AsyncSession], Awaitable[Progress]]] = None


# ---------------------------------------------------------------------------------------
# Canli ilerleme hesaplari. Hepsi tek tek sayim -- SQLite'ta onemsiz maliyet.
# Hata yutulur (asagida `_safe`): izleme sayfasi asla sayfayi cokertmesin.
# ---------------------------------------------------------------------------------------

# 12.12 (kullanici): 4H stratejisi kapatildi -- karisik (4H + 1D) sayaclar 4H satirlarini saymaz.
_NO4H_SIG = func.coalesce(Signal.timeframe, "4h") != "4h"


async def _closed_count(db: AsyncSession, *where) -> int:
    return await db.scalar(
        select(func.count(Signal.id)).where(Signal.closed_at.is_not(None), *where)
    ) or 0


async def _p_chs(db: AsyncSession) -> Progress:
    """CHS (06.12): canli (backfill haric) cozulmus islemler, 1D EMA20 uyumlu olanlar tetik."""
    from app.models import ChsSignal
    rows = (await db.execute(select(ChsSignal.ema_ok, ChsSignal.result_r).where(
        ChsSignal.backfill.is_(False), ChsSignal.status.in_(("win", "loss"))))).all()
    ok = [r for e, r in rows if e]
    def _avg(v):
        return f"{sum(v) / len(v):+.2f} R/işlem" if v else "—"
    return Progress(bars=[Bar("EMA uyumlu canlı işlem", len(ok), 60)],
                    note=f"EMA uyumlu {_avg(ok)} (n {len(ok)}) · hepsi {_avg([r for _, r in rows])} (n {len(rows)})")

async def _p_noncrypto(db: AsyncSession) -> Progress:
    n = await _closed_count(db, Signal.market_type != "crypto")
    return Progress(bars=[Bar("kripto-dışı kapalı işlem", n, 20)])


BE_1R_SINCE = datetime(2026, 11, 22)   # 4H +1R BE (scanner STRATEGY_CFG["4h"]["be_arm_r"]); restart'ta canli


async def _p_be_1r(db: AsyncSession) -> Progress:
    """22.11: 4H +1R BE canlida -- kuraldan sonra dolup kapanan 4H islemler (FX / kripto ayri)."""
    rows = (await db.execute(
        select(Signal.market_type, Signal.rr_value, Signal.exit_reason, Signal.partial_size).where(
            Signal.timeframe == "4h", Signal.closed_at.is_not(None),
            Signal.entry_filled_time >= BE_1R_SINCE,
        )
    )).all()
    n = len(rows)
    tot = sum(float(r.rr_value or 0) for r in rows)
    be0 = sum(1 for r in rows if r.exit_reason == "be" and not r.partial_size)
    sl = sum(1 for r in rows if r.exit_reason == "sl")
    fx = sum(1 for r in rows if r.market_type != "crypto")
    note = (f"{n} işlem · toplam {tot:+.2f}R · +1R'de BE 0R {be0} · SL {sl} · FX {fx} / kripto {n - fx}"
            if n else "kuraldan sonra kapanan 4H işlem yok")
    return Progress(bars=[Bar("kuraldan sonra kapanan 4H işlem", n, 30)], note=note)


async def _p_reclaim_4h(db: AsyncSession) -> Progress:
    """29.11: 4H guclu C2 donusu +1 canlida. Kuraldan sonra DOLUP kapanan 4H kripto islemler, ikiye ayrilir: "+1 ile gecen"
    (Journal kirilimi reclaim = +1 ve +1'siz raw esigin altinda) / digerleri. Dolum bazli R -- Journal'in TP-once olcusu
    eklenen setuplarda yaniltici (cogu dolmadan TP; IZLEME "4H skor tablosu: SMT 0 + guclu C2 donusu +1")."""
    from app.crt_engine import SCORE_CAP10_SINCE
    from app.scanner import MIN_QUALITY_SCORE_4H
    rows = (await db.execute(
        select(Signal.rr_value, SetupJournal.score_parts).select_from(Signal).join(
            SetupJournal, and_(SetupJournal.strategy == Signal.timeframe, SetupJournal.symbol == Signal.symbol,
                               SetupJournal.direction == Signal.direction, SetupJournal.purge_time == Signal.purge_time),
            isouter=True,
        ).where(
            Signal.timeframe == "4h", Signal.market_type == "crypto", Signal.closed_at.is_not(None),
            Signal.entry_filled_time >= SCORE_CAP10_SINCE,
        )
    )).all()
    add, rest = [], []
    for r in rows:
        try:
            pp = json.loads(r.score_parts) if r.score_parts else {}
        except ValueError:
            pp = {}
        added = (pp.get("reclaim") == 1 and int(pp.get("raw") or 0) - 1 < MIN_QUALITY_SCORE_4H)
        (add if added else rest).append(float(r.rr_value or 0))

    def _s(v):
        if not v:
            return "yok"
        w = sum(1 for x in v if x > 0.05)
        return f"{len(v)} işlem · WR %{100 * w / len(v):.0f} · R/işlem {sum(v) / len(v):+.2f}"
    return Progress(bars=[Bar("+1 ile eşiği geçip dolan, kapanan 4H işlem", len(add), 15)],
                    note=f"+1 ile geçen: {_s(add)} | diğer 29.11+ 4H: {_s(rest)}")


RULES_0112_SINCE = datetime(2026, 12, 1)   # 01.12: 4H C1 govde filtresi + 1D LTF likidite kapisi kapandi


async def _signals_split_by_feature(db: AsyncSession, tf: str, in_group) -> tuple[list, list, int, int]:
    """01.12 kurallari: kuraldan sonra ACILAN `tf` sinyalleri, Journal ozelligine (`features_at_levels`, yoksa
    `features`) gore iki gruba. Doner: (grup R'leri, diger R'leri) -- yalniz DOLUP KAPANAN islemler, dolum bazli R
    (kullanici: kural geri acma karari dolum bazli R ile) -- ve acilan sinyal sayilari (grup, diger)."""
    rows = (await db.execute(
        select(Signal.rr_value, Signal.closed_at, Signal.entry_filled_time,
               SetupJournal.features_at_levels, SetupJournal.features).select_from(Signal).join(
            SetupJournal, and_(SetupJournal.strategy == Signal.timeframe, SetupJournal.symbol == Signal.symbol,
                               SetupJournal.direction == Signal.direction, SetupJournal.purge_time == Signal.purge_time),
            isouter=True,
        ).where(Signal.timeframe == tf, Signal.created_at >= RULES_0112_SINCE)
    )).all()
    grp, rest, n_grp, n_rest = [], [], 0, 0
    for r in rows:
        fe: dict = {}
        for raw in (r.features_at_levels, r.features):
            try:
                fe = json.loads(raw) if raw else {}
            except ValueError:
                fe = {}
            if fe:
                break
        g = bool(in_group(fe))
        if g:
            n_grp += 1
        else:
            n_rest += 1
        if r.closed_at is not None and r.entry_filled_time is not None:
            (grp if g else rest).append(float(r.rr_value or 0))
    return grp, rest, n_grp, n_rest


def _r_line(v: list) -> str:
    if not v:
        return "kapanan yok"
    w = sum(1 for x in v if x > 0.05)
    l_ = sum(1 for x in v if x < -0.05)
    return f"{len(v)} işlem · {w}W/{l_}L/{len(v) - w - l_}BE · R/işlem {sum(v) / len(v):+.2f}"


async def _p_c1_weak_off(db: AsyncSession) -> Progress:
    """01.12: 4H C1 govde filtresi kapandi. Zayif C1'li (c1_body_frac < C1_MIN_BODY_FRAC) 4H sinyaller vs digerleri."""
    from app.crt_engine import C1_MIN_BODY_FRAC

    def weak(fe):
        v = fe.get("c1_body_frac")
        return v is not None and float(v) < C1_MIN_BODY_FRAC
    grp, rest, ng, nr = await _signals_split_by_feature(db, "4h", weak)
    return Progress(bars=[Bar("zayıf C1'li dolup kapanan 4H işlem", len(grp), 30)],
                    note=f"01.12+ açılan 4H sinyal: zayıf C1 {ng} · diğer {nr} | dolum bazlı — zayıf C1: {_r_line(grp)} · "
                         f"diğer: {_r_line(rest)}")


async def _p_ltf_liq_1d_off(db: AsyncSession) -> Progress:
    """01.12: LTF likidite kapisi kapandi (once 1D, ayni gun 4H). C2 ucunun yakininda alinmamis LTF swing'i olan (eski
    kural eleyecekti; HTF likidite yakin degil) sinyaller vs digerleri, strateji bazinda (4H yalniz kripto acar)."""
    from app.scanner import LIQ_NEAR_MAX_ATR

    def ltf_only(fe):
        h = fe.get("liq_beyond_atr")
        return fe.get("ltf_liq_atr") is not None and (h is None or float(h) > LIQ_NEAR_MAX_ATR)
    bars, notes = [], []
    for tf, target in (("1d", 20),):   # 12.12: 4H stratejisi kapatildi -- yalniz 1D sayilir
        grp, rest, ng, nr = await _signals_split_by_feature(db, tf, ltf_only)
        bars.append(Bar(f"{tf.upper()}: LTF likiditesi alınmamış, dolup kapanan işlem", len(grp), target))
        notes.append(f"{tf.upper()} — açılan: LTF yakın {ng} · diğer {nr}; dolum bazlı LTF yakın: {_r_line(grp)} · "
                     f"diğer: {_r_line(rest)}")
    return Progress(bars=bars, note=" | ".join(notes))


D1_V2_SINCE = datetime(2026, 11, 11, 12, 0)   # 1D yeni skor tablosu restart'i


async def _p_d1_c2open_revive(db: AsyncSession) -> Progress:
    """02.12: 1D'de C2 ACIKKEN dusuk skorla girise degip elenen (missed_quality) setup, C2 kapaninca skoru esigi
    geciyor (KAS / BCH 1D 01.12: dolumda 0, kapanista 9 / 8). Bunlar TP once mi? Kume: 1D yeni tablo (11.11+), seviyesi
    kesin, analiz skoru (`analysis_parts` -> parts_final) >= sinyal esigi (altcoin 7, digerleri 6), RR >= 2, girise C2
    acikken degmis. Taban: ayni donemde kapiyi gecmis 1D setup (sinyal / waiting / week_close)."""
    from app.setup_journal import analysis_parts, levels_final
    t = SetupJournal.__table__
    rows = (await db.execute(
        select(t).where(t.c.strategy == "1d", t.c.first_seen >= D1_V2_SINCE,
                        or_(t.c.best_stage.in_(("missed_quality", "waiting", "week_close")), t.c.outcome == "signal"))
    )).mappings().all()
    grp, base, fill, rec = [], [], [], []
    for r in rows:
        if not levels_final(r) or r["outcome"] not in ("win", "loss", "tp_before_entry"):
            continue
        tp = r["outcome"] in ("win", "tp_before_entry")
        if r["best_stage"] != "missed_quality":
            base.append(tp)
            continue
        parts, _f = analysis_parts(r)
        rr = (parts or {}).get("rr") if isinstance(parts, dict) else None
        rr = rr if rr is not None else r["rr"]
        # 13.12: altcoin esigi 03.12'den beri 6 (tek standart) -- sayac 7'de kalmisti, altcoinin kapanis skoru 6'yi saymiyordu
        thr = 6
        # Journal'in dokunusu seviyeler dondukten sonrasini gorur; bos ise dokunus donmadan ONCE oldu (motorun kapisi
        # gordu) -> sinir donma ani (C2 kapanisinda donan satirda birkac sn tolerans).
        pt = r["purge_time"]
        touched = r["entry_touched_at"] or (r["levels_at"] - timedelta(minutes=10) if r["levels_at"] else None)
        if (not parts or (parts.get("score") or 0) < thr or rr is None or float(rr) < 2
                or touched is None or pt is None or touched >= pt + timedelta(days=1)):
            continue
        grp.append(tp)
        # 13.12 (kullanici): dusuk skorun nedeni C2 acikken zayif geri donus cezasi (-4) mu? Donma anindaki kirilimdan.
        pal = r["parts_at_levels"]
        pal = json.loads(pal) if isinstance(pal, str) else (pal or {})
        if (pal.get("reclaim") or 0) < 0:
            rec.append(tp)
        if r["outcome"] in ("win", "loss"):
            fill.append(float(rr) if r["outcome"] == "win" else -1.0)
    pct = lambda xs: f"%{100 * sum(xs) / len(xs):.0f}" if xs else "—"   # noqa: E731
    note = (f"C2 açıkken düşük skorla değip kapanışta eşiği geçen: {sum(grp)} TP önce / {len(grp) - sum(grp)} SL önce "
            f"({pct(grp)}) · bunların girişte −4 dönüş cezası alanı {sum(rec)} TP / {len(rec) - sum(rec)} SL ({pct(rec)}) · "
            f"kapıyı geçmiş 1D taban {pct(base)} (n {len(base)}) · dolum bazlı "
            + (f"{sum(1 for x in fill if x > 0)} TP / {sum(1 for x in fill if x < 0)} SL, R/işlem {sum(fill) / len(fill):+.2f}"
               if fill else "—"))
    return Progress(bars=[Bar("çözülmüş setup (TP önce mi SL önce mi)", len(grp), 20)], note=note)


PARTIAL_OFF_SINCE = datetime(2026, 11, 22)   # 22.11: 4H/1D kismi kar kapandi (scanner STRATEGY_CFG)


async def _p_partial(db: AsyncSession) -> Progress:
    # 03.10 (kullanici): esik 25 -> 100; 22.11 (kullanici): kismi kar 4H/1D'de kapandi, olcum iki yonlu surer, esik 150.
    # A = kismi kar almis kapali islem; B = 22.11 sonrasi kismi karsiz 4H/1D islem, TP yolunun %50'sini gormus
    # (`reached_50pct`) -- scripts/partial_vs_be.py ile ayni kume.
    a = await _closed_count(db, Signal.partial_size.is_not(None), Signal.partial_rr.is_not(None), _NO4H_SIG)   # 12.12: 4H haric
    b = await _closed_count(db, Signal.partial_size.is_(None), Signal.reached_50pct.is_(True),
                            Signal.timeframe.in_(("1d",)), Signal.entry_filled_time >= PARTIAL_OFF_SINCE)
    return Progress(bars=[Bar("%50'ye ulaşmış kapalı işlem (kısmi kârlı + 22.11 sonrası kısmi kârsız)", a + b, 150)],
                    note=f"kısmi kâr almış {a} · 22.11 sonrası kısmi kârsız {b}")


async def _p_partial_flat(db: AsyncSession) -> Progress:
    """%50'ye gelip iki kolu da cozulmus motor setup'u; `scripts/partial_flat_stat.py` KARAR (temiz) dilimiyle
    ayni sayar: pt temiz, ayni mum/ufuk disi haric, 4H'te seviyeleri C2 kapaliyken donmus + 1D.

    28.09 (kullanici onayi): eski sayac tum 4H/1D'yi sayiyordu (118), %77'si C2 acikken donmus 4H satiriydi
    (kosan SL) ve temiz dilim (27) ters isaret veriyordu. Esik 100 -> 200, tarih yok (orneklem tetigi)."""
    t = SetupJournal.__table__
    k1 = lambda f: func.json_extract(t.c.shadow, f'$."1".{f}')  # noqa: E731
    n = await db.scalar(
        select(func.count()).select_from(t).where(
            t.c.shadow.is_not(None), t.c.strategy.in_(("4h", "1d")),
            t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)),
            # 03.10: 1D'de yalniz seviyesi kesin satir (eskiden 1D'nin hepsi temiz sayiliyordu, %88'i C2 acik donmustu)
            or_(and_(t.c.strategy == "1d", _final_levels_cond(t, "1d")),
                and_(t.c.strategy == "4h", func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1)),
            k1("pt") == 1, k1("pa").is_not(None), k1("cur").in_(("tp", "be")), k1("o").in_(("win", "loss")))
    ) or 0
    return Progress(bars=[Bar("%50'ye gelip çözülmüş temiz setup", n, 200)])


async def _p_direction(db: AsyncSession) -> Progress:
    rows = await db.execute(
        select(Signal.direction, func.count(Signal.id))
        .where(Signal.closed_at.is_not(None), Signal.closed_at >= datetime(2026, 9, 8),
               Signal.rr_value.is_not(None))
        .group_by(Signal.direction)
    )
    c = {d: n for d, n in rows.all()}
    return Progress(bars=[Bar("LONG", c.get("LONG", 0), 30), Bar("SHORT", c.get("SHORT", 0), 30)])


async def _p_trail(db: AsyncSession) -> Progress:
    n = await _closed_count(db, Signal.exit_reason == "trail")
    avg = await db.scalar(
        select(func.avg(Signal.rr_value)).where(Signal.exit_reason == "trail",
                                                Signal.rr_value.is_not(None))
    )
    note = f"trail çıkışlarının ort. R: {avg:+.2f}" if avg is not None else "henüz trail çıkışı yok"
    return Progress(bars=[Bar("trail ile kapanmış işlem", n, 10)], note=note)


async def _p_c2_penalty(db: AsyncSession) -> Progress:
    n = await _closed_count(db, Signal.closed_at >= datetime(2026, 9, 9))
    return Progress(bars=[Bar("09.09'dan beri kapalı işlem", n, 30)])


async def _p_be_1d_1h(db: AsyncSession) -> Progress:
    n = await _closed_count(db, Signal.timeframe == "4h", Signal.protection_armed_time.is_not(None))
    return Progress(bars=[Bar("4H'te koruma devreye girmiş işlem", n, 20)])


def _journal_table():
    return SetupJournal.__table__


def _journal_col(name: str):
    return _journal_table().c[name]


async def _p_shadow(db: AsyncSession) -> Progress:
    """Gölge izleme + alt başlık "Sürekli k eğrisi"nin tetiği (60 çözülmüş kazanan).

    Sayı `bars` DEĞİL `note`: `Progress.ready` hem tarihi hem TÜM çubukları ister, çubuk eklemek
    28.09 hatırlatmasını dolmamış eşiğin arkasına saklardı. Kardeş "retrace" maddesinin çubuğu bu
    iş için kullanılamaz — o `tp_first`'i sayar, içinde entry hiç dolmamış (`tp_before_entry`)
    satırlar da var; eğri yalnız GERÇEKTEN dolup TP'ye giden işlemi kullanır.
    """
    t = _journal_table()
    n = await db.scalar(select(func.count()).select_from(t).where(t.c.shadow.is_not(None))) or 0
    egri = await db.scalar(
        select(func.count()).select_from(t)
        .where(t.c.retrace.is_not(None), t.c.outcome == "win")
    ) or 0
    return Progress(note=f"{n} setup gölge izlemede · sürekli k eğrisi için çözülmüş kazanan {egri}/60")


async def _p_retrace(db: AsyncSession, strategy: Optional[str] = None, target: int = 30, zone_only: bool = False) -> Progress:
    """first_bar'li (26.09+, yanlissiz) bugunku girisle DOLUP TP'ye giden setup (limit seviyesi karar dilimi).

    01.10: strateji bazinda uc maddeye bolundu (`strategy`, kullanici: "30 az"); C2 kapali donmus sarti yalniz 4H'te
    (1D/1W 25.09'dan beri C2 acikken islem aciyor; rapor `tmp/tmp_limit_variant_depth.py --strategy` ayni kural).
    Tetik yalniz orneklem -- tarih yok.
    """
    t = SetupJournal.__table__
    base = [
        t.c.retrace.is_not(None), t.c.first_bar.is_not(None), t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)),
        or_(t.c.strategy != "4h", func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1),
    ]
    if strategy:
        base.append(t.c.strategy == strategy)
    if zone_only:   # 11.11 (1D): yalniz bolge girisli setup -- %60 stop sorusu orada (IFVG / BPR)
        base.append(or_(func.json_extract(t.c.retrace, "$.d_of.ifvg_near").is_not(None),
                        func.json_extract(t.c.retrace, "$.d_of.bpr_near").is_not(None)))
    n = await db.scalar(select(func.count()).select_from(t).where(*base)) or 0
    # 28.09: kazanan = bugunku girisle DOLUP TP'ye giden (d_of.chosen <= d_tp). Eskiden `tp_first` sayiliyordu;
    # dolmadan TP'ye gidenler de girdigi icin sayac 67/30 gosterirken esli tablolarda varyant basina 5-8 islem
    # doluyordu -- madde erken "aksiyon bekliyor"a dustu (sayac karar kuralinin saydigini saymali).
    d_ch = func.json_extract(t.c.retrace, "$.d_of.chosen")
    if zone_only:
        # 11.11: karar kumesi seviyesi KESIN satirlar (setup_journal.levels_final) -- 1D'de cogu satir C2 acikken donuyor
        from app.setup_journal import levels_final
        cols = (t.c.strategy, t.c.pre_c2, t.c.levels_at, t.c.purge_time, t.c.parts_at_levels)
        wins = (await db.execute(select(*cols).where(
            *base, func.json_extract(t.c.retrace, "$.tp_first") == 1, d_ch >= 0,
            d_ch <= func.coalesce(func.json_extract(t.c.retrace, "$.d_tp"), 0)))).mappings().all()
        allr = (await db.execute(select(*cols).where(*base))).mappings().all()
        win = sum(1 for r in wins if levels_final(r))
        n = sum(1 for r in allr if levels_final(r))
        return Progress(bars=[Bar("bölge girişli, seviyesi kesin first_bar'lı dolmuş kazanan", win, target)],
                        note=f"{n} seviyesi kesin bölge girişli first_bar'lı setup")
    win = await db.scalar(
        select(func.count()).select_from(t).where(
            *base, func.json_extract(t.c.retrace, "$.tp_first") == 1, d_ch >= 0,
            d_ch <= func.coalesce(func.json_extract(t.c.retrace, "$.d_tp"), 0),
        )
    ) or 0
    label = "bölge girişli first_bar'lı dolmuş kazanan" if zone_only else "first_bar'lı dolmuş kazanan"
    return Progress(bars=[Bar(label, win, target)], note=f"{n} first_bar'lı setup ölçekte")


def _p_retrace_for(strategy: str, target: int, zone_only: bool = False):
    async def fn(db: AsyncSession) -> Progress:
        return await _p_retrace(db, strategy, target, zone_only)
    return fn


_CORE_SINCE = datetime(2026, 10, 4)     # 03.10 bulgulari gorulen veriden -> karar yalniz taze veriyle


async def _core_4h_rows(db: AsyncSession) -> list[dict]:
    """03.10 cekirdek maddeleri (min RR / skor sirasi / segment) icin ortak kume: TAZE (levels_at >= 04.10) motor
    setup'u (CRT-oncesi aday degil), 4H'te C2 kapali donmus, `entries.chosen` win/loss ile cozulmus, `imm` degil,
    RR >= 2. Kapilardan gecmis olmasi SART DEGIL -- skor ve bias sorusu kapida elenenleri de gormek zorunda.
    Satir: market, rr, skor (donmus kopya), htf kalemi, gate (kalite kapilarini gecti mi), R (duz TP/SL)."""
    t = SetupJournal.__table__
    rows = await db.execute(
        select(t.c.market_type, t.c.best_stage, t.c.score, t.c.entries, t.c.parts_at_levels).where(
            t.c.strategy == "4h", t.c.entries.is_not(None), t.c.levels_at >= _CORE_SINCE,
            t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)),
        )
    )
    out = []
    for mk, stage, score, ent_raw, pal_raw in rows.all():
        pal = json.loads(pal_raw) if pal_raw else {}
        if pal.get("c2_closed") != 1:
            continue
        ch = (json.loads(ent_raw) or {}).get("chosen") or {}
        if ch.get("o") not in ("win", "loss") or ch.get("imm") or (ch.get("rr") or 0) < 2:
            continue
        out.append(dict(mk=mk, rr=ch["rr"], score=pal.get("score", score), htf=pal.get("htf"),
                        gate=stage not in ("bias_mismatch", "target_taken", "low_quality", "no_cisd", "low_rr",
                                           "score7", "tight_stop"),
                        R=ch["rr"] if ch["o"] == "win" else -1.0))
    return out


def _r_note(groups: dict[str, list[dict]]) -> str:
    parts = []
    for name, v in groups.items():
        if v:
            parts.append(f"{name} n {len(v)} R/setup {sum(x['R'] for x in v) / len(v):+.2f}")
    return " · ".join(parts)


async def _p_min_rr(db: AsyncSession) -> Progress:
    rows = [x for x in await _core_4h_rows(db) if x["gate"]]
    lo = [x for x in rows if x["rr"] < 2.5]
    hi = [x for x in rows if x["rr"] >= 2.5]
    return Progress(bars=[Bar("taze 4H, RR 2–2.5", len(lo), 50), Bar("taze 4H, RR ≥ 2.5", len(hi), 50)],
                    note=_r_note({"RR 2–2.5": lo, "RR ≥ 2.5": hi}))


async def _p_score_order(db: AsyncSession) -> Progress:
    rows = [x for x in await _core_4h_rows(db) if x["score"] is not None]
    lo = [x for x in rows if x["score"] < 7]
    hi = [x for x in rows if x["score"] >= 7]
    return Progress(bars=[Bar("taze 4H, skor < 7", len(lo), 60), Bar("taze 4H, skor ≥ 7", len(hi), 60)],
                    note=_r_note({"skor < 7": lo, "skor ≥ 7": hi}))


async def _p_segment(db: AsyncSession) -> Progress:
    rows = [x for x in await _core_4h_rows(db) if x["gate"]]
    cr = [x for x in rows if x["mk"] == "crypto"]
    fx = [x for x in rows if x["mk"] != "crypto"]
    return Progress(bars=[Bar("taze 4H kripto, kapı geçmiş", len(cr), 60), Bar("taze 4H FX/metal/endeks", len(fx), 30)],
                    note=_r_note({"kripto": cr, "FX": fx}))


async def _p_rr_cap(db: AsyncSession) -> Progress:
    """RR tavani maddesi: first_bar'li, kapilari gecmis, sonuclanmis, GIRISI DEGISEN setup (havuz, esik 20) --
    bugunku RR > 4 ve 3-4R bandinda motorun bildigi bir aday giris (CISD/MSS/IFVG/BPR yakin kenar) var.

    Sayac `scripts/rr_cap_stat.py` karar dilimini birebir sayar; RR retrace ekseninden hesaplandigi icin (giris
    fiyatin gerisindeyse market, TP'si gecilmis satir haric) SQL yerine Python'da.
    """
    t = SetupJournal.__table__
    rows = await db.execute(
        select(t.c.strategy, t.c.direction, t.c.tp, t.c.retrace, t.c.parts_at_levels).where(
            t.c.retrace.is_not(None), t.c.first_bar.is_not(None), t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)),
            t.c.strategy != "4h",   # 12.12: 4H kapatildi
            t.c.best_stage.not_in(("bias_mismatch", "target_taken", "low_quality", "no_cisd", "low_rr", "score7",
                                   "tight_stop")),
        )
    )
    per: dict[str, int] = {}
    aff = 0
    for strat, direction, tp, rt_raw, pal_raw in rows.all():
        rt = json.loads(rt_raw)
        if strat == "4h" and (json.loads(pal_raw) if pal_raw else {}).get("c2_closed") != 1:
            continue
        d, span, ref = (rt.get("d_of") or {}).get("chosen"), rt.get("span"), rt.get("ref")
        if d is None or not span or ref is None or d >= 1 or tp is None or rt.get("amb"):
            continue
        if rt.get("tp_first") is None and not rt.get("done"):
            continue
        rr0 = ((tp - ref) if direction == "LONG" else (ref - tp)) / span
        if rr0 <= 0:
            continue
        rr = lambda x: (rr0 + max(0.0, x)) / (1 - max(0.0, x))  # noqa: E731
        cur = rr(d)
        if cur < 2:
            continue
        aff += cur > 4
        if cur > 4 and any(3 <= rr(c) <= 4 and rr(c) < cur for c in
                           ((rt.get("d_of") or {}).get(k) for k in ("cisd", "mss", "ifvg_near", "bpr_near"))
                           if c is not None and c < 1):
            per[strat] = per.get(strat, 0) + 1
    note = " · ".join(f"{k.upper()} {v}" for k, v in sorted(per.items())) or "henüz yok"
    return Progress(bars=[Bar("first_bar'lı girişi değişen çözülmüş setup", sum(per.values()), 20)],
                    note=f"RR > 4 olan {aff} setupun bandında aday olanlar · strateji: {note}")


async def _p_market_fee(db: AsyncSession, strategy: Optional[str] = None, target: int = 400,
                        note: str = "") -> Progress:
    """first_bar'li (26.09+) cozulmus gercek setup (market vs limit karar dilimi).

    28.09: esik 100 -> 400 (kullanici "iyice emin olmak istiyorum"); 100'de okunan sonuc ara okuma sayildi.
    01.10: setup ilk goruldugunde TP'si gecilmis satirlar sayilmaz (114 satir; sayac 452 gosterip erken tetikledi).
    01.10: strateji bazinda uc maddeye bolundu (`strategy`); C2 kapali donmus sarti yalniz 4H'te -- 1D/1W 25.09'dan
    beri C2 acikken islem aciyor (rapor `--strategy` ile ayni kural).
    Tetik yalniz orneklem: tarih yok, either yok -- tarih tek basina tetiklemesin.
    """
    t = SetupJournal.__table__
    where = [
        t.c.retrace.is_not(None), t.c.first_bar.is_not(None), t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)),
        or_(t.c.strategy != "4h", func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1),
        or_(t.c.retrace.like('%"tp_first":true%'), t.c.retrace.like('%"tp_first":false%'),
            t.c.retrace.like('%"done":true%')),
        # 01.10: ilk goruldugunde TP'si zaten gecilmis satir islem degil (rapor da haric tutar)
        case((t.c.direction == "LONG", t.c.tp > func.json_extract(t.c.retrace, "$.ref")),
             else_=t.c.tp < func.json_extract(t.c.retrace, "$.ref")),
    ]
    if strategy:
        where.append(t.c.strategy == strategy)
    n = await db.scalar(select(func.count()).select_from(t).where(*where)) or 0
    return Progress(bars=[Bar("first_bar'lı çözülmüş setup", n, target)], note=note)


async def _p_market_gated(db: AsyncSession, strategy: str, note: str) -> Progress:
    """03.10 (kullanici): 4H / 1D / 1W market vs limit kapilari gecmis + first_bar diliminde okunur; market %90 ve %80
    RR >= 2 kollari her biri 50 cozulmus islem (TP+SL). Hesap `scripts/market_vs_limit_stat.py` KARAR blogunun aynisi
    (`trade`): market girisi x = 0, stop SL' = k x span, RR = rr0 / k; burada yalniz islem sayilir, fark rapordan.
    C2 kapali donmus sarti yalniz 4H'te (rapor gibi)."""
    t = SetupJournal.__table__
    qual = ("bias_mismatch", "target_taken", "low_quality", "no_cisd", "low_rr", "score7", "tight_stop")
    where = [t.c.strategy == strategy, t.c.retrace.is_not(None), t.c.first_bar.is_not(None),
             t.c.parts_at_levels.is_not(None), t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES) + qual)]
    if strategy == "4h":
        where.append(func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1)
    rows = (await db.execute(select(t.c.direction, t.c.tp, t.c.retrace).where(*where))).all()
    counts = {0.9: 0, 0.8: 0}
    for direction, tp, raw in rows:
        try:
            rt = json.loads(raw)
        except Exception:
            continue
        span, ref = rt.get("span"), rt.get("ref")
        if rt.get("amb") or not span or not ref or rt.get("tp_first") is None:
            continue
        d = (rt.get("d_of") or {}).get("chosen")
        rr0 = ((tp - ref) if direction == "LONG" else (ref - tp)) / span
        if d is None or d >= 1 or rr0 <= 0:
            continue
        for k in counts:
            if rr0 / k >= 2.0:  # cozulmus = tp_first True (TP ya da SL) / False (SL); market x=0 her zaman dolar
                counts[k] += 1
    return Progress(bars=[Bar("market %90 RR ≥ 2 çözülmüş işlem", counts[0.9], 50),
                          Bar("market %80 RR ≥ 2 çözülmüş işlem", counts[0.8], 50)], note=note)


def _p_market_gated_for(strategy: str, note: str):
    async def fn(db: AsyncSession) -> Progress:
        return await _p_market_gated(db, strategy, note)
    return fn


async def _p_bias_outcome(db: AsyncSession, strategy: str, since: Optional[datetime], need: int,
                          note: str) -> Progress:
    """03.10 (kullanici: "bias en onemli konu"): temiz setuplarda bias'i hizali ve ters cozulmus setup, her biri `need`
    (4H taze levels_at >= 04.10 / 200 -- 28.10'da 100'den uzatildi; 1D butun veri / 50). Bias = seviye aninda KAPANMIS son gunun karne bias'i
    (bias_journal.combined) -- `setup_journal.htf_bias` last_seen anina ait, kullanilmaz. C2 kapali donmus sarti yalniz
    4H'te. Kural ve hesap `scripts/bias_outcome_stat.py` ile ayni."""
    t = SetupJournal.__table__
    where = [t.c.strategy == strategy, t.c.levels_at.is_not(None), t.c.parts_at_levels.is_not(None),
             t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)), t.c.outcome.in_(("win", "loss", "signal"))]
    if since is not None:
        where.append(t.c.levels_at >= since)
    if strategy == "4h":
        where.append(func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1)
    where.append(_final_levels_cond(t, strategy))
    rows = (await db.execute(select(t.c.symbol, t.c.direction, t.c.levels_at, t.c.outcome, t.c.shadow)
                             .where(*where))).all()
    kq = select(BiasJournal.symbol, BiasJournal.day, BiasJournal.combined).order_by(BiasJournal.day)
    if since is not None:
        kq = kq.where(BiasJournal.day >= since - timedelta(days=3))
    karne: dict[str, list] = {}
    for sym, day, comb in (await db.execute(kq)).all():
        karne.setdefault(sym, []).append((day, comb))
    n = {"hizali": 0, "ters": 0}
    for sym, direction, lv, outcome, shadow in rows:
        if outcome == "signal":
            try:
                outcome = (json.loads(shadow) if shadow else {}).get("1", {}).get("o")
            except Exception:
                continue
            if outcome not in ("win", "loss"):
                continue
        closed = [c for d, c in karne.get(sym, []) if d + timedelta(hours=24) <= lv]
        b = closed[-1] if closed else None
        if b in ("BULLISH", "BEARISH"):
            n["hizali" if (direction == "LONG") == (b == "BULLISH") else "ters"] += 1
    label = "taze 4H" if strategy == "4h" else strategy.upper()
    return Progress(bars=[Bar(f"{label}, bias hizalı", n["hizali"], need), Bar(f"{label}, bias ters", n["ters"], need)],
                    note=note)


def _p_bias_outcome_for(strategy: str, since: Optional[datetime], need: int, note: str):
    async def fn(db: AsyncSession) -> Progress:
        return await _p_bias_outcome(db, strategy, since, need, note)
    return fn


D1_ALT_THR_SINCE = datetime(2026, 11, 22)   # 1D altcoin esigi 7 (scanner.MIN_QUALITY_SCORE_1D_ALT)


async def _p_d1_alt_thr(db: AsyncSession) -> Progress:
    """22.11: 1D altcoin, RR >= 2, seviyesi kesin, 22.11 sonrasi -- skor 6 (yeni esikte elenen) vs 7+ TP once mi."""
    t = SetupJournal.__table__
    score = func.coalesce(func.json_extract(t.c.parts_final, "$.parts.score"),
                          func.json_extract(t.c.score_parts, "$.score"))
    o = case((t.c.outcome == "signal", func.json_extract(t.c.shadow, '$."1".o')), else_=t.c.outcome)
    rows = (await db.execute(select(score, o).where(
        t.c.strategy == "1d", t.c.market_type == "crypto", t.c.symbol.notin_(("BTCUSDT.P", "ETHUSDT.P")),
        t.c.first_seen >= D1_ALT_THR_SINCE, t.c.entry.is_not(None), t.c.rr >= 2.0,
        t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)), _final_levels_cond(t, "1d"),
    ))).all()
    g = {"6": [0, 0], "7+": [0, 0]}
    for sc_, oc in rows:
        k = "6" if sc_ == 6 else ("7+" if (sc_ or 0) >= 7 else None)
        if k is None or oc not in ("win", "tp_before_entry", "loss"):
            continue
        g[k][0 if oc != "loss" else 1] += 1
    note = " · ".join(f"skor {k}: {w} TP / {l} SL" + (f" %{w / (w + l) * 100:.0f}" if w + l else "") for k, (w, l) in g.items())
    return Progress(bars=[Bar("skor 6 (elenen) çözülmüş", sum(g["6"]), 30), Bar("skor 7+ çözülmüş", sum(g["7+"]), 30)],
                    note=note + " · aynı sayaçla 11.11–22.11: 6 → 6 / 11 (%35), 7+ → 14 / 4 (%78)")


async def _p_runaway_fvg(db: AsyncSession) -> Progress:
    """03.12: 1D'de emri geride kalan FVG'ye gecen (entry_model = "fvg") kapanan islem -- hedef 30; kiyas ayni donem motor girisi."""
    rows = (await db.execute(select(Signal.entry_model, Signal.rr_value, Signal.result, Signal.exit_reason, Signal.market_type).where(
        Signal.timeframe == "1d", Signal.closed_at.is_not(None), Signal.rr_value.is_not(None),
        Signal.created_at >= datetime(2026, 12, 3),
    ))).all()

    def txt(v):
        be = sum(1 for _m, _r, res, ex, _k in v if ex == "be" or res == "breakeven")
        tp = sum(1 for _m, _r, res, ex, _k in v if res == "win" and ex != "be")
        tot = sum(float(r) for _m, r, _res, _ex, _k in v)
        return f"{len(v)} islem {tp} TP / {be} BE / {len(v) - tp - be} SL, {tot:+.1f}R" + (f" ({tot / len(v):+.2f} R/islem)" if v else "")
    fvg = [r for r in rows if r[0] == "fvg"]
    own = [r for r in rows if r[0] != "fvg"]
    return Progress(bars=[Bar("FVG girişli kapanan 1D işlem", len(fvg), 30)],
                    note=f"FVG girişi: {txt(fvg)} · motorun kendi girişi (03.12+): {txt(own)}")


SAME_SETUP_RANK_SINCE = datetime(2026, 12, 12, 11, 15)   # restart ani UTC (12.12 14:15 TSİ; ayni setup kurali + uzak giris MSS canli)


async def _p_d1_supply_1212(db: AsyncSession) -> Progress:
    """12.12: 1D "ayni setup" kota 3 + skor sirasi (motor = BingX). Kume: ayni yon + C1 + C2 kriptoda (BTC/ETH haric) dolum
    sirasina gore 3. dolan kopya -- kapanan islemlerin R'si; ayrica yer degistirme (same_setup_swap) sayisi log'dan degil
    Journal'dan (deleted_reason)."""
    sigs = (await db.execute(select(Signal.symbol, Signal.direction, Signal.crt_bar_time, Signal.purge_time,
                                    Signal.entry_filled_time, Signal.closed_at, Signal.rr_value).where(
        Signal.timeframe == "1d", Signal.market_type == "crypto", Signal.entry_filled_time.is_not(None),
        Signal.symbol.notin_(("BTCUSDT.P", "ETHUSDT.P")), Signal.created_at >= SAME_SETUP_RANK_SINCE,
    ))).all()
    grp: dict = {}
    for _sym, d, c1, c2, ft, ca, r in sigs:
        grp.setdefault((d, c1, c2), []).append((ft, ca, r))
    third = [x for v in grp.values() for x in sorted(v, key=lambda z: z[0])[2:]]
    closed = [x for x in third if x[1] is not None and x[2] is not None]
    tot = sum(float(x[2]) for x in closed)
    t = SetupJournal.__table__
    swaps = await db.scalar(select(func.count()).select_from(t).where(
        t.c.strategy == "1d", t.c.deleted_reason == "same_setup_swap", t.c.last_seen >= SAME_SETUP_RANK_SINCE)) or 0
    note = (f"3. kopya: {len(third)} dolan, {len(closed)} kapanan {tot:+.1f}R"
            + (f" ({tot / len(closed):+.2f} R/işlem)" if closed else "")
            + f" · yer değiştirme (zayıf kopya silindi): {swaps}"
            + " · geçmiş karşı-olgu (11.11–12.12): 3. kopya 14 TP / 4 SL, dolan 7 +3.2R")
    return Progress(bars=[Bar("3. kopya kapanan 1D işlem", len(closed), 10)], note=note)

async def _p_far_mss(db: AsyncSession) -> Progress:
    """12.12: uzak giris -> MSS (`scanner._far_entry_to_mss`, signals.far_mss_from). Kapanan 1D islemlerin R'si + ayni
    setupta eski girisin (Journal `entries` varyanti, e == far_mss_from) duz TP/SL sonucu -- "eski girisle ne olurdu"."""
    rows = (await db.execute(select(Signal.symbol, Signal.direction, Signal.purge_time, Signal.far_mss_from,
                                    Signal.entry_price, Signal.entry_filled_time, Signal.closed_at, Signal.rr_value).where(
        Signal.timeframe == "1d", Signal.far_mss_from.is_not(None)))).all()
    t = SetupJournal.__table__
    closed = [r for r in rows if r.closed_at is not None and r.rr_value is not None]
    tot = sum(float(r.rr_value) for r in closed)
    old_r = new_r = 0.0
    old_n = 0

    def _flat(v):
        return float(v.get("rr") or 0) if v.get("o") == "win" else (-1.0 if v.get("o") == "loss" else 0.0)

    def _var(vs, price):
        return next((v for k, v in vs.items() if isinstance(v, dict) and not k.startswith("_")
                     and v.get("e") is not None and abs(float(v["e"]) - float(price)) < 1e-9), None)
    for r in closed:
        ent = await db.scalar(select(t.c.entries).where(
            t.c.strategy == "1d", t.c.symbol == r.symbol, t.c.direction == r.direction, t.c.purge_time == r.purge_time))
        try:
            vs = json.loads(ent or "{}")
        except Exception:
            vs = {}
        v, m = _var(vs, r.far_mss_from), _var(vs, r.entry_price)
        if v is None or m is None:
            continue
        old_n += 1
        old_r += _flat(v)
        new_r += _flat(m)
    note = (f"{len(rows)} sinyal MSS'e geçti, {len(closed)} kapanan {tot:+.1f}R"
            + (f" ({tot / len(closed):+.2f} R/işlem)" if closed else "")
            + (f" · düz TP/SL, {old_n} eşleşen setup: eski giriş {old_r:+.1f}R / MSS {new_r:+.1f}R" if old_n else "")
            + " · geçmiş karşı-olgu (11.11–12.12, 15 setup): −6.0 → +2.4R")
    return Progress(bars=[Bar("MSS'e geçip kapanan 1D işlem", len(closed), 15)], note=note)


_ORDERLESS_SINCE = datetime(2026, 12, 17)


async def _p_orderless_touch(db: AsyncSession) -> Progress:
    """17.12: emirsiz dokunus kurallariyla (LOW_SCORE_TOUCH_SKIP + kacan-setup FVG `orderless_until`) acilan 1D sinyaller
    (signals.orderless_touch_at) vs ayni donemin diger 1D sinyalleri -- kapanan islem R'si."""
    rows = (await db.execute(select(Signal.orderless_touch_at, Signal.rr_value, Signal.closed_at, Signal.entry_model).where(
        Signal.timeframe == "1d", Signal.created_at >= _ORDERLESS_SINCE, Signal.entry_filled_time.is_not(None)))).all()

    def _grp(rs):
        c = [r for r in rs if r.closed_at is not None and r.rr_value is not None]
        tot = sum(float(r.rr_value) for r in c)
        w = sum(float(r.rr_value) > 0.05 for r in c)
        lo = sum(float(r.rr_value) < -0.05 for r in c)
        return c, tot, f"{len(c)} kapanan {w}W/{len(c) - w - lo}BE/{lo}L {tot:+.1f}R" + (
            f" ({tot / len(c):+.2f} R/işlem)" if c else "")
    mine = [r for r in rows if r.orderless_touch_at is not None]
    c_m, _, txt_m = _grp(mine)
    _, _, txt_o = _grp([r for r in rows if r.orderless_touch_at is None])
    fvg = sum(1 for r in mine if r.entry_model == "fvg")
    note = (f"emirsiz dokunuşla açılan (dolan) {len(mine)}: {txt_m} · FVG'ye taşınan {fvg} · "
            f"karşılaştırma, diğer 1D (17.12+): {txt_o}")
    return Progress(bars=[Bar("emirsiz dokunuşla açılıp kapanan 1D işlem", len(c_m), 15)], note=note)


async def _p_dyn_bias(db: AsyncSession) -> Progress:
    """17.12: dinamik bias olcumu (`scanner._dyn_bias_features`, features.dyn_pass_at) -- bugunku motorun almadigi, bias
    C2'yi gorseydi esigi gecen 1D setuplar: TP once mi SL once mi (24.10 kurali). Kiyas: ayni donemde esigi gecen
    (skor >= esik, RR >= 2) Journal setuplari."""
    from app import score_outcome as so
    t = SetupJournal.__table__
    res = (await db.execute(select(t).where(t.c.strategy == "1d", t.c.first_seen >= _ORDERLESS_SINCE))).mappings().all()
    dyn = [r for r in res if '"dyn_pass_at"' in (r["features"] or "")]
    w = l_ = tpb = 0
    halves: list[tuple[str, int]] = []
    for r in dyn:
        o, _rr = so.outcome_of(r)
        if o in ("win", "tp_before_entry"):
            w += 1
            tpb += o == "tp_before_entry"
            halves.append((str(r["first_seen"]), 1))
        elif o == "loss":
            l_ += 1
            halves.append((str(r["first_seen"]), 0))
    base = so.stats([x for x in so.collect(res, strategy="1d")
                     if (x["pal"].get("score") or 0) >= so.THR["1d"] and x["rr"] >= so.CAND_MIN_RR])
    halves.sort()
    h = len(halves) // 2
    hw = [sum(v for _, v in p) / len(p) * 100 if p else None for p in (halves[:h], halves[h:])]
    note = (f"dinamik bias ile eşiği geçen {len(dyn)} setup: {w} TP önce ({tpb} dolmadan) / {l_} SL önce"
            + (f" (%{w / (w + l_) * 100:.0f})" if w + l_ else "")
            + (f" · yarılar %{hw[0]:.0f} / %{hw[1]:.0f}" if all(v is not None for v in hw) else "")
            + (f" · kıyas, eşiği geçen 1D (17.12+): %{base['wr']:.0f} ({base['res']} çözülmüş)" if base["res"] else ""))
    return Progress(bars=[Bar("dinamik bias ile geçen, çözülmüş 1D setup", w + l_, 30)], note=note)


async def _p_reclaim_penalty(db: AsyncSession) -> Progress:
    """Zayif C2 geri donusu cezasi (-4) alan, ham skoru esigi gecen, cozulmus Journal setupu -- strateji basina 20.

    Rapor `scripts/reclaim_penalty_stat.py` ile ayni kume: 19.09+ (ceza o gun -4 oldu), 4H'te C2 kapali donmus,
    ham skor = raw - reclaim >= esik (tavan SMT'den once uygulandigi icin bu esitlik tavan durumunda da dogru).
    Sonuc `outcome` win/loss; setup sinyale donustuyse `shadow["1"].o`.
    """
    t = SetupJournal.__table__
    pal = t.c.parts_at_levels
    res = or_(t.c.outcome.in_(("win", "loss")),
              (t.c.outcome == "signal") & func.json_extract(t.c.shadow, '$."1".o').in_(("win", "loss")))
    bars = []
    for strat, thr in (("4h", 7), ("1d", 7)):   # 22.11: 1W kapatildi -- cubugu madde tetigini bekletmesin
        if strat == "4h":
            def part(k):
                return func.json_extract(pal, f"$.{k}")
        else:
            # 03.10: 1D/1W'de skor `analysis_parts` ile ayni -- parts_final (sinyal / C2 kapanisi), yoksa son skor;
            # yalniz seviyesi kesin satir (`_final_levels_cond`). Eskiden parts_at_levels: 1D "21/20" sayiyordu, dogrusu 1.
            def part(k):
                return func.coalesce(func.json_extract(t.c.parts_final, f"$.parts.{k}"),
                                     func.json_extract(t.c.score_parts, f"$.{k}"))
        rec = part("reclaim")
        raw = func.coalesce(part("raw"), part("score"))
        n = await db.scalar(select(func.count()).select_from(t).where(
            t.c.strategy == strat, t.c.first_seen >= datetime(2026, 9, 19), t.c.entry.is_not(None),
            t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)), rec == -4, raw - rec >= thr, res,
            or_(t.c.strategy != "4h", func.json_extract(pal, "$.c2_closed") == 1),
            _final_levels_cond(t, strat),
        )) or 0
        bars.append(Bar(f"{strat.upper()} ceza alan, ham skor ≥ {thr}", n, 20))
    return Progress(bars=bars, note="03.10: 4H okundu (ceza kalır, 58 çözülmüş) · 1D/1W yalnız seviyesi kesin satırla — "
                                    "veri birikiyor")


async def _p_entry_models(db: AsyncSession) -> Progress:
    """Entry varyanti tasiyan setup sayisi (karar esigi varyant basina 60)."""
    t = _journal_table()
    n = await db.scalar(
        select(func.count()).select_from(t).where(_journal_col("entries").is_not(None))
    ) or 0
    return Progress(bars=[Bar("entry varyantli setup", n, 60)])


async def _p_bpr(db: AsyncSession) -> Progress:
    """BPR bolgesi olan setup sayisi (karar esigi 40 cozulmus setup)."""
    t = _journal_table()
    n = await db.scalar(
        select(func.count()).select_from(t).where(_journal_col("entries").like('%bpr_near%'))
    ) or 0
    return Progress(bars=[Bar("BPR'li setup", n, 40)])


async def _p_bpr_leg(db: AsyncSession) -> Progress:
    """Karar verilebilir `bfvg_near` sayisi (karar esigi 40).

    `bfvg_near` TASIYAN satiri saymak yetmiyor (24.09): cogu `imm` (seviye donarken fiyat
    adayin gerisinde) ya da henuz sonuclanmamis -- 96 satirda karar verilebilir yalniz 33 vardi
    ve madde erken "aksiyon bekliyor"a dustu. Kurallar `entry_model_stat.tally` ile ayni.
    Gerekce: IZLEME.md "BPR bacagi".
    """
    t = _journal_table()
    rows = (await db.execute(
        select(_journal_col("entries")).select_from(t)
        .where(_journal_col("entries").like('%bfvg_near%'))
    )).scalars().all()
    n = 0
    for raw in rows:
        try:
            v = (json.loads(raw) if isinstance(raw, str) else raw or {}).get("bfvg_near") or {}
        except (ValueError, AttributeError):
            continue
        if v.get("o") in ("win", "loss", "tp_before_entry", "no_touch") and not v.get("imm"):
            n += 1
    return Progress(bars=[Bar("karar verilebilir bacak setup'ı", n, 40)])


async def _p_cfvg(db: AsyncSession) -> Progress:
    """CISD kirilim FVG'si olcumu tasiyan setup sayisi (karar esigi 60 eslenmis setup).

    22.09'dan itibaren yazilir. Pencere FVG'siz kapanirsa da satir yazilir (`no_fvg`), yani
    sayac "model uygulanabildi mi" degil "olcum tamamlandi mi" sayar; karar verilebilir
    (eslenmis) alt kume raporda. Gerekce: IZLEME.md "CISD kirilim FVG'si".
    """
    t = _journal_table()
    n = await db.scalar(
        select(func.count()).select_from(t).where(_journal_col("entries").like('%cfvg_near%'))
    ) or 0
    return Progress(bars=[Bar("kırılım FVG'si ölçülen setup", n, 60)])


async def _p_1d_c2_open(db: AsyncSession) -> Progress:
    """25.09 sonrasi C2 acikken (purge + 24s'ten once) dolup kapanan 1D islem."""
    n = await _closed_count(
        db, Signal.timeframe == "1d", Signal.entry_filled_time >= datetime(2026, 9, 25),
        Signal.purge_time.is_not(None),
        func.julianday(Signal.entry_filled_time) < func.julianday(Signal.purge_time) + 1.0,
    )
    return Progress(bars=[Bar("C2 açıkken dolan kapalı 1D işlem", n, 10)])


async def _p_purge_threshold(db: AsyncSession) -> Progress:
    """Restart sonrasi esik alti supurmeli (features.sweep_pct < 0.05), sonuclanmis Journal satiri (esik 30)."""
    t = SetupJournal.__table__
    n = await db.scalar(
        select(func.count()).select_from(t).where(
            t.c.first_seen >= datetime(2026, 9, 28),
            func.json_extract(t.c.features, "$.sweep_pct") < 0.05,
            t.c.outcome.in_(("win", "loss")),
        )
    ) or 0
    return Progress(bars=[Bar("eşik altı sonuçlanmış setup", n, 30)])


async def _p_nearest_zone(db: AsyncSession) -> Progress:
    """Restart sonrasi (28.09+) bolge girisli (ifvg/bpr) kapali sinyal (karar esigi 10)."""
    n = await _closed_count(
        db, Signal.entry_model.in_(("ifvg", "bpr")), Signal.created_at >= datetime(2026, 9, 28),
    )
    return Progress(bars=[Bar("bölge girişli kapalı sinyal (28.09+)", n, 10)])


async def _kl_count(db: AsyncSession, cond) -> int:
    """29.09+ Journal satiri, key level olcumu dolu, sonuclanmis (win/loss), KARAR KUMESI + ek kosul.

    01.10: karar kumesi IZLEME.md'deki gibi kapilari gecmis + RR >= 2 + 4H'te C2 kapali donmus. Eskiden butun
    satirlari (CRT sayilmayan adaylar ve kapida elenenler dahil) sayiyordu; madde 407/177 ile "aksiyon bekliyor"a
    dustu, karar kumesinde 9 setup vardi.
    """
    t = SetupJournal.__table__
    qual_fail = tuple(PRE_SETUP_STAGES | {"bias_mismatch", "target_taken", "low_quality", "no_cisd", "low_rr",
                                          "score7", "tight_stop"})
    return await db.scalar(
        select(func.count()).select_from(t).where(
            t.c.first_seen >= datetime(2026, 9, 29),
            func.json_extract(t.c.features, "$.key_level_n").is_not(None),
            t.c.outcome.in_(("win", "loss")),
            t.c.best_stage.not_in(qual_fail), t.c.rr >= 2.0,
            or_(t.c.strategy != "4h", func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1),
            cond(t),
        )
    ) or 0


async def _p_key_level_filter(db: AsyncSession) -> Progress:
    """Key level'siz (key_level_n = 0) ve key level'li sonuclanmis setup; her grupta 20."""
    none = await _kl_count(db, lambda t: func.json_extract(t.c.features, "$.key_level_n") == 0)
    some = await _kl_count(db, lambda t: func.json_extract(t.c.features, "$.key_level_n") > 0)
    return Progress(bars=[Bar("key level'siz", none, 30), Bar("key level'li", some, 30)])


async def _p_liq_beyond(db: AsyncSession) -> Progress:
    """Purge otesinde 0.5 ATR icinde alinmamis likidite olan / olmayan sonuclanmis setup; her grupta 20."""
    near = await _kl_count(db, lambda t: func.json_extract(t.c.features, "$.liq_beyond_atr") <= 0.5)
    far = await _kl_count(db, lambda t: func.coalesce(func.json_extract(t.c.features, "$.liq_beyond_atr"), 99) > 0.5)
    return Progress(bars=[Bar("yakında (≤ 0.5 ATR)", near, 20), Bar("uzak / yok", far, 20)])


async def _p_liq_near_bonus(db: AsyncSession) -> Progress:
    """Purge otesinde <= 0.5 ATR alinmamis likidite olan / olmayan sonuclanmis setup, YALNIZ 02.10+ (her grupta 50).

    Hipotez 29.09-01.10 verisinden cikti; karar ayni veriyle verilirse sonuc sisik olur, o yuzden sayac taze veriden
    baslar. Kume: motorun CRT saydigi + RR >= 2 + 4H'te C2 kapali donmus.
    """
    t = SetupJournal.__table__
    notcrt = tuple(PRE_SETUP_STAGES - {"not_selected"})
    atr = func.json_extract(t.c.features, "$.liq_beyond_atr")

    async def _n(cond) -> int:
        return await db.scalar(select(func.count()).select_from(t).where(
            t.c.first_seen >= datetime(2026, 10, 2),
            func.json_extract(t.c.features, "$.key_level_n").is_not(None),
            t.c.outcome.in_(("win", "loss")), t.c.best_stage.not_in(notcrt), t.c.rr >= 2.0,
            or_(t.c.strategy != "4h", func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1),
            cond,
        )) or 0
    near = await _n(atr <= 0.5)
    other = await _n(func.coalesce(atr, 99) > 0.5)
    return Progress(bars=[Bar("yakın (≤ 0.5 ATR)", near, 50), Bar("uzak / yok", other, 50)])


async def _p_c1_shape(db: AsyncSession) -> Progress:
    """TP fitili >= 0.40 / kisa C1 sonuclanmis setup (motorun CRT saydigi, RR >= 2); fitilli grupta 100.

    21.10: H1 (C1-C2 ayni renk) kapandi, sayac H2'ye gecti. C1 olcumu donmus kopyadan (`features_at_levels`):
    30.09 oncesi `features` baska C1'le ezilmis olabilir.
    """
    t = SetupJournal.__table__
    notcrt = tuple(PRE_SETUP_STAGES - {"not_selected"})
    col = func.json_extract(func.coalesce(t.c.features_at_levels, t.c.features), "$.c1_tp_wick_frac")

    async def _n(cond) -> int:
        return await db.scalar(select(func.count()).select_from(t).where(
            col.is_not(None), cond, t.c.outcome.in_(("win", "loss")), t.c.best_stage.not_in(notcrt), t.c.rr >= 2.0,
        )) or 0
    return Progress(bars=[Bar("TP fitili ≥ 0.40", await _n(col >= 0.40), 100), Bar("kısa fitil", await _n(col < 0.40), 100)])


C1_WEAK_SINCE = datetime(2026, 10, 29)   # 4H yeni skor tablosu (crt_engine.SCORE_V2_TFS) -- skor kapisi taklidi ayni tabloyla


async def _p_c1_weak(db: AsyncSession) -> Progress:
    """29.11 (kullanici): 4H C1 govde filtresi (c1_weak, 30.09) kazanan mi eliyor? Eliminated sayfasi TP once olcusune
    gecince 4H kriptoda "Kazanc kesiyor" cikti. Karar kumesi: 4H kripto c1_weak satirlari, purge >= 29.10, RR >= 2, filtre
    olmasaydi sinyal olabilirdi (skor >= 6, bias ters degil, teyit kapisi: key level ya da guclu CISD). Kiyas: ayni donemde
    BUTUN kapilari gecmis 4H kripto setuplar (sinyal dolsun dolmasin + market_off; golge k=1) -- `eliminated._baseline` kurali.
    Sonuc TP once mi (24.10); dolum bazli WR ikinci satir. Tetik taraf basina 60 cozulmus."""
    from app.score_outcome import THR, outcome_of, wr_test
    from app.setup_journal import analysis_parts
    t = SetupJournal.__table__
    base_q = (t.c.strategy == "4h", t.c.market_type == "crypto", t.c.purge_time >= C1_WEAK_SINCE)
    weak = (await db.execute(select(t).where(*base_q, t.c.best_stage == "c1_weak", t.c.rr >= 2.0)
                             .order_by(t.c.purge_time))).mappings().all()
    gw = []   # (sonuc) karar kumesi
    for r in weak:
        pal, _fe = analysis_parts(r)
        if not pal or "key_level" not in pal:
            continue
        if (r["score"] or 0) < THR["4h"] or (pal.get("htf") or 0) < 0:
            continue
        if not pal.get("key_level") and not pal.get("cisd"):
            continue
        gw.append(r["outcome"])
    passed = (await db.execute(select(t.c.best_stage, t.c.outcome, t.c.shadow, t.c.entries, t.c.rr).where(
        *base_q, or_(t.c.outcome == "signal", t.c.best_stage.in_(("waiting", "week_close", "market_off")))))).all()
    gb = []
    for _st, o, sh, ent, rr in passed:
        o2, rr2 = outcome_of({"outcome": o, "shadow": sh, "entries": ent, "rr": rr})
        if (rr2 or 0.0) >= 2.0:
            gb.append(o2)

    def _s(outs: list, fill_only: bool = False) -> dict:
        wins = ("win",) if fill_only else ("win", "tp_before_entry")
        w = sum(1 for o in outs if o in wins)
        l_ = sum(1 for o in outs if o == "loss")
        return {"res": w + l_, "w": w, "l": l_, "wr": (w / (w + l_) * 100) if w + l_ else None,
                "tbe": sum(1 for o in outs if o == "tp_before_entry")}

    sw, sb = _s(gw), _s(gb)
    fw, fb = _s(gw, True), _s(gb, True)

    def _t(s):
        return f"{s['w']} / {s['l']} (%{s['wr']:.0f})" if s["res"] else "çözülmüş yok"
    note = f"c1_weak TP önce {_t(sw)}, {sw['tbe']}'i dolmadan · kapıları geçenler {_t(sb)}, {sb['tbe']}'i dolmadan"
    if sw["res"] and sb["res"]:
        d, p_hi, _p_lo = wr_test(sw, sb)
        note += f" · fark {d:+.0f} puan (p {p_hi:.2f})"
    note += f" · dolum bazlı: c1_weak {_t(fw)} · geçenler {_t(fb)}"
    res_w = [o for o in gw if o in ("win", "tp_before_entry", "loss")]
    if len(res_w) >= 10:
        h = len(res_w) // 2
        halves = [_s(res_w[:h]), _s(res_w[h:])]
        note += " · c1_weak yarılar " + " / ".join(f"%{x['wr']:.0f}" for x in halves)
    return Progress(bars=[Bar("c1_weak karar kümesi (çözülmüş)", sw["res"], 60),
                          Bar("kapıları geçen 4H kripto (çözülmüş)", sb["res"], 60)], note=note)


async def _p_cisd_mss(db: AsyncSession) -> Progress:
    """Kapilardan gecmis, dolumdan once kapanisla kirilim olculmus cozulmus setup: sadece CISD / CISD + MSS (20)."""
    import json as _json
    t = SetupJournal.__table__
    qual_fail = tuple(PRE_SETUP_STAGES | {"bias_mismatch", "target_taken", "low_quality", "no_cisd", "low_rr",
                                          "score7", "tight_stop"})
    rows = (await db.execute(select(t.c.entries, t.c.retrace).where(
        func.json_extract(t.c.retrace, "$.brk").is_not(None), t.c.best_stage.not_in(qual_fail),
        func.json_extract(t.c.entries, "$.chosen.o").in_(("win", "loss")),
        func.json_extract(t.c.entries, "$.chosen.rr") >= 2,
    ))).all()
    only = both = 0
    for ents, rt in rows:
        try:
            fill = str(_json.loads(ents)["chosen"].get("t") or "")[:19]
            brk = _json.loads(rt)["brk"]
        except Exception:
            continue
        ca = fill and brk.get("cisd") and str(brk["cisd"])[:19] < fill
        ma = fill and brk.get("mss") and str(brk["mss"])[:19] < fill
        only += 1 if ca and not ma else 0
        both += 1 if ca and ma else 0
    return Progress(bars=[Bar("sadece CISD", only, 20), Bar("CISD + MSS", both, 20)])


async def _p_prefill_signal(db: AsyncSession) -> Progress:
    """Kosusu olculmus kapali gercek sinyal: >= %50 kosan / digerleri -- 03.10'dan beri grup basina 100 (kullanici:
    "10 setup cok az"; 03.10'da 10/10 okumasi kapatilip geri acildi). Hiz ~2 islem/gun/grup -> ~50 gun."""
    hi = await _closed_count(db, Signal.prefill_run >= 0.5, Signal.result.is_not(None), _NO4H_SIG)   # 12.12: 4H haric
    lo = await _closed_count(db, Signal.prefill_run < 0.5, Signal.result.is_not(None), _NO4H_SIG)
    return Progress(bars=[Bar("≥ %50 koşup dolan", hi, 100), Bar("diğerleri", lo, 100)],
                    note="03.10 ara okuma (10/10): ≥ %50 koşan daha iyi — SL %40 / %90, +0.30 / −0.65 R")


async def _p_ifvg_from_c2(db: AsyncSession) -> Progress:
    """29.09+ bolge girisli (ifvg/bpr) kapali sinyal (esik 10); 28.09 'en yakin bolge' maddesiyle ayni oturumda okunur."""
    n = await _closed_count(
        db, Signal.entry_model.in_(("ifvg", "bpr")), Signal.created_at >= datetime(2026, 9, 29),
    )
    return Progress(bars=[Bar("bölge girişli kapalı sinyal (29.09+)", n, 10)])


async def _p_c2_refreeze(db: AsyncSession) -> Progress:
    """C2 kapanisinda yeniden dondurulan 4H satiri (restart sonrasi dolmaya baslar)."""
    t = SetupJournal.__table__
    n = await db.scalar(
        select(func.count()).select_from(t).where(t.c.strategy == "4h", t.c.pre_c2.is_not(None))
    ) or 0
    # 28.09: cubuk kaldirildi -- yeniden dondurulan satir sayisi (104) karar kumesini (kapilari gecmis kullanilabilir
    # 4H satiri, 28.09'da 3) saymiyordu, madde erken "aksiyon"a dustu. Sayi note'ta, tetik yalniz tarih.
    # 03.10 (kullanici: tarih tetigi yok, yalniz yeterli veri): karar kumesi = kapilari gecmis, yeniden dondurulmus,
    # cozulmus 4H satiri (28.09'daki "tum yeniden dondurulmus satir" sayaci kumeyi saymiyordu).
    usable = await db.scalar(select(func.count()).select_from(t).where(
        t.c.strategy == "4h", t.c.pre_c2.is_not(None),
        t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES | {"bias_mismatch", "target_taken", "low_quality", "no_cisd",
                                                         "low_rr", "score7", "tight_stop"})),
        t.c.outcome.in_(("win", "loss", "signal")),
    )) or 0
    return Progress(bars=[Bar("kapıları geçmiş, yeniden dondurulmuş çözülmüş 4H", usable, 30)],
                    note=f"toplam {n} yeniden dondurulmuş 4H satırı")


async def _p_c2_open_fill(db: AsyncSession) -> Progress:
    """4H: C2 acikken CISD onayli + kapilari gecmis donmus, C2-acik kolu sonuclanmis satir (esik 30)."""
    t = SetupJournal.__table__
    n = await db.scalar(
        select(func.count()).select_from(t).where(
            t.c.strategy == "4h", t.c.pre_c2.is_not(None),
            func.json_extract(t.c.pre_c2, "$.stage_at_levels") == "c2_open",
            func.json_extract(t.c.pre_c2, "$.o").in_(("win", "loss", "open", "no_c2_fill")),
        )
    ) or 0
    return Progress(bars=[Bar("karşılaştırılabilir 4H setup", n, 30)])


async def _p_zone_presence(db: AsyncSession) -> Progress:
    """Karar dilimi (C2 kapali donmus, skor >= 7, RR >= 2) cozulmus Journal setupu: bolgeli / bolgesiz (esik 30)."""
    t = SetupJournal.__table__
    pal = func.json_extract(t.c.parts_at_levels, "$.score")
    base = [
        t.c.entries.is_not(None), t.c.outcome.in_(("win", "loss")), t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)),
        pal >= 7, func.json_extract(t.c.entries, "$.chosen.rr") >= 2,
        or_(t.c.strategy == "1h", func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1),
    ]
    has_zone = or_(func.json_extract(t.c.entries, "$.bpr_near").is_not(None),
                   func.json_extract(t.c.entries, "$.ifvg_near").is_not(None))
    var = await db.scalar(select(func.count()).select_from(t).where(*base, has_zone)) or 0
    yok = await db.scalar(select(func.count()).select_from(t).where(*base, ~has_zone)) or 0
    return Progress(bars=[Bar("bölgeli (IFVG/BPR)", var, 30), Bar("bölgesiz", yok, 30)])


async def _p_week_gap(db: AsyncSession) -> Progress:
    """Hafta boslugu kapisinda elenen setup sayisi (karar esigi 10)."""
    t = _journal_table()
    n = await db.scalar(
        select(func.count()).select_from(t).where(
            or_(t.c.best_stage == "week_gap", t.c.deleted_reason == "week_gap")
        )
    ) or 0
    return Progress(bars=[Bar("week_gap elemesi", n, 10)])


async def _p_pd_midnight(db: AsyncSession) -> Progress:
    """Duzeltmeden SONRA 00:00-00:30 UTC penceresinde dogan setup sayisi.

    Taban ve hedef oran calisma notlarinda: IZLEME.md -> "Gece yarisi PDH/PDL kaymasi duzeltildi".
    """
    t = SetupJournal.__table__
    n = await db.scalar(
        select(func.count()).select_from(t).where(
            t.c.score_parts.is_not(None),
            t.c.first_seen >= datetime(2026, 9, 18, 9, 0),
            func.strftime("%H:%M", t.c.first_seen) < "00:30",
        )
    ) or 0
    return Progress(bars=[Bar("düzeltmeden sonra 00:00–00:30 penceresinde setup", n, 100)])


async def _p_bias_journal(db: AsyncSession) -> Progress:
    """Karnede kac satir var, kac tanesi yonlu + sonucu gelmis (karar esigi ufuk basina 500)."""
    t = BiasJournal.__table__
    n = await db.scalar(select(func.count()).select_from(t)) or 0
    yonlu = await db.scalar(
        select(func.count()).select_from(t)
        .where(t.c.combined.in_(("BULLISH", "BEARISH")), t.c.fwd_3d.is_not(None))
    ) or 0
    # Tarih de kosul: tarih olmadan karne 500 satiri ilk gun astigi icin madde 9 gun erken
    # "aksiyon" diye bagiriyordu. Baslik "ilk okuma 28.09" diyor ama o okuma 21.09'da yapildi
    # (hard filtre kaldi); kalan iki alt sorunun tarihi 03.10 -- trigger ile ayni (24.09).
    return Progress(bars=[Bar("yönlü satır (fwd_3d dolu)", yonlu, 500)],
                    note=f"{n} satır karnede")


_NONSIGNAL_TFS = (("1d", "1D"), ("1w", "1W"), ("1h", "1H (kapalı)"))   # 12.12: 4H kapatildi


async def _p_nonsignal_outcomes(db: AsyncSession) -> Progress:
    """22.10 (kullanici): aktif sinyale DONUSMEMIS butun Journal setuplari kac TP / kac SL. Surekli izleme, tetik yok.

    "Donusmemis" = `outcome != 'signal'` (sinyale donusen satirin izlemesi durur; waiting'e ulasip dolmadan silinen
    setup izlemeye geri doner ve burada sayilir). TP = `win` (giris doldu -> TP), SL = `loss` (giris doldu -> SL);
    `tp_before_entry`, `ambiguous` (ayni mumda giris+TP), dolmadi/izleniyor ayri. Strateji x {CRT sayilan, motorun CRT
    saymadigi aday (PRE_SETUP_STAGES)}. Seviyeler ilk goruldugu haliyle donmus Journal seviyeleri -- duz TP/SL,
    kismi kar/BE yok; 03.10 oncesi 1D/1W satirlarinin cogu C2 acikken donmus (SL yonune yanli)."""
    t = SetupJournal.__table__
    pre = t.c.best_stage.in_(tuple(PRE_SETUP_STAGES))
    week_ago = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=7)

    def _n(cond):
        return func.sum(case((cond, 1), else_=0))

    rows = (await db.execute(select(
        t.c.strategy, pre.label("pre"), func.count(),
        _n(t.c.outcome == "win"), _n(t.c.outcome == "loss"),
        _n(t.c.outcome == "tp_before_entry"), _n(t.c.outcome == "ambiguous"),
        _n(and_(t.c.outcome == "win", t.c.first_seen >= week_ago)),
        _n(and_(t.c.outcome == "loss", t.c.first_seen >= week_ago)),
    ).where(or_(t.c.outcome.is_(None), t.c.outcome != "signal"), t.c.strategy.notin_(("sd", "sd1h", "sd15m")),
            ).group_by(t.c.strategy, pre))).all()
    agg = {(r[0], bool(r[1])): [int(x or 0) for x in r[2:]] for r in rows}

    def _wr(tp: int, sl: int) -> str:
        return f"%{tp / (tp + sl) * 100:.1f}" if tp + sl else "—"

    table = [["Strateji", "Küme", "Setup", "TP", "SL", "Win %", "Girişsiz TP", "Aynı mum", "Son 7 gün TP / SL"]]
    tot = [0] * 7
    for code, label in _NONSIGNAL_TFS:
        for is_pre, kume in ((False, "CRT sayılan"), (True, "CRT sayılmayan aday")):
            v = agg.get((code, is_pre))
            if not v or (code == "1h" and not v[0]):
                continue
            n, tp, sl, tbe, amb, tp7, sl7 = v
            tot = [a + b for a, b in zip(tot, v)]
            table.append([label, kume, str(n), str(tp), str(sl), _wr(tp, sl), str(tbe), str(amb), f"{tp7} / {sl7}"])
    n, tp, sl, tbe, amb, tp7, sl7 = tot
    table.append(["Toplam", "", str(n), str(tp), str(sl), _wr(tp, sl), str(tbe), str(amb), f"{tp7} / {sl7}"])
    return Progress(table=table,
                    note="TP / SL = giriş doldu, sonra TP / SL (düz, kısmi kâr yok) · Girişsiz TP = fiyat girişe "
                         "dönmeden TP'ye gitti · Aynı mum = giriş ve TP aynı mumda · son 7 gün = ilk görülme")


# 22.11 (kullanici): 1D Potential Signals izlemesi -- motorun ALMADIGI kaliteli 1D setuplar (potential_notices; 1W kapali).
# Sonuc Potential Signals sayfasinin kendi hesabindan (`potential_signals.build_potential_signals`: zincir takibi, eski satirda
# bildirim seviyeleriyle store mumlari, yoksa Journal) -- iki yerde ayri mantik yok. Hesap ~2 sn: 10 dk onbellek.
POT1D_MIN_RESOLVED = 30     # alarm: kapi / kil payi grubunda cozulmus
POT1D_R_BAND = 0.15         # alarm: dolum bazli R / dolan >= bu
POT1D_TP_PCT = 50.0         # alarm: TP once orani >= bu
_POT1D_CACHE: dict = {}


def _pot1d_r(r) -> float:
    """Dolum bazli R: TP (dolmadan) = 0 (emir dolmazdi), SL -1, digerleri zincirin kendi R'si."""
    res = r.get("result")
    if res == "sl":
        return -1.0
    if res == "tp_nofill":
        return 0.0
    if r.get("result_r") is not None:
        return float(r["result_r"])
    rr = float(r.get("rr") or 0)
    return {"tp": 0.75 * rr, "be50": 0.25 * rr}.get(res, 0.0)


def _pot1d_row(label: str, g: list) -> tuple[list, dict]:
    c = lambda k: sum(1 for r in g if r.get("result") == k)  # noqa: E731
    tp, tpn, be, sl = c("tp"), c("tp_nofill"), c("be50") + c("be"), c("sl")
    filled = tp + be + sl
    rsum = sum(_pot1d_r(r) for r in g if r.get("result") in ("tp", "be50", "be", "sl"))
    tp_pct = (tp + tpn) / (tp + tpn + sl) * 100 if tp + tpn + sl else None
    rps = rsum / filled if filled else None
    st = dict(n=len(g), resolved=tp + tpn + be + sl, tp_pct=tp_pct, rps=rps)
    return [label, str(len(g)), str(tp), str(tpn), str(be), str(sl), str(len(g) - tp - tpn - be - sl),
            f"%{tp_pct:.0f}" if tp_pct is not None else "—", f"{rps:+.2f}" if rps is not None else "—"], st


def _pot1d_near(r) -> bool:
    """Kil payi: sinyale donmesine bir adim kalan -- skor esigin 1 altinda (1D 6, altcoin 7 -> 5 / 6) ya da RR 1.8-2."""
    # 29.11: etiket yerine KAPI KODU -- 28.11'de sutun Turkcelesince ("Skor eşiğin altında") Ingilizce etiket eslesmesi
    # ("score below") hic tutmuyordu, kil payi 0 gosteriyordu.
    gate = r.get("gate_code") or ""
    alt = (r.get("symbol") or "").endswith("USDT.P") and r.get("symbol") not in ("BTCUSDT.P", "ETHUSDT.P")
    if gate == "low_quality":
        return (r.get("score") or 0) >= (6 if alt else 5)
    if gate == "low_rr":
        return 1.8 <= float(r.get("rr") or 0) < 2.0
    return False


async def _p_pot_1d(db: AsyncSession) -> Progress:
    """Kapi basina: dolup TP / dolmadan TP / %50+BE ya da BE / SL / acik, TP once orani, dolum bazli R. Ek satirlar: kil payi,
    sinyale donen zincirler, ayni donemin gercek 1D sinyalleri (referans). Cubuk = ALARM: kazanc kesen grup sayisi."""
    import time as _time
    now = _time.monotonic()
    if _POT1D_CACHE.get("at") and now - _POT1D_CACHE["at"] < 600:
        return _POT1D_CACHE["p"]
    from app import potential_signals as P
    try:
        from app.market_data import market_data
        store = market_data.store
    except Exception:
        store = None
    rows, page = [], 1
    while True:
        d = await P.build_potential_signals(db, tf="1d", date_from="", page=page, store=store)
        rows += d["rows"]
        if page >= int(d.get("pages") or 1):
            break
        page += 1
    signal = [r for r in rows if str(r.get("status") or "").startswith("signal")]
    pot = [r for r in rows if r not in signal]
    table = [["grup", "n", "TP (dolup)", "TP (dolmadan)", "%50+BE / BE", "SL", "açık", "TP önce", "R / dolan"]]
    groups: dict[str, list] = {}
    for r in pot:
        g_ = r.get("gate")
        groups.setdefault(g_ if g_ and g_ != "—" else "kapı yok (yeni zincir: CRT / düşük kalite)", []).append(r)
    alarms = []
    for label in sorted(groups, key=lambda k: -len(groups[k])):
        line, st = _pot1d_row(label, groups[label])
        table.append(line)
        if (st["resolved"] >= POT1D_MIN_RESOLVED and st["rps"] is not None and st["rps"] >= POT1D_R_BAND
                and (st["tp_pct"] or 0) >= POT1D_TP_PCT):
            alarms.append(label)
    line, _ = _pot1d_row("TOPLAM (potansiyel)", pot)
    table.append(line)
    near = [r for r in pot if _pot1d_near(r)]
    line, st = _pot1d_row("kıl payı (skor eşik−1 / RR 1.8–2)", near)
    table.append(line)
    if (st["resolved"] >= POT1D_MIN_RESOLVED and st["rps"] is not None and st["rps"] >= POT1D_R_BAND
            and (st["tp_pct"] or 0) >= POT1D_TP_PCT):
        alarms.append("kıl payı")
    line, _ = _pot1d_row("sinyale dönen zincir", signal)
    table.append(line)
    # Referans: ayni donemde gercek 1D sinyaller (motorun yonetimiyle kapanan R)
    since = datetime(2026, 10, 24)
    sig = (await db.execute(select(Signal.exit_reason, Signal.rr_value).where(
        Signal.timeframe == "1d", Signal.result.is_not(None), Signal.created_at >= since))).all()
    tp_ = sum(1 for e, _ in sig if e == "tp"); be_ = sum(1 for e, _ in sig if e == "be"); sl_ = sum(1 for e, _ in sig if e == "sl")
    rs = sum(float(v or 0) for _, v in sig)
    table.append(["gerçek 1D sinyal (24.10+, referans)", str(len(sig)), str(tp_), "—", str(be_), str(sl_), "—",
                  f"%{(tp_ + be_) / (tp_ + be_ + sl_) * 100:.0f}" if tp_ + be_ + sl_ else "—",
                  f"{rs / len(sig):+.2f}" if sig else "—"])
    pot_res = [r for r in pot if r.get("result") in ("tp", "tp_nofill", "be50", "be", "sl")]
    nofill = sum(1 for r in pot_res if r.get("result") == "tp_nofill")
    tps = sum(1 for r in pot_res if r.get("result") in ("tp", "tp_nofill"))
    note = (f"{len(pot)} potansiyel · TP'ye gidenlerin {nofill}/{tps}'i girişe dönmeden gitti (hiçbir kapı değişikliği "
            f"yakalayamaz → giriş tipi sorusu) · alarm: kapı ya da kıl payı ≥ {POT1D_MIN_RESOLVED} çözülmüş, R/dolan ≥ "
            f"+{POT1D_R_BAND}, TP önce ≥ %{POT1D_TP_PCT:.0f}" + (f" · KAZANÇ KESEN: {', '.join(alarms)}" if alarms else ""))
    prog = Progress(bars=[Bar("kazanç kesen kapı (1 olunca aksiyon)", len(alarms), 1)], note=note, table=table)
    _POT1D_CACHE.update(at=now, p=prog)
    return prog


BIAS_FID_SINCE = datetime(2026, 10, 22)   # 21.10 hiz siniri (100410) tekrar denemesi canli -- oncesinde restart'ta bos seri bias'i bozuyordu
BIAS_FID_DAYCHANGE = timedelta(minutes=35)
# Nedeni bulunup DUZELTILEN olaylar (29.11): sembol, pencere (first_seen, UTC), neden. Sayactan dusulur, notta ayri yazilir --
# alarm kalici 4'te kalmasin, yeni hata 1'den baslasin. Yalniz kok nedeni kodda kapatilmis olay buraya girer.
BIAS_FID_KNOWN = [
    ("US100", datetime(2026, 11, 26, 0, 8), datetime(2026, 11, 27, 0, 9),
     "26.11 US100: günlük yenilemede derin 1H çekimi yarım kaldı (100410), seri 20–25.11 boşluklu — 29.11 düzeltildi"),
]


async def _p_bias_fidelity(db: AsyncSession) -> Progress:
    """Surekli izleme (03.10, kullanici: "bias cok onemli, hata varsa duzeltilmeli"). 22.11 yeniden yazildi -- eski sayac
    (a) calisan surecin baslangicindan sayiyordu, her restart'ta sifirlaniyordu; (b) yalniz `last_seen`'i 00:00-00:35 UTC'ye
    dusen 4H kripto satirlarini sayiyordu (gunde ~2), 50'ye hic ulasmadi; (c) donmus satirin bayat `htf_bias`'i sahte alarm
    veriyordu (AVAX 4H 09.11 -- 30.09 C1 kimligi: baska C1'in notu yalniz last_seen'i gunceller).

    Simdi: 22.10+, 4H + 1D, kripto + FX. Yalniz `first_seen` ve `last_seen`'i AYNI islem gununde olan satirlar (bias gun icinde
    sabit -- yalniz kapanmis gunlerden -- yani `htf_bias` kesin o gune ait). Karne: `bias_journal.combined`, gun etiketi + 24 saat
    = kapanis (kriptoda 00:00 UTC, FX'te seans baslangici). Gun donumu = ilk gorulme kapanistan sonraki 35 dk icinde (yaris
    riski orada). Yanlis 0 olmali; cikarsa incele (IZLEME "1D bias hesap dogrulugu")."""
    import bisect
    t = SetupJournal.__table__
    karne: dict[str, list] = {}
    for sym, day, comb in (await db.execute(select(BiasJournal.symbol, BiasJournal.day, BiasJournal.combined)
                                            .where(BiasJournal.day >= BIAS_FID_SINCE - timedelta(days=6))
                                            .order_by(BiasJournal.day))).all():
        karne.setdefault(sym, []).append((day + timedelta(hours=24), comb))
    ends = {s: [e for e, _ in v] for s, v in karne.items()}

    def closed(sym, ts):
        k = bisect.bisect_right(ends.get(sym, []), ts) - 1
        return karne[sym][k] if k >= 0 else None

    rows = (await db.execute(select(t.c.strategy, t.c.symbol, t.c.market_type, t.c.first_seen, t.c.last_seen, t.c.htf_bias)
                             .where(t.c.strategy.in_(("4h", "1d")), t.c.first_seen >= BIAS_FID_SINCE,
                                    t.c.htf_bias.is_not(None)))).all()
    cnt: dict[tuple, list] = {}
    known = 0
    for st, sym, mk, fs, ls, hb in rows:
        if any(sym == ks and k0 <= fs < k1 for ks, k0, k1, _ in BIAS_FID_KNOWN):
            known += 1
            continue
        a, b = closed(sym, fs), closed(sym, ls)
        if a is None or b is None or a[0] != b[0]:
            continue   # gun degistirmis satir: htf_bias hangi gune ait belli degil
        seg = "kripto" if mk == "crypto" else "FX"
        dc = (fs - a[0]) < BIAS_FID_DAYCHANGE
        c_ = cnt.setdefault((st, seg, dc), [0, 0])
        c_[0] += 1
        c_[1] += hb != a[1]
    tot = lambda dc: [sum(v[i] for k, v in cnt.items() if k[2] == dc) for i in (0, 1)]  # noqa: E731
    (n_dc, bad_dc), (n_in, bad_in) = tot(True), tot(False)
    table = [["strateji", "segment", "gün dönümü (yanlış / n)", "gün içi (yanlış / n)"]]
    for st in ("4h", "1d"):
        for seg in ("kripto", "FX"):
            d, g = cnt.get((st, seg, True), [0, 0]), cnt.get((st, seg, False), [0, 0])
            # 29.11 (kullanici): 4H kripto disi sinyal acmiyor ama satir kalir -- 1D FX bias'i ayni seriden; veri hatasini
            # (26.11 US100 yarim seri) yakalayan bu satirdi, 1D FX orneklemi cok kucuk.
            seg_lbl = "FX (sinyal kapalı, veri sensörü)" if (st, seg) == ("4h", "FX") else seg
            table.append([st.upper(), seg_lbl, f"{d[1]} / {d[0]}", f"{g[1]} / {g[0]}"])
    # Cubuk = ALARM (22.11): yanlis bias 1 olunca madde "aksiyon bekliyor"a duser. Orneklem tabloda / notta.
    return Progress(bars=[Bar("yanlış bias (1 olunca aksiyon)", bad_dc + bad_in, 1)],
                    note=f"yanlış bias: gün dönümü {bad_dc}/{n_dc} · gün içi {bad_in}/{n_in} (0 olmalı) · "
                         f"{BIAS_FID_SINCE:%d.%m}'den beri, restart'ta sıfırlanmaz"
                         + (f" · bilinen/düzeltilmiş olay hariç: {known} satır ({len(BIAS_FID_KNOWN)} olay)" if known else ""),
                    table=table)


async def _p_prefill(db: AsyncSession) -> Progress:
    """Kova basina dolan setup sayisi; karar esigi her iki kovada da 100."""
    t = SetupJournal.__table__
    col = t.c.prefill
    n = await db.scalar(select(func.count()).select_from(t).where(col.is_not(None))) or 0
    # f_max JSON'da; SQLite json_extract ile kovalara ayir (yalniz dolanlar: "hit" dolu).
    dolan = select(func.count()).select_from(t).where(
        col.is_not(None), func.json_extract(col, "$.hit").is_not(None))
    dus = await db.scalar(dolan.where(func.json_extract(col, "$.f_max") < 0.25)) or 0
    yuk = await db.scalar(dolan.where(func.json_extract(col, "$.f_max") >= 0.5)) or 0
    return Progress(
        bars=[Bar("0-25% kovasi (dolan)", dus, 100), Bar(">=50% kovasi (dolan)", yuk, 100)],
        note=f"{n} setup olcekte",
    )


async def _p_gated_potential(db: AsyncSession) -> Progress:
    """Kac "elenen setup" bildirimi gitti; karar girdisi gunluk mesaj sayisi (tahmin ~4)."""
    t = PotentialNotice.__table__
    gated = await db.scalar(
        select(func.count()).select_from(t).where(t.c.gate.is_not(None))
    ) or 0
    ilk = await db.scalar(select(func.min(t.c.created_at)).select_from(t))
    # created_at naive UTC saklaniyor; karsilastirmayi naive tarafta yap.
    simdi = datetime.now(timezone.utc).replace(tzinfo=None)
    gun = max(1.0, (simdi - ilk).total_seconds() / 86400.0) if ilk else 1.0
    return Progress(
        bars=[Bar("elenen setup bildirimi", gated, 40)],
        note=f"günde ~{gated / gun:.1f} mesaj (tahmin ~4; 8'i aşarsa kapsam daraltılacak)",
    )


# c1 varyantinin canliya alindigi an: bundan SONRA seviyelenen her setup'ta bulunmasi gerekir
# (oncesinde yok ve geriye donuk doldurulmaz -- izleme ortasinda stop eklemek sonucu bozar).
_C1_SINCE = datetime(2026, 9, 17, 18, 0)


async def _p_c1_stop(db: AsyncSession) -> Progress:
    """C1 varyanti olan satirlar + kuralin uygulanamadigi (invalid) oran + KAPSAMA boslugu."""
    col = _journal_col("shadow")
    n = await db.scalar(
        select(func.count()).select_from(_journal_table()).where(col.like('%"c1":%'))
    ) or 0
    bad = await db.scalar(
        select(func.count()).select_from(_journal_table()).where(col.like('%"why":%'))
    ) or 0
    # Seviyesi olup c1'i olmayan satir = izleme boslugu; beklenen 0.
    gap = await db.scalar(
        select(func.count()).select_from(_journal_table())
        .where(col.is_not(None), ~col.like('%"c1":%'), _journal_col("levels_at") >= _C1_SINCE)
    ) or 0
    note = f"{n} setup C1 varyantiyla izleniyor"
    if n:
        note += f" · {bad} tanesinde kural uygulanamadi (%{round(100 * bad / n)})"
    note += " · kapsama tam" if not gap else f" · ⚠️ {gap} satırda seviye var ama c1 yok"
    return Progress(note=note)


async def _p_tight_stop_gate(db: AsyncSession) -> Progress:
    """Dar stop kapisinda elenip SONUCU BELLI olan setup sayisi (karar esigi 20) + R/islem."""
    t = _journal_table()
    rows = await db.execute(
        select(t.c.outcome, t.c.rr).where(t.c.best_stage == "tight_stop",
                                          t.c.outcome.in_(("win", "loss")))
    )
    got = rows.all()
    total = sum((float(rr or 0) if o == "win" else -1.0) for o, rr in got)
    note = f"{len(got)} elenen setup çözüldü"
    if got:
        w = sum(1 for o, _ in got if o == "win")
        note += f" · {w} TP · R/işlem {total / len(got):+.2f}"
    return Progress(bars=[Bar("çözülmüş elenen setup", len(got), 20)], note=note)


def _p_tight_stop_tf(strategy: str):
    """22.10 (kullanici): dar stop kapisi strateji bazinda. Kume ve karar `app/tight_stop_outcome` (rapor
    `scripts/tight_stop_stat.py` ile ayni fonksiyonlar): kapiya kadar gecmis setuplarda stop orani < 1.0 = dar.
    Cubuk: dar grupta cozulmus setup (tetik 4H 30 / 1D 20 / 1W 10)."""
    async def _fn(db: AsyncSession) -> Progress:
        from app import tight_stop_outcome as tso
        t = SetupJournal.__table__
        res = await db.execute(select(t).where(t.c.strategy == strategy, t.c.entry.is_not(None),
                                               t.c.first_seen >= datetime.fromisoformat(tso.SINCE[strategy])))
        sub = tso.collect(res.mappings().all(), strategy)
        sm = tso.summary(sub, strategy)
        d, n = sm["dar"], sm["normal"]

        def _r(st):
            return f"{st['w']} TP / {st['l']} SL, {st['rps']:+.2f} R/setup" if st["res"] else "çözülmüş yok"
        note = f"dar: {_r(d)} · normal: {_r(n)}"
        if sm["diff"] is not None:
            note += f" · fark {sm['diff']:+.2f}"
        return Progress(bars=[Bar("dar stoplu çözülmüş setup", d["res"], sm["need"])],
                        note=note + f" — rapor: python scripts/tight_stop_stat.py")
    return _fn


async def _p_missed_quality(db: AsyncSession) -> Progress:
    """Retest skor kapisinda elenip SONUCU BELLI olan setup, C2 zamanlama dilimine gore (dilim basina 30).

    01.10'dan beri iki cubuk: karar (H3) iki dilimin BIRDEN dolmasini istiyor, `Progress.ready` de
    tam bunu yapiyor. Kume raporla ayni: aktif strateji + RR >= 2 (`missed_quality_stat`).
    """
    t = _journal_table()
    rows = (await db.execute(
        select(t.c.outcome, t.c.rr, t.c.strategy, t.c.purge_time, t.c.entry_touched_at)
        .where(t.c.best_stage == "missed_quality", t.c.outcome.in_(("win", "loss")),
               t.c.levels_at.is_not(None),
               t.c.strategy.in_(("4h", "1d", "1w")), t.c.rr >= 2.0)
    )).all()
    span = {"4h": timedelta(hours=4), "1d": timedelta(days=1), "1w": timedelta(weeks=1)}
    early = [r for r in rows if r.purge_time and r.entry_touched_at
             and r.entry_touched_at < r.purge_time + span[r.strategy]]
    late = [r for r in rows if r.purge_time and r.entry_touched_at
            and r.entry_touched_at >= r.purge_time + span[r.strategy]]
    total = sum((float(r.rr or 0) if r.outcome == "win" else -1.0) for r in rows)
    note = f"{len(rows)} elenen setup çözüldü (RR ≥ 2, 4H/1D/1W)"
    if rows:
        w = sum(1 for r in rows if r.outcome == "win")
        ew = sum(1 for r in early if r.outcome == "win")
        lw = sum(1 for r in late if r.outcome == "win")
        note += (f" · {w} TP · R/işlem {total / len(rows):+.2f}"
                 f" · retest C2 açıkken {ew}/{len(early)} TP, C2 kapalıyken {lw}/{len(late)} TP")
    return Progress(bars=[Bar("retest C2 açıkken", len(early), 30),
                          Bar("retest C2 kapalıyken", len(late), 30)], note=note)


async def _p_liq_sweep(db: AsyncSession) -> Progress:
    """28.10 (kullanici karari): yakin asil likidite alinmadan giris yok. Iki sayi: kapida bekleyip (best_stage =
    liq_unswept) sonuclanan setup -- elenenler TP'ye mi gidiyor -- ve supurmeden sonra acilan 4H sinyal (Journal
    pre_c2.why = liq_sweep; 1D/1W sinyalde zaten why=signal ile dondurulur)."""
    from app.scanner import LIQ_NEAR_MAX_ATR
    t = _journal_table()
    # 01.12: LTF kismi kapandi -- yalniz HTF likiditesinden elenenler (features.liq_beyond_atr <= LIQ_NEAR_MAX_ATR;
    # eliminated._ltf_liq_cond'un tersi), LTF kaynakli eski satirlar sayilmaz.
    h = func.json_extract(t.c.features, "$.liq_beyond_atr")
    n_gate = await db.scalar(select(func.count()).select_from(t).where(
        t.c.best_stage == "liq_unswept", h.is_not(None), h <= LIQ_NEAR_MAX_ATR, t.c.strategy != "4h",   # 12.12: 4H haric
        t.c.outcome.in_(("win", "loss", "tp_before_entry")))) or 0
    # 12.12: "supurmeden sonra acilan 4H sinyal" cubugu kalkti (4H kapatildi)
    return Progress(bars=[Bar("HTF likiditesinde kalıp sonuçlanan setup (likidite hiç alınmadı)", n_gate, 30)],
                    note="log SKIPPED (LIQ UNSWEPT) / LIQ SWEPT · radar liq_unswept · /eliminated")


async def _p_near_tp(db: AsyncSession) -> Progress:
    """28.10 (kullanici karari): dolmadan TP yolunun %80'ini goren bekleyen sinyal iptal. Elenen setup (best_stage =
    near_tp) sonuclandi mi -- Journal donmus seviyelerle sonrasini izliyor (TP once mi SL once mi)."""
    t = _journal_table()
    n = await db.scalar(select(func.count()).select_from(t).where(
        t.c.best_stage == "near_tp", t.c.strategy != "4h",   # 12.12: 4H haric
        t.c.outcome.in_(("win", "loss", "tp_before_entry")))) or 0
    return Progress(bars=[Bar("near_tp ile elenip sonuçlanan setup", n, 30)],
                    note="log SKIPPED (NEAR TP) / MISSED (NEAR TP BEFORE FILL) · /eliminated (Fiyat TP'ye %80 yaklaştı)")


async def _p_sticky_delete(db: AsyncSession) -> Progress:
    """02.10+ silinen (kalici silme canli), sonucu belli, RR >= 2 setup; past_sl/past_tp haric (tanim geregi SL/TP)."""
    t = _journal_table()
    rows = (await db.execute(
        select(t.c.outcome, t.c.rr).where(
            t.c.best_stage == "waiting", t.c.deleted_reason.is_not(None),
            t.c.deleted_reason.not_in(("past_sl", "past_tp", "no_levels", "week_close")),
            t.c.deleted_at >= datetime(2026, 10, 2), t.c.rr >= 2.0, t.c.outcome.in_(("win", "loss")),
        )
    )).all()
    note = f"{len(rows)} engellenen setup çözüldü"
    if rows:
        w = sum(1 for o, _ in rows if o == "win")
        total = sum((float(rr or 0) if o == "win" else -1.0) for o, rr in rows)
        note += f" · {w} TP · R/işlem {total / len(rows):+.2f}"
    return Progress(bars=[Bar("çözülmüş engellenen setup", len(rows), 30)], note=note)


async def _p_stale_days(db: AsyncSession) -> Progress:
    """02.10+ temiz kume (tmp_stale_days_cf ile ayni suzgec, yaklasik): CRT sayilan, skor kirilimi var, 4H'te C2 kapali,
    sonuc belli (win/loss/tp_before_entry/no_touch), RR >= 2, dar stop degil. Hedef 300 (01.10 kumesi 294)."""
    t = SetupJournal.__table__
    srm = func.json_extract(t.c.features, "$.stop_range_mult")
    n = await db.scalar(select(func.count()).select_from(t).where(
        t.c.levels_at >= datetime(2026, 10, 2),
        t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)),
        func.json_extract(t.c.parts_at_levels, "$.raw").is_not(None),
        or_(t.c.strategy != "4h", func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1),
        t.c.outcome.in_(("win", "loss", "tp_before_entry", "no_touch")),
        t.c.rr >= 2.0, or_(srm.is_(None), srm >= 1.0),
    )) or 0
    return Progress(bars=[Bar("taze temiz setup (02.10+)", n, 300)],
                    note="kesin sayım ve kollar: python tmp/tmp_stale_days_cf.py")


async def _p_cluster_recheck(db: AsyncSession) -> Progress:
    """Kume limitinin eledigi, islem acilabilir (RR >= 2) KRIPTO setuplar -- TP once mi SL once mi (29.11, kullanici
    kurali 24.10: TP = win + tp_before_entry, SL = loss, dolum fark etmez). Strateji bazinda: kiyas ayni stratejide butun
    kapilari gecmis setuplar (`/eliminated` ile ayni hesap -- `eliminated._baseline` / `verdict`). Cubuk 4H (hedef 60);
    1D notta (11.11'den beri, yilda birkac eleme -- cubuk olsa 4H'in tetigini bekletirdi)."""
    from app import eliminated as el   # dongusel import yok; yalniz burada gerekiyor

    t = _journal_table()
    parts: list[str] = []
    n4 = 0
    for tf in ("4h", "1d"):
        rows = (await db.execute(select(t.c.outcome).where(
            t.c.best_stage == "cluster_limit", t.c.strategy == tf, t.c.market_type == "crypto",
            t.c.rr >= el.MIN_RR, t.c.outcome.in_(el.TP_FIRST + ("loss",)),
        ))).all()
        w = sum(1 for (o,) in rows if o in el.TP_FIRST)
        l_ = len(rows) - w
        bw, bl = el._base_counts(await el._baseline(db, tf, "crypto", 0, ""))
        if tf == "4h":
            n4 = w + l_
        if not rows:
            parts.append(f"{tf.upper()} 0 çözülmüş")
            continue
        v = el.VERDICT_META[el.verdict(w, l_, bw, bl, "cluster_limit")][0]
        bwr = f"%{bw / (bw + bl) * 100:.0f}" if bw + bl else "—"
        parts.append(f"{tf.upper()} {w} TP önce / {l_} SL önce (%{w / (w + l_) * 100:.0f}; kapıyı geçenler {bwr}) · {v}")
    return Progress(bars=[Bar("4H elenen RR ≥ 2 kripto setup (TP/SL önce)", n4, 60)], note=" · ".join(parts))


async def _p_bias_1h(db: AsyncSession) -> Progress:
    """1H'te bias kapisinda elenip SONUCU BELLI olan setup (karar esigi 25) + skor kalemi kovalari.

    Ikinci sayi `note`ta: `Progress.ready` TUM cubuklari birden ister, kalem kovasini cubuk
    yapmak kapi hatirlatmasini dolmamis esigin arkasina saklardi (kardes `_p_shadow` notu).
    """
    t = _journal_table()
    rows = await db.execute(
        select(t.c.outcome, t.c.rr).where(t.c.strategy == "1h",
                                          t.c.levels_at.is_not(None),
                                          t.c.best_stage == "bias_mismatch",
                                          t.c.outcome.in_(("win", "loss")))
    )
    got = rows.all()
    total = sum((float(rr or 0) if o == "win" else -1.0) for o, rr in got)
    note = f"{len(got)} elenen setup çözüldü"
    if got:
        w = sum(1 for o, _ in got if o == "win")
        note += f" · {w} TP · R/işlem {total / len(got):+.2f}"
    # H2 kovalari (htf +2 / 0) -- kalem karari icin kova basina 25 gerekiyor.
    # Kume raporunkiyle AYNI olmali (scripts/bias_1h_stat.py): seviyesi olan ve motorun CRT
    # saydigi setuplar. On-eleme adaylari sayilirsa sayac esigi rapordan once doldurur.
    pre = ("sweep_small", "range_atr", "c1_stale", "c2_breakout", "c2_wrong_color", "c1_weak", "c2_doji", "c2_second_sweep", "not_selected")
    htf = func.json_extract(t.c.score_parts, "$.htf")
    buckets = await db.execute(
        select(htf, func.count()).where(t.c.strategy == "1h",
                                        t.c.levels_at.is_not(None),
                                        t.c.best_stage.not_in(pre),
                                        t.c.score_parts.is_not(None),
                                        t.c.outcome.in_(("win", "loss"))).group_by(htf)
    )
    by = {int(k): n for k, n in buckets.all() if k is not None}
    note += f" · skor kalemi kovalari htf+2: {by.get(2, 0)}/25, htf0: {by.get(0, 0)}/25"
    return Progress(bars=[Bar("çözülmüş bias elemesi", len(got), 25)], note=note)


async def _p_deleted_gate(db: AsyncSession) -> Progress:
    """`waiting`e ulasip silinen setuplardan SONUCU BELLI olanlar (karar esigi 20).

    Skorla ilgili nedenleri (low_quality / missed_quality / score7_gate) ayrica sayar:
    kullanicinin asil sorusu "skor kapisi kazanan sinyal mi eliyor" (19.09).
    """
    t = _journal_table()
    rows = await db.execute(
        select(t.c.outcome, t.c.rr, t.c.deleted_reason).where(
            t.c.best_stage == "waiting", t.c.deleted_reason.is_not(None)
        )
    )
    got = rows.all()
    resolved = [(o, rr, d) for o, rr, d in got if o in ("win", "loss")]
    total = sum((float(rr or 0) if o == "win" else -1.0) for o, rr, _ in resolved)
    score_gates = ("low_quality", "missed_quality", "score7_gate")
    sc_res = [x for x in resolved if x[2] in score_gates]
    sc_all = [x for x in got if x[2] in score_gates]
    note = f"{len(got)} silinmis setup · {len(sc_all)} tanesi skor kapisindan"
    if resolved:
        w = sum(1 for o, _, _ in resolved if o == "win")
        note += f" · çözülmüş {len(resolved)}: {w} TP · R/işlem {total / len(resolved):+.2f}"
    if sc_res:
        note += f" · skor kapısı çözülmüş {len(sc_res)}"
    return Progress(bars=[Bar("çözülmüş silinen setup", len(resolved), 20)], note=note)


def _final_levels_cond(t, strategy: str):
    """03.10: 1D/1W'de seviyesi KESIN satir (`setup_journal.levels_final` ile ayni) -- pre_c2 dolu (sinyalde / C2
    kapanisinda yeniden donduruldu) ya da seviyeler C2 kapandiktan sonra dondu. 4H'te kosul yok (cagiran C2 kapali
    donmus sartini ayrica koyar)."""
    if strategy == "4h":
        return True
    bar = "+7 days" if strategy == "1w" else "+1 day"
    return or_(t.c.pre_c2.is_not(None), t.c.levels_at >= func.datetime(t.c.purge_time, bar))


async def _score_parts_resolved(db: AsyncSession, strategy: str, since: datetime | None = None) -> int:
    """Stratejinin kirilimli ve sonuclanmis (win/loss) Journal satiri -- raporun okuma birimi."""
    t = _journal_table()
    # 03.10: CRT-oncesi adaylar sayilmaz (raporlar onlari disarida birakir; 1D'de 32 satirin 24'u oydu).
    where = [t.c.strategy == strategy, t.c.score_parts.is_not(None), t.c.outcome.in_(("win", "loss")),
             t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)), _final_levels_cond(t, strategy)]
    if since is not None:
        where.append(t.c.first_seen >= since)
    return await db.scalar(select(func.count()).select_from(t).where(*where)) or 0


async def _p_score_parts_4h(db: AsyncSession) -> Progress:
    """21.10 (kullanici): paket (PD major/aylik 0 + wick 0.30, esik 6) kararini kaderi DEGISEN setuplar verir -- eşik
    6'da giren + paketle dusen. Tetik 150 (0.15 R/setup farki p < 0.10'la ayirmak icin ~150 gerekiyor; 03.10'daki
    "A kolu 30" 0.3'luk farki ancak gorurdu). Kume ve skor `tmp/tmp_score_weight_cf.py` ile birebir: C2 kapali donmus,
    CRT-oncesi / bias / target_taken haric, sinyalde golge sonucu, RR >= 2, dar stop degil, skor-7 kapisi."""
    t = _journal_table()
    early = tuple(PRE_SETUP_STAGES | {"bias_mismatch", "target_taken"})
    rows = (await db.execute(select(
        t.c.parts_at_levels, t.c.features_at_levels, t.c.features, t.c.outcome, t.c.rr, t.c.shadow, t.c.model,
    ).where(t.c.strategy == "4h", t.c.parts_at_levels.is_not(None), t.c.best_stage.not_in(early),
            func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1))).all()

    def _j(v):
        if isinstance(v, dict):
            return v
        try:
            d = json.loads(v) if v else None
        except Exception:
            return None
        return d if isinstance(d, dict) else None

    n = w_in = 0
    total = 0.0
    for pal, fal, fe, o, rr, sh, model in rows:
        p_ = _j(pal) or {}
        if "raw" not in p_:
            continue
        f_ = _j(fal) or _j(fe) or {}
        if o == "signal":
            s1 = (_j(sh) or {}).get("1") or {}
            o, rr = s1.get("o"), s1.get("rr", rr)
        if o not in ("win", "loss", "tp_before_entry", "no_touch"):
            continue
        srm = f_.get("stop_range_mult")
        if rr is None or rr < 2.0 or (srm is not None and srm < 1.0):
            continue
        smt = p_.get("smt", 0)
        d = -p_.get("pd_major", 0) - p_.get("pd_monthly", 0)
        wf = f_.get("wick_frac")
        if p_.get("wick", 0) > 0 and isinstance(wf, (int, float)) and wf < 0.30:
            d -= p_["wick"]
        new_sc = min(11, max(0, min(9, p_["raw"] - smt + d)) + smt)
        pd_any = (p_.get("pd_major", 0) + p_.get("pd_monthly", 0) + p_.get("pd_struct", 0)) > 0
        zone = (model or "cisd") in ("ifvg", "bpr")

        def _passes(sc: int, thr: int) -> bool:
            if sc < thr:
                return False
            if sc == 7:  # skor-7 kapisi motorda skor TAM 7'de (esik 6'da da)
                return (not zone) and pd_any
            return True
        now_ok, pkg_ok = _passes(p_.get("score", 0), 7), _passes(new_sc, 6)
        if now_ok == pkg_ok:
            continue
        R = rr if o == "win" else (-1.0 if o == "loss" else 0.0)
        n += 1
        total += R if pkg_ok else -R
        w_in += pkg_ok
    note = f"paketin farkı {total:+.1f}R · setup başına {total / n:+.2f}" if n else ""
    return Progress(bars=[Bar("paketin kaderini değiştirdiği 4H setup (giren + düşen)", n, 150)],
                    note=(note + f" · giren {w_in} / düşen {n - w_in}" if n else note))


def _p_score_v2_for(strategy: str):
    """11.11: 1D yeni skor tablosu ayni olcumle (4H 29.10). Eski tablo `features.v1_raw` (1D esik THR_V1_1D 7)."""
    async def fn(db: AsyncSession) -> Progress:
        from app import score_outcome as so
        from app import crt_engine as ce
        t = SetupJournal.__table__
        res = await db.execute(select(t).where(
            t.c.strategy == strategy, t.c.parts_at_levels.is_not(None), t.c.entry.is_not(None),
            t.c.first_seen >= ce.SCORE_V2_SINCE_TF[strategy],
        ))
        sub = [x for x in so.collect(res.mappings().all(), strategy=strategy) if x["rr"] >= so.CAND_MIN_RR]
        thr_old = so.THR_V1_1D if strategy == "1d" else so.THR_V1_4H

        def old_ok(x):
            v1 = x.get("v1_raw")
            if not isinstance(v1, (int, float)):
                return None
            smt = x["pal"].get("smt") or 0
            return min(11, max(0, min(9, int(v1))) + smt) >= thr_old

        thr = so.THR[strategy]
        new = [x for x in sub if (x["pal"].get("score") or 0) >= thr]
        added = [x for x in new if old_ok(x) is False]
        dropped = [x for x in sub if old_ok(x) and (x["pal"].get("score") or 0) < thr]
        old = [x for x in sub if old_ok(x)]
        sn, so_, sa, sd = so.stats(new), so.stats(old), so.stats(added), so.stats(dropped)

        def _t(st):
            return f"{st['w']} TP / {st['l']} SL · WR %{st['wr']:.0f}" if st["res"] else "çözülmüş yok"
        note = f"yeni (≥ {thr}) {_t(sn)} · eski (≥ {thr_old}) {_t(so_)} · eklenen {_t(sa)} · çıkarılan {_t(sd)}"
        if sa["res"] and sd["res"]:
            d, _p_hi, p_lo = so.wr_test(sa, sd)
            note += f" · eklenen − çıkarılan {d:+.0f} puan (p kötü {p_lo:.2f})"
        return Progress(bars=[Bar(f"yeni tablonun seçtiği {strategy.upper()} setup (RR ≥ 2, çözülmüş)", sn["res"], 40)],
                        note=note)
    return fn


async def _p_score_v2_4h(db: AsyncSession) -> Progress:
    """29.10 (kullanici karari): 4H yeni skor tablosu canlida tuttu mu? Ayni setuplarda eski tablo da hesaplanir
    (`features.v1_raw`, eski esik 7). Kume `score_outcome.collect` (yalniz yeni tablo satirlari) + RR >= 2. Tetik: yeni
    tablonun sectigi (skor >= 6) 60 cozulmus. Kural: kaderi degisen setuplarda yeni tablonun EKLEDIKLERI, CIKARDIKLARINDAN
    >= 5 puan kotu (WR, TP once mi) ve tek yonlu p < 0.10 -> eski tabloya donus kullaniciya; aksi halde tablo kalir."""
    from app import score_outcome as so
    from app import crt_engine as ce
    t = SetupJournal.__table__
    res = await db.execute(select(t).where(
        t.c.strategy == "4h", t.c.parts_at_levels.is_not(None), t.c.entry.is_not(None),
        t.c.first_seen >= ce.SCORE_V2_SINCE,
    ))
    sub = [x for x in so.collect(res.mappings().all(), strategy="4h") if x["rr"] >= so.CAND_MIN_RR]

    def old_ok(x):
        v1 = x.get("v1_raw")
        if not isinstance(v1, (int, float)):
            return None
        smt = x["pal"].get("smt") or 0
        return min(11, max(0, min(9, int(v1))) + smt) >= so.THR_V1_4H

    new = [x for x in sub if (x["pal"].get("score") or 0) >= so.THR["4h"]]
    added = [x for x in new if old_ok(x) is False]
    dropped = [x for x in sub if old_ok(x) and (x["pal"].get("score") or 0) < so.THR["4h"]]
    old = [x for x in sub if old_ok(x)]
    sn, so_, sa, sd = so.stats(new), so.stats(old), so.stats(added), so.stats(dropped)

    def _t(st):
        return f"{st['w']} TP / {st['l']} SL · WR %{st['wr']:.0f}" if st["res"] else "çözülmüş yok"
    note = f"yeni (≥ 6) {_t(sn)} · eski (≥ 7) {_t(so_)} · eklenen {_t(sa)} · çıkarılan {_t(sd)}"
    if sa["res"] and sd["res"]:
        d, _p_hi, p_lo = so.wr_test(sa, sd)
        note += f" · eklenen − çıkarılan {d:+.0f} puan (p kötü {p_lo:.2f})"
    return Progress(bars=[Bar("yeni tablonun seçtiği 4H setup (RR ≥ 2, çözülmüş)", sn["res"], 60)], note=note)


async def _fx4h_rows(db: AsyncSession) -> list[dict]:
    """02.11: 4H FX yeni tablo satirlari (`score_outcome.collect`), RR >= 2, -4 cezasiz; sembol + yon + levels_at ekli."""
    from app import score_outcome as so
    from app import crt_engine as ce
    t = SetupJournal.__table__
    res = await db.execute(select(t).where(
        t.c.strategy == "4h", t.c.market_type != "crypto", t.c.parts_at_levels.is_not(None), t.c.entry.is_not(None),
        t.c.first_seen >= ce.SCORE_V2_SINCE,
    ))
    out = []
    for r in res.mappings().all():
        for x in so.collect([r], strategy="4h"):
            if x["rr"] >= so.CAND_MIN_RR and int(x["pal"].get("reclaim") or 0) >= 0:
                out.append(dict(x, sym=r["symbol"], dir=r["direction"], levels_at=r["levels_at"]))
    return out


def _fx_split_progress(yes: list, no: list, yes_lbl: str, no_lbl: str, target: int = 30) -> Progress:
    """Iki grup, taraf basina `target` cozulmus; not satirinda WR farki + tek yonlu p (score_outcome.wr_test)."""
    from app import score_outcome as so
    sy, sn = so.stats(yes), so.stats(no)

    def _t(st):
        return f"{st['w']} TP / {st['l']} SL · WR %{st['wr']:.0f}" if st["res"] else "çözülmüş yok"
    note = f"{yes_lbl}: {_t(sy)} · {no_lbl}: {_t(sn)}"
    if sy["res"] and sn["res"]:
        d, _p_hi, p_lo = so.wr_test(sy, sn)
        note += f" · fark {d:+.0f} puan (p kötü {p_lo:.2f})"
    return Progress(bars=[Bar(yes_lbl, sy["res"], target), Bar(no_lbl, sn["res"], target)], note=note)


async def _p_d1_no_confirm(db: AsyncSession) -> Progress:
    """02.11 (kullanici): 4H kriptodaki teyit kapisinin 1D karsiligi. 1D eski tabloda: key level = PWH/PWL, PMH/PML,
    1D FVG/OB kalemi ya da puansiz EQ/SSL (`features.key_level_n` > 0); CISD gucu yalniz olcum (`features.cisd_disp`
    >= CISD_STRONG_DISP). Kume `score_outcome.collect("1d")` (levels_final) + RR >= 2, -4 cezasiz, cisd_disp olan satir."""
    from app import score_outcome as so
    from app import crt_engine as ce
    from app.setup_journal import analysis_parts
    t = SetupJournal.__table__
    res = await db.execute(select(t).where(
        t.c.strategy == "1d", t.c.parts_at_levels.is_not(None), t.c.entry.is_not(None),
    ))
    none_, some = [], []
    for r in res.mappings().all():
        _pal, fe = analysis_parts(r)
        fe = fe or {}
        if fe.get("cisd_disp") is None or fe.get("key_level_n") is None:
            continue
        for x in so.collect([r], strategy="1d"):
            if x["rr"] < so.CAND_MIN_RR or int(x["pal"].get("reclaim") or 0) < 0:
                continue
            ok = int(fe["key_level_n"]) > 0 or float(fe["cisd_disp"]) >= ce.CISD_STRONG_DISP
            (some if ok else none_).append(x)
    return _fx_split_progress(none_, some, "ikisi de yok", "en az biri var")


async def _p_fx4h_no_confirm(db: AsyncSession) -> Progress:
    """02.11 (kullanici, AUDJPY 4H #191): 4H FX'te key level temasi (`key_level`) da guclu CISD (`cisd`) de olmayan
    setup, en az birini tasiyandan kotu mu? Kriptoda kapi acildi (`no_confirm`), FX'te 21.10+ veri farksizdi (%48 / %52)."""
    rows = await _fx4h_rows(db)
    none_ = [x for x in rows if not (int(x["pal"].get("key_level") or 0) or int(x["pal"].get("cisd") or 0))]
    some = [x for x in rows if int(x["pal"].get("key_level") or 0) or int(x["pal"].get("cisd") or 0)]
    # 11.11 (kullanici): 30'da -10 puan, yarilar -2 / -12 ama p 0.16 -> 60'a uzatildi, kural ayni
    return _fx_split_progress(none_, some, "ikisi de yok", "en az biri var", target=60)


async def _p_fx4h_w1_against(db: AsyncSession) -> Progress:
    """02.11 (kullanici, AUDJPY 4H #191 LONG / 1W BEARISH): 4H FX'te seviye anindaki haftalik bias islem yonune
    tersken setup daha mi kotu? 1W bias 4H yeni tabloda kalem degil (29.10'da altcoinde ters cikip kalkti)."""
    from app import score_outcome as so
    rows = await _fx4h_rows(db)
    against, other = [], []
    for x in rows:
        wb = so.weekly_bias_at(x["sym"], x["levels_at"])
        if wb is None:
            continue
        (against if (x["dir"], wb) in (("LONG", "BEARISH"), ("SHORT", "BULLISH")) else other).append(x)
    return _fx_split_progress(against, other, "1W ters", "1W ters değil")


async def _cand_prog(db: AsyncSession, strategy: str) -> list[tuple[str, int]]:
    """Aday basina karar bandinda AZ olan tarafin cozulmusu (`score_outcome.cand_progress`; rapor ile ayni kume)."""
    from app import score_outcome as so
    t = SetupJournal.__table__
    res = await db.execute(select(t).where(
        t.c.strategy == strategy, t.c.parts_at_levels.is_not(None), t.c.entry.is_not(None),
        t.c.first_seen >= datetime(2026, 9, 29),
    ))
    sub = so.collect(res.mappings().all(), strategy=strategy)
    return so.cand_progress(sub, so.THR[strategy], strategy)


def _p_score_candidates(strategy: str):
    """21.10 (kullanici): "Skor tablosu yeni adaylar" -- bugun skorda olmayan adaylar, strateji bazinda. Kume ve karar
    bandi `app/score_outcome` (rapor `scripts/score_candidates_stat.py` ile ayni fonksiyonlar). Cubuk: karar bandinda
    AZ olan tarafin cozulmusu, aday basina bir cubuk (tetik taraf basina 30). 28.10'dan beri madde BUTUN adaylar dolunca
    aksiyona duser (eskiden herhangi biri); karara baglanan aday (`CAND_DECIDED`) ve ayri izlenen aday (`CAND_SEPARATE`,
    kendi maddesi) cubuk olmaz."""
    async def _fn(db: AsyncSession) -> Progress:
        from app import score_outcome as so
        prog = await _cand_prog(db, strategy)
        labels = {k: lab for k, lab, *_ in so.CANDIDATES}
        done = [labels[k].split(" (")[0] for (k, st) in so.CAND_DECIDED if st == strategy]
        sep = [f"{labels[k].split(' (')[0]} {n}" for k, n in prog if k in so.CAND_SEPARATE]
        note = "karar bandında az tarafın çözülmüşü, aday başına 30 — rapor: python scripts/score_candidates_stat.py "                f"--strategy {strategy}" + (f" · karara bağlandı: {', '.join(done)}" if done else "")                + (f" · ayrı maddede: {', '.join(sep)}" if sep else "")
        return Progress(bars=[Bar(labels[k].split(" (")[0], n, so.CAND_MIN_SIDE) for k, n in prog
                              if k not in so.CAND_SEPARATE], note=note)
    return _fn


async def _p_cand_separate(db: AsyncSession) -> Progress:
    """28.10 (kullanici "ayri tutalim"): `CAND_SEPARATE` adaylari (puansiz key level) -- strateji maddelerinin "butun
    adaylar" tetigini bekletmesin. Tek cubuk: en ileri strateji; herhangi bir stratejide 30 olunca aksiyon."""
    from app import score_outcome as so
    counts = [(max((n for k, n in await _cand_prog(db, st) if k == "eq_ssl"), default=0), st)   # 14.12: RSI kendi maddesinde
              for st in ("1d", "1w")]   # 12.12: 4H kapatildi
    best = max(counts, key=lambda c: c[0])   # esitlikte ilk (4H)
    return Progress(bars=[Bar(f"puansız key level, en ileri strateji ({best[1].upper()})", best[0], so.CAND_MIN_SIDE)],
                    note="karar bandında az tarafın çözülmüşü · rapor: python scripts/score_candidates_stat.py --strategy 4h|1d|1w")


async def _p_rsi_div_1d(db: AsyncSession) -> Progress:
    """14.12 (kullanici): 1D RSI uyumsuzlugu +1 kalemi (scanner._apply_rsi_item) canlida tuttu mu? Restart'tan sonra
    DOLAN 1D islemler ikiye ayrilir: yalniz bu +1 sayesinde acilan (skor - rsi < esik) vs diger. Kalem kirilimi Journal
    satirindan (`analysis_parts` -- 1D'de sinyal anindaki kopya), esleme sembol + yon + purge. Olcu dolum bazli R (TP / SL /
    BE), TP once mi ikinci sirada (bilgi)."""
    from app.scanner import STRATEGY_CFG, _min_score_for
    from app.setup_journal import analysis_parts
    since = datetime(2026, 12, 14)
    t = SetupJournal.__table__
    jr = (await db.execute(select(t).where(t.c.strategy == "1d", t.c.first_seen >= since - timedelta(days=5)))).mappings().all()
    parts = {}
    for r in jr:
        pal, _f = analysis_parts(r)
        if pal and "rsi" in pal:
            parts[(r["symbol"], r["direction"], str(r["purge_time"])[:19])] = pal
    sigs = (await db.execute(select(Signal).where(Signal.timeframe == "1d", Signal.entry_filled_time.is_not(None),
                                                  Signal.created_at >= since))).scalars().all()
    agg = {k: {"TP": 0, "SL": 0, "BE": 0, "açık": 0, "R": 0.0, "n": 0} for k in ("rsi", "other", "unknown")}
    for sg in sigs:
        pal = parts.get((sg.symbol, sg.direction, str(sg.purge_time)[:19]))
        if pal is None:
            grp = "unknown"
        else:
            thr = _min_score_for(STRATEGY_CFG.get("1d"), "1d", None)   # 1D esigi her markette 6 (03.12)
            grp = "rsi" if (int(pal.get("rsi") or 0) and int(sg.bias_score or 0) - 1 < thr) else "other"
        g = agg[grp]
        if sg.closed_at is None:
            g["açık"] += 1
            continue
        r = float(sg.rr_value or 0)
        g["BE" if (sg.exit_reason == "be" or abs(r) < 1e-9) else ("TP" if r > 0 else "SL")] += 1
        g["R"] += r
        g["n"] += 1
    table = [["grup", "kapanan", "TP", "SL", "BE", "açık", "R", "R/işlem"]]
    for k, lab in (("rsi", "+1 sayesinde açılan"), ("other", "diğer 1D işlemler"), ("unknown", "kırılım bulunamadı")):
        g = agg[k]
        if k == "unknown" and not (g["n"] or g["açık"]):
            continue
        table.append([lab, str(g["n"]), str(g["TP"]), str(g["SL"]), str(g["BE"]), str(g["açık"]), f"{g['R']:+.2f}",
                      f"{g['R'] / g['n']:+.2f}" if g["n"] else "—"])
    return Progress(bars=[Bar("+1 sayesinde açılıp kapanan 1D işlem", agg["rsi"]["n"], 15)], table=table,
                    note="14.12 restart'ından sonra dolan işlemler · '+1 sayesinde' = skor eksi bu kalem eşiğin altında · "
                         "karar: dolum bazlı R/işlem diğer 1D işlemlerden 0.5R'den fazla gerideyse kalem kalkar")


async def _proposals_a_count(db: AsyncSession, strategy: str, since: datetime) -> int:
    """`scripts/score_proposals_stat.py` A kolu (bugunku kural @7): CRT-oncesi / bias_mismatch / target_taken haric,
    sonuclanmis ya da dolmamis (sinyalde golge shadow["1"]), RR >= 2, dar stop degil, skor >= 7 ve skor TAM 7'de skor-7
    kapisi (bolge girisi degil + key level var); 4H'te C2 kapali donmus. Skor `analysis_parts`'tan.
    28.10: sayac dar stop ve skor-7 kapisini atliyordu (71 sayiyordu, rapor 43) ve madde erken "aksiyon bekliyor"a dustu --
    kurallar artik raporun `load` + `passes` ile ayni."""
    from app.setup_journal import analysis_parts
    t = _journal_table()
    early = tuple(PRE_SETUP_STAGES | {"bias_mismatch", "target_taken"})
    where = [t.c.strategy == strategy, t.c.levels_at >= since, t.c.best_stage.not_in(early),
             t.c.parts_at_levels.is_not(None),
             t.c.outcome.in_(("win", "loss", "tp_before_entry", "no_touch", "signal"))]
    if strategy == "4h":
        where.append(func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1)
    where.append(_final_levels_cond(t, strategy))
    rows = (await db.execute(select(t).where(*where))).mappings().all()
    n = 0
    for r in rows:
        p, f = analysis_parts(r)
        if not p or "raw" not in p:
            continue
        o, rr = r["outcome"], r["rr"]
        if o == "signal":
            try:
                sh = (json.loads(r["shadow"]) if r["shadow"] else {}).get("1") or {}
            except Exception:
                continue
            o, rr = sh.get("o"), sh.get("rr", rr)
        if o not in ("win", "loss", "tp_before_entry", "no_touch") or rr is None or rr < 2.0:
            continue
        f = f or {}
        if f.get("stop_range_mult") is not None and f["stop_range_mult"] < 1.0:
            continue
        sc = p.get("score") or 0
        if sc < 7:
            continue
        if sc == 7:   # skor-7 kapisi: yapisal giris + key level
            pd_any = (p.get("pd_major", 0) + p.get("pd_monthly", 0) + p.get("pd_struct", 0)) > 0                 or (f.get("key_level_n") or 0) > 0
            if (r["model"] or "cisd") in ("ifvg", "bpr") or not pd_any:
                continue
        n += 1
    return n


async def _p_score_proposals_1d(db: AsyncSession) -> Progress:
    """03.10: 1D kardesi -- 25.09'dan (1D skor kurallari degisti) butun veri, A kolu 30 (1D'de bugunku kural ~1 setup/hafta)."""
    n = await _proposals_a_count(db, "1d", datetime(2026, 9, 25))
    return Progress(bars=[Bar("1D 25.09+, bugünkü kural @7 (A kolu)", n, 30)],
                    note="1D'de bugünkü kural haftada ~1 setup açıyor; 03.10'dan beri yalnız seviyesi kesin satır "
                         "(sinyalde / C2 kapanışında) sayılır — örneklem baştan birikiyor")


_D1_SCORE6_GATES = ("low_quality", "missed_quality", "score7")


async def _p_d1_score6(db: AsyncSession) -> Progress:
    """28.10 (kullanici): 1D esigi 7 -> 6 mi? Skor kapisinda (`_D1_SCORE6_GATES`) elenen, skoru TAM 6, secilen giris
    RR >= 2, seviyesi kesin 1D setup (25.09+). Cozulmus = TP once mi SL once mi (`score_outcome.outcome_of`: win +
    tp_before_entry = TP, loss = SL). Skor `analysis_parts`. Tetik 30 cozulmus."""
    from app.score_outcome import outcome_of
    from app.setup_journal import analysis_parts
    t = _journal_table()
    rows = (await db.execute(select(t).where(
        t.c.strategy == "1d", t.c.purge_time >= datetime(2026, 9, 25), t.c.entry.is_not(None),
        t.c.best_stage.in_(_D1_SCORE6_GATES), _final_levels_cond(t, "1d"),
    ))).mappings().all()
    w = l = 0
    rs = 0.0
    for r in rows:
        p, _f = analysis_parts(r)
        if not p or p.get("score") != 6:
            continue
        o, rr = outcome_of(r)
        if (rr or 0) < 2:
            continue
        if o in ("win", "tp_before_entry"):
            w += 1
            rs += rr
        elif o == "loss":
            l += 1
            rs -= 1
    n = w + l
    note = f"{w} TP / {l} SL" + (f" · {rs / n:+.2f} R/setup (TP önce mi)" if n else "") + \
           " · dolum bazlı R ve iki yarı okumada ayrıca hesaplanır"
    return Progress(bars=[Bar("1D skor 6, skor kapısında elenen, RR ≥ 2 — çözülmüş", n, 30)], note=note)


async def _p_bias_neutral(db: AsyncSession) -> Progress:
    """28.10 (kullanici): 1D bias NEUTRAL'i azaltan varyant ("celismede taze structure"). Karsi-olgu `app/bias_variant`
    (rapor `scripts/bias_neutral_stat.py` ile ayni fonksiyon); yalniz levels_at >= DECISION_SINCE (hipotez verisi
    disarida). Cubuklar: 4H'te varyantin ekledigi ve dusurdugu setuplarin cozulmusu."""
    from app import bias_variant as bv
    bj = (await db.execute(select(BiasJournal.__table__))).mappings().all()
    bmap = bv.build_map(dict(r) for r in bj)
    t = _journal_table()
    rows = (await db.execute(select(t).where(t.c.strategy == "4h", t.c.levels_at >= bv.DECISION_SINCE))).mappings().all()
    a, d = bv.flips([dict(r) for r in rows], bmap, bv.bias_variant, bv.DECISION_SINCE)
    sa, sd = bv.stats(a), bv.stats(d)
    return Progress(bars=[Bar("4H varyantın eklediği — çözülmüş", sa["res"], bv.NEED_ADDED),
                          Bar("4H varyantın düşürdüğü — çözülmüş", sd["res"], bv.NEED_DROPPED)],
                    note="29.11: karşı-olgu bugünkü skor tablosu / eşiğiyle (28.10–29.11 sabit eşik 7 + eski tavan kullanıyordu) · "
                         "hipotez verisi (04.10–28.10): eklenen 23 TP / 15 SL, düşen 3 TP / 10 SL · "
                         "rapor: python scripts/bias_neutral_stat.py")


async def _p_score_proposals_4h(db: AsyncSession) -> Progress:
    """03.10 (kullanici): skor onerileri karsi-olgusu, taze (levels_at >= 04.10) A kolu (bugunku kural @7) 60 setup."""
    n = await _proposals_a_count(db, "4h", datetime(2026, 10, 4))
    return Progress(bars=[Bar("taze 4H, bugünkü kural @7 (A kolu)", n, 60)],
                    note="SMT önerileri askıda (SMT düzeltiliyor); diğerleri küçük ya da eşiğe göre işaret değiştiriyor — "
                         "karar taze veri + replay")


async def _p_smt_variants(db: AsyncSession) -> Progress:
    """03.10 (kullanici: "SMT onemli konfirme, cikarmak yerine duzeltelim"): C1 ucuna bagli SMT olcumu (smt_htf / smt_lvl)
    tasiyan cozulmus 4H setup, cift turune gore. Kaba hedef: FX ciftleri 200, altcoin->BTC 300 (28.10'da 100/150'den) -- hukum karar bandinda
    taraf basina 10 ile `scripts/smt_variants_stat.py`'den. 4H'te C2 kapali donmus sarti raporla ayni."""
    t = _journal_table()

    def kind_is(k):
        return or_(func.json_extract(t.c.features_at_levels, "$.smt_kind") == k,
                   func.json_extract(t.c.features, "$.smt_kind") == k)

    base = [t.c.strategy == "4h", t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)),
            func.json_extract(t.c.parts_at_levels, "$.c2_closed") == 1,
            t.c.outcome.in_(("win", "loss", "signal"))]
    n_fx = await db.scalar(select(func.count()).select_from(t).where(*base, kind_is("fx"))) or 0
    n_alt = await db.scalar(select(func.count()).select_from(t).where(*base, kind_is("alt_btc"))) or 0
    return Progress(bars=[Bar("4H FX çiftleri, SMT ölçümlü", n_fx, 200), Bar("4H altcoin→BTC, SMT ölçümlü", n_alt, 300)],
                    note="28.10 ara okuma (119/413): hiçbir tanım geçmedi, altcoinde bugünkü TERS — hedef 100/150 → 200/300 "
                         "(kullanıcı) · 1D/1W raporda (--strategy)")


async def _p_score_parts_1w(db: AsyncSession) -> Progress:
    """1W (01.10): kirilimli + sonuclanmis 1W setup. Hukum kalem basina karar bandinda taraf basina 10 ister
    (`scripts/score_item_outcome_stat.py`); 60 sonuclanmis kaba bir hedef -- hukum raporun kendisinden okunur."""
    n = await _score_parts_resolved(db, "1w")
    return Progress(bars=[Bar("sonuçlanmış 1W setup", n, 60)])


async def _p_smt_segment(db: AsyncSession) -> Progress:
    """SMT segment bazinda -- 21.10'dan beri YALNIZ TAZE veri (first_seen >= 02.10): 4H altcoin karar bandinda TERS (-0.25)
    cikti ama tum kotuluk 02.10 sonrasindan, 1. yari tersineydi. Kume `score_outcome.collect` (rapor ile ayni); karar
    bandi SMT haric skor 5-6, smt_possible != 0. Segment x strateji basina AZ olan taraf; tetik 60 (21.10 kullanici: 30'da
    okundu, kural tuttu ama karar daha cok veriye birakildi) -- herhangi biri dolunca."""
    from app import score_outcome as so
    t = SetupJournal.__table__
    out = {}
    for st in ("4h", "1d"):
        res = await db.execute(select(t).where(
            t.c.strategy == st, t.c.parts_at_levels.is_not(None), t.c.entry.is_not(None),
            t.c.first_seen >= datetime(2026, 10, 2)))
        sub = [x for x in so.collect(res.mappings().all(), strategy=st) if x["smt_ok"] != 0]
        # 29.10: 4H altcoin karara baglandi (SMT puani 0) -- sayac yalniz FX ve BTC/ETH; 1D'de altcoin yok.
        for seg in ("major", "fx"):
            v = 2
            band = [x for x in sub if x["seg"] == seg
                    and 7 - v <= ((x["pal"].get("raw") or 0) - (x["pal"].get("smt") or 0)) <= 6]
            g = so.stats([x for x in band if so.has_smt(x)])
            b = so.stats([x for x in band if not so.has_smt(x)])
            out[(st, seg)] = min(g["res"], b["res"])
    names = {"alt": "altcoin", "major": "BTC/ETH", "fx": "FX"}
    best = max(out, key=out.get)
    note = " · ".join(f"{k[0].upper()} {names[k[1]]} {v}" for k, v in sorted(out.items(), key=lambda kv: -kv[1]) if v)
    return Progress(bars=[Bar(f"taze karar bandı, {best[0].upper()} {names[best[1]]} (az taraf)", out[best], 60)],
                    note=(note or "taze veride karar bandı boş") + " — 02.10+ yalnız")


_RFVG_QUAL_FAIL = ("sweep_small", "range_atr", "c1_stale", "c2_breakout", "c2_wrong_color", "c1_weak", "c2_doji", "c2_second_sweep",
                   "not_selected", "bias_mismatch", "target_taken", "low_quality", "no_cisd", "score7", "tight_stop")


async def _p_retest_ifvg(db: AsyncSession) -> Progress:
    """CISD retest sonrasi IFVG (03.10): karar A'nin birimi -- kapidan gecmis, CISD RR >= 2, retest sonrasi IFVG
    OLUSMUS setup (strateji basina 30). Kural `scripts/retest_ifvg_stat.py` ile ayni (4H'te C2 kapali, imm haric)."""
    t = _journal_table()
    rows = (await db.execute(select(t.c.strategy, t.c.best_stage, t.c.entries, t.c.parts_at_levels).where(
        t.c.entries.like('%"_rfvg"%')))).all()
    n = {"4h": 0, "1d": 0, "1w": 0}
    b = {"4h": 0, "1d": 0, "1w": 0}
    for r in rows:
        if r.strategy not in n or r.best_stage in _RFVG_QUAL_FAIL:
            continue
        pal = json.loads(r.parts_at_levels) if r.parts_at_levels else {}
        if r.strategy == "4h" and pal.get("c2_closed") != 1:
            continue
        ents = json.loads(r.entries) or {}
        st, cv, near = ents.get("_rfvg") or {}, ents.get("cisd") or {}, ents.get("rfvg_near") or {}
        if st.get("imm") or cv.get("imm") or near.get("e") is None:
            continue
        if r.best_stage == "low_rr" or (cv.get("rr") or 0) < 2.0:
            b[r.strategy] += (near.get("rr") or 0) >= 2.0 and near.get("o") in ("win", "loss")
        else:
            n[r.strategy] += 1
    # 29.11 (kullanici onayi): 4H A karara baglandi (CISD kalir, -0.18) -> tetik artik 1D A; B notta (esik 20).
    return Progress(bars=[Bar("1D IFVG oluşan setup (A)", n["1d"], 30)],
                    note=f"4H A {n['4h']} (29.11 karar: CISD kalır) · B (CISD RR < 2) 4H {b['4h']} / 1D {b['1d']} "
                         f"(eşik 20)")


async def _p_score_parts_1d(db: AsyncSession) -> Progress:
    """03.10: tarih doldu, hicbir kalemin karar bandi taraf basina 10'a ulasmadi -> madde ACIK, tetik orneklem
    (kullanici). 300 sonuclanmis 25.09+ setup kaba hedef (03.10'da ~100; karar bandi sayilari ~3 katina cikar);
    hukum kalem kalem raporun kendisinden (`scripts/score_item_outcome_stat.py --strategy 1d --since 2026-09-25`)."""
    n = await _score_parts_resolved(db, "1d")
    n25 = await _score_parts_resolved(db, "1d", datetime(2026, 9, 25))
    return Progress(bars=[Bar("sonuçlanmış 1D setup (25.09+)", n25, 300)],
                    note=f"toplam {n} · 03.10: yalnız −4 cezası hüküm verdi (doğru çalışıyor), diğer kalemler karar "
                         "bandında < 10")


async def _p_w1_live(db: AsyncSession) -> Progress:
    """1W-4H (28.09): Journal'da gorulen 1W setup + acilan/kapanan 1W sinyal (tarihli madde: sayilar note'ta)."""
    t = _journal_table()
    seen = await db.scalar(select(func.count()).select_from(t).where(
        t.c.strategy == "1w", t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)))) or 0
    sigs = await db.scalar(select(func.count()).select_from(Signal).where(Signal.timeframe == "1w")) or 0
    closed = await _closed_count(db, Signal.timeframe == "1w")
    wk = await _closed_count(db, Signal.timeframe == "1w", Signal.exit_reason == "week_close")
    return Progress(bars=[Bar("kapanan 1W sinyal", closed, 3)],
                    note=f"{seen} 1W setup görüldü · {sigs} sinyal · {wk} Cuma kapanışıyla")


async def _p_htf_bonus(db: AsyncSession) -> Progress:
    """W40 (28.09+), skor bandi 0-6, sonuclanmis: TF basina htf +2 / htf 0 kovalari (karar haftasi, esik 50/50).

    Tarihli madde: cubuk eklemek hatirlatmayi saklar -- sayilar note'ta (_p_score_parts_1d deseni)."""
    t = _journal_table()
    htf = func.json_extract(t.c.parts_at_levels, "$.htf")
    sc = func.json_extract(t.c.parts_at_levels, "$.score")
    parts = []
    # 1H 28.09'da kapandi (W40'ta veri gelmez); 1W'nin `htf` kalemi aylik bias -- ayri soru.
    for tf in ("4h", "1d"):
        base = [t.c.strategy == tf, t.c.parts_at_levels.is_not(None), t.c.outcome.in_(("win", "loss")),
                t.c.first_seen >= datetime(2026, 9, 28), sc <= 6]
        n2 = await db.scalar(select(func.count()).select_from(t).where(*base, htf == 2)) or 0
        n0 = await db.scalar(select(func.count()).select_from(t).where(*base, htf == 0)) or 0
        parts.append(f"{tf.upper()} {n2}/{n0}")
    # 1D havuz (28.09, kullanici onayi): hafta sarti yok, tum haftalar -- tek haftada 50/50 hic dolmuyor.
    b1 = [t.c.strategy == "1d", t.c.parts_at_levels.is_not(None), t.c.outcome.in_(("win", "loss")), sc <= 6]
    p2 = await db.scalar(select(func.count()).select_from(t).where(*b1, htf == 2)) or 0
    p0 = await db.scalar(select(func.count()).select_from(t).where(*b1, htf == 0)) or 0
    parts.append(f"1D havuz {p2}/{p0}")
    return Progress(note="W40 bant 0–6, htf +2 / htf 0 (her biri 50): " + " · ".join(parts))


async def _p_journal_live(db: AsyncSession) -> Progress:
    n = await db.scalar(select(func.count()).select_from(_journal_table())) or 0
    return Progress(note=f"{n} Journal satırı")


async def _p_dead_candidate(db: AsyncSession) -> Progress:
    """Olu aday slotu biraktiktan sonra dogan sinyaller (18.09 degisikligi).

    Vekil olcum: elenmis bir kardes aday (`not_selected`) canliyken sinyale donen setup sayisi --
    kardesin olu mu yoksa sadece dar range'li mi oldugunu Journal ayirt etmiyor, ust sinir.
    """
    t = _journal_table()
    a, b = t.alias("a"), t.alias("b")
    sib = select(1).select_from(b).where(
        b.c.strategy == a.c.strategy, b.c.symbol == a.c.symbol, b.c.id != a.c.id,
        b.c.best_stage == "not_selected",
        b.c.first_seen <= a.c.first_seen, b.c.last_seen >= a.c.first_seen,
    ).exists()
    n = await db.scalar(
        select(func.count()).select_from(a)
        .where(a.c.first_seen >= datetime(2026, 9, 18, 12, 0), a.c.best_stage == "waiting", sib)
    ) or 0
    return Progress(bars=[Bar("yeni yolla doğan sinyal (üst sınır)", n, 10)])


async def _p_cluster(db: AsyncSession) -> Progress:
    n = await db.scalar(
        select(func.count()).select_from(_journal_table())
        .where(_journal_col("best_stage") == "cluster_limit")
    ) or 0
    return Progress(bars=[Bar("küme limitine takılmış setup", n, 25)])


# ---------------------------------------------------------------------------------------
# KAYIT. Sira = sayfada gorunecek sira (acik olanlar yeniden eskiye).
# ---------------------------------------------------------------------------------------

_CME_SYMBOLS = ("XAUUSD", "XAGUSD", "US100", "US500", "OILWTI", "OILBRENT")


async def _p_session_anchor(db: AsyncSession) -> Progress:
    """Yeni izgarada (18:00 NY) dogan CME setup'lari: kac tanesi sonuclandi?"""
    t = SetupJournal.__table__
    n = await db.scalar(
        select(func.count()).select_from(t).where(
            t.c.symbol.in_(_CME_SYMBOLS),
            t.c.first_seen >= datetime(2026, 9, 19),
            t.c.outcome.in_(("win", "loss", "tp_before_entry", "no_touch", "signal")),
        )
    ) or 0
    return Progress(bars=[Bar("yeni ızgarada sonuçlanmış CME setup", n, 200)])


async def _p_sd_outcomes(db: AsyncSession, strategy: str = "sd") -> Progress:
    """03.11 (kullanici): Supply/Demand 4H olcumu. Journal `sd` satirlari (sinyal yok, duz TP/SL, seviye = proximal /
    distal + tampon / hedef). Cozulmus = DOLUMDAN sonra TP mi SL mi (win / loss; dolumsuz TP sayilmaz -- 03.11 kullanici). Tablo: tazelik
    (seviye andaki `touches`) ve bolge tipi (devam RBR/DBD, donus DBR/RBD, leg-in zayif ?) x TP/SL; kapi gecen vs gecmeyen.
    Tetik 100 cozulmus kapi gecmis (sd_ready) bolge. 05.11 (kullanici): 4H / 1H'te ana giris LTF onay + retest -> sonuc ve RR onay
    kolundan (entries.sdc; CHOCH'tan once stop / retest yok = islem yok, sayilmaz); 15m'de bolge limiti."""
    from app import sd_confirm
    confirm_main = strategy in sd_confirm.STRATEGIES
    t = _journal_table()
    rows = (await db.execute(select(t).where(t.c.strategy == strategy, t.c.entry.is_not(None),
                                             t.c.best_stage.not_in(("sd_near", "sd_slow"))))).mappings().all()   # olcum kollari disarida (10.11)
    groups: dict[str, list[int]] = {}

    def _add(name: str, tp: bool) -> None:
        g = groups.setdefault(name, [0, 0])
        g[0 if tp else 1] += 1

    ready = 0
    for r in rows:
        o, rr = r["outcome"], r["rr"]
        if confirm_main:
            try:
                sdc = (json.loads(r["entries"] or "{}")).get(sd_confirm.SDC_KEY) or {}
            except Exception:
                sdc = {}
            o, rr = sdc.get("o"), sdc.get("rr")
        if o not in ("win", "loss"):
            continue
        tp = o == "win"
        try:
            f = json.loads(r["features_at_levels"] or "{}")
        except Exception:
            f = {}
        fresh = (f.get("touches") or 0) == 0
        zt = str(f.get("zone_type") or r["model"] or "?")
        fam = "leg-in zayıf (?)" if zt.startswith("?") else ("devam (RBR/DBD)" if zt[0] == zt[-1] else "dönüş (DBR/RBD)")
        gate = r["best_stage"] == "sd_ready"
        if gate:
            ready += 1
        _add("Kapıyı geçen (sd_ready)" if gate else "Kapıda elenen", tp)
        _add("Taze" if fresh else "Test edilmiş", tp)
        _add(fam, tp)
        _add(f"RR {'≥ 3' if (rr or 0) >= 3 else '2–3' if (rr or 0) >= 2 else '< 2'}", tp)
    table = [["Dilim", "TP", "SL", "WR"]]
    for name, (w, l) in groups.items():
        n = w + l
        table.append([name, str(w), str(l), f"%{100 * w / n:.0f}" if n else "-"])
    n_all = sum(w + l for w, l in groups.values()) // 4 if groups else 0
    return Progress(bars=[Bar("S/D kapıyı geçen bölge — çözülmüş", ready, 100)], table=table,
                    note=f"{n_all} çözülmüş bölge · {len(rows)} seviyeli satır · düz TP/SL, sinyal yok"
                         + (" · giriş = LTF onay + retest (işlemsiz bölge sayılmaz)" if confirm_main else ""))


_SD_TF_LABEL = {"sd": "S/D 4H", "sd1h": "S/D 1H", "sd15m": "S/D 15m"}


async def _p_sd_alt(db: AsyncSession, alt_stage: str, alt_label: str, bar_label: str, bar_strats=("sd",)) -> Progress:
    """Olcum kolundaki bolgeler (`sd_near` 05.11 / `sd_slow` 10.11) ana kuralin bolgeleri (`sd_ready`) kadar calisiyor mu?
    Cozulmus = bolge limitiyle dolumdan sonra TP / SL. Tablo: strateji x kol; cubuk `bar_strats` stratejilerinde alt kol."""
    t = _journal_table()
    rows = (await db.execute(select(t.c.strategy, t.c.best_stage, t.c.outcome).where(
        t.c.strategy.in_(("sd", "sd1h", "sd15m")), t.c.best_stage.in_((alt_stage, "sd_ready")),
        t.c.outcome.in_(("win", "loss"))))).all()
    acc: dict[tuple, list[int]] = {}
    for st, stage, o in rows:
        g = acc.setdefault((st, stage), [0, 0])
        g[0 if o == "win" else 1] += 1
    table = [["Strateji · bölge", "TP", "SL", "WR"]]
    for st in ("sd", "sd1h", "sd15m"):
        for stage, label in (("sd_ready", "ana kural (gövde ≥ 1 ATR)"), (alt_stage, alt_label)):
            w, l = acc.get((st, stage), [0, 0])
            if w + l:
                table.append([f"{_SD_TF_LABEL[st]} · {label}", str(w), str(l), f"%{100 * w / (w + l):.0f}"])
    n = sum(sum(acc.get((st, alt_stage), [0, 0])) for st in bar_strats)
    return Progress(bars=[Bar(bar_label, n, 30)], table=table,
                    note="bölge limitiyle dolumdan sonra TP / SL; ölçüm kolu bölgeleri Signals'a girmez")


async def _p_sd_near(db: AsyncSession) -> Progress:
    """05.11 (kullanici, KAS 4H): cikis govdesi 0.8-1 ATR'lik yakin kacan bolgeler (`sd_near`). Tetik: 4H'te sd_near 30 cozulmus."""
    return await _p_sd_alt(db, "sd_near", "yakın kaçan (0,8–1 ATR)", "4H yakın kaçan bölge — çözülmüş")


async def _p_sd_slow(db: AsyncSession) -> Progress:
    """10.11 (kullanici, NZDUSD 4H 05.11 tepesi): cikis mumu govdesi < 0.8 ATR ama 3 mumda >= 2 ATR uzayan yavas cikisli base'ler
    (`sd_slow`, sd_scanner._slow_zones). Tetik: 4H + 1H'te sd_slow 30 cozulmus."""
    return await _p_sd_alt(db, "sd_slow", "yavaş çıkış (gövde < 0,8 ATR, 3 mumda ≥ 2 ATR)",
                           "4H + 1H yavaş çıkışlı bölge — çözülmüş", bar_strats=("sd", "sd1h"))


async def _p_sd1h_outcomes(db: AsyncSession) -> Progress:
    return await _p_sd_outcomes(db, "sd1h")


async def _p_sd_origin(db: AsyncSession, strategy: str = "sd") -> Progress:
    """10.11 (kullanici, NZDUSD 4H SHORT #18600: "06.11 01:00 base'i dususun ortasindaki mum, baslatan degil"): base hareketin
    basinda mi (`features.origin` = base ucu onceki sd_engine.ORIGIN_BARS HTF mumun ucu) yoksa ara duraklama mi -- hangisi tutuyor?
    Kume: kapiyi gecen (sd_ready) bolgeler; sonuc bolge limitiyle dolum sonrasi TP / SL ("bolge tutuyor mu" sorusu). 4H / 1H'te ana
    islem onay kolu (entries.sdc) ek kolon. Tetik: taraf basina 30 cozulmus. `origin` 10.11 restart'indan sonraki satirlarda var."""
    from app import sd_confirm
    from app import sd_engine as sde
    t = _journal_table()
    rows = (await db.execute(select(t.c.outcome, t.c.features_at_levels, t.c.features, t.c.entries).where(
        t.c.strategy == strategy, t.c.best_stage == "sd_ready", t.c.entry.is_not(None)))).all()
    confirm = strategy in sd_confirm.STRATEGIES
    acc = {1: [0, 0, 0, 0], 0: [0, 0, 0, 0]}          # origin -> bolge TP, bolge SL, onay kolu W, onay kolu L
    for o, fal, f, ents in rows:
        try:
            feats = json.loads(fal or f or "{}")
        except Exception:
            continue
        og = feats.get("origin")
        if og is None:
            continue
        g = acc[1 if og else 0]
        if o == "win":
            g[0] += 1
        elif o == "loss":
            g[1] += 1
        if confirm:
            try:
                so = ((json.loads(ents or "{}") or {}).get(sd_confirm.SDC_KEY) or {}).get("o")
            except Exception:
                so = None
            if so == "win":
                g[2] += 1
            elif so == "loss":
                g[3] += 1
    label = {"sd": "4H", "sd1h": "1H", "sd15m": "15m"}.get(strategy, strategy)
    table = [["Base", "Bölge TP", "Bölge SL", "WR"] + (["Onay W", "Onay L"] if confirm else [])]
    for og, name in ((1, f"hareketin başı (origin, ≥ {sde.ORIGIN_BARS} mum)"), (0, "ara duraklama")):
        w, l, cw, cl = acc[og]
        table.append([name, str(w), str(l), f"%{100 * w / (w + l):.0f}" if w + l else "-"] + ([str(cw), str(cl)] if confirm else []))
    return Progress(bars=[Bar(f"{label} origin bölge — çözülmüş", sum(acc[1][:2]), 30),
                          Bar(f"{label} ara duraklama — çözülmüş", sum(acc[0][:2]), 30)], table=table,
                    note="bölge limitiyle dolum sonrası TP / SL (bölge tutuyor mu); origin yalnız 10.11'den sonraki satırlarda")


async def _p_sd1h_origin(db: AsyncSession) -> Progress:
    return await _p_sd_origin(db, "sd1h")


async def _p_sd15m_origin(db: AsyncSession) -> Progress:
    return await _p_sd_origin(db, "sd15m")


async def _p_sd_disp(db: AsyncSession, strategy: str = "sd") -> Progress:
    """10.11 (kullanici, 1000PEPE 4H #19245: "arkasinda 2-3 saglam mum ve FVG yoksa duzgun supply degil"): devam eden cikis
    (`features.disp` = >= 2 ardisik >= 1 ATR mum + FVG + sonraki 3 mumda geri alma < %50) bolgeleri daha mi iyi tutuyor? Ayrica ardisik
    buyuk mum sayisi ve olusumdan ilk dokunusa gecen mum. Alanlar olusumdan sonra dolar -> son `features` okunur (seviye kopyasi degil).
    Kume: sd_ready, sonuc bolge limitiyle dolum sonrasi TP / SL; 4H / 1H'te onay kolu ek kolon. Tetik: disp tarafi basina 30 cozulmus."""
    from app import sd_confirm
    from app import sd_engine as sde
    t = _journal_table()
    rows = (await db.execute(select(t.c.outcome, t.c.features, t.c.entries).where(
        t.c.strategy == strategy, t.c.best_stage == "sd_ready", t.c.entry.is_not(None)))).all()
    confirm = strategy in sd_confirm.STRATEGIES
    acc: dict[tuple, list[int]] = {}

    def _add(k, o, so):
        g = acc.setdefault(k, [0, 0, 0, 0])
        if o == "win":
            g[0] += 1
        elif o == "loss":
            g[1] += 1
        if so == "win":
            g[2] += 1
        elif so == "loss":
            g[3] += 1

    for o, f, ents in rows:
        if o not in ("win", "loss"):
            continue
        try:
            feats = json.loads(f or "{}")
        except Exception:
            continue
        so = None
        if confirm:
            try:
                so = ((json.loads(ents or "{}") or {}).get(sd_confirm.SDC_KEY) or {}).get("o")
            except Exception:
                so = None
        if feats.get("disp") is not None:
            _add(("disp", int(feats["disp"])), o, so)
        nb = feats.get("legout_bars_big")
        if nb is not None:
            _add(("big", "0" if nb == 0 else ("1" if nb == 1 else ("2" if nb == 2 else "3+"))), o, so)
        tl = feats.get("touch_lag")
        if tl is not None:
            _add(("lag", f"≤ {sde.TOUCH_FAST_BARS}" if tl <= sde.TOUCH_FAST_BARS else ("4–8" if tl <= 8 else "> 8")), o, so)
    label = {"sd": "4H", "sd1h": "1H", "sd15m": "15m"}.get(strategy, strategy)
    table = [["Dilim", "Bölge TP", "Bölge SL", "WR"] + (["Onay W", "Onay L"] if confirm else [])]
    rows_def = [(("disp", 1), f"displacement: ≥ {sde.DISP_MIN_BIG_BARS} büyük mum + FVG + geri alma < %{sde.DISP_MAX_RETRACE * 100:.0f}"),
                (("disp", 0), "displacement yok"),
                (("big", "0"), "ardışık ≥ 1 ATR çıkış mumu: 0"), (("big", "1"), "ardışık ≥ 1 ATR çıkış mumu: 1"),
                (("big", "2"), "ardışık ≥ 1 ATR çıkış mumu: 2"), (("big", "3+"), "ardışık ≥ 1 ATR çıkış mumu: 3+"),
                (("lag", f"≤ {sde.TOUCH_FAST_BARS}"), f"oluşumdan dokunuşa ≤ {sde.TOUCH_FAST_BARS} mum (hemen)"),
                (("lag", "4–8"), "oluşumdan dokunuşa 4–8 mum"), (("lag", "> 8"), "oluşumdan dokunuşa > 8 mum")]
    for k, name in rows_def:
        w, l, cw, cl = acc.get(k, [0, 0, 0, 0])
        if w + l == 0 and not k[0] == "disp":
            continue
        table.append([name, str(w), str(l), f"%{100 * w / (w + l):.0f}" if w + l else "-"] + ([str(cw), str(cl)] if confirm else []))
    d1, d0 = acc.get(("disp", 1), [0, 0, 0, 0]), acc.get(("disp", 0), [0, 0, 0, 0])
    return Progress(bars=[Bar(f"{label} displacement bölge — çözülmüş", d1[0] + d1[1], 30),
                          Bar(f"{label} displacement yok — çözülmüş", d0[0] + d0[1], 30)], table=table,
                    note="bölge limitiyle dolum sonrası TP / SL; alanlar son `features`'tan, 10.11'den sonraki satırlarda")


async def _p_sd1h_disp(db: AsyncSession) -> Progress:
    return await _p_sd_disp(db, "sd1h")


async def _p_sd15m_disp(db: AsyncSession) -> Progress:
    return await _p_sd_disp(db, "sd15m")


async def _p_sd_entry_model(db: AsyncSession) -> Progress:
    """03.11 (kullanici): S/D girisi limit (bugunku) mi, 15m CHOCH + retest (`app/sd_confirm`, entries["sdc"]) mi?
    Ayni bolge, iki kol. Tablo: strateji x kol -> TP / SL / R/islem; onay kolunda kacirilan / basarisiz sayisi. Tetik: iki kolu da
    cozulmus (limit win|loss VE onay win|loss|missed|failed) 60 bolge."""
    from app import sd_confirm
    t = _journal_table()
    rows = (await db.execute(select(t).where(t.c.strategy.in_(("sd", "sd1h")), t.c.entry_touched_at.is_not(None)))).mappings().all()
    acc: dict[tuple, list] = {}
    pairs = 0
    for r in rows:
        try:
            st = (json.loads(r["entries"] or "{}")).get(sd_confirm.SDC_KEY) or {}
        except Exception:
            st = {}
        lo, co = r["outcome"], st.get("o")
        if lo in ("win", "loss"):
            g = acc.setdefault((r["strategy"], "limit (proximal)"), [0, 0, 0.0, 0])
            g[0 if lo == "win" else 1] += 1
            g[2] += float(r["rr"] or 0) if lo == "win" else -1.0
        # 04.11: bolge ortasi / distal kenar varyantlari (Journal entries, SL/TP ayni); dolmadan TP = kacirildi
        try:
            ents = json.loads(r["entries"] or "{}")
        except Exception:
            ents = {}
        for vname, label in (("zone_mid", "limit (%50)"), ("zone_far", "limit (distal)")):
            v = ents.get(vname) or {}
            vo = v.get("o")
            if vo in ("win", "loss", "tp_before_entry", "no_touch"):
                g = acc.setdefault((r["strategy"], label), [0, 0, 0.0, 0])
                if vo == "win":
                    g[0] += 1
                    g[2] += float(v.get("rr") or 0)
                elif vo == "loss":
                    g[1] += 1
                    g[2] -= 1.0
                else:
                    g[3] += 1
        if co in ("win", "loss", "missed", "failed"):
            g = acc.setdefault((r["strategy"], "onay+retest"), [0, 0, 0.0, 0])
            if co == "win":
                g[0] += 1
                g[2] += float(st.get("rr") or 0)
            elif co == "loss":
                g[1] += 1
                g[2] -= 1.0
            else:
                g[3] += 1
        if lo in ("win", "loss") and co in ("win", "loss", "missed", "failed"):
            pairs += 1
    table = [["Strateji · giriş", "TP", "SL", "R/işlem", "kaçan/başarısız"]]
    for (st_, label), (w, l, rs, m) in sorted(acc.items()):
        n = w + l
        table.append([f"{ {'sd': 'S/D 4H', 'sd1h': 'S/D 1H'}.get(st_, st_) } · {label}", str(w), str(l), f"{rs / n:+.2f}" if n else "-", str(m)])
    return Progress(bars=[Bar("iki kolu da çözülmüş bölge", pairs, 60)], table=table,
                    note="aynı bölge, SL/TP aynı: limit proximal (bugünkü) / %50 / distal; onay = 15m CHOCH sonrası retest, dar stop (kaçan = dolmadan gitti)")


def _sd_htf_gate_fn(strategy: str, feat: str, label: str):
    """06.11 (kullanici: 1H SSL sweep + displacement/MSS senaryosu, "ilk 2 madde cok onemli"): HTF kriteri (`features.sweep` /
    `features.mss`) hard filtre mi? Sonuc = ANA GIRIS (LTF onay kolu, entries.sdc) TP / SL; sd_ready satirlari (Signals kumesi).
    Tablo: kriter var / yok x TP / SL / WR + iki zaman yarisi; yan bilgi LTF sweep'li / sweep'siz. Tetik: taraf basina 30 cozulmus."""
    async def fn(db: AsyncSession) -> Progress:
        from app import sd_confirm
        t = _journal_table()
        rows = (await db.execute(select(t.c.features_at_levels, t.c.features, t.c.entries, t.c.best_stage_at).where(
            t.c.strategy == strategy, t.c.best_stage == "sd_ready"))).all()
        res = []
        for fal, fe, ents, at in rows:
            try:
                f = json.loads(fal or fe or "{}")
                st = (json.loads(ents or "{}")).get(sd_confirm.SDC_KEY) or {}
            except Exception:
                continue
            if st.get("o") in ("win", "loss") and f.get(feat) is not None:
                res.append((int(bool(f.get(feat))), st["o"] == "win", int(bool(st.get("sw"))), at))
        res.sort(key=lambda x: x[3] or datetime.min)
        half = len(res) // 2
        table = [["Grup", "TP", "SL", "WR", "1. yarı WR", "2. yarı WR"]]

        def wr(xs):
            return f"%{100 * sum(1 for x in xs if x[1]) / len(xs):.0f}" if xs else "-"

        for val, name in ((1, f"{label} var"), (0, f"{label} yok")):
            g = [x for x in res if x[0] == val]
            table.append([name, str(sum(1 for x in g if x[1])), str(sum(1 for x in g if not x[1])), wr(g),
                          wr([x for x in res[:half] if x[0] == val]), wr([x for x in res[half:] if x[0] == val])])
        for val, name in ((1, "yan bilgi: LTF sweep var"), (0, "yan bilgi: LTF sweep yok")):
            g = [x for x in res if x[2] == val]
            table.append([name, str(sum(1 for x in g if x[1])), str(sum(1 for x in g if not x[1])), wr(g), "", ""])
        n1, n0 = sum(1 for x in res if x[0] == 1), sum(1 for x in res if x[0] == 0)
        return Progress(bars=[Bar(f"{label} var — çözülmüş", n1, 30), Bar(f"{label} yok — çözülmüş", n0, 30)], table=table,
                        note="ana giriş (LTF onay + retest) sonucu; 'No trade' satırları işlem olmadığı için sayılmaz")
    return fn


def _sd_disp_fvg_fn(strategy: str):
    """06.11 (kullanici senaryosu: "LTF'de MSS + displacement, sonra FVG retest"): bugunku LTF girisi (CHOCH'ta dort limit, ilk dolan)
    mi, "displacement >= 1 + yalniz FVG retest" mi? Ayni CHOCH'lu satirlarda iki kol: A = entries.sdc sonucu, B = disp >= DISP_STRONG
    ve FVG adayi varsa vars["fvg"] sonucu, yoksa islem yok (0R). Yan bilgi: en derin retest (0 = CHOCH kapanisi, 1 = dip)."""
    async def fn(db: AsyncSession) -> Progress:
        from app import sd_confirm as sc
        t = _journal_table()
        rows = (await db.execute(select(t.c.entries, t.c.direction, t.c.best_stage_at).where(
            t.c.strategy == strategy, t.c.best_stage == "sd_ready"))).all()
        done = ("win", "loss", "missed", "no_touch", "open", "ambiguous", "week_close", "low_rr")
        pairs, b_trades, deep = [], 0, {"win": [], "loss": []}
        disp_split = {1: [0, 0], 0: [0, 0]}
        for ents, d, at in rows:
            try:
                st = (json.loads(ents or "{}")).get(sc.SDC_KEY) or {}
            except Exception:
                continue
            if not st.get("ct") or st.get("o") not in done:
                continue
            a = sc.final_r(st) or 0.0
            strong = st.get("disp") is not None and float(st["disp"]) >= sc.DISP_STRONG
            fv = (st.get("vars") or {}).get("fvg")
            if fv and float(fv.get("rr") or 0) < sc.MIN_RR:
                fv = None                         # 06.11: RR < 2 adayla islem acilmaz (iki kolda da)
            if strong and fv:
                if fv["o"] in ("pending", "filled"):
                    continue                      # B kolu cozulmedi
                b = float(fv.get("rr") or 0) if fv["o"] == "win" else (-1.0 if fv["o"] == "loss" else 0.0)
                b_trades += fv["o"] in ("win", "loss")
            else:
                b = 0.0
            pairs.append((a, b, at))
            if st["o"] in ("win", "loss"):
                disp_split[int(strong)][0 if st["o"] == "win" else 1] += 1
                rd = sc.retest_depth(st, d)
                if rd is not None:
                    deep[st["o"]].append(rd)
        n = len(pairs)

        def per(xs):
            return f"{sum(xs) / len(xs):+.2f}" if xs else "-"

        half = n // 2
        pairs.sort(key=lambda x: x[2] or datetime.min)
        table = [["Kol", "R/setup", "1. yarı", "2. yarı"]]
        for i, name in ((0, "A · bugünkü (ilk dolan aday)"), (1, "B · displacement ≥ 1 + yalnız FVG")):
            table.append([name, per([x[i] for x in pairs]), per([x[i] for x in pairs[:half]]), per([x[i] for x in pairs[half:]])])
        for k, name in ((1, "A'nın işlemleri · displacement ≥ 1"), (0, "A'nın işlemleri · displacement < 1")):
            w, l = disp_split[k]
            table.append([name, f"{w} TP / {l} SL", "", ""])
        for k, name in (("win", "en derin retest · TP olanlar (medyan)"), ("loss", "en derin retest · SL olanlar (medyan)")):
            xs = sorted(deep[k])
            table.append([name, f"{xs[len(xs) // 2]:.2f}" if xs else "-", f"n {len(xs)}", ""])
        return Progress(bars=[Bar("B kolu işlem (FVG dolup TP / SL)", b_trades, 30)], table=table,
                        note=f"{n} CHOCH'lu çözülmüş setup · retest derinliği 0 = CHOCH kapanışı, 1 = dip")
    return fn


def _sd_stop_be_fn(strategy: str):
    """06.11 (kullanici; 4H / 1H'in ilk 6 islemi 6 stop -- ikisinde bolge ayakta kaldi, ucu +1R ustu gorup dondu): LTF onay
    isleminde stop dip - %10 mu, bolge stopu mu, ya da +1R / TP yolunun %50'sinde BE mi? Ayni giris + TP, golge kollar
    entries.sdc.sh (sd_confirm._sh_step). Kol R'si kendi ilk stopunun riskiyle; bolge stopu daha genis degilse = bugunku."""
    async def fn(db: AsyncSession) -> Progress:
        from app import sd_confirm as sc
        t = _journal_table()
        rows = (await db.execute(select(t.c.entries, t.c.direction, t.c.best_stage_at).where(
            t.c.strategy == strategy, t.c.best_stage == "sd_ready"))).all()
        # 07.11: ana stop dip -> bolge plani stopu (st["stop"] == "zone"); iki donemi ayni kolonlara topla
        names = (("dip", "Dip − %10 stop (06.11'e kadar ana)"), ("zone", "Bölge stopu (07.11'den beri ana)"),
                 ("be1r", "+1R'de BE (ana stopla)"), ("be50", "TP yolunun %50'sinde BE (ana stopla)"))
        trades = []
        for ents, d, at in rows:
            try:
                st = (json.loads(ents or "{}")).get(sc.SDC_KEY) or {}
            except Exception:
                continue
            sh = st.get("sh") or {}
            if not sh or any(v.get("late") for v in sh.values()) or st.get("o") not in ("win", "loss", "ambiguous", "week_close"):
                continue
            if any(v.get("o") == "filled" for v in sh.values()):
                continue                          # golge kol cozulmedi
            main = sc.final_r(st) or 0.0
            rs = {}
            for k in sc.SHADOWS:
                v = sh.get(k) or {}
                rs[k] = (main, st["o"]) if v.get("o") in (None, "invalid") else (sc.shadow_r(v, st.get("e"), d) or 0.0, v["o"])
            if st.get("stop") == "zone":
                rs["zone"] = (main, st["o"])
            else:
                rs["zone"], rs["dip"] = rs["zs"], (main, st["o"])
            trades.append((rs, at))
        trades.sort(key=lambda x: x[1] or datetime.min)
        n, half = len(trades), len(trades) // 2

        def per(xs):
            return f"{sum(xs) / len(xs):+.2f}" if xs else "-"

        table = [["Kol", "TP / SL / BE", "R/işlem", "1. yarı", "2. yarı"]]
        for k, name in names:
            os_ = [x[0][k][1] for x in trades]
            rr = [x[0][k][0] for x in trades]
            table.append([name, f"{os_.count('win')} / {os_.count('loss')} / {os_.count('be')}", per(rr),
                          per(rr[:half]), per(rr[half:])])
        return Progress(bars=[Bar("çözülmüş onay işlemi (gölgeler dahil)", n, 30)], table=table,
                        note="aynı giriş + TP · R kolun kendi ilk stopuyla · 06.11 öncesi dolan işlemler sayılmaz")
    return fn


async def _p_sd_score_items(db: AsyncSession) -> Progress:
    """04.11 (kullanici: "1H sinyallerinin skoru cok dusuk"): S/D skor kalemleri kazanani ayiriyor mu? Cozulmus (win/loss) S/D
    satirlarinda her kalem degeri -> TP / SL / WR; BOS ve sweep (puansiz) da. Surekli tablo, tetik yok; tablo kurulurken okunur."""
    t = _journal_table()
    rows = (await db.execute(select(t).where(t.c.strategy.in_(("sd", "sd1h", "sd15m")), t.c.outcome.in_(("win", "loss"))))).mappings().all()
    acc: dict[tuple, list] = {}
    for r in rows:
        try:
            p = json.loads(r["parts_at_levels"] or r["score_parts"] or "{}")
            f = json.loads(r["features_at_levels"] or r["features"] or "{}")
        except Exception:
            continue
        win = r["outcome"] == "win"
        items = [("strength", p.get("strength")), ("base", p.get("base")), ("fvg", p.get("fvg")), ("fresh", p.get("fresh")),
                 ("htf (1D bias)", p.get("htf")), ("bos", f.get("bos")), ("sweep", f.get("sweep")),
                 ("mss (dönüş kırılımı)", f.get("mss")), ("ara swing sweep'i", f.get("sweep_minor")), ("PD uygun", f.get("pd_ok")),
                 ("skor", int(p.get("score")) if p.get("score") is not None else None)]
        for name, val in items:
            if val is None:
                continue
            g = acc.setdefault((name, int(val)), [0, 0])
            g[0 if win else 1] += 1
    table = [["Kalem = değer", "TP", "SL", "WR"]]
    for (name, val), (w, l) in sorted(acc.items()):
        n = w + l
        table.append([f"{name} = {val}", str(w), str(l), f"%{100 * w / n:.0f}"])
    return Progress(table=table, note=f"{len(rows)} çözülmüş S/D bölgesi (üç TF birlikte, kapıdan bağımsız) · seviye andaki kalemler")


async def _p_sd_target_model(db: AsyncSession) -> Progress:
    """05.11 (kullanici): hedef en yakin engel (bugunku; RR >= 2 veren ilk engel, 4R tavan) mi, karsi S/D bolgesi mi? Ayni dolum,
    ayni SL; karsi-bolge kolu `entries.tpz` (app/sd_confirm.tpz_step). Tablo: strateji x hedef -> TP / SL / R/islem; karsi bolge
    olmayan satirlar ('none') ayri sayilir. Tetik: iki kolu da cozulmus 60 bolge."""
    from app import sd_confirm
    t = _journal_table()
    rows = (await db.execute(select(t).where(t.c.strategy.in_(("sd", "sd1h", "sd15m")), t.c.entry_touched_at.is_not(None)))).mappings().all()
    acc: dict[tuple, list] = {}
    pairs = 0
    none_n = 0
    for r in rows:
        try:
            st = (json.loads(r["entries"] or "{}")).get(sd_confirm.TPZ_KEY) or {}
        except Exception:
            st = {}
        lo, zo = r["outcome"], st.get("o")
        if zo == "none":
            none_n += 1
        if lo in ("win", "loss"):
            g = acc.setdefault((r["strategy"], "en yakın engel (bugünkü)"), [0, 0, 0.0])
            g[0 if lo == "win" else 1] += 1
            g[2] += float(r["rr"] or 0) if lo == "win" else -1.0
        if zo in ("win", "loss"):
            g = acc.setdefault((r["strategy"], "karşı S/D bölgesi"), [0, 0, 0.0])
            g[0 if zo == "win" else 1] += 1
            g[2] += float(st.get("rr") or 0) if zo == "win" else -1.0
        if lo in ("win", "loss") and zo in ("win", "loss"):
            pairs += 1
    table = [["Strateji · hedef", "TP", "SL", "R/işlem"]]
    for (st_, label), (w, l, rs) in sorted(acc.items()):
        n = w + l
        table.append([f"{ {'sd': 'S/D 4H', 'sd1h': 'S/D 1H', 'sd15m': 'S/D 15m'}.get(st_, st_) } · {label}", str(w), str(l), f"{rs / n:+.2f}" if n else "-"])
    return Progress(bars=[Bar("iki hedef kolu da çözülmüş bölge", pairs, 60)], table=table,
                    note=f"aynı dolum ve SL, yalnız hedef farklı · karşı bölgesi olmayan {none_n} satır karşı-bölge kolunda yok")


async def _p_sd_stop_width(db: AsyncSession) -> Progress:
    """03.11 (kullanici): S/D ana stop 1.5 ATR taban; Journal golgesi ayni setupta k=0.667 (~1.0 ATR) ve k=1.333 (~2.0 ATR)
    stoplarini izler (`shadow` JSON, duz TP/SL). Tablo: strateji x stop -> TP / SL / WR / R. Tetik: k=1 kolunda 60 cozulmus."""
    t = _journal_table()
    rows = (await db.execute(select(t).where(t.c.strategy.in_(("sd", "sd1h")), t.c.shadow.is_not(None)))).mappings().all()
    acc: dict[tuple, list] = {}
    base_n = 0
    for r in rows:
        try:
            sh = json.loads(r["shadow"] or "{}")
        except Exception:
            continue
        for k, label in (("1", "1,5 ATR (ana)"), ("0.667", "~1,0 ATR"), ("1.333", "~2,0 ATR"), ("c1", "bölge stopu (distal + 0,1 ATR)"),
                         ("liq", "yakın tepe/dibin ötesi (≤ 0,5 ATR)")):
            v = sh.get(k) or {}
            if v.get("o") not in ("win", "loss"):
                continue
            g = acc.setdefault((r["strategy"], label), [0, 0, 0.0])
            if v["o"] == "win":
                g[0] += 1
                g[2] += float(v.get("rr") or 0)
            else:
                g[1] += 1
                g[2] -= 1.0
            if k == "1":
                base_n += 1
    table = [["Strateji · stop", "TP", "SL", "WR", "R/işlem"]]
    for (st, label), (w, l, rs) in sorted(acc.items()):
        n = w + l
        table.append([f"{ {'sd': 'S/D 4H', 'sd1h': 'S/D 1H'}.get(st, st) } · {label}", str(w), str(l), f"%{100 * w / n:.0f}", f"{rs / n:+.2f}"])
    return Progress(bars=[Bar("S/D ana stop (1,5 ATR) — çözülmüş", base_n, 60)], table=table,
                    note="aynı setup, aynı giriş/TP; yalnız stop farklı — düz TP/SL (Journal gölgesi)")


async def _p_sd_plan_0611(db: AsyncSession) -> Progress:
    """06.11 (kullanici, EURJPY 15m SHORT): S/D ana plan stop 1.75 ATR + en yakin engel RR < 2 ise TP = 2R. Eski plan (1.5 ATR +
    ilk RR >= 2 engel) Journal golgesi `shadow.old` (kendi SL + TP; eski kuralda islem yoksa invalid = 0R). Ana plan = k=1 kolu.
    Yalniz 06.11 sonrasi seviyelenen satirlar (`old` anahtari tasiyan). Duz TP/SL; hafta kapanisi fiyattan."""
    t = _journal_table()
    rows = (await db.execute(select(t.c.strategy, t.c.shadow, t.c.direction, t.c.entry, t.c.levels_at).where(
        t.c.strategy.in_(("sd", "sd1h", "sd15m")), t.c.best_stage == "sd_ready", t.c.shadow.is_not(None)))).all()
    done = ("win", "loss", "week_close", "invalid")

    def r_of(v, e, d):
        o = v.get("o")
        if o == "win":
            return float(v.get("rr") or 0)
        if o == "loss":
            return -1.0
        if o == "week_close" and v.get("px") is not None and v.get("sl") is not None and e is not None:
            risk = abs(float(e) - float(v["sl"]))
            return ((float(v["px"]) - float(e)) if d == "LONG" else (float(e) - float(v["px"]))) / risk if risk else 0.0
        return 0.0

    acc: dict[str, list] = {}
    for st_, sh, d, e, lv in rows:
        try:
            s_ = json.loads(sh or "{}")
        except Exception:
            continue
        new, old = s_.get("1") or {}, s_.get("old")
        if not old or new.get("o") not in done[:3] or old.get("o") not in done:
            continue                              # iki kol da cozulmeli (eskide islem yok = invalid, 0R)
        acc.setdefault(st_, []).append((lv, r_of(new, e, d), r_of(old, e, d), new.get("o"), old.get("o")))
    table = [["Strateji · plan", "TP / SL", "R/işlem", "1. yarı", "2. yarı"]]
    names = {"sd": "S/D 4H (bölge limiti)", "sd1h": "S/D 1H (bölge limiti)", "sd15m": "S/D 15m"}
    for st_ in ("sd15m", "sd", "sd1h"):
        xs = sorted(acc.get(st_, []), key=lambda x: x[0] or datetime.min)
        h = len(xs) // 2

        def per(v):
            return f"{sum(v) / len(v):+.2f}" if v else "-"

        for i, label in ((1, "yeni · 1,75 ATR + 2R taban"), (2, "eski · 1,5 ATR + ilk RR ≥ 2 engel")):
            os_ = [x[2 + i] for x in xs]
            rr = [x[i] for x in xs]
            extra = f" · eskide işlem yok {os_.count('invalid')}" if i == 2 and os_.count("invalid") else ""
            table.append([f"{names[st_]} · {label}", f"{os_.count('win')} / {os_.count('loss')}{extra}", per(rr),
                          per(rr[:h]), per(rr[h:])])
    return Progress(bars=[Bar("S/D 15m — iki plan da çözülmüş", len(acc.get("sd15m", [])), 30)], table=table,
                    note="aynı bölge, aynı giriş · yeni = ana plan, eski = Journal gölgesi (kendi stop + TP) · düz TP/SL")


async def _p_sd_zone_wick(db: AsyncSession) -> Progress:
    """07.11 (kullanici, XAUUSD 1D 27.08 doji base: "S/D'de dojinin tamami degil miydi?"): bolge 'govde-fitil' (bugunku proximal) mi,
    'fitil-fitil' (butun base mumu; giris base'in karsi fitilinde) mi? Ayni bolge, SL/TP ayni: Journal giris varyantlari `chosen` ↔
    `zone_wick`. Dolmadan TP / hic dokunmama = 0R (kacan), hafta kapanisi fiyattan. `imm` (seviye aninda gecilmis) dislanir. Dilim:
    iki giris arasi >= 0.25 ATR (doji / fitilli base -- farkin anlamli oldugu bolgeler)."""
    from app import sd_confirm as sc
    t = _journal_table()
    rows = (await db.execute(select(t.c.strategy, t.c.entries, t.c.direction, t.c.sl, t.c.features_at_levels, t.c.levels_at).where(
        t.c.strategy.in_(("sd", "sd1h", "sd15m")), t.c.best_stage == "sd_ready", t.c.entries.is_not(None)))).all()
    done = ("win", "loss", "week_close", "tp_before_entry", "no_touch")

    def r_of(v, sl, d, px):
        o = v.get("o")
        if o == "win":
            return float(v.get("rr") or 0)
        if o == "loss":
            return -1.0
        if o == "week_close":
            return sc.week_close_r(v.get("e"), sl, px, d) or 0.0
        return 0.0

    acc: dict[tuple, list] = {}
    for st_, ents, d, sl, fal, lv in rows:
        try:
            en = json.loads(ents or "{}")
            f = json.loads(fal or "{}")
        except Exception:
            continue
        # 09.11'den beri chosen = fitil-fitil, eski govde kenari `zone_body`; oncesinde chosen = govde, `zone_wick` = fitil
        if "zone_body" in en:
            a, b = en.get("zone_body") or {}, en.get("chosen")
        else:
            a, b = en.get("chosen") or {}, en.get("zone_wick")
        if not b or a.get("o") not in done or b.get("o") not in done or a.get("imm") or b.get("imm"):
            continue
        px = (en.get("_wc") or {}).get("px")
        risk_atr = f.get("risk_atr")
        gap = (abs(float(b["e"]) - float(a["e"])) / (abs(float(a["e"]) - float(sl)) / risk_atr)
               if risk_atr and sl is not None and a.get("e") is not None and b.get("e") is not None and a["e"] != sl else None)
        item = (lv, r_of(a, sl, d, px), r_of(b, sl, d, px), a.get("o"), b.get("o"))
        acc.setdefault((st_, "hepsi"), []).append(item)
        if gap is not None and gap >= 0.25:
            acc.setdefault((st_, "fark ≥ 0,25 ATR"), []).append(item)
    table = [["Strateji · dilim · giriş", "TP / SL / kaçan", "R/bölge", "1. yarı", "2. yarı"]]
    names = {"sd": "S/D 4H", "sd1h": "S/D 1H", "sd15m": "S/D 15m"}
    for st_ in ("sd15m", "sd", "sd1h"):
        for sl_ in ("hepsi", "fark ≥ 0,25 ATR"):
            xs = sorted(acc.get((st_, sl_), []), key=lambda x: x[0] or datetime.min)
            if not xs:
                continue
            h = len(xs) // 2

            def per(v):
                return f"{sum(v) / len(v):+.2f}" if v else "-"

            for i, label in ((1, "gövde-fitil (eski)"), (2, "fitil-fitil (09.11'den beri ana)")):
                os_ = [x[2 + i] for x in xs]
                rr = [x[i] for x in xs]
                miss = sum(os_.count(k) for k in ("tp_before_entry", "no_touch"))
                table.append([f"{names[st_]} · {sl_} · {label}", f"{os_.count('win')} / {os_.count('loss')} / {miss}", per(rr),
                              per(rr[:h]), per(rr[h:])])
    n = len(acc.get(("sd15m", "fark ≥ 0,25 ATR"), []))
    return Progress(bars=[Bar("S/D 15m — fark ≥ 0,25 ATR, iki giriş de çözülmüş", n, 30)], table=table,
                    note="aynı bölge, aynı SL/TP · kaçan (dolmadan TP / dokunmadı) = 0R · 4H/1H ana işlem LTF onay kolu, bu satırlar bilgi")


async def _p_sd_mid_entry(db: AsyncSession) -> Progress:
    """09.11 (kullanici, EURUSD 1H 06.11 13:00 UTC+3 supply): bolge >= sd_engine.MID_ENTRY_MIN_ATR ise giris orta nokta, stop yerinde.
    Ayni bolgede orta (`chosen`) vs kenar (`zone_wick` = fitil-fitil proximal), SL/TP satirinki. Kacan (dolmadan TP / dokunmadi) = 0R,
    hafta kapanisi fiyattan, `imm` dislanir. Yalniz `features.entry_kind = mid` satirlar (09.11 restart'indan sonra)."""
    from app import sd_confirm as sc
    t = _journal_table()
    rows = (await db.execute(select(t.c.strategy, t.c.entries, t.c.direction, t.c.sl, t.c.features_at_levels, t.c.levels_at).where(
        t.c.strategy.in_(("sd", "sd1h", "sd15m")), t.c.best_stage == "sd_ready", t.c.entries.is_not(None)))).all()
    done = ("win", "loss", "week_close", "tp_before_entry", "no_touch")

    def r_of(v, sl, d, px):
        o = v.get("o")
        if o == "win":
            return float(v.get("rr") or 0)
        if o == "loss":
            return -1.0
        if o == "week_close":
            return sc.week_close_r(v.get("e"), sl, px, d) or 0.0
        return 0.0

    acc: dict[str, list] = {}
    for st_, ents, d, sl, fal, lv in rows:
        try:
            en = json.loads(ents or "{}")
            f = json.loads(fal or "{}")
        except Exception:
            continue
        if f.get("entry_kind") != "mid":
            continue
        a, b = en.get("chosen") or {}, en.get("zone_wick") or {}
        if a.get("o") not in done or b.get("o") not in done or a.get("imm") or b.get("imm"):
            continue
        px = (en.get("_wc") or {}).get("px")
        acc.setdefault(st_, []).append((lv, r_of(a, sl, d, px), r_of(b, sl, d, px), a.get("o"), b.get("o")))
    table = [["Strateji · giriş", "TP / SL / kaçan", "R/bölge", "1. yarı", "2. yarı"]]
    names = {"sd": "S/D 4H", "sd1h": "S/D 1H", "sd15m": "S/D 15m"}
    for st_ in ("sd15m", "sd", "sd1h"):
        xs = sorted(acc.get(st_, []), key=lambda x: x[0] or datetime.min)
        if not xs:
            continue
        h = len(xs) // 2

        def per(v):
            return f"{sum(v) / len(v):+.2f}" if v else "-"

        for i, label in ((1, "orta nokta (bugünkü)"), (2, "kenar (fitil)")):
            os_ = [x[2 + i] for x in xs]
            rr = [x[i] for x in xs]
            miss = sum(os_.count(k) for k in ("tp_before_entry", "no_touch"))
            table.append([f"{names[st_]} · {label}", f"{os_.count('win')} / {os_.count('loss')} / {miss}", per(rr), per(rr[:h]), per(rr[h:])])
    n = len(acc.get("sd15m", []))
    return Progress(bars=[Bar("S/D 15m — büyük bölge, iki giriş de çözülmüş", n, 30)], table=table,
                    note="aynı bölge, aynı SL/TP · kaçan (dolmadan TP / dokunmadı) = 0R · 4H/1H ana işlem LTF onay kolu, bu satırlar bilgi")


async def _p_sd_sweep_gate(db: AsyncSession) -> Progress:
    """07.11 (kullanici, XAUUSD 4H): 4H / 1H'te LTF likiditesi alinmadan CHOCH aranmiyor (sd_confirm.SWEEP_CHOCH; ufukta `no_sweep`).
    Soru: sweep sarti kazanani mi eliyor? Ayni bolgelerde bolge limiti (satir outcome, olcum kolu) sonucu: sweep'siz elenen
    (`no_sweep`) vs sweep gelen bolgeler. Duz TP / SL; hafta kapanisi R isaretinden."""
    from app import sd_confirm as sc
    t = _journal_table()
    rows = (await db.execute(select(t.c.strategy, t.c.outcome, t.c.rr, t.c.entries, t.c.entry, t.c.sl, t.c.direction, t.c.levels_at).where(
        t.c.strategy.in_(("sd", "sd1h")), t.c.best_stage == "sd_ready", t.c.entry_touched_at.is_not(None)))).all()
    acc: dict[tuple, list] = {}
    for st_, o, rr, ents, e, sl, d, lv in rows:
        try:
            en = json.loads(ents or "{}")
        except Exception:
            continue
        sd_ = en.get(sc.SDC_KEY) or {}
        if "sw_lv" not in sd_ and sd_.get("o") != "no_sweep":
            continue                              # 07.11 oncesi akis
        grp = "sweep yok (elendi)" if sd_.get("o") == "no_sweep" else ("sweep geldi" if sd_.get("sw_lv") else None)
        if grp is None:
            continue
        r_ = float(rr or 0) if o == "win" else -1.0 if o == "loss" else (
            sc.week_close_r(e, sl, (en.get("_wc") or {}).get("px"), d) if o == "week_close" else None)
        if r_ is None:
            continue
        acc.setdefault((st_, grp), []).append((lv, r_))
    table = [["Strateji · grup", "W / L", "WR", "R/bölge (zone limit)", "1. yarı", "2. yarı"]]
    for st_ in ("sd", "sd1h"):
        for grp in ("sweep geldi", "sweep yok (elendi)"):
            xs = sorted(acc.get((st_, grp), []), key=lambda x: x[0] or datetime.min)
            if not xs:
                continue
            rs = [x[1] for x in xs]
            w, l, h = sum(1 for x in rs if x > 0), sum(1 for x in rs if x < 0), len(rs) // 2
            per = lambda v: f"{sum(v) / len(v):+.2f}" if v else "-"
            table.append([f"{ {'sd': 'S/D 4H', 'sd1h': 'S/D 1H'}[st_] } · {grp}", f"{w} / {l}", f"%{100 * w / (w + l):.0f}" if w + l else "-",
                          per(rs), per(rs[:h]), per(rs[h:])])
    n = len(acc.get(("sd", "sweep yok (elendi)"), [])) + len(acc.get(("sd1h", "sweep yok (elendi)"), []))
    return Progress(bars=[Bar("sweep'siz elenen, sonucu belli bölge (4H + 1H)", n, 30)], table=table,
                    note="sonuç bölge limiti kolundan (aynı bölge, işlem değil) · 07.11 sonrası akış")


async def _p_sd_nosweep_live(db: AsyncSession) -> Progress:
    """22.11 (kullanici): 4H / 1H LTF onay kolunda sweep sarti kalkti (sd_confirm.SWEEP_CHOCH = False). Replay 1H'te +56R / 35 islem
    dedi (33'u altcoin, 13.11 tek hareket yarisi). Canlida tutuyor mu: levels_at >= 23.11 satirlarin onay kolu islemleri (entries.sdc),
    strateji ve 1H'te altcoin / diger ayri. R = sd_confirm.final_r (hafta kapanisi dahil)."""
    from app import sd_confirm as sc
    t = _journal_table()
    rows = (await db.execute(select(t.c.strategy, t.c.symbol, t.c.entries, t.c.levels_at).where(
        t.c.strategy.in_(("sd", "sd1h")), t.c.best_stage == "sd_ready", t.c.levels_at >= datetime(2026, 11, 23)))).all()
    acc: dict[str, list] = {}
    for st_, sym, ents, lv in rows:
        try:
            sd_ = (json.loads(ents or "{}")).get(sc.SDC_KEY) or {}
        except Exception:
            continue
        if sd_.get("o") not in ("win", "loss", "week_close"):
            continue
        r_ = sc.final_r(sd_)
        if r_ is None:
            continue
        alt = str(sym).endswith(".P") and sym not in ("BTCUSDT.P", "ETHUSDT.P")
        acc.setdefault(st_, []).append((lv, r_))
        if st_ == "sd1h":
            acc.setdefault("sd1h_alt" if alt else "sd1h_maj", []).append((lv, r_))
    table = [["Strateji", "İşlem", "W / L", "R", "R/işlem", "1. yarı", "2. yarı"]]
    names = {"sd": "S/D 4H", "sd1h": "S/D 1H", "sd1h_alt": "  1H · altcoin", "sd1h_maj": "  1H · BTC/ETH + FX/CME"}
    for k in ("sd", "sd1h", "sd1h_alt", "sd1h_maj"):
        xs = sorted(acc.get(k, []), key=lambda x: x[0] or datetime.min)
        rs = [x[1] for x in xs]
        if not rs:
            continue
        w, l, h = sum(1 for x in rs if x > 0), sum(1 for x in rs if x < 0), len(rs) // 2
        table.append([names[k], str(len(rs)), f"{w} / {l}", f"{sum(rs):+.1f}", f"{sum(rs) / len(rs):+.2f}",
                      f"{sum(rs[:h]):+.1f}", f"{sum(rs[h:]):+.1f}"])
    return Progress(bars=[Bar("S/D 1H onay kolu işlemi (çözülmüş)", len(acc.get("sd1h", [])), 30),
                          Bar("S/D 4H onay kolu işlemi (çözülmüş)", len(acc.get("sd", [])), 15)], table=table,
                    note="levels_at ≥ 23.11 · sweep şartsız akış · replay beklentisi 1H ~+1,6 R/işlem (korele altcoin hareketi şişirir)")


async def _p_sd15m_filter_live(db: AsyncSession) -> Progress:
    """22.11 (kullanici): 15m'de duzeltilmis skor >= 4 + base <= 3 mum filtresi (sd_scanner.SCORE_GATE / BASE_GATE_MAX). Elenen
    bolgeler seviyeli izleniyor (sd_low_score / sd_long_base). levels_at >= 23.11; bolge limiti, R = TP rr / SL -1 / hafta kapanisi."""
    from app import sd_confirm as sc
    t = _journal_table()
    rows = (await db.execute(select(t.c.best_stage, t.c.outcome, t.c.rr, t.c.entries, t.c.entry, t.c.sl, t.c.direction, t.c.levels_at).where(
        t.c.strategy == "sd15m", t.c.best_stage.in_(("sd_ready", "sd_low_score", "sd_long_base")),
        t.c.levels_at >= datetime(2026, 11, 23), t.c.outcome.in_(("win", "loss", "week_close"))))).all()
    acc: dict[str, list] = {}
    for stg, o, rr, ents, e, sl, d, lv in rows:
        if o == "week_close":
            try:
                px = (json.loads(ents or "{}").get("_wc") or {}).get("px")
            except Exception:
                px = None
            r_ = sc.week_close_r(e, sl, px, d)
        else:
            r_ = float(rr or 0) if o == "win" else -1.0
        if r_ is not None:
            acc.setdefault(stg, []).append((lv, r_))
    acc["elenen (iki kapı)"] = acc.get("sd_low_score", []) + acc.get("sd_long_base", [])
    table = [["Grup", "İşlem", "W / L", "WR", "R", "R/işlem", "1. yarı", "2. yarı"]]
    names = {"sd_ready": "geçen (sd_ready)", "sd_low_score": "skor < 4", "sd_long_base": "base > 3 mum", "elenen (iki kapı)": "elenen toplam"}
    for k in ("sd_ready", "sd_low_score", "sd_long_base", "elenen (iki kapı)"):
        xs = sorted(acc.get(k, []), key=lambda x: x[0] or datetime.min)
        rs = [x[1] for x in xs]
        if not rs:
            continue
        w, l, h = sum(1 for x in rs if x > 0), sum(1 for x in rs if x < 0), len(rs) // 2
        table.append([names[k], str(len(rs)), f"{w} / {l}", f"%{100 * w / len(rs):.0f}", f"{sum(rs):+.1f}",
                      f"{sum(rs) / len(rs):+.2f}", f"{sum(rs[:h]):+.1f}", f"{sum(rs[h:]):+.1f}"])
    return Progress(bars=[Bar("S/D 15m geçen bölge (çözülmüş)", len(acc.get("sd_ready", [])), 100),
                          Bar("S/D 15m elenen bölge (çözülmüş)", len(acc["elenen (iki kapı)"]), 30)], table=table,
                    note="levels_at ≥ 23.11 · altcoinsiz · bölge limiti · analiz beklentisi: geçen WR %36–37, elenen ~%20")


async def _p_sd_partial_be(db: AsyncSession) -> Progress:
    """07.11 (kullanici, EURJPY 15m): S/D 15m'de TP yolunun %50'sinde yarisi kapansin + kalan BE mi? Ana islemin Journal golgesi
    (shadow k=1) motorun CRT kuralini zaten isletiyor (`_apply_partial_arm`: `pa` tetik, `cur` = kalan yarinin sonu tp / be / amb).
    Kismi R = 0.5 x 0.5 x RR + 0.5 x (kalan: TP -> RR, BE / ayni mum -> 0, hafta kapanisi -> fiyattan)."""
    from app import sd_confirm as sc
    t = _journal_table()
    rows = (await db.execute(select(t.c.shadow, t.c.entries, t.c.entry, t.c.sl, t.c.direction, t.c.levels_at).where(
        t.c.strategy == "sd15m", t.c.best_stage == "sd_ready", t.c.shadow.is_not(None)))).all()
    xs = []
    for sh, ents, e, sl, d, lv in rows:
        try:
            v = (json.loads(sh or "{}")).get("1") or {}
            en = json.loads(ents or "{}")
        except Exception:
            continue
        o = v.get("o")
        if o not in ("win", "loss", "week_close"):
            continue
        rr = float(v.get("rr") or 0)
        wc = sc.week_close_r(e, sl, v.get("px") or (en.get("_wc") or {}).get("px"), d) if o == "week_close" else None
        flat = rr if o == "win" else -1.0 if o == "loss" else (wc or 0.0)
        if v.get("pa") is None:
            part = flat
        else:
            rest = rr if v.get("cur") == "tp" else 0.0 if v.get("cur") in ("be", "amb") else (wc or 0.0)
            part = 0.25 * rr + 0.5 * rest
        xs.append((lv, flat, part, v.get("pa") is not None))
    xs.sort(key=lambda x: x[0] or datetime.min)
    h = len(xs) // 2

    def per(v):
        return f"{sum(v) / len(v):+.2f}" if v else "-"

    table = [["Kural", "Artıda biten", "R/işlem", "1. yarı", "2. yarı"]]
    for i, name in ((1, "Düz TP / SL (bugünkü)"), (2, "%50'de yarısı + kalan BE")):
        rs = [x[i] for x in xs]
        table.append([name, f"{sum(1 for r in rs if r > 0)} / {len(rs)}", per(rs), per(rs[:h]), per(rs[h:])])
    table.append(["%50 tetiği görülen", f"{sum(1 for x in xs if x[3])} / {len(xs)}", "", "", ""])
    return Progress(bars=[Bar("S/D 15m — sonuçlanmış işlem", len(xs), 150)], table=table,
                    note="aynı işlem, Journal gölgesi k=1 (ana işlemle aynı giriş / stop / TP) · kısmi R = yarısı %50'de + kalan TP / BE")


async def _p_sd_pd_compare(db: AsyncSession) -> Progress:
    """07.11 (kullanici: premium / discount onceki onemli swing low / high arasinda olmali): son 72 HTF mumu araligi (`pd_ok`) mu,
    base'ten onceki son genis swing tepe-dip araligi (`pd_ok_sw`) mi kazanani ayiriyor? Sonuc ana islemden: 15m satir outcome,
    4H / 1H LTF onay kolu (entries.sdc). Yalniz `pd_ok_sw` tasiyan (07.11 sonrasi seviyelenen) satirlar."""
    t = _journal_table()
    rows = (await db.execute(select(t.c.strategy, t.c.outcome, t.c.entries, t.c.features_at_levels, t.c.levels_at).where(
        t.c.strategy.in_(("sd", "sd1h", "sd15m")), t.c.best_stage == "sd_ready"))).all()
    acc: dict[tuple, list] = {}
    for st_, o, ents, fal, lv in rows:
        try:
            f = json.loads(fal or "{}")
            en = json.loads(ents or "{}")
        except Exception:
            continue
        if "pd_ok_sw" not in f:
            continue
        res = o if st_ == "sd15m" else (en.get("sdc") or {}).get("o")
        if res not in ("win", "loss"):
            continue
        for key, lab in (("pd_ok", "72 mum"), ("pd_ok_sw", "swing aralığı")):
            if f.get(key) is None:
                continue
            acc.setdefault((lab, "uygun" if f[key] else "uygun değil"), []).append((lv, res == "win"))
    table = [["Tanım · grup", "W / L", "WR", "1. yarı WR", "2. yarı WR"]]
    for lab in ("72 mum", "swing aralığı"):
        for g in ("uygun", "uygun değil"):
            xs = sorted(acc.get((lab, g), []), key=lambda x: x[0] or datetime.min)
            if not xs:
                continue
            h = len(xs) // 2
            wr = lambda v: f"%{100 * sum(1 for x in v if x[1]) / len(v):.0f}" if v else "-"
            w = sum(1 for x in xs if x[1])
            table.append([f"{lab} · {g}", f"{w} / {len(xs) - w}", wr(xs), wr(xs[:h]), wr(xs[h:])])
    n = min((len(acc.get(("swing aralığı", g), [])) for g in ("uygun", "uygun değil")), default=0)
    return Progress(bars=[Bar("swing aralığı — en küçük grup (çözülmüş)", n, 30)], table=table,
                    note="uygun = demand alt yarıda (discount), supply üst yarıda (premium) · 4H / 1H sonuç LTF onay kolundan")


async def _p_sd_near_obstacle(db: AsyncSession) -> Progress:
    """06.11 (kullanici: "RR 1'den dusukse onu bir setup saymasin?"): fiyatin otesindeki en yakin engel (karsi bolge / swing) RR < 1
    veriyorsa hedef planinda atlanir (04.11 kurali). Soru: bu bolgeler hic setup sayilmasin mi? `features_at_levels.obst_rr` (06.11 sonrasi
    seviyelenen satirlar). Sonuc ana islemden: 15m bolge limiti (satir outcome), 4H / 1H LTF onay kolu (entries.sdc; islem yoksa sayilmaz)."""
    from app import sd_confirm as sc
    t = _journal_table()
    rows = (await db.execute(select(t.c.strategy, t.c.outcome, t.c.rr, t.c.entries, t.c.features_at_levels, t.c.levels_at).where(
        t.c.strategy.in_(("sd", "sd1h", "sd15m")), t.c.best_stage == "sd_ready", t.c.entry.is_not(None)))).all()
    acc: dict[tuple, list] = {}
    for st_, o, rr, ents, fal, lv in rows:
        try:
            f = json.loads(fal or "{}")
        except Exception:
            continue
        if "obst_rr" not in f:
            continue
        if st_ in sc.STRATEGIES:
            try:
                sdc = (json.loads(ents or "{}")).get(sc.SDC_KEY) or {}
            except Exception:
                continue
            if sdc.get("o") not in ("win", "loss"):
                continue
            r_ = sc.final_r(sdc) or 0.0
            win = sdc["o"] == "win"
        else:
            if o not in ("win", "loss"):
                continue
            win = o == "win"
            r_ = float(rr or 0) if win else -1.0
        near = f.get("obst_rr") is not None and float(f["obst_rr"]) < 1.0
        acc.setdefault((st_, near), []).append((lv, win, r_))
    names = {"sd15m": "S/D 15m", "sd": "S/D 4H (onay kolu)", "sd1h": "S/D 1H (onay kolu)"}
    table = [["Strateji · en yakın engel", "TP / SL", "WR", "R/işlem", "1. yarı", "2. yarı"]]
    for st_ in ("sd15m", "sd", "sd1h"):
        for near, label in ((True, "RR < 1 (atlanan)"), (False, "RR ≥ 1 ya da yok")):
            xs = sorted(acc.get((st_, near), []), key=lambda x: x[0] or datetime.min)
            n, h = len(xs), len(xs) // 2
            w = sum(1 for x in xs if x[1])
            rs = [x[2] for x in xs]

            def per(v):
                return f"{sum(v) / len(v):+.2f}" if v else "-"

            table.append([f"{names[st_]} · {label}", f"{w} / {n - w}", f"%{100 * w / n:.0f}" if n else "-", per(rs),
                          per(rs[:h]), per(rs[h:])])
    bars = [Bar(f"{names[s_]} — RR < 1 engelli çözülmüş", len(acc.get((s_, True), [])), 30) for s_ in ("sd15m",)]
    return Progress(bars=bars, table=table, note="obst_rr = fiyatın ötesindeki en yakın engelin RR'si (seviye anı) · 06.11 öncesi satırlar yok")


_BOS_FRESH_SINCE = datetime(2026, 12, 3)
_BOS_FRESH_TARGET = 700


async def _p_bos_fresh(db: AsyncSession) -> Progress:
    """BOS girisi taze setuplarda (02.12): yalniz DB sayimi, REST yok. Kume = tmp_bos_fvg_replay.load'in DB suzgeci (mum suzgecleri
    okumada; satirlarin ~%27'sini eler, hedef buna gore buyuk)."""
    from app.setup_journal import levels_final

    t = SetupJournal.__table__
    rows = (await db.execute(
        select(t.c.strategy, t.c.market_type, t.c.levels_at, t.c.purge_time, t.c.pre_c2, t.c.parts_at_levels).where(
            t.c.strategy.in_(("4h", "1d")), t.c.levels_at >= _BOS_FRESH_SINCE, t.c.entry.is_not(None), t.c.sl.is_not(None),
            t.c.rr >= 2, t.c.best_stage.not_in(tuple(PRE_SETUP_STAGES)),
        )
    )).mappings().all()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    ok = [r for r in rows if levels_final(r) and (r["strategy"] == "1d" or r["market_type"] == "crypto")]
    n4 = sum(r["strategy"] == "4h" and r["levels_at"] <= now - timedelta(days=5) for r in ok)
    n1 = sum(r["strategy"] == "1d" and r["levels_at"] <= now - timedelta(days=10) for r in ok)
    return Progress(
        bars=[Bar("4H olgunlaşmış setup (elenenler dahil)", n4, _BOS_FRESH_TARGET)],
        note=f"1D olgunlaşmış {n1} (yalnız yön). Sayaç istek atmaz; mumlar eşik dolunca, sorup tek sefer indirilir",
    )


ITEMS: list[WatchItem] = [
    WatchItem(
        key="session_anchor", status="done", started="18.09",
        result="(03.10) KAPANDI, kullanıcı onayı: 18:00 NY anchor'ı KALIYOR — FX kontrol grubuna göre setup sıklığı aynı "
               "oranda (×0.69 / ×0.76), c2_breakout payı ~5 puan daha az; 4H R/setup FX'e göre −0.33 (42/72, ~1 SE, 1D ters yönde) "
               "— belirgin bozulma yok.",
        title="CME seans anchor'ı — endeks/metal/petrol 18:00 NY",
        trigger="yeni ızgarada 200 sonuçlanmış CME setup: bu 6 sembolde setup sayısı/outcome bozuldu mu, c2_breakout payı düştü mü",
        measure="python tmp/tmp_session_anchor_check.py · /setup-journal (CME sembolleri)",
        md="CME seans anchor'ı — endeks/metal/petrol 18:00 NY'ye geçti (18.09.2026, restart bekliyor)",
        progress_fn=_p_session_anchor,
    ),
    WatchItem(
        key="retrace", status="done", started="18.09", onem=1,
        title="Limit giriş seviyesi — CISD/MSS mi IFVG/BPR mi, stop %100/%80/%60",
        trigger="30 first_bar'lı dolmuş kazanan: bir varyant/stop bugünkü girişi +0.15 R/setup geçerse mum re-track'i",
        result="(01.10) STRATEJİ BAZINDA ÜÇ MADDEYE BÖLÜNDÜ (kullanıcı: 30 az): 4H 150 / 1D 40 / 1W 10 dolmuş kazanan; "
               "bölünürken 4H 62, 1D 4, 1W 0. Karar okuması yapılmadı.",
        measure="python tmp/tmp_limit_variant_depth.py --strategy 4h|1d|1w",
        md="Geri çekilme derinliği — limit emri hangi seviyeden dolar? (başladı 18.09.2026, ⏰ ilk okuma 28.09.2026)",
        progress_fn=_p_retrace,
    ),
    WatchItem(
        key="retrace_4h", status="done", started="01.10", onem=1,
        title="Limit giriş seviyesi — 4H",
        trigger="150 first_bar'lı dolmuş kazanan: bir limit varyantı (CISD/MSS/IFVG/BPR) ya da stop (%80/%60) aynı setuplarda bugünkü girişi +0.15 R/setup geçerse mum re-track'i; geçmezse giriş ve stop kalır",
        measure="python tmp/tmp_limit_variant_depth.py --strategy 4h · python scripts/retrace_stat.py",
        md="Limit giriş seviyesi — 4H",
        result="(21.10) GİRİŞ VE STOP KALIYOR (kullanıcı onayı): first_bar'lı eşli setuplarda hiçbir varyant/stop bugünkü girişi "
               "+0.15 geçmedi (IFVG'li 172: +0.001 · bölgesiz 323: MSS %80 +0.04 · BPR'li 222: +0.01). Kapıları geçmişte stop %80 "
               "~+0.10 (eşik altı; 'Market vs limit — 4H'de sürüyor). Yan bulgu: kapı geçmiş BPR girişi 18 dolumda 1 TP → "
               "'Skor tablosu yeni adaylar'a aday bpr_entry.",
        progress_fn=_p_retrace_for("4h", 150),
    ),
    WatchItem(
        key="retrace_1d", status="done", started="01.10", onem=1,
        result="(22.11) KAPANDI — GİRİŞ VE STOP KALIR (kullanıcı: 'pek değişiklik olmuyorsa bu haliyle kalsın', replay yapılmadı). "
               "levels_final süzgeçli rapor, kapı geçmiş 187: bugünkü giriş + stop %60 +0.05 R/setup (yarılar +0.18 / −0.08), en yakın "
               "giriş −0.05 → geçmedi. Tek geçen: BPR'li 47 setupta BPR uzak kenar + stop %60 +0.19 (yarılar +0.20 / +0.18, ~8 kazanan, "
               "~15 kombinasyon denendi) — sınanmadı, kayıt IZLEME.",
        title="Limit giriş seviyesi — 1D",
        trigger="11.11 (kullanıcı): BÖLGE GİRİŞLİ (IFVG/BPR), seviyesi kesin 40 first_bar'lı dolmuş kazanan (o gün 25): stop %60 ya da bir "
                "limit varyantı aynı setuplarda bugünkü girişi +0.15 R/setup geçer VE iki zaman yarısında aynı yöndeyse tek "
                "replay (kısmi kâr/BE + dar stop kapısı); geçmezse giriş ve stop kalır. Rapor levels_final ile okunur",
        measure="python tmp/tmp_limit_variant_depth.py --strategy 1d (⚠️ 1D'de levels_final süzgeci yok — scratchpad kopyası ekliyordu)",
        md="Limit giriş seviyesi — 1D",
        progress_fn=_p_retrace_for("1d", 40, zone_only=True),
    ),
    WatchItem(
        key="retrace_1w", status="done", started="01.10", onem=1,
        result="(22.11) KAPANDI — 1W-4H STRATEJİSİ KAPATILDI (kullanıcı kararı: 28.09'dan beri 8 haftada 1 sinyal, AUDUSD +0.57R). Ölçüm durdu (yeni 1W setup tespit edilmiyor, config.W1_ENABLED = False); karar verilmeden kapandı.",
        title="Limit giriş seviyesi — 1W",
        trigger="10 first_bar'lı dolmuş kazanan: bir limit varyantı (CISD/MSS/IFVG/BPR) ya da stop (%80/%60) aynı setuplarda bugünkü girişi +0.15 R/setup geçerse mum re-track'i; geçmezse giriş ve stop kalır. 01.10'dan beri 1W girişi yalnız CISD + %80 stop (kullanıcı kararı): bugünkü giriş = o kural. 10'da fark iki zaman yarısında da aynı yöndeyse karar, değilse eşik 20'ye uzar",
        measure="python tmp/tmp_limit_variant_depth.py --strategy 1w",
        md="Limit giriş seviyesi — 1W",
        progress_fn=_p_retrace_for("1w", 10),
    ),
    WatchItem(
        key="rr_cap", status="open", started="01.10", onem=1,
        title="Yüksek RR'li setupta 3–4R civarındaki girişe geçmek (RR tavanı)",
        trigger="20 first_bar'lı çözülmüş, girişi değişen setup (bugünkü RR > 4 ve 3–4R bandında CISD/MSS/IFVG/BPR adayı "
                "var; havuz): bant girişi aynı setuplarda bugünkü girişi +0.15 R/setup ve iki zaman yarısında geçerse mum "
                "re-track'i (kısmi kâr + BE), sonra kullanıcıya; geçmezse giriş kalır. Tek strateji 10 setupla ayrıca okunabilir",
        measure="python scripts/rr_cap_stat.py [--strategy 4h|1d|1w]",
        md="Yüksek RR'li setupta 3–4R civarındaki girişe geçmek (RR tavanı)",
        progress_fn=_p_rr_cap,
    ),
    WatchItem(
        key="score_order_4h", status="done", started="03.10", onem=1,
        result="(29.10) DEVREDİLDİ: eşik 7 eski tabloya aitti; yeni tabloda eşik 6 ve sıralama sorusu \"4H yeni skor "
               "tablosu canlıda — tuttu mu?\" maddesinde (Score Table'daki toplam skor kutusu da yeni tabloyu okur)",
        title="Toplam skor kazananı sıralıyor mu? (eşik 7 anlamlı mı) — 4H",
        trigger="taze (levels_at ≥ 04.10) temiz 4H setupta (C2 kapalı, RR ≥ 2, kapıda elenenler dahil) skor < 7 ve ≥ 7 "
                "her biri 60 çözülmüş: S1 skor ≥ 7 − < 7 ≥ +0.15 R/setup + iki yarı → skor çalışıyor, kalem maddelerine "
                "dön · S2 fark ≤ 0 iki yarıda → skor kapısı kazananı seçmiyor: tek replay, sonra kullanıcıya (skoru "
                "yeniden kur / eşiği kaldır) · S3 arada → değişiklik yok",
        measure="/izleme sayacı (not satırı R/setup) · python scripts/score_parts_stat.py --strategy 4h --since 2026-10-04",
        md="Toplam skor kazananı sıralıyor mu? (03.10.2026)",
        progress_fn=_p_score_order,
    ),
    WatchItem(
        key="min_rr_25", status="open", started="03.10", onem=1,
        title="Min RR 2.0 → 2.5 mi? (alt bant 2–2.5 zararda mı)",
        trigger="taze (levels_at ≥ 04.10) temiz, kapıyı geçmiş 4H setupta RR 2–2.5 ve ≥ 2.5 her biri 50 çözülmüş: "
                "alt bant ≥ 0.3 R/setup kötü + iki yarı aynı yön → kısmi kâr + BE ile tek replay, sonra kullanıcıya · "
                "aksi halde min RR 2.0 kalır",
        measure="/izleme sayacı (not satırı R/setup)",
        md="Min RR 2.0 → 2.5 mi? (03.10.2026)",
        progress_fn=_p_min_rr,
    ),
    WatchItem(
        key="segment_4h", status="done", started="03.10", onem=1,
        result="(29.11) KAPANDI — 4H KRİPTO DIŞI KAPATILDI (kullanıcı kararı): 23 gerçek işlem −7.3R, dolan FX sinyali 3 TP / 14 SL; "
               "Journal'ın iyi 'TP önce' oranı dolmadan TP'ye gidenlerden. 4H yalnız kripto sinyal açar, kripto dışı Journal'da "
               "`market_off` olarak ölçülür (scanner.D4_NON_CRYPTO_ENABLED).",
        title="Hangi segment kazanıyor: 4H kripto mu, 4H FX mi?",
        trigger="taze (levels_at ≥ 04.10) temiz, kapıyı geçmiş 4H setupta kripto 60 / FX-metal-endeks 30 çözülmüş: "
                "bir segment düz TP/SL'de ≤ −0.2 R/setup ve canlı kapalı işlemde de eksideyse o segmenti kısma / "
                "kapatma kullanıcıya sorulur; ikisi de artıdaysa değişiklik yok",
        measure="/izleme sayacı · Dashboard strateji kartları (4H Crypto / 4H FX)",
        md="Hangi segment kazanıyor: 4H kripto mu, 4H FX mi? (03.10.2026)",
        progress_fn=_p_segment,
    ),
    WatchItem(
        key="entry_models", status="done", started="18.09",
        title="Entry modeli karşılaştırması",
        trigger="Varyant başına 60 karar verilebilir setup (ilk okuma 28.09.2026)",
        measure="python scripts/entry_model_stat.py",
        md="Entry modeli karşılaştırması (18.09.2026 — kapandı 21.09)",
        result="Bugünkü entry modeli KALIYOR (21.09): 230 karar verilebilir setupta hiçbir varyant "
               "chosen'ı 0.15R geçmedi (chosen -0.281, en iyisi ifvg_far -0.253 R/setup); H2 de "
               "geçmedi (alt kenar dolum -4.5 puan, R/setup yalnız +0.025). DFVG modeli reddedildi. "
               "Açık not: skor>=7 & RR>=2 diliminde ifvg_far +0.463 vs chosen -0.259 ama n=15.",
        progress_fn=_p_entry_models,
    ),
    WatchItem(
        key="bpr", status="done", started="21.09", onem=1,
        title="BPR entry modeli",
        trigger="40 BPR'li çözülmüş setup: bpr_near, ifvg_near'ı 0,15 R/setup geçiyor mu",
        measure="python scripts/entry_model_stat.py",
        md="BPR entry modeli (21.09.2026 — kapandı 24.09)",
        result="BPR KALIYOR, skor ve skor-7 kapısı DEĞİŞMİYOR (24.09): aynı 54 setupta bpr_near "
               "+0.015 vs ifvg_near -0.031 R/setup, fark +0.046 -- bandın içinde. C2 kapalı dilimde "
               "de aynı yön (+0.094, n=32).",
        progress_fn=_p_bpr,
    ),
    WatchItem(
        key="bpr_leg", status="done", started="22.09", onem=1,
        title="BPR bacağı — kesişim yerine bacağın kendisinden mi girmeli?",
        trigger="40 bacak ölçümlü setup: bfvg_near, bpr_near'ı 0,15 R/setup geçiyor mu",
        result="KESİŞİM KALIYOR (28.09): aynı 143 setupta bacak −0.054 vs kesişim −0.051 R/setup (fark −0.004, "
               "bant ±0.15); bacak 2 kazanç fazla dolduruyor ama düşük RR bunu siliyor. bfvg ölçüm olarak duruyor.",
        measure="python scripts/entry_model_stat.py (bölüm 2)",
        md="BPR bacağı — kesişim yerine bacağın kendisinden mi girmeli? (22.09.2026 — kapandı 28.09)",
        progress_fn=_p_bpr_leg,
    ),
    WatchItem(
        key="cfvg", status="done", started="22.09", onem=1,
        title="CISD kırılım FVG'si — onaydan sonra bırakılan boşluktan giriş",
        trigger="60 eşlenmiş setup: cfvg_* varyantlarından biri chosen'ı 0,15 R/setup geçiyor mu",
        measure="python scripts/entry_model_stat.py (bölüm 3)",
        md="CISD kırılım FVG'si — onaydan sonra bırakılan boşluktan giriş (22.09.2026 — kapandı 24.09)",
        result="CISD entry'si KALIYOR (24.09): eşlenmiş 98-106 setupta üç cfvg varyantı da chosen'ın "
               "0.06-0.08 R/setup altında -- bandın içinde, geçen yok. C2 kapalı dilimde de aynı "
               "(far -0.084 vs +0.010, n=61). Kırılım setupların %39'unda FVG bırakmıyor. cfvg "
               "ölçüm olarak duruyor.",
        progress_fn=_p_cfvg,
    ),
    WatchItem(
        key="week_gap", status="open", started="21.09", onem=1,
        title="Hafta boşluğu kapısı — hafta sonunu aşan setup dirilmesin",
        trigger="10 week_gap elemesi: elenenlerin WR'si taban WR'yi 5 puan geçerse kural gevşer",
        measure="python scripts/deleted_gate_stat.py · /setup-journal (kapı week_gap)",
        md="Hafta boşluğu kapısı — hafta sonunu aşan setup dirilmesin (canlıya alındı 21.09.2026)",
        progress_fn=_p_week_gap,
    ),
    WatchItem(
        key="market_vs_limit_fee", status="done", started="27.09", onem=1,
        title="Market vs limit giriş — komisyonsuz / komisyonlu",
        trigger="400 first_bar'lı setup: market kolu NET limiti +0.15 R/setup ve iki zaman yarısında geçerse mum re-track'i",
        result="(01.10) STRATEJİ BAZINDA ÜÇ MADDEYE BÖLÜNDÜ (kullanıcı): 4H / 1D / 1W ayrı tetikle. Bölünmeden önceki "
               "ara okumada (354) her market kolu limitin altındaydı; 114 'TP'si doğmadan geçilmiş' satır dışlandı.",
        measure="python scripts/market_vs_limit_stat.py --strategy 4h|1d|1w",
        md="Market vs limit giriş — komisyonsuz / komisyonlu (27.09.2026, ⏰ 03.10)",
        progress_fn=_p_market_fee,
    ),
    WatchItem(
        key="market_vs_limit_4h", status="open", started="01.10", onem=1,
        title="Market vs limit giriş — 4H",
        trigger="03.10'dan beri kapıları geçmiş + first_bar dilimi: market %90 / %80 RR ≥ 2 kolu 50 çözülmüş işlem → "
                "komisyonlu VE komisyonsuz hüküm ayrı (+0.15 R/setup, iki yarı); ikisi de kullanıcıya söylenir, karar onun",
        measure="python scripts/market_vs_limit_stat.py --strategy 4h",
        md="Market vs limit giriş — 4H",
        progress_fn=_p_market_gated_for("4h", "kapıları geçmiş + first_bar · 03.10: %90 +0.125 R/setup (14 işlem), "
                                              "%80 +0.02 (23)"),
    ),
    WatchItem(
        key="market_vs_limit_1d", status="open", started="01.10", onem=1,
        title="Market vs limit giriş — 1D",
        trigger="03.10'dan beri 4H gibi: kapıları geçmiş + first_bar dilimi, market %90 / %80 RR ≥ 2 kolu 50 çözülmüş "
                "işlem → komisyonlu VE komisyonsuz hüküm ayrı (+0.15 R/setup, iki yarı); ikisi de kullanıcıya söylenir, "
                "karar onun",
        measure="python scripts/market_vs_limit_stat.py --strategy 1d (en alttaki KARAR bloğu)",
        md="Market vs limit giriş — 1D",
        progress_fn=_p_market_gated_for("1d", "kapıları geçmiş + first_bar · 03.10 (10 setup): %90 −0.47 / %80 −0.56 "
                                              "R/setup, komisyonsuz da eksi"),
    ),
    WatchItem(
        key="market_vs_limit_1w", status="done", started="01.10", onem=1,  # 03.10: 0 -> 1, kapiyi gecen 1W setup yok, aylar
        result="(22.11) KAPANDI — 1W-4H STRATEJİSİ KAPATILDI (kullanıcı kararı: 28.09'dan beri 8 haftada 1 sinyal, AUDUSD +0.57R). Ölçüm durdu (yeni 1W setup tespit edilmiyor, config.W1_ENABLED = False); karar verilmeden kapandı.",
        title="Market vs limit giriş — 1W",
        trigger="03.10'dan beri 4H/1D gibi: kapıları geçmiş + first_bar dilimi, market %90 / %80 RR ≥ 2 kolu 50 çözülmüş "
                "işlem → komisyonlu VE komisyonsuz hüküm ayrı (+0.15 R/setup, iki yarı), karar kullanıcının. 01.10'dan beri "
                "1W limiti = yalnız CISD + %80 stop (kullanıcı kararı); market kolları o SL'den ölçülür",
        measure="python scripts/market_vs_limit_stat.py --strategy 1w (en alttaki KARAR bloğu)",
        md="Market vs limit giriş — 1W",
        progress_fn=_p_market_gated_for("1w", "kapıları geçmiş + first_bar · 03.10: kapıyı geçen 1W setup yok (tüm "
                                              "kümede 25 setup, limit 2 TP / 16 SL)"),
    ),
    WatchItem(
        key="reclaim_penalty_by_tf", status="done", started="01.10", onem=0,
        result="(22.11) KAPANDI — CEZA KALIR (kullanıcı onayı): 4H 03.10'da karara bağlanmıştı; 1D ham skor ≥ 6 (yeni eşik), TP önce mi: "
               "ceza alan 32 TP / 52 SL %38 vs cezasız 87 / 40 %69 (p < 0.001; eski ve yeni tabloda ayrı ayrı aynı), dolum bazlı R farkı "
               "−0.20. 1W stratejisi kapalı. Rapor artık TP önce satırını da basar.",
        title="Zayıf C2 geri dönüşü cezası (−4) alan setup gerçekten stop oluyor mu?",
        trigger="strateji başına 20 çözülmüş ceza alan setup (ham skor ≥ eşik): ceza alanın R/setup'ı cezasızdan "
                "0.15'ten az kötüyse o stratejide ceza gevşetme adayı (−2, replay öncesi kullanıcıya); değilse kalır",
        measure="python scripts/reclaim_penalty_stat.py",
        md="Zayıf C2 geri dönüşü cezası (−4) alan setup gerçekten stop oluyor mu?",
        progress_fn=_p_reclaim_penalty,
    ),
    WatchItem(
        key="zone_presence", status="done", started="27.09", onem=1,
        title="Bölgesiz setup daha çok mu stop oluyor?",
        trigger="her grupta 30 çözülmüş (C2 kapalı, skor ≥ 7, RR ≥ 2): bölgesizin SL oranı "
                "≥ 10 puan ve R/setup ≥ 0.25 kötüyse bölge şartı önerilir (21.10: ceza/puan sorusu 'Skor tablosu yeni "
                "adaylar'da, aday no_zone)",
        measure="python scripts/zone_presence_stat.py · setup_journal.entries",
        md="Bölgesiz setup daha çok mu stop oluyor? (ölçüm 27.09.2026 — kapandı 21.10)",
        result="(21.10) FİLTRE YOK, konu 'Skor tablosu yeni adaylar'a devredildi (kullanıcı): karar dilimi bölgeli 47 · +0.06 vs "
               "bölgesiz 38 · −0.18 R/setup, SL oranı farkı 1.8 puan (H1 10 ister) — fark tamamen 1D'nin 10 setupundan, 4H'te "
               "−0.08 / −0.08. Puan + filtre sorusu aday no_zone'da (≥ 0.3 R kötüyse bölge şartı seçeneği de).",
        progress_fn=_p_zone_presence,
    ),
    WatchItem(
        key="c2_open_fill_4h", status="done", started="27.09", onem=1,
        title="4H'te C2 açıkken dolum olsun mu?",
        result="(29.11) KAPANDI, kullanıcı onayı (H2): 4H C2 kapanışını beklemeye devam — 32 çiftte C2 açıkken dolum "
               "TP 4 / SL 19, −0.30 R/setup; bugünkü kural −0.06 (fark −0.24, eşik +0.15). Motor değişmedi.",
        trigger="30 çift: C2 açıkken CISD onaylı dolum (A) bugünkü kuralı (B) +0.15 R/setup "
                "geçerse 4H require_c2_closed=False önerilir",
        measure="python scripts/c2_open_fill_stat.py · setup_journal.pre_c2",
        md="4H'te C2 açıkken dolum olsun mu? (27.09.2026, restart bekliyor)",
        progress_fn=_p_c2_open_fill,
    ),
    WatchItem(
        key="c2_refreeze", status="done", started="27.09", onem=2,
        result="(03.10) KAPANDI, kullanıcı onayı: çalışıyor — kapıları geçmiş 4H satırlarında kullanılabilir (C2 kapalı seviye) "
               "%11 → %96 (24/211 → 77/80), birikim 2.5 → 13.3/gün; C2-açık kalan 3 satır beklenen istisna (setup C2 kapanmadan "
               "düştü / C2 hâlâ açık).",
        title="Journal: 4H setup'ta SL/TP seviyeleri C2 kapanışında tekrar güncellenir",
        trigger="kapıları geçmiş, yeniden dondurulmuş 30 çözülmüş 4H satırı: kullanılabilir küme büyüdü mü, yeni 4H "
                "satırlarında C2 açık seviyeyle kalan 'geçmiş' satır var mı (28.09 ara okuma: mekanizma çalışıyor)",
        measure="python tmp/tmp_gate_passed_depth.py · setup_journal.pre_c2",
        md="Journal: 4H setup'ta SL/TP seviyeleri C2 kapanışında tekrar güncellenir (27.09.2026)",
        progress_fn=_p_c2_refreeze,
    ),
    WatchItem(
        key="purge_threshold", status="done", started="28.09", onem=1,
        title="Purge eşiği kaldırıldı (%0.05 → 0)",
        trigger="restart sonrası 30 sonuçlanmış eşik altı (sweep_pct < 0.05) setup: "
                "eşik altı ≥ 0.3 R/setup kötüyse eşik geri gelir (C1 aralığına oranlı)",
        measure="setup_journal.features.sweep_pct · outcome (düz TP/SL)",
        md="Purge eşiği kaldırıldı (28.09.2026 — kapandı 01.10)",
        result="(01.10) EŞİK KALDIRILMIŞ KALIYOR (H2): eşik altı süpürmeler kötü değil — tüm adaylarda 136 vs 795 setup, "
               "fark −0.05 R/setup (%90 aralık −0.22…+0.14, 0.3'lük kötülük dışlandı); CRT + RR ≥ 2'de −0.07 (n 36/106), "
               "FX'te eşik altı tersine daha iyi. Kapı koşullu küme 3/15 — karar kuralının izin verdiği geniş kümeden. "
               "Yeniden okuma 21.10 (taze 02.10+): karar tutuyor — CRT + RR ≥ 2'de fark −0.10 (61/265), iki yarıda aynı yön.",
        progress_fn=_p_purge_threshold,
    ),
    WatchItem(
        key="bias_outcome_4h", status="done", started="03.10", onem=0,
        result="(11.11) B3, kapandı (kullanıcı): taze 4H'te (hizalı 252 / ters 340 çözülmüş) hizalı setup TP önce %67 vs ters "
               "%55 (p < 0.001, iki yarıda, kripto ve FX) — htf +2 doğru; ters ≈ NEUTRAL (+3 puan, p 0.11) → filtre "
               "etkisiz ama zararsız, kalır; ict-only (C1) yok. Değişiklik yok.",
        title="1D bias kazananı seçiyor mu? — 4H",
        trigger="taze (levels_at ≥ 04.10) temiz 4H setupta bias hizalı ve ters her biri 200 çözülmüş (28.10: 100'de B3, uzatıldı): B1 ters − hizalı "
                "≥ +0.15 R/setup + WR ≥ 0 + iki yarı → filtre/+2 için tek replay · B2 ters − NEUTRAL ≤ −0.15 + iki yarı → "
                "filtre kalır · B3 → değişiklik yok, kullanıcıya sor; ayrıca yalnız-ict karşı-olgusu (C1)",
        measure="python scripts/bias_outcome_stat.py (en alttaki KARAR bloğu) · python scripts/bias_stat.py",
        md="1D bias 4H'te kazananı seçiyor mu? (03.10.2026)",
        progress_fn=_p_bias_outcome_for("4h", datetime(2026, 10, 4), 200,
                                        "28.10 ara okuma (141/231): hizalı +0.34 · NEUTRAL −0.17 · ters −0.18 R/setup — "
                                        "B3, 03.10 hipotezi tersine döndü; 200'e uzatıldı (kullanıcı)"),
    ),
    WatchItem(
        key="bias_outcome_1d", status="done", started="03.10", onem=0, pinned=True, pin_order=0,
        title="1D bias kazananı seçiyor mu? — 1D",
        result="(29.11) KAPANDI, kullanıcı onayı: değişiklik yok, 1D'de bias doğru çalışıyor — 833 çözülmüş, TP önce hizalı %55 / "
               "NEUTRAL %42 / ters %33 (hizalı − ters +21 puan, p < 0.001, yarılar +27 / +16, kripto ve FX aynı yön); ters NEUTRAL'dan "
               "da 9 puan kötü → htf +2 ve hard filtre kalır. Dolum bazlı rapor B3 (yarılar zıt), karar TP önce ölçüsüyle.",
        trigger="temiz 1D setupta (bütün veri) bias hizalı ve ters her biri 50 çözülmüş: 4H ile aynı kural — B1 ters − "
                "hizalı ≥ +0.15 R/setup + WR ≥ 0 + iki yarı → tek replay · B2 ters − NEUTRAL ≤ −0.15 + iki yarı → filtre "
                "kalır · B3 → kullanıcıya sor · C1 yalnız-ict karşı-olgusu",
        measure="python scripts/bias_outcome_stat.py --strategy 1d (en alttaki KARAR bloğu)",
        md="1D bias 1D'de kazananı seçiyor mu? (03.10.2026)",
        progress_fn=_p_bias_outcome_for("1d", None, 50,
                                        "03.10'dan beri yalnız seviyesi kesin 1D satırı (eski 130'un çoğu C2 açık "
                                        "donmuş, koşan SL) — örneklem baştan birikiyor"),
    ),
    WatchItem(
        key="bias_neutral", status="done", started="28.10", onem=0, pinned=True, pin_order=0,  # bias en onemli konu
        title="1D bias NEUTRAL'ı azaltmak — çatışmada taze yapısal yön",
        result="(29.11) KAPANDI (K2), kullanıcı onayı: bias kuralı aynı — çatışmada NEUTRAL doğru. Karşı-olgu bugünkü skor "
               "tablosuyla (28.10–29.11 sabit eşik 7 + eski tavan kullanıyordu, düzeltildi): 4H eklenen 66 %56 TP önce / düşen "
               "29 %72, −0.42 R/setup, iki yarıda eksi; 1D eklenen 4 / düşen 20 (15 TP / 5 SL), −1.21; yalnız 4H kripto fark yok.",
        trigger="levels_at ≥ 29.10 4H'te varyantın eklediği 40 ve düşürdüğü 15 çözülmüş (TP önce mi): K1 eklenen dolum "
                "R/işlem > 0 + (eklenen − düşen) ≥ +0.15 R/setup + iki yarı + 1D'de ≤ −0.15 değil → tek replay (4H + 1D), "
                "karar kullanıcıya · K2 fark ≤ −0.15 ya da eklenen dolum ≤ 0 → kural aynı · K3 → kullanıcıya sor",
        measure="python scripts/bias_neutral_stat.py (en alttaki KARAR bloğu)",
        md="1D bias NEUTRAL'ı azaltmak — çatışmada taze yapısal yön (28.10.2026)",
        progress_fn=_p_bias_neutral,
    ),
    WatchItem(
        key="key_level_filter", status="done", started="29.09", onem=0, pinned=True,
        result="(22.11) KAPANDI — FİLTRE YOK (kullanıcı onayı): kapı geçmiş RR ≥ 2; 4H key level'siz parada kötü değil (yeni kalem "
               "+0.50 vs −0.26 R/dolan, TP önce %62 / %60; eski tanım kripto TP önce %49 / %67 ama R +0.01 / +0.25, FX ters). 1D yeni "
               "kalemde key level'li iyi (%77 / %53, n 13). Soru zaten skorda: key level teması 4H 29.10 / 1D 11.11'den beri +1 kalem "
               "(EQ/SSL dahil), 4H kriptoda no_confirm kapısı.",
        title="Key level teması yoksa işlem açılmasın mı? (+ EQ/SSL puan almalı mı)",
        trigger="29.09 sonrası her grupta 30 sonuçlanmış setup (kapı geçmiş, RR ≥ 2; 01.10'da 20 → 30) + fark tek yönlü "
                "bootstrap p < 0.10: key level'siz grup ≥ 0.3 R/setup kötüyse hard filtre, "
                "0.15–0.3 → puan sorusu 'Skor tablosu yeni adaylar'da (21.10), < 0.15 ise değişiklik yok (önce tek replay); EQ/SSL puanı da yeni adaylarda; EQ/SSL'li grup PDL/PWL'li kadar "
                "iyiyse +1 puan adayı",
        measure="setup_journal.features.key_level_n (EQ/SSL dahil etiket sayısı) · outcome (düz TP/SL)",
        md="Key level teması yoksa işlem açılmasın mı? (başladı 29.09.2026, ⏰ tetik: kapı geçmiş setupta grup başına 30)",
        progress_fn=_p_key_level_filter,
    ),
    WatchItem(
        key="liq_beyond", status="done", started="29.09", onem=0,
        title="Purge ötesinde alınmamış likidite varsa setup daha çok stop mu oluyor?",
        trigger="29.09 sonrası her grupta 20 sonuçlanmış setup: 0.5 ATR içinde alınmamış likidite olan grup "
                "≥ 0.3 R/setup kötüyse kapı/ceza adayı (önce tek replay)",
        measure="setup_journal.features.liq_beyond_atr / liq_beyond_frac · outcome (düz TP/SL)",
        md="Purge ötesinde alınmamış likidite (29.09.2026 — kapandı 01.10)",
        result="(01.10) KAPI YOK — hipotezin tersi: 0.5 ATR içinde alınmamış likidite olan setup daha İYİ gidiyor "
               "(CRT + RR ≥ 2: yakın 24 setup WR %45.8 / +0.95 R, uzak/yok 55 setup %12.7 / −0.53 R); her gün × yön "
               "hücresinde aynı yönde. Veri 2 günlük — puan adayı olarak ayrı soru, karar değil. Yeniden okuma 21.10 (taze "
               "02.10+): kapı kararı tutuyor (yakın +0.14 vs uzak −0.20, 91/235); 'yakın daha iyi' etkisi küçüldü, son haftada ters.",
        progress_fn=_p_liq_beyond,
    ),
    WatchItem(
        key="liq_near_bonus", status="done", started="01.10", onem=1,
        title="Purge yakınında alınmamış likidite: +1 puan hak ediyor mu?",
        trigger="02.10 sonrası her grupta 50 sonuçlanmış setup (CRT + RR ≥ 2): yakın grup ≥ 0.3 R/setup iyi, iki yarıda "
                "aynı yön ve tek yönlü bootstrap p < 0.10 ise +1 puan adayı (önce tek replay)",
        measure="setup_journal.features.liq_beyond_atr ≤ 0.5 · outcome (düz TP/SL) · okuma tmp/tmp_kl_liq_read.py",
        md="Purge yakınında alınmamış likidite: +1 puan hak ediyor mu? (başladı 01.10.2026, ⏰ tetik: grup başına 50 taze setup)",
        result="(21.10) DEVREDİLDİ (kullanıcı onayı): puan sorusu \"Skor tablosu yeni adaylar — 4H / 1D / 1W\" maddelerinde "
               "(aday liq_near, aynı 0.5 ATR eşiği, karar bandı yöntemiyle). Devirde taze 02.10+ veri: yakın +0.14 vs uzak "
               "−0.20 (91/235), p 0.11, ikinci yarıda ters — eski kuralla +1 adayı değildi.",
        progress_fn=_p_liq_near_bonus,
    ),
    WatchItem(
        key="c1_shape", status="done", started="29.09", onem=0,
        title="C1'in şekli: TP'si C1'in uzun fitilinin ucunda olan setup daha kötü mü?",
        trigger="fitilli grupta (TP fitili ≥ 0.40) 100 sonuçlanmış RR ≥ 2 setup + fark tek yönlü bootstrap p < 0.10: "
                "fitilli grup ≥ 0.3 R/setup kötüyse hard filtre, 0.15–0.3 → puan sorusu 'Skor tablosu yeni adaylar'da (21.10), < 0.15 ise değişiklik yok "
                "(önce tek replay). 21.10: H1 (aynı renk) kapandı — fark yok, filtre geri gelmiyor",
        measure="python scripts/c1_shape_stat.py · setup_journal.features.c1_same_color / c1_body_frac / c1_tp_wick_frac"
                " · 30.09: 4H'te C1 gövdesi < %30 filtrelendi (c1_weak, kullanıcı kararı) — 01.12'de kaldırıldı",
        md="C1'in şekli — fitil tepesine TP (başladı 29.09.2026; aynı renk kapandı 21.10, ⏰ tetik: fitilli grupta 100)",
        result="(28.10) H2 TP fitili de kapandı: filtre yok — fitilli 119 / kısa 557 (RR ≥ 2) kötülük +0.11 R/setup (p 0.28, "
               "yarılar +0.09 / +0.14); TP önce mi ölçüsünde fitilli daha iyi (%52 / %48). İşaret yalnız 1D'de (n 36) → puan "
               "sorusu 'Skor tablosu yeni adaylar — 1D' (c1_tp_wick). H1 (aynı renk) 21.10'da kapanmıştı.",
        progress_fn=_p_c1_shape,
    ),
    WatchItem(
        key="c1_weak_off", status="open", started="01.12", onem=1,
        title="4H C1 gövde filtresi kapandı — zayıf C1'li sinyaller tuttu mu?",
        trigger="zayıf C1'li (gövde < %30) 30 dolup kapanan 4H işlem: dolum bazlı R/işlem diğer 4H işlemlerden ≥ 0.3 kötüyse "
                "VE iki yarıda aynı yön → filtreyi geri açmayı kullanıcıya öner; aksi halde kapalı kalır, madde kapanır",
        measure="/izleme sayacı (Signal × Journal features c1_body_frac, created_at ≥ 01.12) · /signals?tf=4h",
        md="4H C1 gövde filtresi ve 1D LTF likidite kapısı kapandı — sinyal azlığı (01.12.2026)",
        progress_fn=_p_c1_weak_off,
    ),
    WatchItem(
        key="ltf_liq_1d_off", status="open", started="01.12", onem=1,
        title="LTF likidite kapısı kapandı (4H + 1D) — LTF likiditesi alınmamış sinyaller tuttu mu?",
        trigger="strateji bazında LTF likiditesi alınmamış (ltf_liq_atr var, HTF likidite yakın değil) dolup kapanan işlem — 4H 30, "
                "1D 20: dolum bazlı R/işlem aynı stratejinin diğer işlemlerinden ≥ 0.3 kötüyse VE iki yarıda aynı yön → o "
                "stratejide kapıyı geri açmayı kullanıcıya öner; aksi halde kapalı kalır (iki çubuk ayrı okunur)",
        measure="/izleme sayacı (Signal × Journal features ltf_liq_atr / liq_beyond_atr, created_at ≥ 01.12)",
        md="4H C1 gövde filtresi ve 1D LTF likidite kapısı kapandı — sinyal azlığı (01.12.2026)",
        progress_fn=_p_ltf_liq_1d_off,
    ),
    WatchItem(
        key="d1_c2open_revive", status="done", started="02.12", onem=1,
        result="(17.12) KAPANDI (kullanıcı, \"güzel sinyalleri kaçırıyoruz\" — XAUUSD 1D SHORT 14.12 TP, US500 1D LONG 16.12): "
               "tetik beklenmeden kural canlıya alındı — yeni kayıtta skoru eşik altındaki dokunuş dolum sayılmaz, setup "
               "sonraki dokunuşu bekler (scanner.LOW_SCORE_TOUCH_SKIP). Potansiyel kayıtlarında bu kapıda dolan 10 işlem 3 TP / "
               "5 SL / 2 BE, +2.6R.",
        title="1D: C2 açıkken düşük skorla girişe değip elenen setup — C2 kapanınca diriltilsin mi?",
        trigger="20 çözülmüş setup (1D 11.11+, kapanış skoru ≥ sinyal eşiği, RR ≥ 2, giriş C2 açıkken test edildi): TP önce oranı "
                "kapıyı geçmiş 1D tabanından en fazla 5 puan geride VE dolum bazlı R/işlem ≥ 0 VE iki yarıda aynı yön → "
                "'C2 kapanınca skor eşiği geçerse ve fiyat TP / SL'ye gitmediyse setup yeniden açılır' kuralını kullanıcıya öner; "
                "aksi halde motor aynı kalır (potansiyel bildirimi 02.12'den beri gidiyor)",
        measure="/izleme sayacı (Journal best_stage missed_quality, analysis_parts skoru, entry_touched_at < purge_time + 1 gün)",
        md="1D: C2 açıkken düşük skorla girişe değip elenen setup — C2 kapanınca diriltilsin mi? (02.12.2026)",
        progress_fn=_p_d1_c2open_revive,
    ),
    WatchItem(
        key="c1_weak", status="done", started="29.11", onem=1,
        result="(01.12) KAPANDI (kullanıcı, \"çok az sinyal\"): filtre 4H'te kaldırıldı — tetik (60) beklenmeden; purge ≥ 01.11, skor ≥ 6, "
               "RR ≥ 2, bias ters değil: c1_weak TP önce %86 (iki yarıda 21/25, 21/24) vs kapıları geçenler %61; dolum bazlı 5 TP / 7 SL. "
               "Doğrulama 'C1 gövde filtresi kapandı' maddesinde (dolum bazlı R).",
        title="4H C1 gövde filtresi (c1_weak): elenen setuplar kapıları geçenlerden daha sık TP önce mi?",
        trigger="iki tarafta 60 çözülmüş (TP önce + SL önce): c1_weak karar kümesi ≥ 5 puan yüksek + iki yarıda aynı yön + "
                "tek yönlü p < 0.10 → tek replay (filtresiz gerçek sinyal kümesi: dolum, BE, aynı setup / küme kapıları) → "
                "kullanıcıya, dolum bazlı farkı da söyle; fark < 5 puan → filtre kalır, madde kapanır; arada 100'e uzat",
        measure="/izleme sayacı · /eliminated?tf=4h&market=crypto&gate=c1_weak · karar kümesi: purge ≥ 29.10, RR ≥ 2, "
                "skor ≥ 6, bias ters değil, key level ya da güçlü CISD (crt_engine.C1_MIN_BODY_FRAC)",
        md="4H C1 gövde filtresi (c1_weak): elenen setuplar kapıları geçenlerden daha sık TP önce mi? (29.11.2026)",
        progress_fn=_p_c1_weak,
    ),
    WatchItem(
        key="cisd_mss", status="done", started="29.09", onem=1,
        result="(11.11) KAPANDI (kullanıcı): MSS şartı yok — karar kümesinde (kapı geçmiş, RR ≥ 2) sadece CISD %55 SL / "
               "+0.73 R/setup (20), CISD + MSS %67 / +0.31 (89); geniş kümede de %57 / %68. Kural (sadece CISD ≥ 0.3 R kötü → "
               "MSS şartı) tersine çıktı; skor adayı mss_broken 29.10'da zaten reddedilmişti.",
        title="Sadece CISD onaylı setup, CISD + MSS onaylıdan daha çok mu stop oluyor?",
        trigger="kapılardan geçmiş (RR ≥ 2) her grupta 20 çözülmüş setup: sadece CISD grubu ≥ 0.3 R/setup kötüyse "
                "MSS şartı, 0.15–0.3 → puan sorusu 'Skor tablosu yeni adaylar'da (21.10), < 0.15 ise değişiklik yok (önce tek replay)",
        measure="python scripts/cisd_mss_stat.py · setup_journal.retrace.brk (CISD/MSS kapanışla ilk kırılım) · entries.chosen",
        md="CISD onayı mı, CISD + MSS onayı mı? (ilk okuma 29.09.2026)",
        progress_fn=_p_cisd_mss,
    ),
    WatchItem(
        key="prefill_signal", status="open", started="29.09", onem=1,
        title="Gerçek sinyallerde: TP yolunun %50'sini koşup entry'ye dönen işlem stop mu oluyor?",
        trigger="grup başına 100 kapalı işlem (03.10, kullanıcı: 10 çok az): ≥ %50 grubu SL oranı ≥ 15 puan yüksek VE "
                "R/işlem ≥ 0.30 kötüyse kapı adayı (önce tek replay), aksi değişiklik yok",
        measure="python scripts/prefill_signal_stat.py · signals.prefill_run / prefill_cov",
        md="Gerçek sinyallerde dolum öncesi %50+ koşu (29.09.2026, restart bekliyor)",
        progress_fn=_p_prefill_signal,
    ),
    WatchItem(
        key="ifvg_from_c2", status="done", started="29.09", onem=2,
        title="IFVG'nin FVG'si C2 içinde oluşmalı (C1'deki boşluklar aday değil)",
        trigger="restart sonrası 10 kapalı bölge girişli sinyal: 21–28.09'a göre R/işlem 0.3R'den "
                "fazla düşmediyse kural kalır; 'en yakın bölge' maddesiyle aynı oturumda okunur (ayrıştırılamaz)",
        measure="signals (entry_model ifvg/bpr, created_at ≥ 29.09) + dar stop elemeleri (setup_journal best_stage)",
        md="IFVG'nin FVG'si C2 içinde oluşmalı (29.09.2026, restart bekliyor)",
        result="(21.10) KURAL KALIYOR (kullanıcı onayı, kural lafzen tutmadı): bölge girişli R/işlem 21–28.09 +0.54 (17) → 29.09+ "
               "−0.14 (12), düşüş 0.68 > 0.3 — ama tamamı BPR'den (7 işlem 1 TP / 6 SL); IFVG girişi +0.39 (5). CISD/MSS aynı "
               "dönemde −0.22 → +0.16. BPR sorunu 'Skor tablosu yeni adaylar' aday bpr_entry'de. Dar stoplu bölge silmesi 0.",
        progress_fn=_p_ifvg_from_c2,
    ),
    WatchItem(
        key="nearest_zone", status="done", started="27.09", onem=2,
        result="(03.10) KAPANDI, kullanıcı onayı: giriş kuralları KALIYOR — önceden yazılmış dönem kuralı lafzen H2 (bölge "
               "girişli R/işlem +0.72 → −0.10, 12/11 işlem, dönem karışık) ama aynı setupta seçilen bölge vs CISD: kapıları geçmiş 13 setupta "
               "+0.54 / +0.21, 28.09 kuralının değiştirdiği 8 setupta +0.52 / −0.25; dolum %50 → %58. Dönem kuralı bilerek aşıldı.",
        title="Birden çok IFVG'de fiyata en yakın bölge (+28.09: RR ≥ 2 bölge CISD'den sığ olsa da seçilir)",
        trigger="restart sonrası 10 kapalı bölge girişli sinyal: dolum oranı arttı ve R/işlem "
                "0.3R'den fazla düşmediyse kural kalır (iki değişiklik birlikte okunur)",
        measure="signals (entry_model ifvg/bpr, created_at ≥ 28.09) vs 21–27.09",
        md="Birden çok IFVG'de fiyata en yakın bölge (27.09.2026, restart bekliyor)",
        progress_fn=_p_nearest_zone,
    ),
    WatchItem(
        key="rules_0925", status="open", started="25.09", onem=2,  # 28.09: 1 -> 2, canliya alinan degisikligin dogrulamasi
        title="1D C2 hard filtreleri kalktı + CISD bloğu + IFVG C1 şartı",
        trigger="C2 açıkken dolan 10 kapalı 1D işlem: bu işlemler diğer 1D işlemlerden "
                "0.3R+ kötüyse require_c2_closed geri açılır",
        measure="signals (timeframe=1d, entry_filled_time < purge_time + 24s) · setup_journal 1d base=0",
        md="1D C2 hard filtreleri kalktı + CISD bloğu + IFVG C1 şartı (25.09.2026, restart bekliyor)",
        progress_fn=_p_1d_c2_open,
    ),
    WatchItem(
        key="pd_midnight", status="done", started="18.09",
        result="(03.10) KAPANDI, kullanıcı onayı: düzeltme tuttu — 18–29.09 (eski tanım) 00:00–00:30 UTC penceresinde "
               "pd_major %37 (73) vs dışarıda %26 (1175); düzeltme öncesi %14 vs %30. Yeni tanımda (29.09+) %3 vs %8, n 37, anlamsız.",
        title="Gece yarısı PDH/PDL kayması düzeltildi",
        trigger="düzeltmeden sonra pencerede 100 setup: pencere içi pd_major oranı %44.7'ye yakınsadı mı (yoksa %30 altı = tutmadı)",
        measure="setup_journal.score_parts — first_seen 00:00-00:30 UTC penceresi",
        md="Gece yarısı PDH/PDL kayması düzeltildi (canlıya alındı 18.09.2026)",
        progress_fn=_p_pd_midnight,
    ),
    WatchItem(
        key="bias_journal", status="done", started="18.09", onem=1,
        title="1D bias tahmin karnesi",
        # 21.09 ara okumasi: H1 battı (0/3 ufuk) ama hard filtre YERINDE KALDI -- karne 1-5 gun
        # olcuyor, setuplar medyan 1.2 saat yasiyor. Maddenin kalan isi iki alt soru.
        trigger="03.10: htf +2 ödülü hak edilmiş mi (hizalı −0.461 vs NEUTRAL −0.406) · "
                "STRUCTURE_STALE_DAYS düşsün mü (bayat dal %52.0 vs taze AND %46.1)",
        result="KAPANDI (28.09): STRUCTURE_STALE_DAYS = 7 KALIYOR — Journal karşı-olgusunda (3 strateji) hiçbir eşik "
               "(0–∞, yalnız ict) +5R şartına yaklaşmadı; eşik setupların yalnız 0–1'ini (C2 açık dahil ≤14) "
               "değiştiriyor. htf +2 sorusu 'Skor kalemleri — 4H'e devredildi (1H'te +2 kanıtlı). Karne ölçümü sürüyor.",
        measure="python scripts/bias_stat.py",
        md="1D bias tahmin karnesi (18.09.2026 — kapandı 28.09)",
        progress_fn=_p_bias_journal,
    ),
    WatchItem(
        key="stale_days_recheck", status="done", started="01.10", onem=1,
        title="STRUCTURE_STALE_DAYS 7 → 2 mi? (28.09 kararının denetimi)",
        trigger="02.10 sonrası 300 temiz setup: N=2 kolu taze veride A'dan (N=7) > 0 R, 4H'te negatif değil VE tüm veride "
                "≥ +5R + iki yarı > 0 → tek replay; aksi halde 7 kalır",
        measure="python tmp/tmp_stale_days_cf.py (taze dilim: --since 2026-10-02)",
        md="STRUCTURE_STALE_DAYS 7 → 2 mi? (denetim 01.10.2026 — kapandı 21.10)",
        result="(21.10) 7 KALIYOR (kullanıcı onayı): taze 02.10+ 478 setupta N=2 kolu A'dan −0.91R (giren 5: 1 TP / 4 SL) — "
               "eski verideki +5R tekrarlamadı; 1D'de de N=2 kötü (+0.07 vs +2.07).",
        progress_fn=_p_stale_days,
    ),
    WatchItem(
        key="nonsignal_outcomes", status="open", started="22.10", onem=3, pinned=True, pin_order=-1, continuous=True,
        title="Sinyale dönüşmeyen setuplar — kaçı TP, kaçı SL?",
        trigger="SÜREKLİ İZLEME (22.10, kullanıcı): tetik yok, madde kapanmaz — sistemin elediği setupların sonrasını takip",
        measure="/eliminated (filtre bazında TP/SL + bütün setuplar)",
        md="Sinyale dönüşmeyen setuplar — kaçı TP, kaçı SL? (başladı 22.10.2026, sürekli izleme)",
        progress_fn=_p_nonsignal_outcomes,
    ),
    WatchItem(
        key="pot_1d", status="open", started="22.11", onem=1, pinned=True, pin_order=1,
        title="1D Potential Signals — TP'ye gidenler neden elendi, sinyale dönüşebilir miydi?",
        trigger="SÜREKLİ İZLEME (22.11, kullanıcı): kapı başına sonuç tablosu; çubuk alarm — bir kapı ya da kıl payı grubu ≥ 30 "
                "çözülmüş, dolum bazlı R/dolan ≥ +0.15 ve TP önce ≥ %50 olunca aksiyon (o kapı kazanç kesiyor olabilir → kapı "
                "maddesi + önceden yazılmış hipotezle tek replay); madde kapanmaz",
        measure="/potential-signals?tf=1d · bu kartın tablosu (potential_signals.build_potential_signals ile aynı hesap)",
        md="1D Potential Signals — TP'ye gidenler neden elendi, sinyale dönüşebilir miydi? (22.11.2026, kullanıcı)",
        progress_fn=_p_pot_1d,
    ),
    WatchItem(
        key="bias_fidelity", status="open", started="24.09", onem=0, pinned=True, pin_order=0,  # 03.10: bias en onemli konu (kullanici)
        title="1D bias hesap doğruluğu — motor doğru günün bias'ını mı kullanıyor?",
        trigger="SÜREKLİ İZLEME (03.10, kullanıcı): 4H + 1D, kripto + FX — yanlış bias 1 olunca aksiyon (çubuk alarm); hata çıkarsa "
                "incele ve düzelt, madde kapanmaz (22.11: sayaç 22.10'dan sayar, restart'ta sıfırlanmaz, sayılar tabloda)",
        measure="python scripts/bias_fidelity_stat.py",
        md="1D bias hesap doğruluğu (başladı 24.09.2026, ⏰ 03.10.2026)",
        progress_fn=_p_bias_fidelity,
    ),
    WatchItem(
        key="prefill", status="done", started="18.09", onem=3,
        title="Dolum öncesi koşu",
        trigger="0-25% ve >=50% kovalarının her birinde 100 dolan setup (ilk okuma 28.09.2026)",
        result="KAPI AÇILMIYOR (28.09): hipotezin tersi — dolumdan önce TP yolunun ≥%50'sini koşan setup %41.6 "
               "kazanıyor, 0-25% kovası %22.2 (n 166 / 2727). ENA #71 tek vaka olarak kalır.",
        measure="python scripts/prefill_stat.py",
        md="Dolum öncesi koşu (18.09.2026 — kapandı 28.09)",
        progress_fn=_p_prefill,
    ),
    WatchItem(
        key="gated_potential", status="done", started="18.09", onem=3,
        title="Elenen 1D setup bildirimi",
        trigger="02.10.2026: kapsam daraltıldıktan sonra günlük mesaj ~4'e indi mi (8'i aşarsa RR tabanı 1.8)",
        measure="potential_notices — gate dolu satırlar",
        md="Elenen 1D setup bildirimi (18.09.2026, restart bekliyor)",
        result="(29.09) Bildirim kaldırıldı, ölçüm yapılmadı: kullanıcı potansiyel bildirimlerini iptal etti, "
               "tüm stratejilerde yalnız WAITING ENTRY gidiyor (scanner.POTENTIAL_NOTICES_ENABLED = False).",
        progress_fn=_p_gated_potential,
    ),
    WatchItem(
        key="dead_candidate", status="done", started="18.09",
        result="(22.11) KAPANDI — DÜZELTME KALIR (kullanıcı onayı): yeni yolla doğan 13 setup; 6'sı gerçek işlem 3 TP / 3 SL +4.4R, 7'si "
               "dolmadan silindi; Journal TP önce 6 / 6 (1 açık). Seçili setupta past_sl payı %0.7 (hafta 37) → %0.0–0.4.",
        title="Ölü CRT adayı slotu tutmasın",
        trigger="yeni yolla doğan 10 sinyal: sonuçları + past_sl radar durumu seyrekleşti mi",
        measure="setup_journal — best_stage='waiting' satırları, kardeş not_selected ile",
        md="Ölü CRT adayı slotu tutmasın (18.09.2026, restart bekliyor)",
        progress_fn=_p_dead_candidate,
    ),
    WatchItem(
        key="direction", status="done", started="17.09",
        title="LONG/SHORT ayrışması + 16.09 FOMC etkisi",
        trigger="Her iki yönde de 30 kapalı işlem birikmesi",
        result="KAPANDI (28.09, kullanıcı kararı — kural uygulanmadan): açılıştaki LONG 2/15 vs SHORT 7/12 farkı kapandı "
               "(LONG 31 / SHORT 29 işlem, fark +2.7 puan, 4H'te ikisi de %40). Journal taban oranında SHORT 8 puan geride "
               "= piyasa yönü. Dashboard hatırlatması kaldırıldı; rapor scripts/direction_stat.py duruyor.",
        measure="python scripts/direction_stat.py",
        md="LONG/SHORT ayrışması + 16.09 FOMC etkisi (17.09.2026 — kapandı 28.09)",
        progress_fn=_p_direction,
    ),
    WatchItem(
        key="partial_vs_be", status="open", started="17.09", onem=1,
        title="Kısmi kâr vs BE-only",
        trigger="150 kapalı işlem TP yolunun %50'sine ulaşmış (03.10'da 25 → 100; 22.11'de kısmi kâr 4H/1D'de kapandı, "
                "ölçüm iki yönlü sürer, 100 → 150, kullanıcı): kısmi kârın toplam katkısı belirgin artıysa (BE > TP) geri açılır",
        measure="python scripts/partial_vs_be.py",
        md="Kısmi kâr vs BE-only — canlı takip (başladı 17.09.2026, ⏰ tetik: 25 işlem)",
        progress_fn=_p_partial,
    ),
    WatchItem(
        key="partial_flat", status="done", started="24.09", onem=1,
        title="Kısmi kâr + BE kapatılsın mı?",
        trigger="200 temiz setup %50'ye gelip çözülünce (Journal; 4H'te C2 kapalıyken donmuş + 1D) — 28.09'da "
                "100 + 03.10'dan değişti, kullanıcı onayı",
        measure="python scripts/partial_flat_stat.py",
        md="Kısmi kâr + BE kapatılsın mı? (ölçüm başladı 24.09.2026 — kapandı 21.10)",
        result="(21.10) KISMİ KÂR + BE KALIYOR (H3, kullanıcı onayı): 350 temiz setupta düz TP/SL −0.015 R/tetik; RR ≥ 2 +0.05, "
               "skor ≥ 7 +0.09, 1D −0.13 — hepsi ±0.15 içinde; canlı 23 işlemde +0.03 R/işlem. BE'de kapanan kalan yarı sonra "
               "TP 79 / SL 117 — getiri aynı, WR daha yüksek.",
        progress_fn=_p_partial_flat,
    ),
    WatchItem(
        key="tight_stop_gate", status="done", started="18.09", onem=1,
        title="Dar stop kapısı — elenen setup TP'ye gidiyor mu?",
        trigger="20 çözülmüş elenen setup (kapı haftada ~1–2 eliyor)",
        measure="python scripts/tight_stop_stat.py",
        md="Dar stop kapısı — elenen setup TP'ye gidiyor mu? (18.09.2026 — kapandı 29.09)",
        result="(29.09) Kapı KALIYOR: elenen 10 çözülmüş setupun 10'u kayıp (−10R), taban WR %22.4. Eşik (20) "
               "dolmadan kapandı — dar stoplu bölge artık atlandığı için elenen akışı azalıyor. Denetim 01.10: 12/12 SL, "
               "aç-kapa sızıntısı kalıcı silmeyle kapandı. "
               "22.10: strateji bazında yeniden açıldı → \"Dar stop kapısı — 4H / 1D / 1W\".",
        progress_fn=_p_tight_stop_gate,
    ),
    WatchItem(
        key="tight_stop_4h", status="open", started="22.10", onem=1,
        title="Dar stop kapısı — 4H",
        trigger="dar grupta çözülmüş 30 (kapıya kadar bütün kapıları geçmiş setuplar, stop oranı < 1.0 = dar, düz TP/SL): dar − normal ≤ −0.15 R/setup + iki yarıda aynı yön + tek yönlü p < 0.10 → KAPI DOĞRU, kalır; dar normalden 0.15'ten az kötü VE dar R/setup > 0 → kapı kazanç kesiyor → tek replay → kullanıcıya (kaldır / eşiği düşür); arada 60'ye uzat. Dinamik eşik: stop oranı kovaları (bilgi)",
        measure="python scripts/tight_stop_stat.py",
        md="Dar stop kapısı — strateji bazında (4H / 1D / 1W)",
        progress_fn=_p_tight_stop_tf("4h"),
    ),
    WatchItem(
        key="tight_stop_1d", status="open", started="22.10", onem=1,
        title="Dar stop kapısı — 1D",
        trigger="dar grupta çözülmüş 20 (kapıya kadar bütün kapıları geçmiş setuplar, stop oranı < 1.0 = dar, düz TP/SL): dar − normal ≤ −0.15 R/setup + iki yarıda aynı yön + tek yönlü p < 0.10 → KAPI DOĞRU, kalır; dar normalden 0.15'ten az kötü VE dar R/setup > 0 → kapı kazanç kesiyor → tek replay → kullanıcıya (kaldır / eşiği düşür); arada 40'ye uzat. Dinamik eşik: stop oranı kovaları (bilgi)",
        measure="python scripts/tight_stop_stat.py",
        md="Dar stop kapısı — strateji bazında (4H / 1D / 1W)",
        progress_fn=_p_tight_stop_tf("1d"),
    ),
    WatchItem(
        key="tight_stop_1w", status="done", started="22.10", onem=1,
        result="(22.11) KAPANDI — 1W-4H STRATEJİSİ KAPATILDI (kullanıcı kararı: 28.09'dan beri 8 haftada 1 sinyal, AUDUSD +0.57R). Ölçüm durdu (yeni 1W setup tespit edilmiyor, config.W1_ENABLED = False); karar verilmeden kapandı.",
        title="Dar stop kapısı — 1W",
        trigger="dar grupta çözülmüş 10 (kapıya kadar bütün kapıları geçmiş setuplar, stop oranı < 1.0 = dar, düz TP/SL): dar − normal ≤ −0.15 R/setup + iki yarıda aynı yön + tek yönlü p < 0.10 → KAPI DOĞRU, kalır; dar normalden 0.15'ten az kötü VE dar R/setup > 0 → kapı kazanç kesiyor → tek replay → kullanıcıya (kaldır / eşiği düşür); arada 20'ye uzat. Dinamik eşik: stop oranı kovaları (bilgi) (1W'de kapıyı geçen setup ayda birkaç tane — rapordaki geniş küme erken işaret verir)",
        measure="python scripts/tight_stop_stat.py",
        md="Dar stop kapısı — strateji bazında (4H / 1D / 1W)",
        progress_fn=_p_tight_stop_tf("1w"),
    ),
    WatchItem(
        key="missed_quality", status="done", started="21.09", onem=0,
        result="(30.11) Kullanıcı kararı: kayıtlı (WAITING / aktif) sinyal skor düşüşüyle silinmez — skor kilidi "
               "(SCORE_LOCK_ON_RECORD); retest skoru yalnız yeni kaydın geçmiş dolumunda bakılır. Vaka BTC 1D LONG 29.11 "
               "(skor 6 → 5, C2 dönüşü mum içinde %56 → %36). 01.10–30.11 skorla silinen WAITING sinyallerin dolanları "
               "toplam ~+1R (nötr) — silme bir şey kazandırmıyordu.",
        title="Retest skor kapısı — kazanan mı eliyor?",
        trigger="her C2 zamanlama diliminde 30 çözülmüş elenen setup (RR ≥ 2, 4H/1D/1W; 01.10'da 20 → 30/dilim)",
        measure="python scripts/missed_quality_stat.py",
        md="Retest skor kapısı — kazanan mı eliyor? (başladı 21.09.2026, ⏰ tetik: dilim başına 30 çözülmüş setup)",
        progress_fn=_p_missed_quality,
    ),
    WatchItem(
        key="c1_stop", status="done", started="17.09",
        title="C1 ucu stop — gölge izleme",
        trigger="28.09.2026 değerlendirmesi (kardeş madde “Dar stop” ile aynı oturumda)",
        measure="python scripts/c1_stop_stat.py",
        md="C1 ucu stop — gölge izleme (17.09.2026 — kapandı 21.09)",
        result="C1 ucu stop KULLANILMIYOR (21.09): H1 her dilimde battı (havuz -0.096, 4H -0.082, "
               "1H -0.160 R/işlem). Bugünkü SL'le TP olan 136 setupun 45'i C1'le stop olurdu, C1'in "
               "kurtardığı sıfır. Fikri açık tutan skor>=7 dilimi n=102'de -0.009'a oturdu; kural "
               "setupların %52'sinde zaten uygulanamıyor.",
        progress_fn=_p_c1_stop,
    ),
    WatchItem(
        key="deleted_gate", status="done", started="19.09", onem=1,
        title="Silinen waiting setup — kapı kazanan sinyal mi eliyor?",
        trigger="20 çözülmüş silinen setup (~7/gün siliniyor; skor kapıları ~1,3/gün)",
        measure="python scripts/deleted_gate_stat.py",
        md="Silinen waiting setup — kapı kazanan sinyal mi eliyor? (19.09.2026 — kapandı 01.10)",
        result="(01.10) Skor elemesi kazanan kesmiyor: skor nedenleriyle silinen 11 setup 1 TP / 10 SL (−0.70 R/işlem); "
               "kapılar kalıyor. H3: silinip geri doğan 13 işlem 2 TP / 11 SL (−0.68), kalan 54 işlem +0.17 → "
               "KALICI SİLME canlıya alındı (kullanıcı kararı): bir kez silinen CRT yeniden sinyal açmaz. "
               "Doğrulaması 'Kalıcı silme' maddesinde.",
        progress_fn=_p_deleted_gate,
    ),
    WatchItem(
        # 28.10 (kullanici karari, LINK 4H #181): kural olcumsuz canliya alindi -> tuttu mu?
        key="liq_sweep", status="open", started="28.10", onem=2,
        title="Yakın asıl likidite alınmadan giriş yok — tuttu mu?",
        trigger="kapıda kalıp sonuçlanan 30 setup + süpürmeden sonra açılan 10 sinyal: elenenlerin (likidite hiç "
                "alınmadı) TP önce mi %'si taban oranın ≥ 10 puan üstündeyse kural kazanç kesiyor → kullanıcıya; süpürme "
                "sonrası sinyaller R/işlem < −0.3 ise yeniden giriş kısmı kullanıcıya",
        measure="log SKIPPED (LIQ UNSWEPT) / LIQ SWEPT · /eliminated (Yakın asıl likidite alınmadı — 01.12'den beri yalnız HTF; "
                "LTF kaynaklı eski elemeler 'Yakın LTF likiditesi alınmadı', kapalı) · Journal pre_c2.why",
        md="Yakın asıl likidite alınmadan giriş yok — tuttu mu? (28.10.2026)",
        progress_fn=_p_liq_sweep,
    ),
    WatchItem(
        # 28.10 (kullanici karari "garanti olsun", AUDUSD #184 / GBPJPY #183 / ETH #182): olcumsuz canliya alindi
        key="near_tp", status="open", started="28.10", onem=2,
        title="Dolmadan TP'ye %80 yaklaşan sinyal iptal — tuttu mu?",
        trigger="near_tp ile elenip sonuçlanan 30 setup: elenenlerin TP önce mi %'si aynı dönemde kapıları geçen "
                "setuplardan ≥ 10 puan yüksekse kural kazanç kesiyor → kullanıcıya (eşik / geri alma)",
        measure="/eliminated (Fiyat TP'ye %80 yaklaştı) · log SKIPPED (NEAR TP) · scripts/prefill_signal_stat.py",
        md="Dolmadan TP'ye %80 yaklaşan sinyal iptal — tuttu mu? (28.10.2026)",
        progress_fn=_p_near_tp,
    ),
    WatchItem(
        key="sticky_delete", status="done", started="01.10", onem=2,
        result="(22.11) KAPANDI — KALICI SİLME KALIR (kullanıcı onayı): 32 çözülmüş engellenen setup (RR ≥ 2), dolum bazlı 6 TP / 26 SL "
               "−0.25 R/işlem; P(R/işlem > +0.3) %4. TP önce ölçüsü %65 ama 49 TP'nin 43'ü dolmadan (34'ü near_tp silmesi — tanım gereği); "
               "skor düşüşüyle silinenler 4H 5 TP / 7 SL, 1D 5 / 9.",
        title="Kalıcı silme — engellenen setup TP'ye gidiyor mu?",
        trigger="02.10 sonrası silinen 30 çözülmüş setup (RR ≥ 2, past_sl/past_tp hariç): R/işlem > +0.3 ve "
                "bootstrap p < 0.10 ise kural kazanç kesiyor → kullanıcıya geri alma önerisi",
        measure="python scripts/deleted_gate_stat.py · log SKIPPED (DELETED BEFORE) · radar deleted_before",
        md="Kalıcı silme — engellenen setup TP'ye gidiyor mu? (başladı 01.10.2026, ⏰ tetik: 30 çözülmüş setup)",
        progress_fn=_p_sticky_delete,
    ),
    WatchItem(
        key="bias_1h", status="done", started="20.09", onem=1,
        title="1D bias 1H'te iki kez mi eliyor?",
        trigger="25 çözülmüş bias elemesi (1H, ~2/gün) — “Skor kalemleri” ile aynı oturumda",
        result="İKİ KANAL DA KALIYOR (28.09): 1H hard filtresinin elediği 40 çözülmüş setup −0.417 R/işlem "
               "(koruyucu); htf +2 ile 0 farkı 1H'te +8.3 puan (n 51/38, kalem kanıtlı). 4H'te +2 vs 0 farkı "
               "+3.0 — orada karar 'Skor kalemleri — 4H' maddesinde. ⚠️ +8.3 bütün skor bantlarından; seçilimsiz bant 0–6'da "
               "+1.6 — +2 sorusu 'hizalı setup'a +2' maddesinde yeniden okunuyor.",
        measure="python scripts/bias_1h_stat.py",
        md="1D bias 1H'te iki kez mi eliyor? (20.09.2026 — kapandı 28.09)",
        progress_fn=_p_bias_1h,
    ),
    WatchItem(
        key="score_v2_4h", status="done", started="29.10", onem=1,
        result="(22.11) KAPANDI — TABLO KALIR (kullanıcı onayı): 123 çözülmüş (tetik 60), RR ≥ 2, TP önce mi: yeni (≥ 6) 87 TP / 36 SL %71, "
               "eski (≥ 7) 76 / 36 %68; eklenen 30 / 8 %79 vs çıkarılan 19 / 8 %70 (+9 puan, dönüş kuralı tersi). Segment: altcoin "
               "eklenen %78 / çıkarılan %74, FX %83 / %62.",
        title="4H yeni skor tablosu canlıda — tuttu mu?",
        trigger="yeni tablonun seçtiği (skor ≥ 6) RR ≥ 2 4H setup 60 çözülmüş (TP önce mi SL önce mi). Aynı setuplarda eski "
                "tablo (features.v1_raw, eşik 7) paralel: yeni tablonun EKLEDİKLERİ çıkardıklarından ≥ 5 puan kötü (WR) ve "
                "tek yönlü p < 0.10 → eski tabloya dönüş kullanıcıya; aksi halde tablo kalır. Kalem hükümleri /skor-tablosu'nda",
        measure="/izleme sayacı (not satırı) · /skor-tablosu?tf=4h · python scripts/score_item_outcome_stat.py --strategy 4h",
        md="4H yeni skor tablosu canlıda — tuttu mu? (29.10.2026)",
        progress_fn=_p_score_v2_4h,
    ),
    WatchItem(
        key="score_v2_1d", status="done", started="11.11", onem=1,
        result="(22.11) TABLO KALIR (kullanıcı onayı): 43 çözülmüş, yeni (≥ 6) 25 TP / 18 SL %58 · eski (≥ 7) 18 / 10 %64 · eklenen 7 / 8 "
               "%47 · çıkarılan yok → dönüş kuralı uygulanamadı. Eklenenlerin geri kalması tamamen altcoin skor 6'dan (3 TP / 11 SL vs "
               "7+ 11 / 4, p 0.003; FX skor 6 3 / 0) → 1D altcoin eşiği 7 yapıldı (MIN_QUALITY_SCORE_1D_ALT), doğrulaması "
               "'1D altcoin eşiği 7 — tuttu mu?'.",
        title="1D yeni skor tablosu canlıda — tuttu mu?",
        trigger="yeni tablonun seçtiği (skor ≥ 6) RR ≥ 2 1D setup 40 çözülmüş (TP önce mi SL önce mi). Aynı setuplarda eski "
                "tablo (features.v1_raw, eşik 7) paralel: yeni tablonun EKLEDİKLERİ çıkardıklarından ≥ 5 puan kötü (WR) ve "
                "tek yönlü p < 0.10 → eski tabloya dönüş kullanıcıya; aksi halde tablo kalır. Kalem hükümleri /skor-tablosu'nda",
        measure="/izleme sayacı (not satırı) · /skor-tablosu?tf=1d · karşı-olgu IZLEME \"1D yeni skor tablosu — karşı-olgu\"",
        md="1D yeni skor tablosu — karşı-olgu (11.11.2026, kullanıcı: \"4H gibi 1D'yi de düzeltelim\")",
        progress_fn=_p_score_v2_for("1d"),
    ),
    WatchItem(
        key="orderless_touch_1d", status="open", started="17.12", onem=0,
        title="1D emirsiz dokunuş kuralları (skor eşik altındayken dokunuş dolum değil + FVG geçişi) — tuttu mu?",
        trigger="emirsiz dokunuşla açılıp kapanan 15 1D işlem: R/işlem diğer 1D işlemlerinden 0.5R'den fazla geride VE "
                "toplam R ≤ 0 → kuralı kapatma önerisi (scanner.LOW_SCORE_TOUCH_SKIP = False); aksi halde kalır",
        measure="/izleme sayacı · signals.orderless_touch_at (son emirsiz dokunuş) · log LOW SCORE TOUCH SKIPPED",
        md="1D emirsiz dokunuş kuralları canlıda — tuttu mu? (17.12.2026, kullanıcı; ÖNCEDEN YAZILDI)",
        progress_fn=_p_orderless_touch,
    ),
    WatchItem(
        key="dyn_bias_1d", status="open", started="17.12", onem=0,
        title="1D dinamik bias (C2 açıkken bias C2'yi görsün) — tuttu mu?",
        trigger="dinamik bias ile eşiği geçen (bugünkü motor almıyor) 30 çözülmüş 1D setup: TP önce oranı eşiği geçen 1D "
                "setuplarından en fazla 5 puan geride VE iki yarıda aynı yön → dinamik bias'ı motora alma önerisi "
                "(dolum bazlı R'yi de söyle); 5 puandan fazla gerideyse bias aynı kalır",
        measure="/izleme sayacı · Journal features.bias_dyn / score_dyn / dyn_pass_at · log DYN BIAS PASS",
        md="1D dinamik bias — C2 açıkken bias C2'yi görsün mü? (17.12.2026, kullanıcı; ÖNCEDEN YAZILDI)",
        progress_fn=_p_dyn_bias,
    ),
    WatchItem(
        key="far_entry_mss", status="open", started="12.12", onem=0,
        title="1D uzak giriş (RR > 4) → MSS — tuttu mu?",
        trigger="MSS'e geçip kapanan 15 1D işlem: R/işlem ≤ 0 ya da eski girişin düz TP/SL toplamı MSS'inkinden iyi → kapatma "
                "önerisi (STRATEGY_CFG 1d far_entry_mss_rr = None); ikisi de lehteyse kalır",
        measure="/izleme sayacı · signals.far_mss_from (geçişten önceki giriş) · Journal entries varyantı (eski giriş sonucu)",
        md="1D uzak giriş (RR > 4) → MSS (12.12.2026, kullanıcı; ÖNCEDEN YAZILDI)",
        progress_fn=_p_far_mss,
    ),
    WatchItem(
        key="d1_supply_1212", status="done", started="12.12", onem=0,
        result="(17.12) Kullanıcı kararı: limit 1 (POL + CRV 1D LONG, C1 10.12, ikisi SL, −2R). Karar anında 11.11+ ikinci dolan "
               "kopyalar 3 işlem +1.0R (TAO+ADA +3.6R, AVAX+SUI −1R, POL+CRV −2R) — örneklem karar için yetmiyordu, "
               "kullanıcı kuralı daralttı. Skor sırası (yüksek skor dolmamış kopyanın yerini alır) kalır.",
        title="1D aynı setup limiti 3 + skor sırası (motor = BingX) — tuttu mu?",
        trigger="aynı setupun 3. dolan kopyası 10 kapanan 1D işlem: R/işlem ≤ 0 → same_setup_max 2'ye dönüş kullanıcıya; "
                "> 0 → kalır",
        measure="/izleme sayacı · signals 1D kripto (BTC/ETH hariç) dolum sırası · Journal deleted_reason = same_setup_swap",
        md="1D aynı setup limiti 3 + skor sırası, motor ve BingX aynı (12.12.2026, kullanıcı; ÖNCEDEN YAZILDI)",
        progress_fn=_p_d1_supply_1212,
    ),
    WatchItem(
        key="runaway_fvg", status="open", started="03.12", onem=0,
        title="1D kaçan setupa geride kalan FVG'den giriş — tuttu mu?",
        trigger="30 FVG girişli (entry_model = fvg) kapanan 1D işlem: R/işlem ≤ 0 → kapatma önerisi (RUNAWAY_FVG_TFS boş küme); "
                "> 0 ve 1D toplamı bozulmadıysa kalır; arada ise 60'a uzar. Tetikte aynı işlemlerde mumdan tek seferlik iki kol "
                "(13.12, kullanıcı): FVG'nin %50'sinden giriş · daha önce dokunulmuş (taze olmayan) giriş seviyesini atlamak",
        measure="/izleme sayacı · signals.entry_model = 'fvg' (Journal motorun kendi girişini izler) · 13.12'den beri SL bacakta",
        md="Kaçan setupa geride kalan FVG'den giriş — SL serbest, hedef daha çok işlem (03.12.2026, kullanıcı; ÖNCEDEN YAZILDI)",
        progress_fn=_p_runaway_fvg,
    ),
    WatchItem(
        key="d1_alt_thr7", status="done", started="22.11", onem=2,
        result="(03.12) KAPANDI — EŞİK 6'YA DÖNDÜ (kullanıcı: 'standart olsun, farklı olmasın'; tetik 12 / 30 beklenmedi). 22.11 sonrası "
               "TP önce: skor 6 10 TP / 2 SL %83 · 7+ 31 / 7 %82; 11.11–22.11 %35 vs %78. Çekince: tek dönem, 01.12 SHORT günü ağırlıklı.",
        title="1D altcoin eşiği 7 — tuttu mu?",
        trigger="22.11 sonrası 1D altcoin, RR ≥ 2, seviyesi kesin: skor 6 (artık elenen) ve skor 7+ gruplarında 30'ar çözülmüş "
                "(TP önce mi SL önce mi). Skor 6 grubu 7+'tan ≥ 10 puan geride DEĞİLSE (ya da iki yarıda yön değişirse) eşik "
                "6'ya döner — kullanıcıya; aksi halde 7 kalır",
        measure="/izleme sayacı · Journal 1D (analysis_parts skoru, levels_final)",
        md="1D altcoin eşiği 7 (22.11.2026, kullanıcı kararı)",
        progress_fn=_p_d1_alt_thr,
    ),
    WatchItem(
        key="fx4h_no_confirm", status="done", started="02.11", onem=1,
        result="(22.11) KAPANDI — FX'TE KAPI YOK (kullanıcı onayı): 60 / 78 çözülmüş, TP önce mi: ikisi de yok 36 TP / 24 SL %60 vs en az "
               "biri var 54 / 24 %69 (−9 puan, yarılar −8 / −7) ama p 0.13 > 0.10. Dolum bazlı R ters: ikisi de yok +0.36 vs −0.19 "
               "R/dolan (yarılar tutarsız) — kapı FX'te para kazandıran grubu keserdi.",
        title="4H FX: key level teması da güçlü CISD de olmayan setup daha mı kötü? — kripto filtresi FX'e açılsın mı",
        trigger="4H FX yeni tablo, RR ≥ 2, −4 cezasız: 'ikisi de yok' ve 'en az biri var' gruplarında 60'ar çözülmüş (11.11: "
                "30'da −10 puan, yarılar −2 / −12, p 0.16 → uzatıldı; TP önce "
                "mi SL önce mi). Kural: 'ikisi de yok' ≥ 5 puan kötü + iki yarıda aynı yön + tek yönlü p < 0.10 → kriptodaki "
                "no_confirm kapısını FX'e de aç (kullanıcıya); aksi halde FX'te kapı yok",
        measure="/izleme sayacı (not satırı) · /eliminated (no_confirm, kripto)",
        md="4H FX: key level teması da güçlü CISD de olmayan setup daha mı kötü? — kripto filtresi FX'e açılsın mı (02.11.2026)",
        progress_fn=_p_fx4h_no_confirm,
    ),
    WatchItem(
        key="d1_no_confirm", status="done", started="02.11", onem=2,
        title="1D: key level da güçlü CISD de olmayan setup daha mı kötü? — 4H kripto teyit kapısı 1D'ye gelsin mi",
        result="(29.11) KAPANDI, kullanıcı onayı: 1D'ye teyit kapısı yok — 'ikisi de yok' %72 TP önce (34 / 13), 'en az biri var' "
               "%69 (52 / 23), fark +3 puan lehte (p 0.64). Motor değişmedi.",
        trigger="1D (levels_final), RR ≥ 2, −4 cezasız: 'ikisi de yok' (key_level_n = 0 ve cisd_disp < 1.0) ve 'en az biri var' "
                "gruplarında 30'ar çözülmüş (TP önce mi). Kural: 'ikisi de yok' ≥ 5 puan kötü + iki yarıda aynı yön + tek yönlü "
                "p < 0.10 → 1D'ye teyit kapısı önerisi kullanıcıya; aksi halde değişiklik yok. 1D'de haftada ~1 setup — aylar sürer",
        measure="/izleme sayacı (not satırı)",
        md="1D: key level da güçlü CISD de olmayan setup daha mı kötü? — 4H kripto teyit kapısı 1D'ye gelsin mi (02.11.2026)",
        progress_fn=_p_d1_no_confirm,
    ),
    WatchItem(
        key="fx4h_w1_against", status="done", started="02.11", onem=1,
        result="(11.11) KAPANDI (kullanıcı): değişiklik yok — 4H FX'te seviye anındaki 1W bias ters setup %72 TP önce (40), "
               "ters değil %77 (39), fark −4 puan, yarılar −5 / −2, p 0.33; hizalı %80 / NEUTRAL %67 / ters %72 sıralamıyor. "
               "02.11'deki %52 / %64 son-görülme kolonundandı.",
        title="4H FX: 1W bias işlem yönüne tersken setup daha mı kötü?",
        trigger="4H FX yeni tablo, RR ≥ 2, −4 cezasız, haftalık bias seviye anında (bias karnesi): '1W ters' ve '1W ters değil' "
                "gruplarında 30'ar çözülmüş. Kural: '1W ters' ≥ 5 puan kötü + iki yarıda aynı yön + tek yönlü p < 0.10 → "
                "FX'e özel 1W kalemi (−1 / −2) ya da filtre önerisi kullanıcıya; aksi halde değişiklik yok",
        measure="/izleme sayacı (not satırı)",
        md="4H FX: 1W bias işlem yönüne tersken setup daha mı kötü? (02.11.2026)",
        progress_fn=_p_fx4h_w1_against,
    ),
    WatchItem(
        key="score_parts_4h", status="done", started="16.09", onem=1,
        result="(29.10) KARARA BAĞLANDI (kullanıcı): yeni 4H tablosu — C2 doji 0, reversal-at-PD yok, key level teması +1 "
               "(PD major / PD aylık / FVG-OB yerine), fitil 0/1/2, CISD güçlü +1; 1W uyumu ve C2 kapalı kalktı, eşik 6, "
               "sınır skor kapısı kapalı. Journal kripto eşik 6: %78 (RR ≥ 2 %67) vs eski %69 (%57). Canlı takip "
               "\"4H yeni skor tablosu canlıda — tuttu mu?\"",
        title="Skor kalemleri — 4H",
        trigger="paketin kaderini değiştirdiği 150 setup (21.10, kullanıcı; eskiden A kolu 30): paket (PD major/aylık 0 + "
                "wick 0.30, eşik 6) değişen setuplarda ≥ +0.15 R/setup, iki yarıda aynı yön ve tek yönlü p < 0.10 → tek replay; "
                "değilse paket reddedilir. Gerekirse kalem kalem okuma (score_item_outcome_stat) aynı oturumda yenilenir",
        measure="python scripts/score_item_outcome_stat.py --strategy 4h (kalem başına TP/SL) · "
                "python scripts/score_parts_stat.py --strategy 4h",
        md="Skor kalemleri — 4H (ölçüm 16.09.2026, ilk okuma 28.09, ⏰ 03.10.2026)",
        progress_fn=_p_score_parts_4h,
    ),
    WatchItem(
        key="smt_variants", status="done", started="03.10", onem=0,  # 03.10: kullanici "SMT cok onemli konfirme"
        result="(11.11) KAPANDI (kullanıcı): tanım değişmez — 4H karar bandında (satırın kendi skor tablosu, TP önce mi) FX "
               "bugünkü SMT %83 / %75 (+8, p 0.17, iki yarıda) → +2 kalır; HTF / seviyeye bağlı −3 (R'deki 'ayırıyor' RR "
               "yanlılığı); altcoin bugünkü −17 puan (puanı 0 kalır), yeni tanımlar da −4 / −6; BTC↔ETH veri yok. FX'te SMT'nin "
               "tutması \"SMT +2 — segment bazında\"da.",
        title="SMT doğru tanımla — bugünkü / HTF / seviyeye bağlı",
        trigger="çift türüne göre ayrı (FX/metal/endeks ↔ altcoin→BTC): karar bandında taraf başına 10 çözülmüş; bir tanım "
                "SMT'li − SMT'siz ≥ +0.15 R/setup ve iki yarıda > 0 ise 'kazananı ayırıyor' → o tür için bugünkü tanımın "
                "yerine aday (tek replay); bugünkü tanım hiçbir türde ayırmıyorsa kullanıcıyla konuşulur",
        measure="python scripts/smt_variants_stat.py [--strategy 4h|1d|1w]",
        md="SMT doğru tanımla — bugünkü / HTF / seviyeye bağlı (03.10.2026)",
        progress_fn=_p_smt_variants,
    ),
    WatchItem(
        key="score_proposals_4h", status="done", started="03.10", onem=1,
        result="(29.10) DEVREDİLDİ: öneriler eski tabloya göreydi; 4H yeni skor tablosu kuruldu (\"Skor kalemleri — 4H\" "
               "sonucu), canlı takip \"4H yeni skor tablosu canlıda — tuttu mu?\"",
        title="Skor önerileri — 4H",
        trigger="taze (levels_at ≥ 04.10) A kolu 60 setup: öneri A'ya göre ≥ +3R ve iki yarıda > 0 → tek replay adayı; "
                "≤ −3R ve iki yarıda < 0 → red. Öneriler: SMT +1 / 0, FVG-OB 0, major +2, C2 doji/dolu yer değiştir, "
                "C1 aralığı/ATR ≥ 1.3 −1, 1W 0, IFVG 0, wick 0.30. SMT önerileri ASKIDA (03.10, kullanıcı: SMT önemli, "
                "çıkarmak yerine düzelt → 'SMT doğru tanımla')",
        measure="python scripts/score_proposals_stat.py (en alttaki KARAR bloğu)",
        md="Skor önerileri — 4H (03.10.2026)",
        progress_fn=_p_score_proposals_4h,
    ),
    WatchItem(
        key="score_proposals_1d", status="done", started="03.10", onem=1,
        result="(11.11) DEVREDİLDİ: öneriler eski 1D tablosuna göreydi; 1D yeni skor tablosu kuruldu, canlı takip "
               "\"1D yeni skor tablosu canlıda — tuttu mu?\"",
        title="Skor önerileri — 1D",
        trigger="1D 25.09+ bütün veri, A kolu (bugünkü kural @7) 30 setup: 4H ile aynı kural — öneri ≥ +3R ve iki yarıda > 0 "
                "→ tek replay adayı; ≤ −3R → red. SMT önerileri askıda",
        measure="python scripts/score_proposals_stat.py --strategy 1d (en alttaki KARAR bloğu)",
        md="Skor önerileri — 1D (03.10.2026)",
        progress_fn=_p_score_proposals_1d,
    ),
    WatchItem(
        key="d1_score6", status="done", started="28.10", onem=1,
        result="(11.11) KARARA BAĞLANDI (kullanıcı): 1D yeni skor tablosuna geçildi, eşik 6 (C2 kapalı +1 kalktığı için eski 7'nin "
               "karşılığı). Takip \"1D yeni skor tablosu canlıda — tuttu mu?\"",
        title="1D giriş eşiği 7 → 6 mı? (skor 6'da elenen setuplar)",
        trigger="skor kapısında elenen, skoru tam 6, RR ≥ 2, seviyesi kesin 1D setup 30 çözülmüş (TP önce mi): R/setup "
                "≥ +0.15 VE dolum bazlı R/işlem > 0 VE iki zaman yarısında aynı yön → tek replay, sonra eşik 6 kararı "
                "kullanıcıya; aksi halde 7 kalır",
        measure="Journal 1D 25.09+, best_stage low_quality|missed_quality|score7, analysis_parts skor 6, RR ≥ 2",
        md="1D giriş eşiği 7 → 6 mı? (28.10.2026)",
        progress_fn=_p_d1_score6,
    ),
    WatchItem(
        key="score_parts_1d", status="done", started="16.09", onem=1,
        result="(11.11) DEVREDİLDİ: kalem okuması 1D yeni skor tablosunu kurdu (IZLEME \"1D yeni skor tablosu — karşı-olgu\"); "
               "kalem hükümleri /skor-tablosu?tf=1d, canlı takip \"1D yeni skor tablosu canlıda — tuttu mu?\"",
        title="Skor kalemleri — 1D",
        trigger="300 sonuçlanmış 1D setup (25.09+; 03.10'da tarih doldu, kalemlerin karar bandı < 10 → örneklem "
                "tetiği): her kalem karar bandında taraf başına 10 çözülmüş, ±0.15 R/setup — hüküm raporda",
        measure="python scripts/score_item_outcome_stat.py --strategy 1d (kalem başına TP/SL) · "
                "python scripts/score_parts_stat.py --strategy 1d  (C2/renk: --since 2026-09-25)",
        md="Skor kalemleri — 1D (ölçüm 16.09.2026, ⏰ okuma 03.10.2026)",
        progress_fn=_p_score_parts_1d,
    ),
    WatchItem(
        key="score_parts_1w", status="done", started="01.10", onem=1,
        result="(22.11) KAPANDI — 1W-4H STRATEJİSİ KAPATILDI (kullanıcı kararı: 28.09'dan beri 8 haftada 1 sinyal, AUDUSD +0.57R). Ölçüm durdu (yeni 1W setup tespit edilmiyor, config.W1_ENABLED = False); karar verilmeden kapandı.",
        title="Skor kalemleri — 1W",
        trigger="kalem başına karar bandında (kalemin sinyali değiştirdiği setuplar) taraf başına 10 çözülmüş: puan alan "
                "almayandan 0.15 R/setup kötüyse (cezada iyiyse) kalem TERS → kullanıcıya; aylık bias, haftalık, PMH/PML 1W'ye özgü",
        measure="python scripts/score_item_outcome_stat.py --strategy 1w",
        md="Skor kalemleri — 1W",
        progress_fn=_p_score_parts_1w,
    ),
    WatchItem(
        key="score_candidates_4h", status="open", started="21.10", onem=1,
        title="Skor tablosu yeni adaylar — 4H",
        trigger="BÜTÜN adaylarda (28.10, kullanıcı; eskiden ilk dolan) karar bandında (adayın puanı sinyali değiştirecek setuplar, RR ≥ 2) taraf başına 30 çözülmüş, sonra aday aday: lehte WR farkı ≥ 5 puan (TP önce mi; 29.10'a kadar 0.15 R/setup) + iki yarıda aynı yön + tek yönlü p < 0.10 → tek replay → kullanıcıya; < 5 puan RED; arada taraf başına 60'a uzat. Filtre (≥ 0.3 R) adayın eski maddesinde",
        measure="python scripts/score_candidates_stat.py --strategy 4h · adaylar app/score_outcome.CANDIDATES (seans, CISD "
                "gücü, likidite, EQ/SSL, MSS, C1 aralığı, key level yok, C1 TP fitili, BPR girişi; IFVG/BPR bölgesi oluşmamış 28.10 RED)",
        md="Skor tablosu yeni adaylar — 4H",
        progress_fn=_p_score_candidates("4h"),
    ),
    WatchItem(
        # 28.10 (kullanici): cok yavas biriken aday strateji maddelerinden ayrildi (4H'te 1/30).
        key="score_candidate_eq_ssl", status="open", started="28.10", onem=1,
        title="Skor adayı ayrı — puansız key level (EQ / SSL) +1",
        trigger="herhangi bir stratejide karar bandında taraf başına 30 çözülmüş: lehte WR farkı ≥ 5 puan + iki yarıda "
                "aynı yön + tek yönlü p < 0.10 → tek replay → kullanıcıya; < 5 puan RED; arada 60'a uzat (aday maddeleriyle aynı kural)",
        measure="python scripts/score_candidates_stat.py --strategy 4h|1d|1w (aday 'Puansız key level')",
        md="Skor adayı ayrı — puansız key level (EQ / SSL) +1 (28.10.2026)",
        progress_fn=_p_cand_separate,
    ),
    WatchItem(
        # 14.12 (kullanici): "RSI'i kestirip atmayalim" -- diskteki 1H ile ilk okuma karar bandinda fark yok (C1 tanimi),
        # swing tanimi lehte ama kucuk; motor 14.12 restart'indan sonra ikisini de olcer.
        key="rsi_div_1d", status="open", started="14.12", onem=1,
        title="1D RSI uyumsuzluğu +1 canlıda — tuttu mu?",
        trigger="yalnız bu +1 sayesinde açılıp kapanan 15 1D işlem → dolum bazlı R/işlem diğer 1D işlemlerden 0.5R'den "
                "fazla gerideyse kalem kalkar (scanner.RSI_ITEM_TFS boş), değilse kalır → kullanıcıya",
        measure="/izleme tablosu · /skor-tablosu 1D '1H RSI uyumsuzluğu' satırı · kalem scanner._apply_rsi_item, ölçüm "
                "features.rsi_div_sw / rsi_c2 / rsi_sw (C1 ↔ C2 tanımı rsi_div ölçüm olarak sürer)",
        md="1D RSI uyumsuzluğu +1 canlıda — tuttu mu?",
        progress_fn=_p_rsi_div_1d,
    ),
    WatchItem(
        key="score_candidates_1d", status="open", started="21.10", onem=1,
        title="Skor tablosu yeni adaylar — 1D",
        trigger="BÜTÜN adaylarda (28.10, kullanıcı; eskiden ilk dolan) karar bandında (adayın puanı sinyali değiştirecek setuplar, RR ≥ 2) taraf başına 30 çözülmüş, sonra aday aday: lehte WR farkı ≥ 5 puan (TP önce mi; 29.10'a kadar 0.15 R/setup) + iki yarıda aynı yön + tek yönlü p < 0.10 → tek replay → kullanıcıya; < 5 puan RED; arada taraf başına 60'a uzat. Filtre (≥ 0.3 R) adayın eski maddesinde",
        measure="python scripts/score_candidates_stat.py --strategy 1d · adaylar app/score_outcome.CANDIDATES (seans, CISD "
                "gücü, likidite, EQ/SSL, MSS, C1 aralığı, key level yok, C1 TP fitili, IFVG/BPR bölgesi oluşmamış, BPR girişi)",
        md="Skor tablosu yeni adaylar — 1D",
        progress_fn=_p_score_candidates("1d"),
    ),
    WatchItem(
        # 24.10 (kullanici, 1W skor kalemleri incelemesi): 5 yalniz-1W aday eklendi, madde pasiften cikti (onem 3 -> 1).
        key="score_candidates_1w", status="done", started="21.10", onem=1,
        result="(22.11) KAPANDI — 1W-4H STRATEJİSİ KAPATILDI (kullanıcı kararı: 28.09'dan beri 8 haftada 1 sinyal, AUDUSD +0.57R). Ölçüm durdu (yeni 1W setup tespit edilmiyor, config.W1_ENABLED = False); karar verilmeden kapandı.",
        title="Skor tablosu yeni adaylar — 1W",
        trigger="BÜTÜN adaylarda (28.10, kullanıcı; eskiden ilk dolan) karar bandında (adayın puanı sinyali değiştirecek setuplar, RR ≥ 2) taraf başına 30 çözülmüş, sonra aday aday: lehte WR farkı ≥ 5 puan (TP önce mi; 29.10'a kadar 0.15 R/setup) + iki yarıda aynı yön + tek yönlü p < 0.10 → tek replay → kullanıcıya; < 5 puan RED; arada taraf başına 60'a uzat. Filtre (≥ 0.3 R) adayın eski maddesinde. "
                "Sonuç = TP önce mi SL önce mi (24.10, giriş dolmadan TP de TP). 1W'de birikme yavaş (haftada ~10 setup)",
        measure="python scripts/score_candidates_stat.py --strategy 1w · ortak adaylar (seans, CISD gücü, likidite, EQ/SSL, "
                "MSS, C1 aralığı, key level yok, C1 TP fitili, IFVG/BPR bölgesi oluşmamış, BPR girişi) + 24.10 yalnız 1W: haftalık "
                "bias yönde +1 / ters −2, purge fitili ≥ %40 +1, likidite ≥ 1 ATR ötede +1, C2 doji 0 (−1) · /skor-tablosu 1W sekmesi",
        md="Skor tablosu yeni adaylar — 1W",
        progress_fn=_p_score_candidates("1w"),
    ),
    WatchItem(
        key="retest_ifvg", status="open", started="03.10", onem=1,
        title="CISD retest sonrası IFVG — ikinci konfirme mi?",
        trigger="29.11 4H A KARAR (kullanıcı): CISD kalır — 97 setupta CISD +0.07, yalnız rfvg_near −0.11 R/setup. Kalan: "
                "A: 1D'de 30 kapıdan geçmiş (CISD RR ≥ 2) setupta retest sonrası IFVG oluşmuş — yalnız "
                "rfvg_near girişi CISD girişinden ≥ 0.15 R/setup iyiyse 'IFVG'yi bekle' kuralı kullanıcıya (replay "
                "sonrası); B: CISD RR < 2 iken IFVG RR ≥ 2 olan 20 sonuçlanmış giriş — R/işlem işareti",
        measure="python scripts/retest_ifvg_stat.py [--strategy 4h|1d|1w]",
        md="CISD retest sonrası IFVG — ikinci konfirme mi?",
        progress_fn=_p_retest_ifvg,
    ),
    WatchItem(
        key="smt_segment", status="open", started="02.10", onem=1,
        title="SMT +2 — segment bazında (altcoin / BTC-ETH / FX)",
        trigger="24.10 KARAR (kullanıcı, 60 beklenmeden): 4H altcoin SMT +2 → +1; 29.10 KARAR: altcoin +1 → 0 (karar bandında "
                "SMT'li %48 / SMT'siz %69 TP önce, p 0.01, iki yarıda). Sürüyor: FX / BTC-ETH (29.11: 4H FX kapatıldı — FX yalnız 1D'de okunur). "
                "YALNIZ 02.10+ veri: segment × strateji karar bandında (SMT hariç skor 5–6; 4H altcoin 6–6) taraf başına 60 "
                "çözülmüş + iki zaman yarısı aynı yön + tek yönlü p < 0.10: SMT'li ≥ 0.15 R/setup kötüyse o segmentte "
                "puanı kaldırma/düşürme önerisi (önce 'SMT doğru tanımla' sonucuna bakılır); |fark| < 0.15 etkisiz",
        measure="python scripts/score_item_outcome_stat.py  (en alttaki SMT segment bölümü)",
        md="SMT +2 — segment bazında (altcoin / BTC-ETH / FX)",
        progress_fn=_p_smt_segment,
    ),
    WatchItem(
        key="w1_live", status="done", started="28.09", onem=2,
        result="(22.11) KAPANDI — 1W-4H STRATEJİSİ KAPATILDI (kullanıcı kararı: 28.09'dan beri 8 haftada 1 sinyal, AUDUSD +0.57R). Ölçüm durdu (yeni 1W setup tespit edilmiyor, config.W1_ENABLED = False); karar verilmeden kapandı.",
        title="1W-4H stratejisi canlıda (1H-5M'in yerine)",
        trigger="3 kapanan 1W sinyal: no_data yok mu (veri derinliği), kaç setup/sinyal, Cuma kapanışı kaç 1W "
                "işlemi kesti; skor eşiği 6 ve aylık bias +2 için yalnız 'veri birikiyor' notu",
        measure="/radar?tf=1w · /setup-journal?strategy=1w · log: “1w” satırları",
        md="1W-4H stratejisi canlıda (28.09.2026, restart bekliyor, ⏰ 03.10)",
        progress_fn=_p_w1_live,
    ),
    WatchItem(
        key="htf_bonus", status="done", started="28.09", onem=1,
        title="1D bias: hizalı setup'a +2 puan hak ediliyor mu?",
        result="(03.10) KAPANDI, devredildi (kullanıcı onayı): 4H W40 +0.5 → H3 (fark ~0); soru \"1D bias kazananı "
               "seçiyor mu? — 4H / — 1D\" maddelerinde doğru yöntemle sürüyor. Bu maddenin ölçümü hatalıydı: CRT-öncesi "
               "adaylar dahil ve +2 kovası NEUTRAL'da PD dönüşünü de sayıyordu (1D hizalı 47 → doğrusu 21).",
        trigger="03.10.2026: W40'ta (bant 0–6) htf +2 ile htf 0 farkı, TF bazında (4H/1D) × market — 4H W38 +5.8 / "
                "W39 −7.5 (salınım kriptodan); 1H 28.09'da kapandı (W38–39: −0.6 / +5.1, karar dışı); "
                "1D hafta şartsız havuz 50/50 (28.09: 27/36). "
                "Ters (−2) = hard filtre doğru mu da aynı tabloda (4H filtre kripto dışında güçlü); kural IZLEME.md'de",
        measure="python tmp/tmp_htf_bonus_weeks.py  (--md: IZLEME tablosu)",
        md="1D bias: hizalı setup'a +2 puan hak ediliyor mu? (28.09.2026, ⏰ 03.10)",
        progress_fn=_p_htf_bonus,
    ),
    WatchItem(
        key="ws_watchdog", status="open", started="16.09", onem=3,
        title="WS bekçisi — 60 sn veri yoksa yeniden bağlan",
        trigger="Bekçi günde birkaç kez GEREKSİZ tetiklenirse (normal gün 0–1)",
        measure="Dashboard sağlık şeridi → WS kopma sayısı; log'da “60 sn veri yok”",
        md="WS bekçisi — 60 sn veri yoksa yeniden bağlan (canlıya alındı 16.09.2026, `658424e`)",
    ),
    WatchItem(
        key="shadow_stop", status="done", started="14.09",
        title="Dar stop — gölge izleme (4H/1D/1H)",
        trigger="28.09.2026 değerlendirmesi",
        measure="python scripts/stop_width_stat.py · scripts/c1_stop_stat.py · /setup-journal → shadow",
        md="Dar stop — gölge izleme, 4H/1D/1H (14.09.2026 — kapandı 21.09)",
        result="SL purge ucunda KALIYOR (21.09): 162 çözülmüş kazananla eğri monoton düşüyor "
               "(k=1 -0.472 → k=0.75 -0.567) ve tepe k=1.00, ızgaranın kenarında — kazanç varsa daha "
               "GENİŞ stop tarafında. 18.09'un 'tepe 0.75-0.85' okuması (21 kazanan) yanlışlandı. "
               "Gölge kollarında 4H B_0.5'in geçmesi daraltmadan değil eklenen low_rr setuplarından "
               "geliyor; işlem başına R A'nın altında (+0.141 vs +0.168).",
        progress_fn=_p_shadow,
    ),
    WatchItem(
        key="journal_live", status="done", started="14.09", onem=3,
        title="Setup Journal canlıda",
        trigger="2 hafta sonra kapı × sonuç özeti (özellikle “1D bias opposite” satırı)",
        result="ÇALIŞIYOR (28.09): günde ~260–470 satır, flush hatası yalnız 14.09/18.09'da birkaç dakikalık iki "
               "pakette; bias kapısının elediği 452 çözülmüş setup %23 win / −0.48 R (taban %29 / −0.36). "
               "Yan bulgu: Pazartesi evren geçişinde WS aboneliği gitmiyordu (FX 28.09 03:18'den beri kör) — düzeltildi.",
        measure="/setup-journal",
        md="Setup Journal canlıda — izlenecek (commit `c2c9fc2`, restart bekliyor)",
        progress_fn=_p_journal_live,
    ),
    WatchItem(
        key="partial_live", status="done", started="11.09",
        title="Kısmi kâr + bias düzeltmesi canlıda",
        trigger="Kısmi kâr alan işlemlerin dağılımı; bias düzeltmesinin yönlü bias oranına etkisi",
        measure="scripts/partial_vs_be.py · scripts/bias_stat.py (devredildi)",
        md="Kısmi kâr + bias düzeltmesi canlıda (11.09) — izlenecek",
        result="Devredildi (19.09): iki yarısı da sayaçlı maddelere geçti — kısmi kâr "
               "“Kısmi kâr vs BE-only” (17.09), bias “1D bias tahmin karnesi” (18.09).",
    ),
    WatchItem(
        key="be_1d_1h", status="done", started="09.09", onem=1,
        result="(28.09) SORU KALMADI: 1D'de BE + kısmi kâr 11.09'dan beri açık, yeni 1W-4H'te de açık; "
               "1H-5M 28.09'da kapatıldı. 1H geri açılırsa madde yeniden açılır.",
        title="1D/1H'te BE açılsın mı?",
        trigger="4H'te BE @ TP %50 yeterli veri biriktirince karar ver",
        measure="BE tetiklenen işlemlerin kaçı 0R'de kapandı, kaçı TP'ye yürüdü",
        md="6. 1D/1H'te BE açılsın mı?",
        progress_fn=_p_be_1d_1h,
    ),
    WatchItem(
        key="c2_reclaim", status="done", started="09.09",
        result="Ceza −2 → −4 (19.09): zayıf geri dönüş (<%25) win %7.8 / −0.800R, güçlü %37.5 / "
               "−0.152R; eşiğin altına düşen 31 setup 4 win / 20 loss = −15.3R.",
        title="C2 geri dönüş cezası (−2)",
        trigger="Birkaç düzine işlem sonra: ceza alan setuplar gerçekten daha mı kötü",
        measure="python scripts/score_parts_stat.py → “Zayıf C2 geri dönüşü”",
        md="5. C2 geri dönüş cezası (−2) — INJ'yi engellemiyor, dikkat",
        progress_fn=_p_c2_penalty,
    ),
    WatchItem(
        key="trail_90", status="done", started="09.09", onem=1,
        result="(28.09) SORU KALMADI: trail yalnız 1H-5M'de açıktı, strateji 28.09'da kapatıldı; 4H/1D/1W'de "
               "trail kapalı. 1H geri açılırsa madde yeniden açılır.",
        title="Trail arm eşiği %90 — kazananları kesiyor mu?",
        trigger="Trail çıkışlarının ortalama R'si < 1R olursa",
        measure="python scripts/logstat.py → çıkış türü dağılımı",
        md="4. Trail arm eşiği %90 — kazananları kesiyor muydu?",
        progress_fn=_p_trail,
    ),
    WatchItem(
        key="cluster", status="done", started="09.09",
        result="Limit KORUYUCU (19.09): elediği 49 sonuçlanmış setup 12 win / 37 loss = "
               "−18.1R. Gevşetme adayı değil; ayarlar aynen kalıyor. Denetim 01.10: −18R'nin çoğu RR < 2 setuplardan; "
               "RR ≥ 2'de elenenler −0.02 R/işlem (n 36) → 'koruyucu' desteklenmiyor, yeniden izleniyor.",
        title="Kripto küme limiti",
        trigger="Küme limiti kazananları eliyorsa (kapı hunisinde gevşetme adayı)",
        measure="/setup-journal → best_stage = cluster_limit",
        md="3. Kripto küme limiti",
        progress_fn=_p_cluster,
    ),
    WatchItem(
        key="cluster_recheck", status="open", started="01.10", onem=1,
        title="Küme limiti — işlem açılabilir setuplarda kazanan mı eliyor?",
        trigger="4H'te 60 çözülmüş elenen RR ≥ 2 kripto setup (TP önce mi SL önce mi; 29.11): TP önce oranı kapıları "
                "geçenlerden ≥ 5 puan yüksek + p < 0.10 ise gevşetme önerisi (önce tek replay); aksi halde limit kalır",
        measure="/eliminated?tf=4h&market=crypto&days=0 → 'Kume limiti' satırı (aynı hesap) · 1D notta · ⚠️ 03.12'den beri limit "
                "yalnız dolmuş işlemleri sayar, dolum anında elenen satır best_stage = waiting + deleted_reason",
        md="Küme limiti — işlem açılabilir setuplarda kazanan mı eliyor? (başladı 01.10.2026, ⏰ tetik: 60 çözülmüş setup)",
        progress_fn=_p_cluster_recheck,
    ),
    WatchItem(
        key="daily_bias", status="done", started="09.09",
        title="1D bias — bayatlık düzeltmesi",
        trigger="structure ↔ ict ayrışma oranı kalıcı olarak yükselirse",
        measure="python scripts/bias_stat.py (devredildi)",
        md="2. 1D BIAS — bayatlık düzeltmesi",
        result="Devredildi (19.09): ölçümü /logs'un satır sayan metriğine dayanıyordu; "
               "aynı soruyu 1D bias karnesi (bias_journal) 2700+ satırla doğru ölçüyor.",
    ),
    WatchItem(
        key="fixes_general", status="done", started="08.09",
        title="Genel: 08–09.09 motor düzeltmelerinin etkisi",
        trigger="Üretilen waiting sinyal sayısı/kalitesi ve SKIPPED dağılımının değişimi",
        measure="/setup-journal · “Kapı hunisi” maddesi (devredildi)",
        md="1. Genel: 2026-09-08/09 düzeltmelerinin etkisi",
        result="Devredildi (19.09): “SKIPPED dağılımı” sorusunu Setup Journal kapı bazında "
               "ölçüyor; toplu cevabı karara bağlanmış “Kapı hunisi” maddesi verdi (16.09).",
    ),
    WatchItem(
        key="crt60_off", status="open", started="10.09", onem=3,
        title="CRT %60 invalidation KAPATILDI",
        trigger="Breach sonrası fill'le açılan işlemlerin sonucu kötüyse kuralı geri açmayı tartış",
        measure="python scripts/logstat.py → BACKFILL etkisi",
        md="0c. CRT %60 invalidation KAPATILDI (10.09)",
    ),
    WatchItem(
        key="session_align", status="done", started="09.09",
        title="NY-hizalı HTF + seans filtresi + Cuma kapanışı",
        trigger="İlk 20 kapalı kripto-dışı işlem, ya da aynı yönde 3+ korele FX sinyali",
        measure="/signals?market=fx · week_close çıkışlarının R dağılımı",
        md="0. NY-hizalı HTF + seans filtresi + Cuma kapanışı (09.09)",
        result="(21.10) ÇALIŞIYOR, değişiklik yok (kullanıcı onayı): 21 kapalı kripto-dışı işlem +3.7R (+0.18/işlem; kripto 62 "
               "işlem +0.01); Cuma kapanışıyla kapanan işlem 0 (ölçülemedi); aynı yön 3+ korele FX hiç olmadı (en çok 2), "
               "corr_open 39 setup eledi. Pazartesi gap'i 'Hafta boşluğu kapısı'nda.",
        progress_fn=_p_noncrypto,
    ),

    # ---------------- karara baglananlar ----------------
    WatchItem(
        key="gate_funnel", status="done", started="16.09",
        title="Kapı hunisi: eleme kazandırıyor mu?",
        trigger="—", md="Kapı hunisi: eleme kazandırıyor mu? (ilk ölçüm 16.09.2026)",
        result="Eleme ~80R kayıp önlemiş, ~4R kazanç kaçırmış. Gevşetme adayı yalnız low_rr ve cluster_limit.",
    ),
    WatchItem(
        key="limit_vs_market", status="done", started="14.09",
        title="1D limit vs market giriş",
        trigger="—", md="1D limit vs market giriş (14.09) — limit korunur",
        result="Limit + purge SL korunur; market girişi kaybı 124 → 183'e çıkarıyordu. Dar stop fikri kapandı.",
    ),
    WatchItem(
        key="funnel_1d", status="done", started="14.09",
        title="1D sinyal hunisi — geçen hafta neden sinyal az?",
        trigger="—", md="1D sinyal hunisi (13–14.09) — geçen hafta neden sinyal az? (26 sembol, FX dahil)",
        result="Sinyal azlığı kural değişiklikleri + kesintilerle açıklandı; huni taban değerlerinin içinde.",
    ),
    WatchItem(
        key="partial_replay_4h", status="done", started="11.09",
        title="Kısmi kâr — 4H replay",
        trigger="Kurallar değişirse replay yeniden koşulmalı",
        md="Kısmi kâr — 4H replay (11.09): getiri gerekçesi yok; eski 4H replay fazla iyimserdi",
        result="Getiri gerekçesi yok (+0.06R/işlem, sıfırı içeriyor). Uygulanırsa gerekçe psikolojik/risk tercihi.",
    ),
    WatchItem(
        key="partial_replay_1d", status="done", started="11.09",
        title="Kısmi kâr — 1D replay",
        trigger="1D kuralları değişirse replay yeniden koşulmalı",
        md="Kısmi kâr — 1D replay (11.09): yarı kâr + BE getiriyi değiştirmiyor",
        result="Yarı kâr + BE getiriyi değiştirmiyor; kazanma oranı yükseliyor, büyük kazançlar yarılanıyor.",
    ),
    WatchItem(
        key="long_filter", status="done", started="10.09",
        title="4H kripto LONG kayıp serisi — filtre araması",
        trigger="—", md="0e. 4H kripto LONG kayıp serisi — replay + örneklem dışı doğrulama: FİLTRE YOK (10.09)",
        result="Hiçbir filtre eklenmedi: in-sample güçlü görünen kesitler örneklem dışında tutmadı.",
    ),
    WatchItem(
        key="ghost", status="done", started="10.09",
        title="Hayalet işlemler — tespit ve düzeltme",
        trigger="Log'da aynı saniyede FILLED + CLOSED görülürse",
        md="0d. Hayalet işlemler — tespit ve düzeltme (10.09)",
        result="Üç koruma eklendi (kayıt zamanı / C2 zamanı / STALE FILL); izole DB'de 11/11 test geçti.",
    ),
    WatchItem(
        key="c2_doji_4h", status="done", started="02.11",
        title="4H C2 doji filtresi",
        trigger="/eliminated c2_doji satırı ≥ 30 çözülmüşte 'Kazanç kesiyor' derse geri aç",
        md="4H C2 doji filtresi (02.11.2026 — kullanıcı kararı, restart bekliyor)", measure="/eliminated (c2_doji)",
        result="(02.11) 4H'te kapanmış doji C2 CRT sayılmaz — Journal TP önce %42.5 vs %58.6, gerçek sinyaller 3 TP / 10 SL.",
        onem=1,
    ),
    WatchItem(
        key="ifvg_fallback", status="done", started="09.09",
        title="IFVG fallback — ölçüldü, YAPILMADI",
        trigger="CISD RR'si ≥ 2.0 olan bir setup IFVG yüzünden kaçarsa maddeyi geri aç",
        md="0b. IFVG fallback — ölçüldü, YAPILMADI (09.09)",
        result="Yapılmadı; gerekçe ölçüme dayanıyor. IFVG-RR koruması sorunun çoğunu zaten çözdü.",
    ),
    WatchItem(
        key="sd_measure", status="open", started="03.11", onem=1, group="sd",
        title="Supply/Demand 4H — ölçüm modu: hangi bölge kazanıyor?",
        trigger="kapıyı geçen (sd_ready) 100 çözülmüş bölge (TP önce mi): WR ≥ %50 ve taze/test edilmiş, devam/dönüş "
                "dilimlerinde fark ≥ 5 puan okunur → canlı sinyal (hangi dilimle, hangi evrende) kararı kullanıcıya; "
                "WR < %40 ise eşikler (leg-out ATR, base, tazelik) gözden geçirilir",
        measure="/setup-journal?tf=sd (özet) · /radar?tf=sd · python tmp/tmp_sd_check.py",
        md="Supply/Demand 4H — ölçüm modu (03.11.2026)",
        progress_fn=_p_sd_outcomes,
    ),
    WatchItem(
        key="sd1h_measure", status="open", started="03.11", onem=1, group="sd",
        title="Supply/Demand 1H — ölçüm modu: hangi bölge kazanıyor?",
        trigger="kapıyı geçen (sd_ready) 100 çözülmüş 1H bölgesi (TP önce mi); kural 4H maddesiyle aynı — 4H ile kıyas "
                "(WR, dilimler) canlıya hangisinin alınacağını söyler",
        measure="/setup-journal?tf=sd1h · /radar?tf=sd1h · python tmp/tmp_sd_check.py",
        md="Supply/Demand 1H — ölçüm modu (03.11.2026)",
        progress_fn=_p_sd1h_outcomes,
    ),
    WatchItem(
        key="sd_entry_model", status="done", started="03.11", onem=1, group="sd",
        result="(05.11) KULLANICI KARARI (tetik dolmadan): 4H ve 1H'te ana giriş LTF onay + retest — limit kayıplarının çoğu CHOCH'tan "
               "önce stop (4H limit 5 TP / 20 SL −7,8R, onay 5 / 3 +11,6R; 1H limit −9,0R, onay −1,0R); örneklem ~5–6 bağımsız olay. "
               "Bölge limiti ölçüm kolu olarak sürüyor (Signals 'Zone limit').",
        title="S/D giriş: limit (proximal / %50 / distal) mi, 15m CHOCH + retest mi?",
        trigger="iki kolu da çözülmüş 60 bölge: onay kolu R/işlemde ≥ +0,15 ileride VE kaçırdığı (retest gelmeyen) bölgeler "
                "hesaba katılınca toplam R de ileride VE iki yarıda aynı yön → canlıda onaylı giriş; aksi halde limit",
        measure="/sd-signals CONFIRM sütunu · /izleme tablosu (Journal entries.sdc)",
        md="S/D giriş: limit mi, 15m CHOCH + retest mi? (03.11.2026)",
        progress_fn=_p_sd_entry_model,
    ),
    WatchItem(
        key="sd_htf_sweep_gate_sd", status="open", started="06.11", onem=1, group="sd", pinned=True,
        title="S/D: HTF sweep hard filtre mi? — 4H",
        trigger="taraf başına 30 çözülmüş (ana giriş = LTF onay): kriteri taşımayan tarafın WR'si ≥ 10 puan geride VE iki zaman yarısında aynı yön VE tek yönlü p < 0,10 → hard filtre; 5–10 puan → skor kalemi (+2); < 5 puan → yalnız etiket",
        measure="/sd-izleme tablosu (Journal features.sweep × entries.sdc)",
        md="S/D: HTF sweep ve HTF MSS hard filtre mi? (06.11.2026)",
        progress_fn=_sd_htf_gate_fn("sd", "sweep", "HTF sweep"),
    ),
    WatchItem(
        key="sd_htf_sweep_gate_sd1h", status="open", started="06.11", onem=1, group="sd", pinned=True,
        title="S/D: HTF sweep hard filtre mi? — 1H",
        trigger="taraf başına 30 çözülmüş (ana giriş = LTF onay): kriteri taşımayan tarafın WR'si ≥ 10 puan geride VE iki zaman yarısında aynı yön VE tek yönlü p < 0,10 → hard filtre; 5–10 puan → skor kalemi (+2); < 5 puan → yalnız etiket",
        measure="/sd-izleme tablosu (Journal features.sweep × entries.sdc)",
        md="S/D: HTF sweep ve HTF MSS hard filtre mi? (06.11.2026)",
        progress_fn=_sd_htf_gate_fn("sd1h", "sweep", "HTF sweep"),
    ),
    WatchItem(
        key="sd_htf_mss_gate_sd", status="open", started="06.11", onem=1, group="sd", pinned=True,
        title="S/D: HTF MSS hard filtre mi? — 4H",
        trigger="taraf başına 30 çözülmüş (ana giriş = LTF onay): kriteri taşımayan tarafın WR'si ≥ 10 puan geride VE iki zaman yarısında aynı yön VE tek yönlü p < 0,10 → hard filtre; 5–10 puan → skor kalemi (+2); < 5 puan → yalnız etiket",
        measure="/sd-izleme tablosu (Journal features.mss × entries.sdc)",
        md="S/D: HTF sweep ve HTF MSS hard filtre mi? (06.11.2026)",
        progress_fn=_sd_htf_gate_fn("sd", "mss", "HTF MSS"),
    ),
    WatchItem(
        key="sd_htf_mss_gate_sd1h", status="open", started="06.11", onem=1, group="sd", pinned=True,
        title="S/D: HTF MSS hard filtre mi? — 1H",
        trigger="taraf başına 30 çözülmüş (ana giriş = LTF onay): kriteri taşımayan tarafın WR'si ≥ 10 puan geride VE iki zaman yarısında aynı yön VE tek yönlü p < 0,10 → hard filtre; 5–10 puan → skor kalemi (+2); < 5 puan → yalnız etiket",
        measure="/sd-izleme tablosu (Journal features.mss × entries.sdc)",
        md="S/D: HTF sweep ve HTF MSS hard filtre mi? (06.11.2026)",
        progress_fn=_sd_htf_gate_fn("sd1h", "mss", "HTF MSS"),
    ),
    WatchItem(
        key="sd_disp_fvg_sd", status="open", started="06.11", onem=1, group="sd",
        title="S/D LTF giriş: ilk dolan aday mı, displacement + yalnız FVG retest mi? — 4H",
        trigger="B kolu (displacement ≥ 1 + FVG) 30 işlem: aynı CHOCH'lu setuplarda B R/setup'ta A'dan ≥ +0,15 ileride VE iki yarıda "
                "aynı yön → ana giriş B; aksi halde bugünkü kalır (FVG oluşmayan dönüşte B işlem açmaz, kayıp R'ye 0 olarak girer)",
        measure="/sd-izleme tablosu (Journal entries.sdc: disp, vars.fvg, rt)",
        md="S/D LTF giriş: displacement + yalnız FVG retest mi? (06.11.2026)",
        progress_fn=_sd_disp_fvg_fn("sd"),
    ),
    WatchItem(
        key="sd_disp_fvg_sd1h", status="open", started="06.11", onem=1, group="sd",
        title="S/D LTF giriş: ilk dolan aday mı, displacement + yalnız FVG retest mi? — 1H",
        trigger="B kolu (displacement ≥ 1 + FVG) 30 işlem: aynı CHOCH'lu setuplarda B R/setup'ta A'dan ≥ +0,15 ileride VE iki yarıda "
                "aynı yön → ana giriş B; aksi halde bugünkü kalır (FVG oluşmayan dönüşte B işlem açmaz, kayıp R'ye 0 olarak girer)",
        measure="/sd-izleme tablosu (Journal entries.sdc: disp, vars.fvg, rt)",
        md="S/D LTF giriş: displacement + yalnız FVG retest mi? (06.11.2026)",
        progress_fn=_sd_disp_fvg_fn("sd1h"),
    ),
    WatchItem(
        key="sd_stop_be_sd", status="open", started="06.11", onem=1, group="sd",
        title="S/D LTF onay stopu: dip stopu mu, bölge stopu mu, BE mi? — 4H",
        trigger="30 çözülmüş onay işlemi: bir kol (bölge stopu / +1R'de BE / %50'de BE) R/işlemde bugünküden ≥ +0,15 ileride VE "
                "iki yarıda aynı yön → ana işlemin stopu / yönetimi o kol olur; aksi halde dip − %10 stop kalır",
        measure="/sd-izleme tablosu (Journal entries.sdc.sh)",
        md="S/D LTF onay stopu: dip stopu mu, bölge stopu mu, BE mi? (06.11.2026)",
        progress_fn=_sd_stop_be_fn("sd"),
    ),
    WatchItem(
        key="sd_stop_be_sd1h", status="open", started="06.11", onem=1, group="sd",
        title="S/D LTF onay stopu: dip stopu mu, bölge stopu mu, BE mi? — 1H",
        trigger="30 çözülmüş onay işlemi: bir kol (bölge stopu / +1R'de BE / %50'de BE) R/işlemde bugünküden ≥ +0,15 ileride VE "
                "iki yarıda aynı yön → ana işlemin stopu / yönetimi o kol olur; aksi halde dip − %10 stop kalır",
        measure="/sd-izleme tablosu (Journal entries.sdc.sh)",
        md="S/D LTF onay stopu: dip stopu mu, bölge stopu mu, BE mi? (06.11.2026)",
        progress_fn=_sd_stop_be_fn("sd1h"),
    ),
    WatchItem(
        key="sd_score_items", status="open", started="04.11", onem=2, group="sd", continuous=True,
        title="S/D skor kalemleri — hangisi kazananı ayırıyor?",
        trigger="sürekli; 100 çözülmüş bölgede kalem başına taraf ≥ 20 olunca tablo yeniden kurulur (puan sadece ayıran kaleme)",
        measure="/sd-izleme tablosu (Journal parts_at_levels / features_at_levels)",
        md="S/D skor kalemleri — hangisi kazananı ayırıyor? (04.11.2026)",
        progress_fn=_p_sd_score_items,
    ),
    WatchItem(
        key="sd_target_model", status="done", started="05.11", onem=1, group="sd",
        result="(22.11) EN YAKIN ENGEL KALIR (kullanıcı onayı): karşı S/D bölgesi her TF'de çok geride — 4H 1 TP / 33 SL −0,92, 1H −0,22 / −0,00, 15m −0,20 / +0,01 R/işlem.",
        title="S/D hedef: en yakın engel mi, karşı S/D bölgesi mi?",
        trigger="iki kolu da çözülmüş 60 bölge: karşı-bölge kolu R/işlemde ≥ +0,15 ileride VE iki yarıda aynı yön → hedef karşı bölge "
                "(bölge yoksa bugünkü kural); aksi halde en yakın engel kalır",
        measure="/sd-izleme tablosu (Journal entries.tpz, features.tp_zone)",
        md="S/D hedef: en yakın engel mi, karşı S/D bölgesi mi? (05.11.2026)",
        progress_fn=_p_sd_target_model,
    ),
    WatchItem(
        key="sd_near_legout", status="open", started="05.11", onem=1, group="sd",
        title="S/D çıkış mumu: gövdesi 0,8–1 ATR olan yakın kaçan bölgeler de çalışıyor mu?",
        trigger="4H'te yakın kaçan bölge (sd_near) 30 çözülmüş: WR'si ana kuralınkinden en fazla 5 puan geride VE iki yarıda aynı "
                "→ çıkış gövdesi eşiği 0,8 ATR'ye iner; 10 puandan fazla gerideyse 1 ATR kalır",
        measure="/sd-izleme tablosu (Journal best_stage sd_near / sd_ready)",
        md="S/D çıkış mumu gövdesi — 0,8–1 ATR yakın kaçan bölgeler (05.11.2026)",
        progress_fn=_p_sd_near,
    ),
    WatchItem(
        key="sd_slow_legout", status="done", started="10.11", onem=1, group="sd",
        result="(22.11) ÖLÇÜM KOLU KALIR (kullanıcı onayı): 4H+1H yavaş çıkış WR %35 / ana %29 ama yarılarda tutmuyor (1. yarı %28 / %34 — 6 puan geride, 2. yarı %39 / %30); 15m %30 / %30, yarılar ters. Gövde şartı kalkmaz.",
        title="S/D yavaş çıkışlı base: tek mumu 1 ATR olmayan ama 3 mumda ≥ 2 ATR giden bölgeler de çalışıyor mu?",
        trigger="4H + 1H'te yavaş çıkışlı bölge (sd_slow) 30 çözülmüş: WR'si ana kuralınkinden en fazla 5 puan geride VE iki yarıda aynı "
                "→ çıkış mumu gövde şartı kalkar (3 mumda ≥ 2 ATR yeter); 10 puandan fazla gerideyse ölçüm kolu kalır",
        measure="/sd-izleme tablosu (Journal best_stage sd_slow / sd_ready, features.slow)",
        md="S/D yavaş çıkışlı base — tek mum gövdesi yok, 3 mumda ≥ 2 ATR (10.11.2026)",
        progress_fn=_p_sd_slow,
    ),
    WatchItem(
        key="sd_origin_4h", status="open", started="10.11", onem=1, group="sd",
        title="S/D: hareketi başlatan base mi, ara duraklama mı? — 4H",
        trigger="taraf başına 30 çözülmüş (bölge limiti): origin bölgelerin WR'si ara duraklamadan ≥ 10 puan iyi VE iki yarıda aynı → "
                "origin skor kalemi / kapı adayı (karar kullanıcıda); fark yoksa ölçüm kalır",
        measure="/sd-izleme tablosu (Journal features.origin / origin_bars; S/D Skor Tablosu aday satırı)",
        md="S/D: hareketi başlatan base mi, ara duraklama mı? (10.11.2026)",
        progress_fn=_p_sd_origin,
    ),
    WatchItem(
        key="sd_origin_1h", status="done", started="10.11", onem=1, group="sd",
        result="(22.11) FARK YOK, ÖLÇÜM KALIR (kullanıcı onayı): 1H origin %32 (31) / ara duraklama %32 (243).",
        title="S/D: hareketi başlatan base mi, ara duraklama mı? — 1H",
        trigger="taraf başına 30 çözülmüş (bölge limiti): origin bölgelerin WR'si ara duraklamadan ≥ 10 puan iyi VE iki yarıda aynı → "
                "origin skor kalemi / kapı adayı (karar kullanıcıda); fark yoksa ölçüm kalır",
        measure="/sd-izleme tablosu (Journal features.origin / origin_bars; S/D Skor Tablosu aday satırı)",
        md="S/D: hareketi başlatan base mi, ara duraklama mı? (10.11.2026)",
        progress_fn=_p_sd1h_origin,
    ),
    WatchItem(
        key="sd_origin_15m", status="open", started="10.11", onem=2, group="sd",
        title="S/D: hareketi başlatan base mi, ara duraklama mı? — 15m",
        trigger="taraf başına 30 çözülmüş (bölge limiti): origin bölgelerin WR'si ara duraklamadan ≥ 10 puan iyi VE iki yarıda aynı → "
                "origin skor kalemi / kapı adayı (karar kullanıcıda); fark yoksa ölçüm kalır",
        measure="/sd-izleme tablosu (Journal features.origin / origin_bars; S/D Skor Tablosu aday satırı)",
        md="S/D: hareketi başlatan base mi, ara duraklama mı? (10.11.2026)",
        progress_fn=_p_sd15m_origin,
    ),
    WatchItem(
        key="sd_disp_4h", status="open", started="10.11", onem=1, group="sd",
        title="S/D displacement (devam eden çıkış) bölgeler daha mı iyi tutuyor? — 4H",
        trigger="displacement tarafı başına 30 çözülmüş (bölge limiti): displacement bölgelerin WR'si ≥ 10 puan iyi VE iki yarıda aynı → "
                "skor kalemi / kapı adayı (karar kullanıcıda); fark yoksa ya da tersse ölçüm kalır (sert çıkış bugüne kadar kötüydü)",
        measure="/sd-izleme tablosu (Journal features.disp / legout_bars_big / legout_retrace / touch_lag; S/D Skor Tablosu aday satırları)",
        md="S/D displacement — devam eden çıkış: 2+ büyük mum + FVG + geri alma < %50 (10.11.2026)",
        progress_fn=_p_sd_disp,
    ),
    WatchItem(
        key="sd_disp_1h", status="open", started="10.11", onem=1, group="sd",
        title="S/D displacement (devam eden çıkış) bölgeler daha mı iyi tutuyor? — 1H",
        trigger="displacement tarafı başına 30 çözülmüş (bölge limiti): displacement bölgelerin WR'si ≥ 10 puan iyi VE iki yarıda aynı → "
                "skor kalemi / kapı adayı (karar kullanıcıda); fark yoksa ya da tersse ölçüm kalır (sert çıkış bugüne kadar kötüydü)",
        measure="/sd-izleme tablosu (Journal features.disp / legout_bars_big / legout_retrace / touch_lag; S/D Skor Tablosu aday satırları)",
        md="S/D displacement — devam eden çıkış: 2+ büyük mum + FVG + geri alma < %50 (10.11.2026)",
        progress_fn=_p_sd1h_disp,
    ),
    WatchItem(
        key="sd_disp_15m", status="open", started="10.11", onem=2, group="sd",
        title="S/D displacement (devam eden çıkış) bölgeler daha mı iyi tutuyor? — 15m",
        trigger="displacement tarafı başına 30 çözülmüş (bölge limiti): displacement bölgelerin WR'si ≥ 10 puan iyi VE iki yarıda aynı → "
                "skor kalemi / kapı adayı (karar kullanıcıda); fark yoksa ya da tersse ölçüm kalır (sert çıkış bugüne kadar kötüydü)",
        measure="/sd-izleme tablosu (Journal features.disp / legout_bars_big / legout_retrace / touch_lag; S/D Skor Tablosu aday satırları)",
        md="S/D displacement — devam eden çıkış: 2+ büyük mum + FVG + geri alma < %50 (10.11.2026)",
        progress_fn=_p_sd15m_disp,
    ),
    WatchItem(
        key="sd_plan_0611", status="done", started="06.11", onem=1, group="sd",
        result="(22.11) YENİ PLAN KALIR (kullanıcı onayı): 15m yeni +0,04 / eski +0,03 R/işlem (iki yarıda da aynı), geride değil; 4H/1H bölge limiti bilgi (+0,15 / +0,20, +0,04 / +0,07).",
        title="S/D planı 06.11 — 1,75 ATR stop + 2R TP tabanı eskisine göre tuttu mu?",
        trigger="15m'de iki plan da çözülmüş 30 bölge: yeni plan R/işlemde eskiden ≥ 0,15 geride VE iki yarıda aynı yön → eski plana "
                "(1,5 ATR + ilk RR ≥ 2 engel) dönüş; aksi halde yeni plan kalır. 4H/1H bölge limiti satırları bilgi (ana işlem LTF onay kolu)",
        measure="/sd-izleme tablosu (Journal shadow k=1 ↔ shadow.old)",
        md="S/D planı 06.11 — 1,75 ATR stop + 2R TP tabanı (06.11.2026)",
        progress_fn=_p_sd_plan_0611,
    ),
    WatchItem(
        key="sd_zone_wick", status="done", started="07.11", onem=1, group="sd",
        result="(09.11) KULLANICI KARARI (tetik dolmadan): bölge sınırı fitil-fitil — proximal base'in karşı fitili; giriş, dokunuş / "
               "tazelik ve plan bu kenardan, tespit aynı. Eski gövde kenarı Journal varyantı `zone_body` (tablo ölçmeye devam ediyor). "
               "İlk okuma: çözülen 19 bölgede iki giriş aynı sonucu verdi.",
        title="S/D bölge sınırı: gövde-fitil mi, fitil-fitil (bütün base mumu) mu?",
        trigger="15m'de iki giriş arası ≥ 0,25 ATR olan, iki girişi de çözülmüş 30 bölge: fitil-fitil R/bölgede gövde-fitilden ≥ 0,15 "
                "önde VE iki yarıda aynı yön → proximal base'in karşı fitili olur (giriş + çizim); aksi halde bugünkü kural kalır. "
                "4H/1H satırları bilgi (ana işlem LTF onay kolu)",
        measure="/sd-izleme tablosu (Journal entries chosen ↔ zone_wick)",
        md="S/D bölge sınırı: gövde-fitil mi, fitil-fitil mi? (07.11.2026)",
        progress_fn=_p_sd_zone_wick,
    ),
    WatchItem(
        key="sd_mid_entry", status="done", started="09.11", onem=1, group="sd",
        result="(22.11) ORTA NOKTA KALIR (kullanıcı onayı): 15m orta nokta −0,06 / kenar −0,06 R/bölge (iki yarıda aynı), geride değil.",
        title="S/D büyük bölgede orta nokta girişi — kenardan iyi mi?",
        trigger="15m'de bölge ≥ 1,25 ATR, iki girişi de çözülmüş 30 bölge: orta nokta R/bölgede kenardan ≥ 0,15 geride VE iki yarıda "
                "aynı yön → giriş kenara döner (MID_ENTRY_MIN_ATR = None) ya da eşik büyür; aksi halde kalır. 4H/1H bilgi",
        measure="/sd-izleme tablosu (Journal entries chosen = orta ↔ zone_wick = kenar, features.entry_kind = mid)",
        md="S/D büyük bölgede orta nokta girişi (09.11.2026)",
        progress_fn=_p_sd_mid_entry,
    ),
    WatchItem(
        key="sd_sweep_gate", status="done", started="07.11", onem=1, group="sd",
        result="(22.11) Sweep şartı KALDIRILDI (kullanıcı kararı, 4H + 1H, altcoin dahil) — replay 10.11–22.11 (FX hariç): 1H bugünkü "
               "kural 4 işlem −0,6R, sweep'siz 35 işlem 25 TP / 10 SL +56R, iki yarıda artı (33'ü altcoin, 13.11 tek hareket +28,6R); "
               "4H 0 → 5 işlem +2,1R. sd_confirm.SWEEP_CHOCH = False, geçersizlik kuralı aynen.",
        title="S/D LTF sweep şartı: sweep olmadan elenen bölgeler kazanan mı?",
        trigger="4H + 1H'te sweep'siz elenen, sonucu belli 30 bölge: bölge limiti R/bölgede sweep gelenlerden ≥ 0,15 önde VE iki yarıda "
                "aynı yön → sweep şartı gevşetilir (etikete döner); aksi halde şart kalır",
        measure="/sd-izleme tablosu (Journal entries.sdc o = no_sweep ↔ sw_lv; sonuç satır outcome = bölge limiti)",
        md="S/D LTF sweep + CHOCH yeniden tanımı (07.11.2026)",
        progress_fn=_p_sd_sweep_gate,
    ),
    WatchItem(
        key="sd_nosweep_live", status="open", started="22.11", onem=2, group="sd",
        title="S/D LTF onay kolu sweep şartsız canlıda — tuttu mu?",
        trigger="1H 30 + 4H 15 çözülmüş onay kolu işlemi (levels_at ≥ 23.11): R/işlem > 0 VE iki yarıda artı → kalır; 1H'te "
                "artı yalnız altcoinden geliyorsa altcoin sorusu ayrıca açılır; eksi → sweep şartını geri alma kararı",
        measure="/sd-izleme tablosu (Journal entries.sdc, sd_confirm.final_r)",
        md="S/D LTF sweep + CHOCH yeniden tanımı (07.11.2026)",
        progress_fn=_p_sd_nosweep_live,
    ),
    WatchItem(
        key="sd15m_filter_live", status="open", started="22.11", onem=2, group="sd",
        title="S/D 15m skor ≥ 4 + base ≤ 3 filtresi canlıda — tuttu mu?",
        trigger="levels_at ≥ 23.11: geçen 100 + elenen 30 çözülmüş — elenenin WR'si geçenden ≥ 5 puan geride VE R/işlemi düşük, iki yarıda "
                "aynı yön → filtre kalır; aksi halde eşik / base kuralı yeniden açılır",
        measure="/sd-izleme tablosu (Journal sd15m best_stage sd_ready / sd_low_score / sd_long_base)",
        md="S/D 15m: WR'yi ne ayırıyor — skor filtresi? (22.11.2026)",
        progress_fn=_p_sd15m_filter_live,
    ),
    WatchItem(
        key="sd_partial_be", status="done", started="07.11", onem=1, group="sd",
        result="(22.11) DÜZ TP/SL KALIR (kullanıcı onayı): 445 işlemde kısmi + BE +0,02 / düz +0,05 R/işlem — önde değil.",
        title="S/D 15m: TP yolunun %50'sinde yarısı kapansın + kalan BE mi?",
        trigger="150 sonuçlanmış 15m işlem: kısmi + BE R/işlemde düz TP/SL'den ≥ 0,15 önde VE iki yarıda aynı yön → 15m'de açılır; "
                "aksi halde düz TP/SL kalır (07.11 ilk okuma 73 işlemde −0,12 geride)",
        measure="/sd-izleme tablosu (Journal shadow k=1 pa / cur)",
        md="S/D 15m: %50 kısmi kâr + BE mi? (07.11.2026)",
        progress_fn=_p_sd_partial_be,
    ),
    WatchItem(
        key="sd_pd_compare", status="done", started="07.11", onem=1, group="sd",
        result="(22.11) İKİ TANIM DA AYIRMIYOR (kullanıcı onayı): 'uygun' grup 72 mumda %28 / %32, swing aralığında %28 / %32 — rozet değişmez, puan adayı değil.",
        title="S/D premium / discount: son 72 mum mu, swing aralığı mı?",
        trigger="swing aralığı tanımında uygun / uygun değil gruplarının her biri 30 çözülmüş: hangi tanımda uygun − uygun değil WR farkı "
                "daha büyük VE iki yarıda aynı yön → rozet o tanıma geçer; ikisi de ≥ 10 puan ayırırsa puan kalemi adayı",
        measure="/sd-izleme tablosu (features pd_ok ↔ pd_ok_sw)",
        md="S/D premium / discount: 72 mum mu, swing aralığı mı? (07.11.2026)",
        progress_fn=_p_sd_pd_compare,
    ),
    WatchItem(
        key="sd_near_obstacle", status="open", started="06.11", onem=1, group="sd",
        title="S/D: en yakın engel RR < 1 veriyorsa bölge setup sayılmasın mı?",
        trigger="15m'de en yakın engeli RR < 1 olan 30 çözülmüş bölge: bu grup R/işlemde diğerlerinden ≥ 0,15 geride VE iki yarıda aynı yön "
                "→ bu bölgeler setup sayılmaz (kapı); aksi halde engel atlanmaya devam eder (04.11 kuralı). 4H/1H onay kolu bilgi",
        measure="/sd-izleme tablosu (Journal features_at_levels.obst_rr)",
        md="S/D: en yakın engel RR < 1 — setup sayılsın mı? (06.11.2026)",
        progress_fn=_p_sd_near_obstacle,
    ),
    WatchItem(
        key="be_1r_4h", status="open", started="22.11", onem=1,
        title="4H +1R BE canlıda — kayıpları kurtarıyor mu, kazanan kesiyor mu?",
        trigger="kuraldan sonra 30 kapanan 4H işlem: R/işlem 22.11 öncesi 4H'ten (93 işlem −0,02) iyi değilse VE '+1R'de BE 0R' "
                "kapananların çoğu sonra TP'ye gittiyse → +1R tetiği kalkar (BE yine TP yolunun %50'si); kullanıcı ayrıca takip ediyor",
        measure="Dashboard 4H kartları · bu sayaç (signals: exit_reason='be' + partial_size boş = +1R'de BE 0R)",
        md="4H +1R BE canlıda (22.11.2026, kullanıcı kararı)",
        progress_fn=_p_be_1r,
    ),
    WatchItem(
        key="reclaim_4h_plus1", status="open", started="29.11", onem=2,
        title="4H güçlü C2 dönüşü +1 canlıda — eşiği geçirdiği setuplar dolunca kazanıyor mu?",
        trigger="+1 ile eşiği geçip dolan 15 kapanan 4H işlem: R/işlem diğer 29.11 sonrası 4H işlemlerinden 0,3 R'den fazla "
                "kötüyse → +1 geri alınır (tavan 10 kalır); değilse kalır. Journal'da 34 eklenen setupun 29'u dolmadan TP "
                "(girişe medyan 2,2R uzak), dolan 5: 1 TP / 4 SL — bugünkü sinyallerle aynı %20",
        measure="bu sayaç (signals × setup_journal.score_parts: reclaim = +1 ve raw − 1 < 6) · /skor-tablosu 4H \"C2 dönüşü\"",
        md="4H skor tablosu: SMT 0 + güçlü C2 dönüşü +1, 4H/1D tavan 10 (29.11.2026, kullanıcı kararı)",
        progress_fn=_p_reclaim_4h,
    ),
    WatchItem(
        key="sd_stop_width", status="done", started="03.11", onem=1, group="sd",
        result="(06.11) KULLANICI KARARIYLA KAPANDI, tetik dolmadan: ana stop 1,5 → 1,75 ATR + en yakın engel RR < 2 ise TP = 2R "
               "(EURJPY 15m SHORT 06.11 09:45 TSİ: stop tepeyi 0,55 pip geçti, sonra TP; hedef zaten süpürülmüş swing'di). O gün "
               "15m'de aynı TP ile 2,0 ATR gölgesi 56 işlemde R/işlem +0,24 → +0,11 idi (karar aleyhine). Doğrulama: 'S/D planı "
               "06.11 — 1,75 ATR stop + 2R TP tabanı eskisine göre tuttu mu?'",
        title="S/D stop genişliği — 1,5 ATR mı, 1,0 / 2,0 ATR mı, bölge stopu mu, yakın tepe/dibin ötesi mi?",
        trigger="ana stop (1,5 ATR) 60 çözülmüş; aynı setuplarda 1,0 ATR / 2,0 ATR / bölge stopu / yakın tepe-dip ötesi gölgesi R/işlemde ≥ +0,15 ileride VE "
                "iki yarıda aynı yönde → ana stop o kurala; aksi halde 1,5 ATR kalır (ATR pariteye göre ölçeklenir, ayrı çarpan yok)",
        measure="/izleme tablosu (Journal shadow k=1 / 0.667 / 1.333) · python tmp/tmp_sd_check.py",
        md="S/D stop genişliği — 1,5 ATR taban mı, 1,0 / 2,0 ATR mı? (03.11.2026)",
        progress_fn=_p_sd_stop_width,
    ),
    WatchItem(
        key="bos_fvg_entry", status="done", started="02.12", onem=1,
        result="(02.12) GİRİŞ AYNI KALIR: 4H'te fark yok (186 setup, en iyi kol +0,014 R/setup; işlem 122 → 16, medyan RR 3,1 → 1,1), "
               "1D'de belirgin kötü (−0,24). TP seçenekleri de ölçüldü (LTF swing, sabit 2,5R / 3R): hiçbiri kuralı geçmedi, TP aynı kalır. "
               "Gerçek sinyaller eklenince (4H 227 setup) düz +0,06 R/setup (p 0,26), BE kuralıyla fark sıfır. "
               "BOS sonrası başka girişler, düşük RR'de sabit R ve SL → FVG ucu da geçmedi",
        title="BOS sonrası FVG girişi — retest'ten sonra yapı kırılımını beklemek daha mı iyi?",
        trigger="tek seferlik mum oynatması: bir kol bugünkü girişten ≥ +0,15 R/setup iyi + iki yarıda artı + p < 0,025 → canlı ölçüm önerisi",
        measure="python tmp/tmp_bos_fvg_replay.py tmp/bos_data",
        md="BOS sonrası FVG girişi — retest'ten sonra yapı kırılımını beklemek (02.12.2026, kullanıcı; ÖNCEDEN YAZILDI)",
    ),
    WatchItem(
        key="bos_fresh", status="open", started="02.12", onem=1,
        title="BOS girişi taze setuplarda (işleme dönmeyenler dahil) — bugünkü girişi geçiyor mu?",
        trigger=f"03.12 sonrası {_BOS_FRESH_TARGET} olgunlaşmış 4H setup (~500 kullanılabilir) → mumları sorup indir, üç sabit kolu oku "
                "(FVG ucu, BOS seviyesi, bacağın %50'si): ≥ +0,15 R/setup + iki yarı artı + p < 0,008 + kapı geçmişte ≥ 0",
        measure="python tmp/tmp_bos_fvg_download.py tmp/bos_data2 2026-11-20 (önce sor) → python tmp/tmp_bos_entry_alts.py tmp/bos_data2 --since 2026-12-03",
        md="BOS girişi taze setuplarda — işleme dönmeyenler dahil (02.12.2026, kullanıcı; ÖNCEDEN YAZILDI)",
        progress_fn=_p_bos_fresh,
    ),
    WatchItem(
        key="chs_live", status="done", started="06.12", onem=1,
        result="(09.12) Kullanıcı kararı: CHS kapatıldı, kullanılmayacak — veri beklenmeden. Ölçüm durdu (market_data çağrısı "
               "yorumda, chs_scanner.CHS_ENABLED = False), /chs Dashboard'a yönlenir; chs_signals tablosu DB'de duruyor.",
        title="CHS (CHoCH + sweep + FVG) canlıda — 1D EMA20 yönündeki işlemler artıda mı?",
        trigger="1D EMA20 uyumlu 60 canlı (backfill hariç) çözülmüş işlem: R/işlem > 0 VE gün kümeli bootstrap p < 0,10 VE "
                "EMA ters grup uyumludan kötü → gerçek sinyale (Telegram) taşımayı öner; R/işlem ≤ 0 → CHS kapatılır; arası → 60 daha",
        measure="/chs?view=stats (Origin: Live) · python tmp/tmp_chs_check.py",
        md="CHS — CHoCH + Sweep + FVG ölçüm bölümü canlıda (06.12.2026, kullanıcı; ÖNCEDEN YAZILDI)",
        # progress_fn=_p_chs,   # 09.12: CHS kapatildi
    ),
]

# 29.11 (kullanici): S/D stratejisi komple kapatildi -- S/D izleme maddeleri olcum yapmaz. Acik olanlar karar verilmeden
# kapanir, sayaclari (progress_fn) devreden cikar; tanimlar yukarida duruyor (geri acmak: bu donguyu sil).
for _it in ITEMS:
    if _it.group == "sd":
        _it.progress_fn = None
        if _it.status == "open":
            _it.status = "done"
            _it.result = "(29.11) S/D stratejisi kapatıldı (kullanıcı) — karar verilmeden kapandı, ölçüm durdu."

# 12.12 (kullanici): 4H-15M stratejisi kapatildi (scanner.D4_CRYPTO_ENABLED) -- yalniz 4H'i olcen izleme maddeleri karar verilmeden
# kapanir, sayaclari devreden cikar (tanimlar yukarida duruyor; geri acmak: bu donguyu sil). Karisik madde `ltf_liq_1d_off`
# acik kalir, 4H cubugu cikarildi.
CLOSED_4H_KEYS = ("market_vs_limit_4h", "c1_weak_off", "tight_stop_4h", "score_candidates_4h", "be_1r_4h", "reclaim_4h_plus1",
                  "min_rr_25", "cluster_recheck", "smt_segment", "bos_fresh")
for _it in ITEMS:
    if _it.key in CLOSED_4H_KEYS:
        _it.progress_fn = None
        _it.pinned = False
        if _it.status == "open":
            _it.status = "done"
            _it.result = "(12.12) 4H-15M stratejisi kapatıldı (kullanıcı) — karar verilmeden kapandı, ölçüm durdu."


# ---------------------------------------------------------------------------------------
# IZLEME.md'den bolum metni + kucuk markdown render'i (yeni bagimlilik eklemeden)
# ---------------------------------------------------------------------------------------

_md_cache: dict = {"mtime": None, "sections": {}}


def _load_sections() -> dict[str, str]:
    """IZLEME.md'yi '## ' basliklarindan bol; baslik metni -> govde. mtime ile onbellekli."""
    try:
        mtime = IZLEME_PATH.stat().st_mtime
    except OSError:
        return {}
    if _md_cache["mtime"] == mtime:
        return _md_cache["sections"]
    try:
        text = IZLEME_PATH.read_text(encoding="utf-8")
    except OSError:
        return {}
    sections: dict[str, str] = {}
    head, body = None, []
    for line in text.splitlines():
        if line.startswith("## "):
            if head is not None:
                sections[head] = "\n".join(body).strip()
            head, body = line[3:].strip(), []
        elif head is not None:
            body.append(line)
    if head is not None:
        sections[head] = "\n".join(body).strip()
    _md_cache.update(mtime=mtime, sections=sections)
    return sections


_INLINE = (
    (re.compile(r"`([^`]+)`"), r'<code class="px-1 py-0.5 rounded bg-dark-900 text-accent-blue text-[11px]">\1</code>'),
    # Icerikte tek `*` gecebilir (ör. `tmp_session_anchor_probe*.py`): [^*]+ olsaydi o kalin
    # hic donusmez, sayfada ham ** kalirdi. Tembel eslesme ayri kalinlari birlestirmez.
    (re.compile(r"\*\*(.+?)\*\*"), r"<strong class='text-white'>\1</strong>"),
    (re.compile(r"~~([^~]+)~~"), r"<del class='text-gray-600'>\1</del>"),
    (re.compile(r"(?<![*\w])\*([^*]+)\*(?!\*)"), r"<em>\1</em>"),
    (re.compile(r"\[([^\]]+)\]\(([^)]+)\)"), r"<span class='text-gray-400'>\1</span>"),  # yerel dosya linki: duz metin
)


def _inline(s: str) -> str:
    s = html.escape(s)
    for pat, rep in _INLINE:
        s = pat.sub(rep, s)
    return s


_BULLET_RE = re.compile(r"^\s*(-|\*|\d+\.)\s+")


def _starts_block(ln: str) -> bool:
    """Satir YENI bir blok mu basliyor? Degilse onceki paragrafin/maddenin devamidir.

    IZLEME.md satirlari ~110 karakterde sarilir ve `**kalin**` bir satir sonunu asabilir
    (dosyada 58 yerde oyle). Markdown bunlari tek paragraf sayar; her satiri ayri <p>
    yapmak kalin isaretini ORTADAN bolup sayfada ham `**` gosteriyordu.
    """
    s = ln.strip()
    if not s or s.startswith("```") or s in ("---", "***"):
        return True
    if ln.startswith("### ") or ln.startswith("#### "):
        return True
    return bool(_BULLET_RE.match(ln)) or s.startswith("|")


def render_section(md_heading: str) -> Markup:
    """Bir IZLEME.md bolumunu HTML'e cevir. Desteklenen: ###/####, liste, tablo, kod blogu, hr."""
    body = _load_sections().get(md_heading)
    if body is None:
        return Markup('<p class="text-gray-500 text-xs">Detay bulunamadı — '
                      'IZLEME.md\'deki başlık değişmiş olabilir.</p>')
    return Markup(_render_md(body))


def _render_md(body: str) -> str:
    """render_section'in govdesi, ayri fonksiyon: dogrulama betigi ham markdown verebilsin."""
    out: list[str] = []
    lines = body.splitlines()
    i, in_code = 0, False
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("```"):
            if not in_code:
                out.append('<pre class="my-2 p-2 rounded bg-dark-900 overflow-x-auto '
                           'text-[11px] text-gray-300"><code>')
            else:
                out.append("</code></pre>")
            in_code = not in_code
            i += 1
            continue
        if in_code:
            out.append(html.escape(ln) + "\n")
            i += 1
            continue
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("#### "):
            out.append(f'<h5 class="mt-3 mb-1 text-xs font-semibold text-gray-300">{_inline(ln[5:])}</h5>')
        elif ln.startswith("### "):
            out.append(f'<h4 class="mt-3 mb-1 text-sm font-semibold text-white">{_inline(ln[4:])}</h4>')
        elif ln.strip() in ("---", "***"):
            out.append('<hr class="my-3 border-dark-600">')
        elif ln.lstrip().startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            rows = []
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            header, data = rows[0], rows[2:]
            out.append('<div class="my-2 overflow-x-auto"><table class="w-full text-[11px]">'
                       '<thead><tr class="text-gray-500 border-b border-dark-600">')
            out.append("".join(f'<th class="py-1 pr-3 text-left font-medium">{_inline(c)}</th>' for c in header))
            out.append("</tr></thead><tbody>")
            for r in data:
                out.append('<tr class="border-b border-dark-700/50">'
                           + "".join(f'<td class="py-1 pr-3 align-top">{_inline(c)}</td>' for c in r)
                           + "</tr>")
            out.append("</tbody></table></div>")
            i = j
            continue
        elif _BULLET_RE.match(ln):
            items = []
            j = i
            while j < len(lines):
                if _BULLET_RE.match(lines[j]):
                    items.append(_BULLET_RE.sub("", lines[j]))
                elif items and not _starts_block(lines[j]):
                    items[-1] += " " + lines[j].strip()   # sarilmis satir: ayni maddenin devami
                else:
                    break
                j += 1
            out.append('<ul class="my-1.5 ml-4 space-y-0.5 list-disc text-gray-400">'
                       + "".join(f"<li>{_inline(x)}</li>" for x in items) + "</ul>")
            i = j
            continue
        else:
            para = [ln]
            j = i + 1
            while j < len(lines) and not _starts_block(lines[j]):
                para.append(lines[j].strip())   # sarilmis satir: ayni paragrafin devami
                j += 1
            out.append('<p class="my-1.5 text-gray-400 leading-relaxed">'
                       f'{_inline(" ".join(para))}</p>')
            i = j
            continue
        i += 1
    if in_code:
        out.append("</code></pre>")
    return "".join(out)


# ---------------------------------------------------------------------------------------
# Sayfa verisi
# ---------------------------------------------------------------------------------------

_DUE_HORIZON_DAYS = 30      # tarihli maddede "yakinlik" bu pencereye gore olculur
PASSIVE = -1.0              # sayaci olmayan izleme: siralanamaz, ayri kumede durur


def closeness(prog: Optional[Progress]) -> float:
    """Tetige yakinlik, 0..1 (1 = dolmus) -- sayfayi ONCELIGE gore sirlamak icin.

    Birden fazla kisit varsa **en geride olani** belirler, cunku `Progress.ready` hepsini
    birden ister (iki cubuk + tarih ise hepsi dolmali). Sayaci olmayan madde `PASSIVE` doner:
    tetigi bir GOZLEM oldugu icin (ör. "bekci gereksiz tetiklenirse") ilerleme diye bir sey yok,
    listede yukari cikmasi da anlamsiz.
    """
    if prog is None:
        return PASSIVE
    vals: list[float] = []
    for b in prog.bars:
        vals.append(min(1.0, b.current / b.target) if b.target > 0 else 1.0)
    if prog.due is not None:
        left = prog.days_left if prog.days_left is not None else 0
        vals.append(1.0 if left <= 0 else max(0.0, 1.0 - min(left, _DUE_HORIZON_DAYS) / _DUE_HORIZON_DAYS))
    return min(vals) if vals else PASSIVE


def _decided_key(result: str) -> tuple[int, int]:
    """Sonuc metnindeki ilk 'gg.aa' (karar tarihi, ör. "KAPANDI (28.09)") -> (ay, gun); yoksa en sona."""
    m = re.search(r"\b(\d{2})\.(\d{2})\b", result or "")
    return (int(m.group(2)), int(m.group(1))) if m else (0, 0)


def _started_key(started: str) -> tuple[int, int]:
    """"18.09" -> (9, 18); esitlikte EN ESKI izleme one gelsin diye."""
    m = re.match(r"(\d{1,2})\.(\d{1,2})", started or "")
    return (int(m.group(2)), int(m.group(1))) if m else (99, 99)


# Ayni isi strateji bazinda yapan maddeler (01.10, kullanici "alt alta yaz"): baslik "<aile> — 4H|1D|1W" kalibinda.
_FAMILY_RE = re.compile(r"^(.*?) — (4H|1D|1W|1H)$")
_TF_ORDER = {"4H": 0, "1D": 1, "1W": 2, "1H": 3}


def _family(item: WatchItem) -> tuple[str, int]:
    """(aile adi, strateji sirasi); kaliba uymayan madde kendi basina bir aile."""
    m = _FAMILY_RE.match(item.title or "")
    return (m.group(1), _TF_ORDER[m.group(2)]) if m else (item.key, 0)


def _group_families(rows: list[dict]) -> list[dict]:
    """Siralanmis kumede aile uyelerini alt alta topla: aile, en iyi siradaki uyesinin yerinde durur, uyeler 4H/1D/1W.

    Kume siniri asilmaz: tetigi dolan uye tek basina "Aksiyon bekliyor"a cikar (o kume "tetik doldu" demek).
    """
    out: list[dict] = []
    seen: set[str] = set()
    for r in rows:
        fam = _family(r["item"])[0]
        if fam in seen:
            continue
        seen.add(fam)
        out.extend(sorted((x for x in rows if _family(x["item"])[0] == fam), key=lambda x: _family(x["item"])[1]))
    return out


async def build_watchlist(db: AsyncSession, show_done: bool = False, group: str = "crt") -> dict:
    """Dort kume: aksiyon bekleyen / acik (oncelige gore) / pasif / tamamlanan.

    Tamamlananlar 28.09'dan beri HER ZAMAN doner ve sayfanin en altinda KATLANMIS bir baslikta durur
    (kullanici istegi; 18.09'da sayfa karisiyor diye hic basilmiyordu). `show_done` artik yalniz o
    basligin acik gelip gelmeyecegini soyler (`?done=1`). En yeni karar ustte (`_decided_key`).
    """
    action, open_items, passive, done_items = [], [], [], []
    for item in ITEMS:
        if item.group != group or item.group == "sd":   # 29.11: S/D kapatildi -- grup hic hesaplanmaz
            continue
        prog: Optional[Progress] = None
        if item.status == "open" and item.progress_fn is not None:
            try:
                prog = await item.progress_fn(db)
            except Exception:  # izleme sayfasi asla sayfayi cokertmesin
                prog = None
        row = {
            "item": item,
            "progress": prog,
            "detail": render_section(item.md),
            "status_label": STATUS_META[item.status][0],
            "closeness": closeness(prog),
            "onem_label": ONEM_META[item.onem][0],
            "onem_class": ONEM_META[item.onem][1],
        }
        if item.status == "done":
            done_items.append(row)
        elif prog is not None and prog.ready:
            action.append(row)
        elif row["closeness"] == PASSIVE:
            passive.append(row)
        else:
            open_items.append(row)

    # Siralama (21.09, kullanici istegi "onemsizler alt siralarda olsun"): BIRINCIL anahtar
    # ONEM, ikincil tetige yakinlik, esitlikte en eski izleme. Eskiden yalniz yakinlik vardi ve
    # bir bildirim maddesi sayaci doldu diye kural maddesinin ustune cikabiliyordu.
    # Sabitlenen maddeler (29.09, kullanici "cok onemli, uste yaz"): hangi kumede olursa olsun sayfanin EN
    # USTUNDE ayri bolum ("Sabitlenenler"); diger kumelerden cikarilir. Tetigi dolmussa kartta yazilir.
    pinned = [r for r in action + open_items + passive if r["item"].pinned]
    action = [r for r in action if not r["item"].pinned]
    open_items = [r for r in open_items if not r["item"].pinned]
    passive = [r for r in passive if not r["item"].pinned]
    pinned.sort(key=lambda r: (r["item"].pin_order, r["item"].onem, _started_key(r["item"].started)))
    open_items.sort(key=lambda r: (not r["item"].pinned, r["item"].onem, -r["closeness"],
                                   _started_key(r["item"].started)))
    action.sort(key=lambda r: (not r["item"].pinned, r["item"].onem, _started_key(r["item"].started)))
    passive.sort(key=lambda r: (not r["item"].pinned, r["item"].onem, _started_key(r["item"].started)))
    pinned, action, open_items, passive = (_group_families(x) for x in (pinned, action, open_items, passive))

    # "Ne bekliyor" ozeti: ayni tarihi bekleyen maddeler IZLEME.md'de zaten "ayni oturumda oku"
    # diye bagli (kardes maddeler ayni golge verisini okuyor). 18 satirlik listede bunu gormek
    # imkansizdi; ust satirda kac maddenin hangi tarihi/esigi bekledigini yaziyoruz.
    by_due: dict[date, int] = {}
    sample_only = 0
    for r in open_items:
        due = r["progress"].due if r["progress"] else None
        if due is None:
            sample_only += 1
        else:
            by_due[due] = by_due.get(due, 0) + 1
    waiting = [{"due": d, "count": n, "days_left": (d - datetime.now(timezone.utc).date()).days}
               for d, n in sorted(by_due.items())]
    return {
        "waiting": waiting,
        "sample_only": sample_only,
        "pinned": pinned,
        "action": action,
        "open_items": open_items,
        "passive_items": passive,
        "done_items": sorted(done_items, key=lambda r: _decided_key(r["item"].result), reverse=True),
        "show_done": show_done,
        "md_ok": bool(_load_sections()),
        "counts": {"action": len(action), "open": len(open_items),
                   "passive": len(passive), "done": len(done_items)},
    }
