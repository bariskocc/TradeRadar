"""Skor tablosu + hard filtreler sayfasi (/skor-tablosu, 28.09 kullanici istegi).

Uc stratejinin (4H / 1D / 1W) kalite skoru farkli oldugu icin unutuluyordu; sayfa her strateji
icin bir sekmede (1) skor kalemlerini, (2) hard filtreleri ve (3) her satirin CANLI saglik
kontrolunu gosterir. Saglik kontrolu Setup Journal'dan (tablo `setup_journal`) okunur, motora
dokunmaz:

- Skor kalemi: son pencerede motorun setup'larinda kalem kac kez puan verdi; beklenmeyen deger
  (izinli kume disinda) ya da bu stratejide olmamasi gereken puan -> hata. Hic tetiklenmeyen
  ya da neredeyse her setupta puan veren kalem -> uyari (ayirt etmiyor).
- Toplam: kalemlerin toplami `raw` ile, tavan formulu `score` ile tutuyor mu.
- Hard filtre: pencerede kac setup'i eledi (`best_stage`); bu stratejide KAPALI olmasi gereken
  filtre eleme yaptiysa -> hata.

Puanlar ve esikler motor sabitlerinden okunur (crt_engine / scanner), elle yazilmaz.
Arayuz metinleri bu sayfada TURKCE (kullanici istegi 28.09; diger sayfalar Ingilizce).
⚠️ SKOR TABLOSU DEGISINCE BU DOSYAYI DA GUNCELLE: kalem ekle/cikar (`_score_rows`), izinli
degerler, `RULES_SINCE` (kuralin degistigi gun -- oncesi saglik penceresine girmez) ve olcum
notlari (`_NOTES`). `crt_engine.SCORE_PART_KEYS`'te burada olmayan kalem varsa sayfa kirmizi
uyari basar. Dogrulama: tmp/tmp_score_table_check.py.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import crt_engine as ce
from app import exchange
from app import scanner as sc
from app.models import SetupJournal
from app import score_outcome as so
from app.setup_journal import PRE_SETUP_STAGES

log = logging.getLogger(__name__)

TABS = (("1d", "1D-1H"),)   # 22.11: 1W-4H kapatildi (config.W1_ENABLED); 12.12: 4H-15M kapatildi -- kalemleri kodda duruyor

# Skor kuralinin bu stratejide son degistigi gun: saglik penceresi bundan once baslamaz
# (eski kuralla yazilmis satirlar yanlis alarm verir). Skor degisince guncelle.
#   4H/1D 25.09: IFVG mid'in C1'de olma sarti kalkti; 1D'de acik C2 +1 almiyor, yanlis renk 0.
#   1W 28.09: strateji acildi.
#   29.09 key level duzeltmesi (pd_major / pd_monthly / pd_struct tanimi) ayni gerekceyle ilerletilmedi.
#   30.09 donem ucunu C1 yaptiysa PDL/PWL/PML sayilmaz (pd_major/pd_monthly + NEUTRAL'da htf): ilerletilmedi.
#   29.09 IFVG'nin FVG'si C2 icinde olusmali (ifvg kalemi): tarih ILERLETILMEDI -- eski satirlar da
#   izinli degerleri (0/1) tasiyor, yanlis alarm uretmez; pencereyi sifirlamak tum kalemleri korlestirirdi.
#   4H 29.10: yeni skor tablosu (crt_engine.SCORE_V2_TFS) -- eski satirlar kural disi puan tasir.
#   29.11: 4H SMT 0 + guclu C2 donusu +1, 4H / 1D tavan 10 (SMT dahil) -- eski satirlar eski tavani / SMT +2'yi tasir.
RULES_SINCE = {
    "4h": ce.SCORE_CAP10_SINCE.replace(tzinfo=timezone.utc),
    "1d": ce.SCORE_CAP10_SINCE.replace(tzinfo=timezone.utc),   # 11.11 1D yeni tablo; 29.11 tavan 10
    "1w": datetime(2026, 9, 28, tzinfo=timezone.utc),
}
WINDOW = timedelta(days=7)
# Filtre bazinda kuralin degistigi an (sayim bundan sonraki first_seen ile): kapatilan filtre restart'a kadar eledigi
# satirlar yuzunden bir hafta "Hatali" gorunmesin. Deger = bu surecin baslangici (kural restart'ta canliya girer; sonraki
# restart'larda 7 gunluk pencere eski satirlari zaten disarida birakir). 01.12: 4H C1 govde filtresi kapandi.
_LOADED_AT = datetime.now(timezone.utc)
FILTER_SINCE = {
    ("4h", "c1_weak"): _LOADED_AT,
}

# 04.10 (kullanici: "efektif calismali, bilgi vermeli"): kalem basina SONUC -- puani alan setup TP'ye mi SL'ye mi
# gitti. Pencere 7 gun degil, kalemin bugunku tanimindan beri (TP/SL icin 7 gun cok az). Tanim degisince guncelle.
OUTCOME_SINCE = {
    "4h": ce.SCORE_V2_SINCE,          # 29.10 yeni tablo (score_outcome.collect eski tablo satirlarini zaten almaz)
    "1d": ce.SCORE_V2_SINCE_TF["1d"],  # 11.11: 1D yeni tablo (score_outcome.collect eski satirlari almaz)
    "1w": datetime(2026, 9, 28),      # strateji acildi
}
ITEM_SINCE = {
    "pd_major": datetime(2026, 9, 29), "pd_monthly": datetime(2026, 9, 29), "pd_struct": datetime(2026, 9, 29),
    "reclaim": datetime(2026, 9, 19),  # 19.09: ceza -2 -> -4
    # 24.10: 1W'de iki yuvanin anlami degisti (1D bias uyumu / guclu C2 donusu); eski 1W satirlarinda hep 0.
    ("1w", "weekly"): datetime(2026, 10, 24), ("1w", "pd_monthly"): datetime(2026, 10, 24),
    # 12.12: 1D'de iki kalemin tanimi 10.12 restart'inda degisti (key level'a OB girdi, IFVG puan esigi 0.15 -> 0.08);
    # eski satirlarda ne `kl_ob` ne puan bolgesi var, bugunku kurala cekilemez -> okuma restart'tan sonraki satirlardan.
    ("1d", "key_level"): datetime(2026, 12, 10, 15, 0), ("1d", "ifvg"): datetime(2026, 12, 10, 15, 0),
    # 14.12: 1D RSI uyumsuzlugu kalemi restart'ta canli (eski satirlarda `rsi` yok)
    ("1d", "rsi"): _LOADED_AT.replace(tzinfo=None),   # first_seen naive UTC
}
MIN_N = 10            # bunun altinda "veri az" -- oran yorumlanmaz
ALWAYS_FRAC = 0.95    # kalem setuplarin >= %95'inde puan veriyorsa ayirt etmiyor

# Olcum notu (IZLEME.md'deki kararin tek satirlik hali). Kalem/strateji karara baglaninca guncelle.
_NOTES: dict[tuple[str, str], str] = {
    ("4h", "htf"): "−2 tek başına bir şey değiştirmez: 4H'te bias hard filtresi ters setupu zaten eler. 29.10: reversal-at-PD "
                   "(NEUTRAL'da PD seviyesinde +2) kalktı — key level'ı ikinci kez sayıyordu. Karar /izleme \"1D bias "
                   "kazananı seçiyor mu? — 4H\"",
    ("4h", "base"): "29.10: doji +1 → 0 (Journal: doğru renk %62 / doji %43 TP önce)",
    ("1d", "key_level"): "10.12: OB de sayılır (Journal 1D RR ≥ 2: aynı skor bandında OB'li +17 puan TP önce, iki yarıda) — "
                         "10.12 öncesi satırlarda OB yok",
    ("1d", "ifvg"): "10.12: kalem eşiği 0.15 → 0.08 (giriş 0.15'te kaldı) — 10.12 öncesi satırlar eski eşikle",
    ("4h", "key_level"): "29.10 yeni (PD major / PD aylık / FVG-OB yerine). Journal kripto: temaslı %62 / temassız %54; "
                         "FX'te henüz ölçülmedi",
    ("4h", "wick"): "29.10: kademeli (Journal: < %10 %38 · %10–40 %53 · ≥ %40 %62 TP önce)",
    ("4h", "cisd"): "29.10 yeni. Journal 21.10+ 328 setup: güçlü %81 / değil %60 TP önce",
    ("1d", "rsi"): "14.12 yeni (kullanıcı). Journal 1D karar bandı %75 / %52 TP önce (12 / 23) — küçük örneklem, canlıda "
                   "izleniyor: /izleme \"1D RSI uyumsuzluğu +1 canlıda — tuttu mu?\"",
    ("4h", "weekly"): "29.10 kaldırıldı: altcoinde ters (−18 puan WR, iki yarıda), FX'te dengesiz. Ölçüm features.w1_align",
    ("4h", "c2_closed"): "29.10 kaldırıldı: 4H'te her sinyal zaten C2 kapalı — herkese +1 veriyordu (eşik 7 → 6)",
    ("4h", "pd_major"): "29.10 kaldırıldı → key level teması (features.kl_pd)",
    ("4h", "pd_monthly"): "29.10 kaldırıldı → key level teması (features.kl_pd)",
    ("4h", "pd_struct"): "29.10 kaldırıldı → key level teması (4H / 1D FVG saygısı; OB ters çıkmıştı)",
    ("1d", "htf"): "Filtre koruyor; +2 ödülü karar 03.10",
    ("1d", "wick"): "29.10: +2 kademesi (≥ %40) eklendi — Journal 1D: ≥ %40 +29 WR puanı, iki yarıda; 29.10 öncesi satırlar 0/1",
    ("1d", "c2_closed"): "25.09'dan beri açık C2 +1 almıyor, karar 03.10",
    ("1d", "base"): "25.09'dan beri yanlış renk de setup olur (0 puan)",
    ("4h", "smt"): "29.11: 4H'te SMT puanı her sembolde 0 (FX kapandı, altcoin 29.10'dan beri 0; yalnız BTC↔ETH kalıyordu — iki "
                   "ayda 4 setup). Ölçüm features.smt_div ile sürer; sayfa eski satırları 0'a çeker",
    ("4h", "reclaim"): "29.11: güçlü C2 dönüşü (≥ %50) +1 eklendi — Journal 4H kripto karar bandında %87 / %39 TP önce (38 / 44), "
                       "iki yarıda; eski satırlar features.reclaim_pct'den bugünkü kurala çekilir. ⚠ eklenen setupların çoğu "
                       "dolmadan TP (dolan 5'te 1 TP / 4 SL)",
    ("1w", "htf"): "Yeni (28.09), henüz ölçüm yok",
    ("1w", "weekly"): "24.10 eklendi (eski yuva hep 0'dı); Journal: hizalı %53 TP, değil %14 · 7 gün dolana kadar "
                      "eski satırlar 0 taşır",
    ("1w", "pd_monthly"): "24.10 eklendi (eski yuva hep 0'dı); Journal: %60 TP, değil %13 · 7 gün dolana kadar "
                          "eski satırlar 0 taşır",
}
_RECLAIM_NOTE = "19.09 kanıtlandı: zayıf dönüş belirgin kötü"


def _score_rows(strategy: str) -> list[dict]:
    """Stratejinin skor kalemleri. `allowed` = motorun setup'inda gorulebilecek degerler;
    `absent` = bu stratejide kalem yok, her zaman 0 olmali."""
    w1 = strategy == ce.W1_TIMEFRAME
    d1 = strategy == "1d"
    pen = ce.C2_RECLAIM_PENALTY
    doji = int(ce.DOJI_BODY_RATIO_MAX * 100)
    color_hard = strategy in ce.C2_COLOR_HARD_FILTER_TFS
    rows = [
        {
            "key": "base", "label": "C2 rengi",
            "points": "+2 / +1 / 0",
            "rule": f"Doğru renk +2 · doji (gövde < %{doji}) +1 · yanlış renk 0"
                    + (" — yanlış renk zaten hard filtrede elenir" if color_hard else " (yine de setup olur)"),
            "allowed": {0, 1, 2},
        },
        {
            "key": "htf", "label": "Aylık bias" if w1 else "1D bias",
            "points": "+2 / 0 / −2",
            "rule": ("Aylık bias yönde +2 · NEUTRAL iken PMH/PML'de dönüş +2 · ters −2 · NEUTRAL 0"
                     if w1 else
                     "1D bias yönde +2 · NEUTRAL iken major PD'de dönüş +2 · ters −2 · NEUTRAL 0"),
            "allowed": {-2, 0, 2},
        },
        {
            # 24.10: 1W'de bu yuva 1D bias uyumu (HTF haftalik oldugu icin 1W uyumu hep 0'di).
            "key": "weekly", "label": "1D bias uyumu" if w1 else "1W bias uyumu",
            "points": "+1",
            "rule": ("1D bias işlem yönündeyse +1 (ters bias ceza almaz; 24.10'da eklendi)" if w1
                     else "Haftalık bias işlem yönündeyse +1"),
            "allowed": {0, 1},
        },
        {
            "key": "c2_closed", "label": "C2 kapalı",
            "points": "+1",
            "rule": "C2 mumu kapandıysa +1"
                    + (" (C2 açıkken de setup olur, +1'i almaz)" if (d1 or w1) else ""),
            "allowed": {0, 1},
        },
        {
            "key": "pd_major", "label": "Likidite (key level)",
            "points": "+1",
            "rule": ("C2 PMH/PML'ye dokundu (PDH/PDL/PWH/PWL sayılmaz)" if w1
                     else ("C2 PWH/PWL'ye dokundu (PDH/PDL 1D'de totolojik, sayılmaz)" if d1
                           else "C2 PDH/PDL/PWH/PWL'ye dokundu"))
                    + ". Seviyeyi ilk süpüren C2 olmalı, seviyeler C2 açılışına göre. "
                      "EQH/EQL ve SSL/BSL etiket olarak yazılır, puan almaz",
            "allowed": {0, 1},
        },
        {
            # 24.10: 1W'de bu yuva guclu C2 donusu (aylik seviye zaten pd_major'da).
            "key": "pd_monthly", "label": "Güçlü C2 dönüşü" if w1 else "PD aylık",
            "points": "+1",
            "rule": (f"C2, C1 aralığının en az %{int(ce.W1_STRONG_RECLAIM_PCT)}'sine geri kapandı "
                     f"(zayıf dönüş cezasının aynası; 24.10'da eklendi)" if w1
                     else "C2 PMH/PML'ye dokundu (major ile toplanır)"),
            "allowed": {0, 1},
        },
        {
            "key": "pd_struct", "label": "HTF FVG / OB",
            "points": "+1",
            "rule": ("Haftalık" if w1 else "HTF") + " FVG ya da OB'ye dokundu (ikisi birden yine +1). "
                    "Bölgeye ilk giren C2 olmalı; OB = yapıyı kıran hamleden önceki son ters mum; "
                    f"FVG boşluğu ≥ {ce.MIN_HTF_FVG_ATR_FRAC:g} × ATR",
            "allowed": {0, 1},
        },
        {
            "key": "wick", "label": "Purge fitili",
            "points": "+1",
            "rule": f"C2 fitili ≥ C1 aralığının %{ce.PURGE_WICK_SCORE_PCT * 100:g}'u",
            "allowed": {0, 1},
        },
        {
            "key": "ifvg", "label": "LTF IFVG",
            "points": "+1",
            "rule": (f"C2 mumu içinde oluşmuş{'' if ce.IFVG_FVG_FROM_C2 else ' (C1 dahil)'}, purge sonrası invert "
                     f"olmuş açık FVG (boşluk ≥ {ce.MIN_IFVG_GAP_RANGE_FRAC:g} × ort. LTF mumu)"),
            "allowed": {0, 1},
        },
        {
            "key": "reclaim", "label": "Zayıf C2 dönüşü",
            "points": f"−{pen}",
            "rule": f"C2, C1 aralığına %{ce.C2_RECLAIM_WEAK_PCT:g}'ten az geri döndüyse −{pen} (ceza, filtre değil)",
            "allowed": {0, -pen},
        },
        {
            # 24.10 (kullanici karari): 4H altcoinde SMT +1 (sc.smt_bonus_for).
            "key": "smt", "label": "SMT divergence",
            "points": (f"+{sc.SMT_4H_BONUS}" if strategy == "4h" else f"+{sc.SMT_QUALITY_BONUS}"),
            "rule": ("29.11'den beri 4H'te puan yok (FX kapalı, altcoin 0; yalnız ölçülür)" if strategy == "4h"
                     else f"Korele paritede SMT +{sc.SMT_QUALITY_BONUS} (1D altcoinde 0) — tavandan SONRA eklenir"
                          + (f", skor {ce.SCORE_CAP_V2}'u aşamaz" if strategy in ce.SCORE_V2_TFS else "")),
            "allowed": ({0, sc.SMT_4H_BONUS} if strategy == "4h" else {0, sc.SMT_QUALITY_BONUS}),
        },
    ]
    rows += [
        {"key": "key_level", "label": "Key level teması", "points": "+1",
         "rule": "C2 bir key level'a dokunup saygı duydu: 4H ya da 1D FVG (C1'den önce oluşmuş, C2 bölgeye girip berisinde "
                 "kapandı, önceki temas serbest) · PDH/PDL/PWH/PWL/PMH/PML süpürmesi · EQH/EQL ya da SSL/BSL süpürmesi",
         "allowed": {0, 1}},
        {"key": "cisd", "label": "CISD mumu güçlü", "points": "+1",
         "rule": f"CISD onay mumunun işlem yönündeki gövdesi ≥ {ce.CISD_STRONG_DISP:g} × ort. LTF mumu (onay yoksa 0)",
         "allowed": {0, 1}},
    ]
    if strategy in ce.SCORE_V2_TFS:
        # 29.10 4H / 11.11 1D yeni tablo: degisen kurallar + kalkan kalemler (absent, hep 0)
        d1v2 = strategy == "1d"
        by = {r["key"]: r for r in rows}
        if not d1v2:   # 4H: doji 0, reversal-at-PD yok, 1W uyumu yok
            by["base"].update(points="+2 / 0", allowed={0, 2},
                              rule=f"Doğru renk +2 · doji (gövde < %{doji}) 0 — yanlış renk zaten hard filtrede elenir")
            by["htf"].update(rule="1D bias yönde +2 · ters −2 · NEUTRAL 0 (reversal-at-PD yok)")
        by["wick"].update(points="+1 / +2", allowed={0, 1, 2},
                          rule=f"C2 fitili ≥ C1 aralığının %{ce.PURGE_WICK_SCORE_PCT * 100:g}'u +1, "
                               f"≥ %{ce.PURGE_WICK_STRONG_PCT * 100:g}'ı +2")
        gone = (("c2_closed", "C2 kapalı"), ("pd_major", "PD major"), ("pd_monthly", "PD aylık"),
                ("pd_struct", "HTF FVG / OB")) + (() if d1v2 else (("weekly", "1W bias uyumu"),))
        for k, why in gone:
            by[k].update(absent=True, allowed={0}, points="—", label=why,
                         rule=("11.11" if d1v2 else "29.10") + "'da kaldırıldı (ölçüm olarak kalır)")
        if d1v2:
            by["key_level"].update(rule="C2 bir key level'a dokunup saygı duydu: 1D FVG ya da OB (C1'den önce oluşmuş, C2 bölgeye "
                                        "girip berisinde kapandı; OB = yapı kırılımından önceki son ters mum, 10.12) · "
                                        "PWH/PWL/PMH/PML süpürmesi · EQH/EQL ya da SSL/BSL süpürmesi (11.11)")
            g1 = ce.IFVG_SCORE_GAP_FRAC.get("1d")
            if g1 is not None:
                by["ifvg"].update(rule=by["ifvg"]["rule"].replace(f"{ce.MIN_IFVG_GAP_RANGE_FRAC:g} × ort. LTF mumu",
                                                                  f"{g1:g} × ort. LTF mumu — 10.12; giriş bölgesi "
                                                                  f"{ce.MIN_IFVG_GAP_RANGE_FRAC:g}"))
        if strategy in ce.STRONG_RECLAIM_TFS:   # 1D 11.11, 4H 29.11: guclu C2 donusu +1 (ayni kalem)
            rc = by["reclaim"]
            rc.update(label="C2 dönüşü", points=f"−{pen} / +1", allowed={-pen, 0, 1},
                      rule=f"C2, C1 aralığına %{ce.C2_RECLAIM_WEAK_PCT:g}'ten az geri döndüyse −{pen}; "
                           f"en az %{int(ce.W1_STRONG_RECLAIM_PCT)}'sine geri kapandıysa +1 "
                           f"({'11.11' if d1v2 else '29.11'})")
        # c2_closed 4H'te puan degil bayrak (1 = C2 kapali; Journal suzgecleri okur), raw'a girmez
        by["c2_closed"].update(allowed={0, 1}, flag=True,
                               rule="29.10'da puan olarak kaldırıldı; kırılımda yalnız \"C2 kapalı\" bayrağı (toplama girmez)")
        order = (("base", "htf", "weekly", "key_level", "wick", "ifvg", "cisd", "reclaim", "smt",
                  "c2_closed", "pd_major", "pd_monthly", "pd_struct") if d1v2 else
                 ("base", "htf", "key_level", "wick", "ifvg", "cisd", "reclaim", "smt",
                  "weekly", "c2_closed", "pd_major", "pd_monthly", "pd_struct"))
        rows = [by[k] for k in order]
    else:
        if strategy in ce.WICK_STRONG_TFS:   # 29.10: 1D'de de fitil kademesi
            w = next(r for r in rows if r["key"] == "wick")
            w.update(points="+1 / +2", allowed={0, 1, 2},
                     rule=f"C2 fitili ≥ C1 aralığının %{ce.PURGE_WICK_SCORE_PCT * 100:g}'u +1, "
                          f"≥ %{ce.PURGE_WICK_STRONG_PCT * 100:g}'ı +2 (29.10)")
        for r in rows[-2:]:
            r.update(absent=True, allowed={0}, points="—", rule="Yalnız 4H (29.10)")
        if strategy in ce.STRONG_RECLAIM_TFS:   # 11.11: 1D'de guclu C2 donusu +1 (ayni kalem)
            rc = next(r for r in rows if r["key"] == "reclaim")
            rc.update(label="C2 dönüşü", points=f"−{pen} / +1", allowed={-pen, 0, 1},
                      rule=f"C2, C1 aralığına %{ce.C2_RECLAIM_WEAK_PCT:g}'ten az geri döndüyse −{pen}; "
                           f"en az %{int(ce.W1_STRONG_RECLAIM_PCT)}'sine geri kapandıysa +1 (11.11)")
    # 14.12: 1D RSI uyumsuzlugu (sc.RSI_ITEM_TFS); diger stratejilerde yok
    rsi_on = strategy in sc.RSI_ITEM_TFS
    rows.append({"key": "rsi", "label": "1H RSI uyumsuzluğu", "points": "+1" if rsi_on else "—", "absent": not rsi_on,
                 "rule": (f"C2'nin uç 1H mumundaki RSI({sc.RSI_DIV_PERIOD}), C2 ucunca aşılan son onaylı 1H swing'indekinden "
                          f"(her yanda {sc.RSI_DIV_PIVOT} mum) zayıf — SHORT: tepe yüksek, RSI düşük; LONG ayna (14.12)")
                 if rsi_on else "Yalnız 1D (14.12)",
                 "allowed": {0, 1} if rsi_on else {0}})
    for r in rows:
        r.setdefault("absent", False)
        r["note"] = _NOTES.get((strategy, r["key"])) or (_RECLAIM_NOTE if r["key"] == "reclaim" else "")
    return rows


def _trade_plan(strategy: str) -> dict:
    """Emir turu / giris modeli / stop seviyesi (01.10, kullanici istegi) -- STRATEGY_CFG'den okunur.

    Motor her stratejide LIMIT emir gibi davranir (sinyal `waiting_entry`, retest'te dolar); market girisi
    yalniz olcumde (IZLEME "Market vs limit giris"). Giris modeli ve stop kesri strateji ayarindan gelir,
    elle yazilmaz -- ayar degisince sayfa kendiliginden dogru kalir.
    """
    cfg = sc.STRATEGY_CFG.get(strategy) or {}
    if cfg.get("zone_entry") is False:
        zones = None
    elif cfg.get("ifvg_requires_c2_closed"):
        zones = "BPR → IFVG (C2 kapandıktan sonra)"
    else:
        zones = "BPR → IFVG"
    struct = "yalnız CISD" if cfg.get("entry_cisd_only") else "CISD / MSS (daha iyi RR)"
    entry = f"{zones} → {struct}" if zones else struct[0].upper() + struct[1:]
    if zones:   # 01.11: gercekci olmayan bolge -> CISD/MSS (scanner._zone_unrealistic)
        entry += (f" · bölge RR > {sc.ZONE_HIGH_RR:g} ve stopu CISD stopunun %{sc.ZONE_TIGHT_STOP_FRAC * 100:g}'sinden"
                  f" kısaysa CISD / MSS (CISD RR ≥ {sc._min_rr_for_market('crypto'):g} ise)")
    if cfg.get("far_entry_mss_rr"):   # 12.12: uzak giris -> MSS (scanner._far_entry_to_mss)
        entry += (f" · seçilen girişin RR'si > {float(cfg['far_entry_mss_rr']):g} ise fiyata daha yakın, kapanışla kırılmış MSS"
                  f" (swing ucu) RR ≥ {sc._min_rr_for_market('crypto'):g} ise giriş MSS")
    entry += " · bekleyen emir duyurulduktan sonra derine taşınmaz"
    if sc._runaway_on(strategy):   # 03.12
        entry += (f" · fiyat girişe dönmeden TP yolunun %{sc.RUNAWAY_SWITCH_FRAC * 100:.0f}'sini giderse emir geride kalan en yakın"
                  f" FVG'ye geçer (SL / TP aynı, RR ≥ {sc.RUNAWAY_MIN_RR:g})")
    frac = float(cfg.get("stop_frac") or 1.0)
    stop = "Purge ucu (%100)" if frac >= 1.0 else f"Girişten purge ucuna mesafenin %{frac * 100:.0f}'i"
    # 22.11: koruma da STRATEGY_CFG'den (4H +1R BE; kismi kar TP yolunun kesrinde)
    be_frac, be_r = cfg.get("be_arm_tp_fraction"), cfg.get("be_arm_r")
    part = cfg.get("partial_close_fraction")
    be_txt = " ya da ".join(x for x in (
        f"TP yolunun %{float(be_frac) * 100:g}'si" if be_frac else "",
        f"+{float(be_r):g}R" if be_r else "") if x)
    protect = f"BE: {be_txt} (hangisi önce)" if be_frac and be_r else (f"BE: {be_txt}" if be_txt else "BE yok")
    if part and be_frac:
        protect += (" · kısmi kâr: " + ("yarısı" if float(part) == 0.5 else f"%{float(part) * 100:g}")
                    + f", TP yolunun %{float(be_frac) * 100:g}'sinde")
    return {"code": strategy, "label": dict(TABS).get(strategy, strategy), "order": "Limit",
            "entry": entry, "stop": stop, "protect": protect}


def _limits(strategy: str) -> dict:
    cfg = sc.STRATEGY_CFG.get(strategy) or {}
    max_score = int(cfg.get("max_score", sc.MAX_QUALITY_SCORE))
    # 29.11: 4H / 1D kalem tavani 10, SMT dahil skor da en fazla 10 (max_score)
    cap = (ce.base_score_cap(strategy) if strategy in ce.SCORE_V2_TFS or strategy == ce.W1_TIMEFRAME
           else max_score - sc.SMT_QUALITY_BONUS)
    return {"cap": cap, "max": max_score, "min": sc._min_score(cfg)}


def _filter_rows(strategy: str) -> list[dict]:
    """Hard filtreler, motordaki sirayla. `on` = bu stratejide uygulanir mi (sabitten okunur).
    `stage` = Journal'daki eleme kodu (None: Journal saymiyor, canli kontrol yok)."""
    cfg = sc.STRATEGY_CFG.get(strategy) or {}
    lim = _limits(strategy)
    c2_wait = bool(cfg.get("require_c2_closed"))
    bias_on = bool(sc.REQUIRE_HTF_BIAS_ALIGN and cfg.get("require_bias_align", True))
    color_on = strategy in ce.C2_COLOR_HARD_FILTER_TFS
    # 12.12: 1D evreninde 11.11'den beri altcoin var (D1_ALTS_ENABLED) -- kume limiti 1D'de de calisiyor; eskiden yalniz
    # 4H sayiliyordu ve sayfa 1D'de "kapali olmaliydi ama eledi -> Hatali" basiyordu. 1W evreninde kripto yalniz BTC/ETH.
    crypto_alts = strategy == "4h" or (strategy == "1d" and exchange.D1_ALTS_ENABLED)
    rr = sc._min_rr_for_market("crypto")
    stop_mult = cfg.get("min_stop_range_mult", sc.MIN_STOP_RANGE_MULT)
    backfill = cfg.get("max_backfill_fill_bars", sc.MAX_BACKFILL_FILL_BARS)
    return [
        # --- CRT tanimi (setup hic dogmaz) ---
        {"group": "CRT yapısı", "label": "C2, C1 aralığının içinde kapanmalı", "stage": "c2_breakout", "on": True},
        {"group": "CRT yapısı",
         "label": f"C1 aralığı ATR bandında ({ce.MIN_RANGE_ATR_RATIO:g}–{ce.MAX_RANGE_ATR_RATIO:g} × ATR)",
         "stage": "range_atr", "on": True},
        {"group": "CRT yapısı", "label": "C1 ucu purge'den önce alınmamış olmalı", "stage": "c1_stale", "on": True},
        {"group": "CRT yapısı", "label": "C2 rengi (belirgin yanlış renk C1'i eler)", "stage": "c2_wrong_color",
         "on": color_on, "off_note": "Yalnız skorda (yanlış renk 0 puan)"},
        {"group": "CRT yapısı",
         "label": f"C1 gövdesi ≥ aralığın %{ce.C1_MIN_BODY_FRAC * 100:g}'u (doji / kararsız C1 CRT sayılmaz)",
         "stage": "c1_weak", "on": strategy in ce.C1_BODY_FILTER_TFS, "off_note": "Yok — C1 şekline bakılmaz"},
        {"group": "CRT yapısı",
         "label": f"C2 doji değil (gövde > aralığın %{ce.DOJI_BODY_RATIO_MAX * 100:g}'u, kapanmış C2)",
         "stage": "c2_doji", "on": strategy in ce.C2_DOJI_FILTER_TFS, "off_note": "Yalnız skorda (doji puanı)"},
        {"group": "CRT yapısı", "label": "C2 iki ucu da süpürdüyse yön ilk süpürülen uçtan (öbür yön CRT değil)",
         "stage": "c2_second_sweep", "on": True},
        # --- Kapilar (scanner.detect_and_create_waiting sirasi) ---
        {"group": "Kapı", "label": "1D bias ters olmamalı (NEUTRAL geçer)", "stage": "bias_mismatch",
         "on": bias_on, "off_note": "Yok — aylık bias yalnız skorda"},
        {"group": "Kapı", "label": "Hedef tarafı C2'den sonra alınmamış olmalı", "stage": "target_taken", "on": True},
        {"group": "Kapı", "label": f"Skor ≥ {lim['min']}" + (f" (altcoin ≥ {sc.MIN_QUALITY_SCORE_1D_ALT})" if strategy == "1d" and sc.MIN_QUALITY_SCORE_1D_ALT != lim["min"] else ""),
         "stage": "low_quality", "on": True},
        {"group": "Kapı", "label": "Aynı sembolde açık sinyal olmamalı", "stage": "has_open", "on": True},
        {"group": "Kapı", "label": "Korele paritede " + ("dolmuş açık işlem olmamalı (bekleyen engellemez, dolum anında da bakılır; 03.12)" if sc.LIMIT_COUNTS_FILLED_ONLY else "açık sinyal olmamalı"), "stage": "corr_open", "on": True},
        {"group": "Kapı", "label": "Aynı setup daha önce kaydedilmemiş olmalı", "stage": "duplicate", "on": True},
        {"group": "Kapı", "label": "Aynı setup daha önce silinmemiş olmalı (silinen CRT yeniden açılmaz)",
         "stage": "deleted_before", "on": bool(sc.STICKY_DELETE_ENABLED)},
        {"group": "Kapı",
         "label": "Kripto aynı yön küme limiti (muaf: BTC/ETH ve skor ≥ "
                  f"{cfg.get('cluster_exempt_score', sc.CLUSTER_EXEMPT_MIN_SCORE)})"
                  + (" — yalnız dolmuş işlemler sayılır, dolum anında da bakılır (03.12)" if sc.LIMIT_COUNTS_FILLED_ONLY else ""),
         "stage": "cluster_limit", "on": crypto_alts,
         "off_note": "Fiilen yok — 1W evreninde yalnız BTC/ETH var (muaf)"},
        {"group": "Kapı",
         "label": f"Kripto: aynı setup'tan (C1 + C2 + yön) en fazla {cfg.get('same_setup_max', 1)} "
                  + ("dolmuş işlem — bekleyen sinyal yer tutmaz, dolum anında da bakılır; muafiyet yok (28.10, 03.12)" if sc._same_setup_filled_only()
                     else "sinyal (bekleyen + dolan) — kota doluysa dolmamış en zayıf kopyanın yerini daha iyi skor / RR alır; "
                          "BTC/ETH muaf; BingX aynı kural (12.12)"),
         "stage": "same_setup", "on": bool(sc.SAME_SETUP_ONE_TRADE)},
        {"group": "Kapı",
         "label": f"C2 ucunun ≤ {sc.LIQ_NEAR_MAX_ATR:g} ATR ötesinde alınmamış HTF likidite"
                  + (f" ya da ≤ {sc.LTF_LIQ_NEAR_MAX_ATR:g} ATR ötesinde alınmamış büyük LTF swing'i (13.11)"
                     if sc.LTF_LIQ_SWEEP_ENABLED and strategy in sc.LTF_LIQ_SWEEP_TFS
                     else " (LTF swing'i 01.12'den beri kapıya sayılmaz)")
                  + " varsa önce o süpürülmeli; süpürülünce giriş yeni uçtan (SL yeni uç) — 28.10",
         "stage": "liq_unswept", "on": strategy in sc.LIQ_SWEEP_REQUIRED_TFS},
        {"group": "Kapı",
         "label": "Likidite kapısındaki setupta C2'den sonra bir HTF mumu C2 ucunun ötesinde kapanırsa setup biter — 29.11",
         "stage": "liq_broken", "on": strategy in sc.LIQ_SWEEP_REQUIRED_TFS and bool(sc.LIQ_CRT_BREAK_CANCEL)},
        {"group": "Kapı", "label": "CISD / MSS onayı ve giriş seviyesi olmalı", "stage": "no_cisd", "on": True},
        {"group": "Kapı", "label": f"RR ≥ {rr:g}", "stage": "low_rr", "on": True},
        {"group": "Kapı",
         "label": f"Skor tam {lim['min']} ise: CISD/MSS girişi + key level" + (" + kapalı C2" if c2_wait else ""),
         "stage": "score7", "on": bool(cfg.get("score7_requires_cisd_pd")),
         "off_note": "Kapalı (29.10) — sınırdaki setupları kalite farkı olmadan eliyordu"},
        {"group": "Kapı",
         "label": "Key level teması ya da güçlü CISD'den en az biri olmalı"
                  + (" (yalnız " + "/".join(m.upper() if m == "fx" else m for m in cfg["confirm_required_markets"]) + ")"
                     if cfg.get("confirm_required_markets") else "") + " — 02.11",
         "stage": "no_confirm", "on": bool(cfg.get("confirm_required_markets")),
         "off_note": "Yok — iki kalem yalnız skorda"},
        {"group": "Kapı", "label": f"Stop ≥ {stop_mult:g} × ort. LTF mumu"
                  + (" — emir geride kalan FVG'ye taşındıysa stop o girişten ölçülür (12.12)" if sc._runaway_on(strategy) else ""),
         "stage": "tight_stop", "on": True},
        {"group": "Kapı", "label": "CISD hafta kapanışından önce olmamalı (yalnız FX/metal/endeks/petrol)",
         "stage": "week_gap", "on": True},
        {"group": "Kapı", "label": "Girişten önce TP görülmemiş olmalı", "stage": "past_tp", "on": True},
        {"group": "Kapı",
         "label": f"Girişten önce TP yolunun %{sc.PREFILL_TP_CANCEL_FRAC * 100:.0f}'i görülmemiş olmalı (28.10)"
                  + (" — 1D'de önce geride kalan FVG'ye geçilir, uygun FVG yoksa iptal (03.12)" if sc._runaway_on(strategy) else ""),
         "stage": "near_tp", "on": True},
        {"group": "Kapı", "label": "CISD'den sonra SL görülmemiş olmalı", "stage": "past_sl", "on": True},
        {"group": "Kapı", "label": "CRT %60 geçilmemiş olmalı", "stage": "invalidated",
         "on": bool(sc.REQUIRE_CRT_MID_INVALIDATION), "off_note": "Kapalı (10.09)"},
        {"group": "Kapı", "label": f"Retest anında skor ≥ {lim['min']} (SMT dahil, 04.10)" + (f" · altcoin ≥ {sc.MIN_QUALITY_SCORE_1D_ALT}" if strategy == "1d" and sc.MIN_QUALITY_SCORE_1D_ALT != lim["min"] else "")
                  + (" — yalnız kayıt anında; WAITING / aktif sinyalde skor kilitli, düşen skor silmez (30.11); C2 açıkken skor kayıttaki gibi kalır, C2 kapanınca güncel skor yazılır (12.12)" if sc.SCORE_LOCK_ON_RECORD else ""),
         "stage": "missed_quality", "on": True},
        {"group": "Kapı", "label": "4H'te yalnız kripto sinyal açılır — FX / metal / endeks / petrol kapalı, yalnız ölçülür (29.11)",
         "stage": "market_off", "on": strategy == "4h" and not sc.D4_NON_CRYPTO_ENABLED,
         "off_note": "Yok — bütün marketler açık"},
        {"group": "Kapı", "label": f"Retest {backfill} LTF mumundan eski olmamalı", "stage": "stale", "on": True},
        # --- Dolum ---
        {"group": "Dolum", "label": "C2 kapanmadan sinyal / dolum yok", "stage": None,
         "on": c2_wait, "off_note": "Yok — C2 açıkken dolabilir"},
        {"group": "Dolum", "label": "C2 kapanmadan IFVG/BPR girişi yok", "stage": None,
         "on": bool(cfg.get("ifvg_requires_c2_closed")), "off_note": "Yok — bölge girişi C2 açıkken serbest"},
    ]


def _expected_score(parts: dict, lim: dict) -> int:
    """Motorun formulu: tavan SMT'den ONCE, SMT sonra (scanner._apply_smt_bonus)."""
    smt = int(parts.get("smt") or 0)
    base = max(0, min(lim["cap"], int(parts.get("raw") or 0) - smt))
    return min(lim["max"], base + smt)


def _score_health(rows: list[dict], parts_list: list[dict], lim: dict) -> dict:
    """Her kaleme `health` = {level, text, detail} yazar; toplam kontrolunu doner.

    Kullanici istegi 28.09: sutun "puan veriyor mu"yu degil **dogru calisiyor mu**yu soyler.
    `text` = hukum (DURUM sutunu), `detail` = tek cumlelik ozet (OZET sutunu). Dort hukum:
    ok "Doğru çalışıyor" · warn "Etkisi yok" (hep ya da hic puan -> iyiyi kotuden ayirmiyor) ·
    bad "Hatalı" (kural disi puan / toplam-tavan tutmuyor) · na "Yetersiz veri"."""
    n = len(parts_list)
    item_keys = [r["key"] for r in rows if not r.get("flag")]   # 29.10: 4H c2_closed bayrak, toplama girmez
    for r in rows:
        vals = [int(p.get(r["key"]) or 0) for p in parts_list]
        bad = sum(1 for v in vals if v not in r["allowed"])
        # "Etkisi yok" = setupların >= %95'i AYNI puanı alıyor (hep 0 ya da hep +1; C2 renginde
        # hep +2 gibi). Sifir-olmayan sayimi degil: cok degerli kalemde (+2/+1) yanlis alarm verirdi.
        top_v, top_n = max(Counter(vals).items(), key=lambda kv: kv[1]) if vals else (0, 0)
        if bad:
            wrong = ", ".join(f"{v:+d}" for v in sorted({v for v in vals if v not in r["allowed"]}))
            r["health"] = _h("bad", "Hesap hatalı", f"{bad} setupa kurala aykırı puan verdi ({wrong}).")
        elif n < MIN_N:
            r["health"] = _h("na", "Yetersiz veri", f"Son 7 günde {n} setup var, karar için en az {MIN_N} gerekli.")
        elif r.get("flag"):
            r["health"] = _h("ok", "Hesap doğru", "Puan değil, bayrak; toplama girmiyor.")
        elif r["absent"]:
            r["health"] = _h("ok", "Hesap doğru", "Bu stratejide kullanılmıyor; beklendiği gibi hiç puan vermedi.")
        elif top_n / n >= ALWAYS_FRAC and top_v == 0:
            r["health"] = _h("warn", "Hep aynı puan",
                             f"Neredeyse hiçbir setupa puan vermiyor ({n} setupta {n - top_n}); skoru değiştirmiyor.")
        elif top_n / n >= ALWAYS_FRAC:
            r["health"] = _h("warn", "Hep aynı puan",
                             f"Neredeyse her setup aynı puanı alıyor ({n} setupta {top_n} kez {top_v:+d}); "
                             "iyiyi kötüden ayırmıyor.")
        else:
            r["health"] = _h("ok", "Hesap doğru", "Kurala uygun puan veriyor; puanlar setuplara dağılıyor.")
    raw_bad = sum(
        1 for p in parts_list
        if sum(int(p.get(k) or 0) for k in item_keys) != int(p.get("raw") or 0)
    )
    score_bad = sum(1 for p in parts_list if int(p.get("score") or 0) != _expected_score(p, lim))
    if n < MIN_N:
        return _h("na", "Yetersiz veri", f"Son 7 günde {n} setup var, karar için en az {MIN_N} gerekli.")
    if raw_bad or score_bad:
        return _h("bad", "Hesap hatalı", f"{raw_bad + score_bad} setupta toplam skor kalemlerden yanlış hesaplanmış.")
    return _h("ok", "Hesap doğru", "Toplam skor her setupta kalemlerden ve tavandan doğru hesaplanıyor.")


def _h(level: str, text: str, detail: str = "") -> dict:
    return {"level": level, "text": text, "detail": detail}


# 29.10 (kullanici): tablo tek, ama sonuc okumasi segment bazinda da gorulsun -- bir kalem bir segmentte tutup
# otekinde ters cikarsa yalniz o kalemin puani segmente ozel olur (SMT gibi). Kod -> (etiket, collect `seg` kumesi).
SEGMENTS = {
    "all": ("Hepsi", None),
    "alt": ("Altcoin", {"alt"}),
    "major": ("BTC/ETH", {"major"}),
    "fx": ("FX", {"fx"}),
    "fxmajor": ("FX + BTC/ETH", {"fx", "major"}),
}
_SEG_TABS = {"4h": ("all", "alt", "major", "fx", "fxmajor"),
             "1d": ("all", "alt", "major", "fx", "fxmajor")}   # 11.11: 1D'ye altcoinler eklendi; 1W'de altcoin yok


def segments_for(strategy: str) -> tuple:
    return _SEG_TABS.get(strategy, ("all", "major", "fx"))


async def build_score_table(db: AsyncSession, strategy: str, now: datetime | None = None,
                            segment: str = "all") -> dict:
    strategy = strategy if strategy in dict(TABS) else TABS[0][0]
    segment = segment if segment in segments_for(strategy) else "all"
    now = now or datetime.now(timezone.utc)
    since = max(now - WINDOW, RULES_SINCE.get(strategy, now - WINDOW))
    rows = _score_rows(strategy)
    filters = _filter_rows(strategy)
    lim = _limits(strategy)
    known = {r["key"] for r in rows}
    missing = [k for k in ce.SCORE_PART_KEYS if k not in ("raw", "score") and k not in known]

    stage_counts: dict[str, int] = {}
    parts_list: list[dict] = []
    error = None
    try:
        res = await db.execute(
            select(SetupJournal.best_stage, SetupJournal.score_parts, SetupJournal.first_seen).where(
                SetupJournal.strategy == strategy,
                SetupJournal.first_seen >= since.replace(tzinfo=None),
            )
        )
        for stage, parts, seen in res.all():
            f_since = FILTER_SINCE.get((strategy, stage))
            if f_since is None or (seen is not None and seen >= f_since.replace(tzinfo=None)):
                stage_counts[stage] = stage_counts.get(stage, 0) + 1
            # Skor sagligi yalniz motorun setup'larinda (CRT saymadigi adaylar haric).
            if parts and stage not in PRE_SETUP_STAGES:
                try:
                    parts_list.append(json.loads(parts))
                except (TypeError, ValueError):
                    pass
    except Exception as exc:  # sayfa akisi bozulmasin
        log.warning("score_table: journal okunamadi: %s", exc)
        error = str(exc)

    total = _score_health(rows, parts_list, lim)
    sub_out = await _outcome_rows(db, strategy)
    seg_set = SEGMENTS[segment][1]
    if seg_set:   # yalniz sonuc okumasi suzulur; canli hesap kontrolu (HESAP / filtreler) butun setuplardan
        sub_out = [x for x in sub_out if x["seg"] in seg_set]
    ranking = _attach_outcomes(rows, sub_out, strategy)
    candidates = _candidate_rows(sub_out, strategy)
    for f in filters:
        cnt = stage_counts.get(f["stage"], 0) if f["stage"] else None
        f["count"] = cnt
        if f["stage"] is None:
            f["health"] = _h("na", "Ölçülemiyor", "Journal bu kuralı ayrıca kaydetmiyor.")
        elif not f["on"]:
            f["health"] = (_h("bad", "Hatalı", f"Bu stratejide kapalı olmalıydı ama {cnt} setup eledi.") if cnt
                           else _h("ok", "Doğru çalışıyor", "Bu stratejide kapalı; beklendiği gibi hiç setup elemedi."))
        elif cnt:
            # 12.12 (kullanici): "Dogru calisiyor" filtrenin iyi oldugu sanilmasin -- yalniz uygulandigini gosterir.
            f["health"] = _h("ok", "Uygulanıyor", f"Son 7 günde {cnt} setup eledi. İyi mi kötü mü → Eliminated.")
        else:
            f["health"] = _h("na", "Yetersiz veri", "Son 7 günde bu filtreye takılan setup olmadı.")

    issues = (
        sum(1 for r in rows if r["health"]["level"] == "bad")
        + sum(1 for f in filters if f["health"]["level"] == "bad")
        + (1 if total["level"] == "bad" else 0) + len(missing)
    )
    warns = sum(1 for r in rows if r["health"]["level"] == "warn")
    return {
        "tabs": TABS,
        "strategy": strategy,
        "plans": [_trade_plan(code) for code, _ in TABS],
        "rows": rows,
        "filters": filters,
        "limits": lim,
        "total": total,
        "missing_keys": missing,
        "since": since,
        "n_setups": len(parts_list),
        "issues": issues,
        "warns": warns,
        "error": error,
        "ranking": ranking,
        "outcome_since": OUTCOME_SINCE.get(strategy),
        "candidates": candidates,
        "cand_since": CAND_SINCE,
        "cand_min_side": so.CAND_MIN_SIDE,
        "cand_min_rr": so.CAND_MIN_RR,
        "segment": segment,
        "segment_label": SEGMENTS[segment][0],
        "segments": [(c, SEGMENTS[c][0]) for c in segments_for(strategy)],
    }


# 24.10 (kullanici: "/skor-tablosu sayfasini da guncelle"): bugun skorda OLMAYAN aday kalemler sayfada da gorunsun.
# Hesap `score_outcome.cand_flip` (rapor `scripts/score_candidates_stat.py` ve /izleme "Skor tablosu yeni adaylar" ile
# ayni). Sayfadaki hukum yalniz ilk kosul (karar bandi farki); tam kural (iki yari + p < 0.10) rapordadir.
CAND_SINCE = datetime(2026, 9, 29)   # /izleme sayaciyla ayni kume (29.09 key level tanimi)


def _candidate_rows(sub: list[dict], strategy: str) -> list[dict]:
    thr = so.THR.get(strategy, 7)
    part = [x for x in sub if _fs(x) and _fs(x) >= CAND_SINCE]
    out = []
    for key, label, v, src, filt in so.candidates_for(strategy, include_decided=True):
        g, b, _d, (lo, hi), _band = so.cand_flip(part, key, thr)
        side_n = min(g["res"], b["res"])
        decided = so.CAND_DECIDED.get((key, strategy))
        # 29.10: sayfadaki hukum WR farkindan (so.judge); aday raporunun KARAR kurali (R) ayri, rapordadir.
        lvl, jt = so.judge(g, b, v < 0, min_n=1)
        if decided and decided.startswith("KABUL"):   # 29.10: skora giren aday
            h = _h("ok", "Skora girdi", decided[len("KABUL"):].strip())
        elif decided:   # 28.10: karara baglanan aday satirda kalir, hukmu kayittan
            h = _h("bad", "Reddedildi", decided)
        elif side_n < so.CAND_MIN_SIDE:
            h = _h("na", "Veri birikiyor", f"Karar bandında az taraf {side_n}/{so.CAND_MIN_SIDE} çözülmüş"
                                           + (f" · {jt}" if g["res"] and b["res"] else "") + ".")
        elif lvl == "ok":
            h = _h("ok", "Puana aday", f"{jt.capitalize()}. Tam kural rapordan (iki yarı + p), sonra tek replay.")
        elif lvl == "bad":
            h = _h("bad", "Ters", f"Bu puan kazananı seçmiyor: {jt}.")
        elif lvl == "warn":
            h = _h("warn", "Fark yok", f"{jt.capitalize()} (bant ±{so.WR_BAND:g} puan).")
        else:
            h = _h("na", "Belirsiz", jt.capitalize() + ".")

        def txt(st):
            return (f"{st['w']} TP / {st['l']} SL · WR %{st['wr']:.0f}" if st["res"] else "çözülmüş yok")

        out.append(dict(
            key=key, label=label, points=f"{v:+d}".replace("-", "−"), src=src, filt=filt,
            only=sorted(so.CAND_ONLY.get(key, ())), band=f"{lo}–{hi}",
            measured=sum(1 for x in part if x["cand"].get(key) is not None),
            have=sum(1 for x in part if x["cand"].get(key) == 1),
            got=txt(g), base=txt(b), side_n=side_n, health=h,
        ))
    return out


async def _outcome_rows(db: AsyncSession, strategy: str) -> list[dict]:
    """Journal'dan sonuc analizi kumesi (`score_outcome.collect`). Hata yutulur: sayfa bozulmasin."""
    t = SetupJournal.__table__
    try:
        res = await db.execute(select(t).where(
            t.c.strategy == strategy, t.c.parts_at_levels.is_not(None), t.c.entry.is_not(None),
            t.c.first_seen >= OUTCOME_SINCE.get(strategy, datetime(2026, 9, 16)),
        ))
        return so.collect(res.mappings().all(), strategy=strategy)
    except Exception as exc:
        log.warning("score_table: sonuc kumesi okunamadi: %s", exc)
        return []


def _fs(x) -> datetime | None:
    v = x.get("first_seen")
    if isinstance(v, str):
        try:
            v = datetime.fromisoformat(v)
        except ValueError:
            return None
    return v


# Kalem degerlendirmesi (04.10, kullanici: "iyi mi degil mi yazsin, negatif seyler de olmali -- sistem iyi calismiyor").
# Hukum karar bandindan (score_outcome.judge); metin degerlendirme dilinde.
_VERDICT_TEXT = {
    "ok": "İyi",
    "warn": "İşe yaramıyor",
    "bad": "Zararlı",
    "na": "Belirsiz",
}
_VERDICT_TAG = {"ok": "iyi", "warn": "işe yaramıyor", "bad": "zararlı", "na": "belirsiz"}  # str.lower() "İ"yi bozuyor
_VERDICT_WHY = {   # (seviye, ceza mi)
    ("ok", False): "Puan verdiği setuplar belirgin daha iyi gidiyor; kazananı seçiyor.",
    ("ok", True): "Ceza verdiği setuplar belirgin daha kötü gidiyor; kaybedeni eliyor.",
    ("warn", False): "Puan veriyor ama sonucu değiştirmiyor: puan alan ile almayan aynı gidiyor. Skoru boşuna şişiriyor.",
    ("warn", True): "Ceza veriyor ama ceza alan ile almayan aynı gidiyor; iyi setupları boşuna eliyor olabilir.",
    ("bad", False): "Puan verdiğimiz setuplar DAHA KÖTÜ gidiyor; kalem kaybedeni seçiyor.",
    ("bad", True): "Ceza verdiğimiz setuplar DAHA İYİ gidiyor; kalem kazananı eliyor.",
    ("na", False): "Karar için yeterli kanıt yok (veri az ya da fark şansla ayrılamıyor).",
    ("na", True): "Karar için yeterli kanıt yok (veri az ya da fark şansla ayrılamıyor).",
}


def _lean(part: list[dict], key: str, v: int) -> str:
    """Veri azken egilim: tum bantlarda kontrollu WR farki (bu kalem haric skor ayni) -- hukum degil, yon bilgisi."""
    if so.stats([x for x in part if x["pal"].get(key) == 0])["res"] < 5:   # karsilastirma grubu yok denecek kadar az
        return ""
    d = so.controlled_diff(part, key, v, wr=True)
    if d is None:
        return ""
    good = -d if v < 0 else d
    word = "olumlu" if good >= so.WR_BAND else ("olumsuz" if good <= -so.WR_BAND else "nötr")
    return f"eğilim {word} ({v:+d}: tüm bantlarda WR farkı {d:+.0f} puan, örneklem küçük)"


def _wr(st) -> str:
    return f"%{st['wr']:.0f}" if st["res"] else "—"


# 29.10: SMT 4H'te segment bazinda okunur (altcoin +1 24.10'dan beri); deger -> etiket.
_SMT_SEG = {("4h", 2): "FX + BTC/ETH"}   # 29.10: altcoin SMT puani 0


def _attach_outcomes(rows: list[dict], sub: list[dict], strategy: str) -> dict:
    """Her kalem satirina `out` = {cells, level, text, detail}; toplam skor sirasini doner."""
    thr = so.THR.get(strategy, 7)
    for r in rows:
        if r.get("absent"):
            r["out"] = None
            continue
        since = ITEM_SINCE.get((strategy, r["key"]), ITEM_SINCE.get(r["key"]))
        part = [x for x in sub if since is None or (_fs(x) and _fs(x) >= since)]
        io = so.item_outcomes(part, r["key"], thr)
        cells = [dict(v=v, w=io["by"][v]["w"], l=io["by"][v]["l"], wr=io["by"][v]["wr"], rps=io["by"][v]["rps"],
                      seg=_SMT_SEG.get((strategy, v)) if r["key"] == "smt" else None) for v in io["vals"]]
        n_res = sum(io["by"][v]["res"] for v in io["vals"])
        if io["single"] and n_res < so.MIN_TOTAL:
            out = _h("na", _VERDICT_TEXT["na"], f"{n_res} çözülmüş setup; hepsi aynı puanı almış.")
        elif io["single"]:
            out = _h("warn", _VERDICT_TEXT["warn"],
                     "Bütün setuplar aynı puanı alıyor; hiçbir setupu diğerinden ayırmıyor, skoru boşuna şişiriyor.")
        elif not io["verdicts"]:
            out = _h("na", _VERDICT_TEXT["na"], "Karşılaştırılacak 0 puanlı setup yok.")
        else:
            # Birden cok deger (bias +2 / -2): en kotu hukum basa, detayda hepsi.
            order = {"bad": 0, "warn": 1, "ok": 2, "na": 3}
            vds = sorted(io["verdicts"], key=lambda z: order[z["level"]])
            lvl = vds[0]["level"]
            parts = []
            for z in io["verdicts"]:
                g, b = z["g"], z["b"]
                tag = _VERDICT_TAG[z["level"]]
                seg = _SMT_SEG.get((strategy, z["v"])) if r["key"] == "smt" else None
                head = f"{z['v']:+d}" + (f" ({seg})" if seg else "")
                if z["text"] == "veri az":
                    ln = _lean(part, r["key"], z["v"])
                    parts.append(f"{head}: belirsiz ({g['res']}/{b['res']} çözülmüş, taraf başına {so.MIN_FLIP})"
                                 + (f" — {ln}" if ln else ""))
                else:
                    parts.append(f"{head} {tag}: alan {g['w']} TP / {g['l']} SL (WR {_wr(g)}) vs almayan "
                                 f"{b['w']} TP / {b['l']} SL (WR {_wr(b)}) — {z['text']}")
            out = _h(lvl, _VERDICT_TEXT[lvl], _VERDICT_WHY[(lvl, vds[0]["v"] < 0)] + " " + " · ".join(parts))
        out["cells"] = cells
        out["since"] = since
        r["out"] = out
    tr = so.total_ranking(sub, thr)
    hi, lo = tr["hi"], tr["lo"]

    def side(st):
        return (f"{st['w']} TP / {st['l']} SL · WR %{st['wr']:.0f}" if st["res"] else "çözülmüş yok")

    tr["text"] = {"ok": "İyi — skor kazananı seçiyor",
                  "warn": "Kötü — skor kazananı seçmiyor (≥ eşik olanlar elenenlerden iyi değil)",
                  "bad": "Çok kötü — skor ters çalışıyor (≥ eşik olanlar elenenlerden kötü)",
                  "na": "Belirsiz — " + ("veri az" if tr["text"] == "veri az" else "fark şansla ayrılamıyor")}[tr["level"]]
    if tr["d"] is not None:
        tr["text"] += f" (WR farkı {tr['d']:+.0f} puan)"
    if tr["level"] == "warn":
        tr["level"] = "bad"          # sistem kazanmiyorken "siralamiyor" uyari degil sorun (kullanici 04.10)
    tr["thr"] = thr
    tr["hi_txt"], tr["lo_txt"] = side(hi), side(lo)
    tr["n"] = len(sub)
    tr["counts"] = {k: sum(1 for r in rows if r.get("out") and r["out"]["level"] == k) for k in ("ok", "warn", "bad", "na")}
    return tr
