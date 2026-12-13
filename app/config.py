from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _require_env(name: str) -> str:
    value = (os.getenv(name) or "").strip()
    if not value:
        raise RuntimeError(f"{name} .env icinde tanimli olmali")
    return value


SECRET_KEY = _require_env("SECRET_KEY")
ADMIN_USERNAME = _require_env("ADMIN_USERNAME")
ADMIN_PASSWORD = _require_env("ADMIN_PASSWORD")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Haber bildirimi (app/news.py) — sinyal botundan AYRI bir Telegram botu. Token yoksa
# bildirim gitmez ama takvim/sonuc yine cekilir (Open Signals haber kutusu icin).
NEWS_ENABLED = (os.getenv("NEWS_ENABLED", "1").strip().lower() not in ("0", "false", "no", ""))
NEWS_TELEGRAM_BOT_TOKEN = os.getenv("NEWS_TELEGRAM_BOT_TOKEN", "").strip()
NEWS_TELEGRAM_CHAT_ID = os.getenv("NEWS_TELEGRAM_CHAT_ID", "").strip()
NEWS_CURRENCIES = tuple(c.strip().upper() for c in os.getenv("NEWS_CURRENCIES", "USD").split(",") if c.strip())
NEWS_ALERT_MINUTES = int(os.getenv("NEWS_ALERT_MINUTES", "15"))
NEWS_MORNING_HOUR = int(os.getenv("NEWS_MORNING_HOUR", "9"))   # TSI
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite+aiosqlite:///{BASE_DIR / 'traderadar.db'}")

ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 30  # 30 gun (10.12, kullanici: telefonda her gun giris yapmasin; yalniz ev agi)

# ──────────────────── Loglama ────────────────────
# Scanner/CRT karar loglari (NEW WAITING, SKIPPED, BACKFILL FILL ...) INFO'dadir.
LOG_LEVEL = (os.getenv("LOG_LEVEL") or "INFO").upper()
LOG_FILE_MAX_BYTES = int(os.getenv("LOG_FILE_MAX_BYTES", str(5 * 1024 * 1024)))
LOG_BACKUP_COUNT = int(os.getenv("LOG_BACKUP_COUNT", "5"))

# ──────────────────── BingX veri kaynagi ────────────────────
BINGX_REST_BASE = os.getenv("BINGX_REST_BASE", "https://open-api.bingx.com")
BINGX_WS_URL = os.getenv("BINGX_WS_URL", "wss://open-api-swap.bingx.com/swap-market")

# Bootstrap'ta cekilecek gecmis mum sayilari (timeframe basina)
BOOTSTRAP_LIMITS = {
    "4h": 120,
    "1d": 60,
    "15m": 200,
    "1h": 200,
    "5m": 300,
}

# Seans sembolleri (FX/metal/endeks/petrol) icin 4H ve 1D serileri BingX'ten
# degil, 1H'ten NY-hizali sentezlenir (bkz. app/session.py). Olu seans (haftanin
# 48 saati) elendigi icin takvim saatinin ~5/7'si canli kalir:
#   60 islem gunu = 1440 canli saat ~= 2016 takvim saati
# BingX tek istekte en fazla 1000 mum dondurdugunden sayfalanarak cekilir.
SESSION_1H_BARS = int(os.getenv("SESSION_1H_BARS", "2100"))
SESSION_1H_PAGE = 1000

# 1W-4H stratejisi (28.09): haftalik HTF 1D'den sentezlenir ve CRT tespiti >= 16 haftalik mum
# + ATR14 ister; aylik bias/PMH-PML icin 2 kapali ay gerekir. Bugunku seriler yetmiyor (kripto 1D
# 60 bar ~ 8 hafta, seans 1H 2100 bar ~ 12 hafta). Bu yuzden 1W evrenine AYRI, uzun bir 1D
# gecmisi (store "1d_deep") tutulur; 1h/4h/1d serileri eskisiyle birebir ayni kalir.
# - Kripto (BTC/ETH): ayni 1D istegi daha buyuk limitle (ek istek YOK), kuyrugu "1d"ye yazilir.
# - Seans: derin 1H sayfasi yalniz "1d_deep" yoksa (acilis) cekilir (~5 sayfa, 2100'un 3'u yerine).
W1_DAILY_BARS = int(os.getenv("W1_DAILY_BARS", "400"))
W1_SESSION_1H_BARS = int(os.getenv("W1_SESSION_1H_BARS", "4400"))

# 1H-5M stratejisi 28.09'da KAPATILDI (kullanici karari; yerine 1W-4H). Kod duruyor: True yapmak
# 5m aboneliklerini, bootstrap'i ve 1H tespitini geri acar (scanner.STRATEGY_CFG'deki yorumlu
# 1H blogu da acilmali).
H1_5M_ENABLED = False
# 1W-4H CRT stratejisi 22.11'de KAPATILDI (kullanici karari: 28.09'dan beri 8 haftada 1 sinyal). Kod, ayar
# (STRATEGY_CFG["1w"]) ve veri yuklemesi ("1d_deep": S/D 1H/15m evreni + Charts 1W de kullaniyor) duruyor; yalniz TESPIT
# durur -- acik 1W Journal satirlari / potansiyel zincirleri fiyatla sonuclanmaya devam eder. Geri acmak: True.
W1_ENABLED = False
# S/D 1H olcumu icin 5m veri (03.11, kullanici): 1D evreni (BTC/ETH + FX/metal/endeks/petrol, 30 sembol) 5m abonelik +
# bootstrap. 1H CRT stratejisini ACMAZ (get_h1_symbols_flat bos kalir); 5m kapanisi yalniz Journal `sd1h` izlemesine gider.
# 29.11 (kullanici): S/D stratejisi komple kapatildi -- 5m abonelik / bootstrap da kapali (yalniz S/D icindi).
# SD_5M_ENABLED = os.getenv("SD_5M_ENABLED", "1") == "1"
SD_5M_ENABLED = False

# Bakim dongusu araligi (saniye): aktif sembol seti degisim kontrolu + gunluk
# 1D yenileme burada yapilir. Periyodik REST TARAMA YOKTUR; tespit tamamen WS
# olaylariyla (15m/4h kapanis) calisir. 0 => bakim dongusu kapali.
MAINTENANCE_INTERVAL_SEC = int(os.getenv("MAINTENANCE_INTERVAL_SEC", "1800"))

# ──────────────────── BingX otomatik islem (09.12, kullanici -- TODO 5q) ────────────────────
# Motorun 1D sinyalleri BingX'e gercek emir olarak gider (app/auto_trader.py). Varsayilan KAPALI: .env'de
# AUTO_TRADE_ENABLED=1 + anahtarlar olmadan hicbir emir istegi atilmaz. Ilk asama DEMO (VST) hesap.
# Anahtar yalniz okuma + perpetual islem izinli olmali, PARA CEKME IZNI KAPALI, IP beyaz listesi acik.
BINGX_API_KEY = os.getenv("BINGX_API_KEY", "").strip()
BINGX_API_SECRET = os.getenv("BINGX_API_SECRET", "").strip()
AUTO_TRADE_ENABLED = (os.getenv("AUTO_TRADE_ENABLED", "0").strip().lower() in ("1", "true", "yes"))
AUTO_TRADE_DEMO = (os.getenv("AUTO_TRADE_DEMO", "1").strip().lower() not in ("0", "false", "no"))
BINGX_TRADE_BASE_LIVE = "https://open-api.bingx.com"
BINGX_TRADE_BASE_DEMO = "https://open-api-vst.bingx.com"
AUTO_TRADE_TFS = tuple(t.strip() for t in os.getenv("AUTO_TRADE_TFS", "1d").split(",") if t.strip())
AUTO_TRADE_CAPITAL = float(os.getenv("AUTO_TRADE_CAPITAL", "30"))         # sanal sermaye ($) -- demo 100k VST verse de
AUTO_TRADE_RISK_PCT = float(os.getenv("AUTO_TRADE_RISK_PCT", "3"))        # islem basina risk, GUNCEL sanal bakiyeden
AUTO_TRADE_MAX_POSITIONS = int(os.getenv("AUTO_TRADE_MAX_POSITIONS", "5"))  # acik pozisyon + bekleyen emir toplami
AUTO_TRADE_MAX_MARGIN_PCT = float(os.getenv("AUTO_TRADE_MAX_MARGIN_PCT", "50"))  # toplam marj <= bakiyenin %50'si
# Skor esigi (13.12, kullanici: "motor ile arasinda hicbir fark olmasin"): bos = MOTORUN esigi (scanner._min_score_for,
# 1D 6) -- motorun actigi her sinyal borsaya gider. 09.12-13.12 arasi 7'ydi (motor 6'dan aciyordu). .env'de sayi
# verilirse o kullanilir (ayrisma bilerek istenmisse).
_ms = os.getenv("AUTO_TRADE_MIN_SCORE", "").strip()
AUTO_TRADE_MIN_SCORE = float(_ms) if _ms else None
AUTO_TRADE_SYNC_SEC = int(os.getenv("AUTO_TRADE_SYNC_SEC", "30"))         # uzlastirma dongusu araligi
