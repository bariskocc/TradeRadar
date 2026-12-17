from datetime import datetime, timedelta

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase

from app.config import DATABASE_URL

_ENGINE_KW: dict = {"echo": False}
if "sqlite" in (DATABASE_URL or ""):
    _ENGINE_KW["connect_args"] = {"timeout": 30}
engine = create_async_engine(DATABASE_URL, **_ENGINE_KW)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


# Mevcut DB'ye sonradan eklenen kolonlar (basit ileri-migrasyon).
_MIGRATIONS: dict[str, list[tuple[str, str]]] = {
    "signals": [
        ("entry_filled_time", "ALTER TABLE signals ADD COLUMN entry_filled_time DATETIME"),
        ("smt_pair", "ALTER TABLE signals ADD COLUMN smt_pair VARCHAR"),
        ("tg_message_id", "ALTER TABLE signals ADD COLUMN tg_message_id INTEGER"),
        ("pd_array", "ALTER TABLE signals ADD COLUMN pd_array VARCHAR"),
        ("c2_closed", "ALTER TABLE signals ADD COLUMN c2_closed BOOLEAN DEFAULT 0"),
        ("weekly_bias", "ALTER TABLE signals ADD COLUMN weekly_bias VARCHAR"),
        ("initial_stop_loss", "ALTER TABLE signals ADD COLUMN initial_stop_loss FLOAT"),
        ("partial_hit", "ALTER TABLE signals ADD COLUMN partial_hit BOOLEAN DEFAULT 0"),
        ("trail_active", "ALTER TABLE signals ADD COLUMN trail_active BOOLEAN DEFAULT 0"),
        ("mfe_price", "ALTER TABLE signals ADD COLUMN mfe_price FLOAT"),
        ("planned_rr", "ALTER TABLE signals ADD COLUMN planned_rr FLOAT"),
        ("mss_ref_time", "ALTER TABLE signals ADD COLUMN mss_ref_time DATETIME"),
        ("entry_model", "ALTER TABLE signals ADD COLUMN entry_model VARCHAR"),
        ("bpr_low", "ALTER TABLE signals ADD COLUMN bpr_low FLOAT"),
        ("bpr_high", "ALTER TABLE signals ADD COLUMN bpr_high FLOAT"),
        ("ifvg_low", "ALTER TABLE signals ADD COLUMN ifvg_low FLOAT"),
        ("ifvg_high", "ALTER TABLE signals ADD COLUMN ifvg_high FLOAT"),
        ("protection_armed_time", "ALTER TABLE signals ADD COLUMN protection_armed_time DATETIME"),
        ("exit_reason", "ALTER TABLE signals ADD COLUMN exit_reason VARCHAR"),
        ("partial_size", "ALTER TABLE signals ADD COLUMN partial_size FLOAT"),
        ("partial_price", "ALTER TABLE signals ADD COLUMN partial_price FLOAT"),
        ("partial_rr", "ALTER TABLE signals ADD COLUMN partial_rr FLOAT"),
        ("partial_time", "ALTER TABLE signals ADD COLUMN partial_time DATETIME"),
        ("tg_potential_id", "ALTER TABLE signals ADD COLUMN tg_potential_id INTEGER"),
        ("tg_potential_state", "ALTER TABLE signals ADD COLUMN tg_potential_state VARCHAR"),
        ("closed_at", "ALTER TABLE signals ADD COLUMN closed_at DATETIME"),
        ("prefill_run", "ALTER TABLE signals ADD COLUMN prefill_run FLOAT"),
        ("prefill_cov", "ALTER TABLE signals ADD COLUMN prefill_cov INTEGER"),
        ("entry_moved_at", "ALTER TABLE signals ADD COLUMN entry_moved_at DATETIME"),
        ("far_mss_from", "ALTER TABLE signals ADD COLUMN far_mss_from FLOAT"),
        ("orderless_touch_at", "ALTER TABLE signals ADD COLUMN orderless_touch_at DATETIME"),
        ("rsi_div", "ALTER TABLE signals ADD COLUMN rsi_div INTEGER"),
    ],
    "setup_journal": [
        ("shadow", "ALTER TABLE setup_journal ADD COLUMN shadow VARCHAR"),
        ("score_parts", "ALTER TABLE setup_journal ADD COLUMN score_parts VARCHAR"),
        ("features", "ALTER TABLE setup_journal ADD COLUMN features VARCHAR"),
        ("parts_at_levels", "ALTER TABLE setup_journal ADD COLUMN parts_at_levels VARCHAR"),
        ("features_at_levels", "ALTER TABLE setup_journal ADD COLUMN features_at_levels VARCHAR"),
        ("entries", "ALTER TABLE setup_journal ADD COLUMN entries VARCHAR"),
        ("retrace", "ALTER TABLE setup_journal ADD COLUMN retrace VARCHAR"),
        ("prefill", "ALTER TABLE setup_journal ADD COLUMN prefill VARCHAR"),
        ("first_bar", "ALTER TABLE setup_journal ADD COLUMN first_bar BOOLEAN"),
        ("pre_c2", "ALTER TABLE setup_journal ADD COLUMN pre_c2 VARCHAR"),
        ("parts_final", "ALTER TABLE setup_journal ADD COLUMN parts_final VARCHAR"),
    ],
    # 24.10: /potential-signals -- bildirim anindaki seviyeler + iptal nedeni.
    "potential_notices": [
        ("score", "ALTER TABLE potential_notices ADD COLUMN score INTEGER"),
        ("entry", "ALTER TABLE potential_notices ADD COLUMN entry FLOAT"),
        ("sl", "ALTER TABLE potential_notices ADD COLUMN sl FLOAT"),
        ("tp", "ALTER TABLE potential_notices ADD COLUMN tp FLOAT"),
        ("rr", "ALTER TABLE potential_notices ADD COLUMN rr FLOAT"),
        ("model", "ALTER TABLE potential_notices ADD COLUMN model VARCHAR"),
        ("cancel_reason", "ALTER TABLE potential_notices ADD COLUMN cancel_reason VARCHAR"),
        # 11.11: yeni bildirim zinciri (CRT -> WAITING -> dolum -> sonuc) + sayfadaki CISD sutunu
        ("cisd_time", "ALTER TABLE potential_notices ADD COLUMN cisd_time DATETIME"),
        ("wait_at", "ALTER TABLE potential_notices ADD COLUMN wait_at DATETIME"),
        ("filled_at", "ALTER TABLE potential_notices ADD COLUMN filled_at DATETIME"),
        ("partial_at", "ALTER TABLE potential_notices ADD COLUMN partial_at DATETIME"),
        ("result", "ALTER TABLE potential_notices ADD COLUMN result VARCHAR"),
        ("result_at", "ALTER TABLE potential_notices ADD COLUMN result_at DATETIME"),
        ("result_r", "ALTER TABLE potential_notices ADD COLUMN result_r FLOAT"),
        ("tracked_to", "ALTER TABLE potential_notices ADD COLUMN tracked_to DATETIME"),
    ],
    "exchange_orders": [
        ("funding_usd", "ALTER TABLE exchange_orders ADD COLUMN funding_usd FLOAT"),
    ],
}


async def _backfill_closed_at(conn) -> None:
    """closed_at kolonundan once kapanan kayitlar: dolum (yoksa CISD) + duration_hours.

    Iki kapanis yolu da sureyi bu referanstan kapanis anina kadar yazdigi icin kapanis
    ani ±3 dk (0.1 saat yuvarlama) hassasiyetle geri elde edilir. Bir kez doldurulan
    kayda tekrar dokunulmaz.
    """
    rows = (await conn.execute(text(
        "SELECT id, entry_filled_time, cisd_time, duration_hours FROM signals "
        "WHERE closed_at IS NULL AND result IS NOT NULL AND duration_hours IS NOT NULL"
    ))).fetchall()
    is_sqlite = "sqlite" in (DATABASE_URL or "")
    for sid, filled, cisd, dur in rows:
        ref = filled or cisd
        if ref is None:
            continue
        if isinstance(ref, str):
            ref = datetime.fromisoformat(ref)
        closed = ref.replace(tzinfo=None) + timedelta(hours=float(dur))
        value = closed.strftime("%Y-%m-%d %H:%M:%S.%f") if is_sqlite else closed
        await conn.execute(text("UPDATE signals SET closed_at = :c WHERE id = :i"), {"c": value, "i": sid})


async def _relax_paper_entry_price(conn) -> None:
    """paper_trades.entry_price'taki NOT NULL'u kaldir (25.09: giris fiyati zorunlu degil).

    SQLite bir kolonun kisitini ALTER ile degistiremez; tablo kendi CREATE cumlesinden
    yeniden kurulur, veri ve indeksler aynen tasinir. Kisit zaten yoksa hicbir sey yapmaz.
    """
    if "sqlite" not in (DATABASE_URL or ""):
        return
    info = (await conn.exec_driver_sql("PRAGMA table_info(paper_trades)")).fetchall()
    if not any(row[1] == "entry_price" and row[3] for row in info):
        return
    create_sql = (await conn.exec_driver_sql(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='paper_trades'")).scalar()
    new_sql = create_sql.replace("entry_price FLOAT NOT NULL", "entry_price FLOAT", 1)
    if new_sql == create_sql:
        return                                         # beklenmeyen sema: dokunma
    new_sql = new_sql.replace("CREATE TABLE paper_trades", "CREATE TABLE paper_trades__new", 1)
    indexes = [r[0] for r in (await conn.exec_driver_sql(
        "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name='paper_trades' "
        "AND sql IS NOT NULL")).fetchall()]
    await conn.exec_driver_sql(new_sql)
    await conn.exec_driver_sql("INSERT INTO paper_trades__new SELECT * FROM paper_trades")
    await conn.exec_driver_sql("DROP TABLE paper_trades")
    await conn.exec_driver_sql("ALTER TABLE paper_trades__new RENAME TO paper_trades")
    for ddl in indexes:
        await conn.exec_driver_sql(ddl)


async def _signals_autoincrement(conn) -> None:
    """signals tablosunu AUTOINCREMENT'e cevir (29.11).

    Duz `INTEGER PRIMARY KEY` tablosunda SQLite yeni satira max(id)+1 verir: en son kaydedilen sinyal silinince
    (dolmadan silinen bekleyen sinyal -- gunde birkac kez) numarasi bir sonraki sinyale gecer. Log/Telegram/
    kullanicinin "#258" atiflari baska sinyale kayiyordu. AUTOINCREMENT `sqlite_sequence`'te en buyuk numarayi
    tutar, silinen numara bir daha verilmez. Tablo kendi CREATE cumlesinden yeniden kurulur (veri + indeks aynen);
    zaten AUTOINCREMENT ise ya da sema beklenmedikse dokunmaz. Sayac donusum anindaki max(id)'den baslar --
    daha once silinmis daha buyuk numaralar bilinemez.
    """
    if "sqlite" not in (DATABASE_URL or ""):
        return
    create_sql = (await conn.exec_driver_sql(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='signals'")).scalar()
    if not create_sql or "AUTOINCREMENT" in create_sql.upper():
        return
    import re
    new_sql, n_pk = re.subn(r",\s*PRIMARY KEY \(id\)", "", create_sql, count=1)
    new_sql, n_id = re.subn(r"\bid INTEGER NOT NULL,", "id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,", new_sql, count=1)
    if n_pk != 1 or n_id != 1:
        return                                         # beklenmeyen sema: dokunma
    new_sql = new_sql.replace("CREATE TABLE signals", "CREATE TABLE signals__new", 1)
    cols = [r[1] for r in (await conn.exec_driver_sql("PRAGMA table_info(signals)")).fetchall()]
    col_list = ", ".join(f'"{c}"' for c in cols)
    indexes = [r[0] for r in (await conn.exec_driver_sql(
        "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name='signals' "
        "AND sql IS NOT NULL")).fetchall()]
    await conn.exec_driver_sql(new_sql)
    await conn.exec_driver_sql(f"INSERT INTO signals__new ({col_list}) SELECT {col_list} FROM signals")
    await conn.exec_driver_sql("DROP TABLE signals")
    await conn.exec_driver_sql("ALTER TABLE signals__new RENAME TO signals")
    for ddl in indexes:
        await conn.exec_driver_sql(ddl)


async def _apply_column_migrations(conn) -> None:
    for table, columns in _MIGRATIONS.items():
        res = await conn.exec_driver_sql(f"PRAGMA table_info({table})")
        existing = {row[1] for row in res.fetchall()}
        for col_name, ddl in columns:
            if col_name not in existing:
                await conn.exec_driver_sql(ddl)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await _apply_column_migrations(conn)
        if "sqlite" in (DATABASE_URL or ""):
            await conn.exec_driver_sql("PRAGMA journal_mode=WAL")
            await conn.exec_driver_sql("PRAGMA busy_timeout=5000")
            await conn.exec_driver_sql("PRAGMA synchronous=NORMAL")
    # Veri guncellemesi AYRI transaction'da: UPDATE acik bir transaction baslatir ve ayni
    # blokta ardindan gelen `PRAGMA synchronous` "Safety level may not be changed inside a
    # transaction" ile uygulama acilisini dusuruyordu (14.09 16:11).
    async with engine.begin() as conn:
        await _backfill_closed_at(conn)
        await _relax_paper_entry_price(conn)
        await _signals_autoincrement(conn)


async def get_db():
    async with async_session() as session:
        yield session
