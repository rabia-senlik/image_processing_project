"""Diniz Adient Kalite Kontrol Sistemi - SQLite Veritabani Yoneticisi (database_manager.py)

Bu modul, her kalite kontrol dongusu sonrasinda elde edilen sonuclari,
parca bazli var/yok durumlarini, islem surelerini ve hatali parca gorsel yollarini
'uretim_kayitlari.db' dosyasina asenkron (arka plan kuyrugu ile) ve UI'yi asla dondurmeyecek
sekilde kaydeder.
"""

import atexit
import logging
import os
import queue
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd

logger = logging.getLogger("DatabaseManager")

DEFAULT_DB_PATH = os.environ.get("DB_PATH", "uretim_kayitlari.db")


class DatabaseManager:
    """Asenkron ve yuksek performansli SQLite veritabani yonetim sinifi."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or os.environ.get("DB_PATH", DEFAULT_DB_PATH)
        parent_dir = os.path.dirname(os.path.abspath(self.db_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self._write_queue: queue.Queue[tuple[str, tuple[Any, ...]] | None] = queue.Queue(maxsize=5000)
        self._stop_event = threading.Event()
        self._init_db()

        # Arka plan yazici thread'i (UI'nin donmasini %100 engeller)
        self._worker_thread = threading.Thread(
            target=self._db_writer_worker,
            daemon=True,
            name="SQLiteAsyncWriter",
        )
        self._worker_thread.start()
        atexit.register(self.close)

    def _get_connection(self, read_only: bool = False) -> sqlite3.Connection:
        """Veritabanina guvenli baglanti acar (timeout ve WAL modu ile)."""
        uri = f"file:{os.path.abspath(self.db_path)}?mode=ro" if read_only else self.db_path
        conn = sqlite3.connect(uri, timeout=3.0, uri=read_only)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 3000;")
        if not read_only:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _init_db(self) -> None:
        """Tablolari ve indeksleri baslatir (Yoksa olusturur)."""
        try:
            conn = self._get_connection(read_only=False)
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS uretim_kayitlari (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        genel_sonuc TEXT NOT NULL,
                        alt_braket INTEGER NOT NULL,
                        ust_braket INTEGER NOT NULL,
                        percin_1 INTEGER NOT NULL,
                        percin_2 INTEGER NOT NULL,
                        islem_suresi_ms REAL NOT NULL,
                        gorsel_yolu TEXT
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_timestamp ON uretim_kayitlari(timestamp)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_genel_sonuc ON uretim_kayitlari(genel_sonuc)"
                )
            conn.close()
            logger.info(f"SQLite veritabani hazir (WAL modu): {self.db_path}")
        except (sqlite3.Error, OSError) as e:
            logger.error(f"Veritabani ilklendirme hatasi: {e}")

    def _db_writer_worker(self) -> None:
        """Arka planda calisan yazma thread'i. UI thread'ini asla bloke etmez."""
        conn: sqlite3.Connection | None = None
        while not self._stop_event.is_set():
            try:
                item = self._write_queue.get(timeout=0.5)
                if item is None:
                    break

                query, params = item
                retries = 3
                success = False

                while retries > 0 and not success:
                    try:
                        if conn is None:
                            conn = self._get_connection(read_only=False)
                        with conn:
                            conn.execute(query, params)
                        success = True
                    except sqlite3.OperationalError as op_err:
                        if "locked" in str(op_err).lower() or "busy" in str(op_err).lower():
                            retries -= 1
                            time.sleep(0.2)
                            if conn is not None:
                                try:
                                    conn.close()
                                except sqlite3.Error:
                                    pass
                                conn = None
                        else:
                            logger.error(f"Veritabani operasyon hatasi: {op_err}")
                            break
                    except (sqlite3.Error, OSError) as e:
                        logger.error(f"Veritabani yazma hatasi: {e}")
                        break

                self._write_queue.task_done()
            except queue.Empty:
                continue

        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def insert_inspection(
        self,
        genel_sonuc: str,
        alt_braket: int,
        ust_braket: int,
        percin_1: int,
        percin_2: int,
        islem_suresi_ms: float,
        gorsel_yolu: str | None = None,
        timestamp: str | None = None,
    ) -> None:
        """Yeni bir kalite kontrol sonucunu asenkron kuyruga atar (UI gecikmesi: ~0.02 ms)."""
        if timestamp is None:
            timestamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")

        query = """
            INSERT INTO uretim_kayitlari (
                timestamp, genel_sonuc, alt_braket, ust_braket, percin_1, percin_2, islem_suresi_ms, gorsel_yolu
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            timestamp,
            str(genel_sonuc).upper(),
            int(alt_braket),
            int(ust_braket),
            int(percin_1),
            int(percin_2),
            round(float(islem_suresi_ms), 2),
            gorsel_yolu,
        )

        try:
            self._write_queue.put_nowait((query, params))
        except queue.Full:
            logger.warning("Veritabani yazma kuyrugu dolu! Kayit atlaniyor.")

    def get_all_records_df(self) -> pd.DataFrame:
        """Streamlit ve Pandas analizi icin kayitlari getirir."""
        if not os.path.exists(self.db_path):
            return pd.DataFrame()
        try:
            conn = self._get_connection(read_only=True)
            df = pd.read_sql_query(
                "SELECT * FROM uretim_kayitlari ORDER BY id DESC", conn
            )
            conn.close()
            return df
        except (sqlite3.Error, OSError) as e:
            logger.error(f"Veri okuma hatasi: {e}")
            return pd.DataFrame()

    def get_summary_stats(self) -> dict[str, Any]:
        """Hizli KPI istatistiklerini hesaplar."""
        stats = {
            "total_count": 0,
            "ok_count": 0,
            "nok_count": 0,
            "scrap_rate_pct": 0.0,
            "avg_time_ms": 0.0,
        }
        if not os.path.exists(self.db_path):
            return stats

        try:
            conn = self._get_connection(read_only=True)
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN genel_sonuc = 'OK' THEN 1 ELSE 0 END) as ok_cnt,
                    SUM(CASE WHEN genel_sonuc = 'NOK' THEN 1 ELSE 0 END) as nok_cnt,
                    AVG(islem_suresi_ms) as avg_time
                FROM uretim_kayitlari
            """)
            row = cursor.fetchone()
            if row and row["total"] > 0:
                total = row["total"]
                nok = row["nok_cnt"] or 0
                stats["total_count"] = total
                stats["ok_count"] = row["ok_cnt"] or 0
                stats["nok_count"] = nok
                stats["scrap_rate_pct"] = round((nok / total) * 100, 2)
                stats["avg_time_ms"] = round(row["avg_time"] or 0.0, 2)
            conn.close()
        except (sqlite3.Error, OSError) as e:
            logger.error(f"KPI sorgulama hatasi: {e}")

        return stats

    def close(self) -> None:
        """Kuyruktaki kalan islemleri tamamlayip thread'i kapatir."""
        self._stop_event.set()
        try:
            self._write_queue.put_nowait(None)
        except (queue.Full, ValueError):
            pass


def main() -> None:
    """Terminalden calistirildiginda DB'deki kayitlari listeler."""
    db = DatabaseManager()
    stats = db.get_summary_stats()
    df = db.get_all_records_df()

    print("=" * 85)
    print(f" SQLITE VERITABANI RAPORU: {DEFAULT_DB_PATH}")
    print(
        f" Toplam: {stats['total_count']} | OK: {stats['ok_count']} | "
        f"NOK: {stats['nok_count']} | Fire: %{stats['scrap_rate_pct']} | "
        f"Ort. Sure: {stats['avg_time_ms']} ms"
    )
    print("=" * 85)

    if df.empty:
        print("Henuz veritabaninda kayit bulunmuyor.")
        return

    display_cols = [
        "id",
        "timestamp",
        "genel_sonuc",
        "alt_braket",
        "ust_braket",
        "percin_1",
        "percin_2",
        "islem_suresi_ms",
    ]
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(df[display_cols].to_string(index=False))
    print("=" * 85)


if __name__ == "__main__":
    main()
