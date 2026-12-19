import io
import os
import re
import sqlite3
from datetime import datetime, date, timedelta


class DatabaseHandler:
    def __init__(self, db_path):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._initialize_database()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize_database(self):
        conn = self._connect()
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS registered_vehicles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_number TEXT UNIQUE NOT NULL,
                owner_name TEXT NOT NULL,
                vehicle_type TEXT NOT NULL,
                permission_status TEXT NOT NULL
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS entry_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_number TEXT NOT NULL,
                owner_name TEXT NOT NULL,
                vehicle_type TEXT NOT NULL,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                status TEXT NOT NULL,
                image_path TEXT
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS visitor_passes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                visitor_name TEXT NOT NULL,
                phone TEXT NOT NULL,
                vehicle_number TEXT NOT NULL,
                id_type TEXT NOT NULL,
                purpose TEXT NOT NULL,
                entry_time TEXT NOT NULL
            )
            """
        )

        conn.commit()

        cursor.execute("SELECT COUNT(1) FROM registered_vehicles")
        if cursor.fetchone()[0] == 0:
            cursor.executemany(
                "INSERT INTO registered_vehicles (vehicle_number, owner_name, vehicle_type, permission_status) VALUES (?, ?, ?, ?)",
                [
                    ("KA01AB1234", "Amit Kumar", "Car", "allowed"),
                    ("TN02XY5678", "Sneha Patel", "SUV", "allowed"),
                    ("DL4CAF5040", "Ravi Sharma", "Car", "denied"),
                ],
            )
            conn.commit()

        conn.close()

    def add_vehicle(self, vehicle_number, owner_name, vehicle_type, permission_status):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO registered_vehicles (vehicle_number, owner_name, vehicle_type, permission_status) VALUES (?, ?, ?, ?)",
            (vehicle_number, owner_name, vehicle_type, permission_status),
        )
        conn.commit()
        conn.close()

    def _normalize_plate(self, plate_text):
        if not plate_text:
            return ""
        return re.sub(r"[^A-Z0-9]", "", plate_text.upper()).strip()

    def _levenshtein_distance(self, a, b):
        if a == b:
            return 0
        if len(a) == 0:
            return len(b)
        if len(b) == 0:
            return len(a)
        previous = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            current = [i]
            for j, cb in enumerate(b, start=1):
                insertions = previous[j] + 1
                deletions = current[j - 1] + 1
                substitutions = previous[j - 1] + (ca != cb)
                current.append(min(insertions, deletions, substitutions))
            previous = current
        return previous[-1]

    def get_vehicle_by_plate(self, vehicle_number):
        normalized = self._normalize_plate(vehicle_number)
        if not normalized:
            return None

        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM registered_vehicles WHERE vehicle_number = ?",
            (normalized,),
        )
        row = cursor.fetchone()
        if row:
            conn.close()
            return dict(row)

        cursor.execute("SELECT * FROM registered_vehicles")
        rows = cursor.fetchall()
        best_match = None
        best_distance = None

        for row in rows:
            registered = self._normalize_plate(row["vehicle_number"])
            if normalized == registered:
                best_match = row
                best_distance = 0
                break
            if normalized in registered or registered in normalized:
                best_match = row
                best_distance = 0
                break
            distance = self._levenshtein_distance(normalized, registered)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_match = row

        conn.close()
        if best_match and best_distance is not None and best_distance <= 2:
            return dict(best_match)
        return None

    def list_vehicles(self, limit=15, query=None):
        conn = self._connect()
        cursor = conn.cursor()
        if query:
            query_value = f"%{query}%"
            cursor.execute(
                "SELECT * FROM registered_vehicles WHERE vehicle_number LIKE ? OR owner_name LIKE ? ORDER BY id DESC LIMIT ?",
                (query_value, query_value, limit),
            )
        else:
            cursor.execute(
                "SELECT * FROM registered_vehicles ORDER BY id DESC LIMIT ?",
                (limit,),
            )
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def add_entry_log(self, vehicle_number, owner_name, status, image_path, vehicle_type="Unknown"):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO entry_logs (vehicle_number, owner_name, vehicle_type, entry_time, status, image_path) VALUES (?, ?, ?, ?, ?, ?)",
            (vehicle_number, owner_name, vehicle_type, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), status, image_path),
        )
        conn.commit()
        conn.close()

    def list_logs(self, limit=100, search=None, status=None):
        conn = self._connect()
        cursor = conn.cursor()
        conditions = []
        params = []
        if search:
            conditions.append("(vehicle_number LIKE ? OR owner_name LIKE ? OR status LIKE ?)")
            q = f"%{search}%"
            params.extend([q, q, q])
        if status:
            conditions.append("status = ?")
            params.append(status)
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        params.append(limit)
        cursor.execute(f"SELECT * FROM entry_logs {where} ORDER BY id DESC LIMIT ?", params)
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def delete_entry_log(self, log_id):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM entry_logs WHERE id = ?", (log_id,))
        conn.commit()
        conn.close()

    def add_visitor_pass(self, visitor_name, phone, vehicle_number, id_type, purpose):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO visitor_passes (visitor_name, phone, vehicle_number, id_type, purpose, entry_time) VALUES (?, ?, ?, ?, ?, ?)",
            (visitor_name, phone, vehicle_number, id_type, purpose, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()

    def get_stats(self):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(1) FROM registered_vehicles")
        total_vehicles = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(1) FROM entry_logs WHERE status = 'GRANTED'")
        granted = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(1) FROM entry_logs WHERE status = 'DENIED'")
        denied = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(1) FROM visitor_passes")
        visitor_passes = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(1) FROM entry_logs WHERE exit_time IS NULL")
        vehicles_inside = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(1) FROM entry_logs WHERE DATE(entry_time) = DATE('now', 'localtime')")
        entries_today = cursor.fetchone()[0]
        conn.close()
        return {
            "total_vehicles": total_vehicles,
            "granted": granted,
            "denied": denied,
            "visitor_passes": visitor_passes,
            "vehicles_inside": vehicles_inside,
            "entries_today": entries_today,
        }

    def get_daily_entry_counts(self, days=30):
        today = date.today()
        start_date = today - timedelta(days=days - 1)
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT DATE(entry_time) AS day, COUNT(1) AS total FROM entry_logs "
            "WHERE DATE(entry_time) >= ? "
            "GROUP BY day ORDER BY day ASC",
            (start_date.strftime("%Y-%m-%d"),),
        )
        rows = cursor.fetchall()
        conn.close()

        counts = {row["day"]: row["total"] for row in rows}
        result = []
        for offset in range(days):
            current_day = start_date + timedelta(days=offset)
            current_key = current_day.strftime("%Y-%m-%d")
            result.append({
                "day": current_key,
                "count": counts.get(current_key, 0),
            })
        return result

    def get_report_rows(self, start_date, end_date):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM entry_logs WHERE DATE(entry_time) BETWEEN ? AND ? ORDER BY entry_time ASC",
            (start_date, end_date),
        )
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def delete_vehicle(self, vehicle_id):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM registered_vehicles WHERE id = ?", (vehicle_id,))
        conn.commit()
        conn.close()

    def list_visitor_passes(self, limit=20):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM visitor_passes ORDER BY id DESC LIMIT ?", (limit,))
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]
