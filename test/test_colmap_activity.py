"""The activity observer must read counters without modifying the SfM database."""
import hashlib
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.activity import sample_activity, save_activity


class ActivityTest(unittest.TestCase):
    def test_samples_live_database_read_only_and_preserves_attempt_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            processed = Path(folder) / "processed"
            db = processed / "colmap/database.db"
            db.parent.mkdir(parents=True)
            with sqlite3.connect(db) as connection:
                for table in ("images", "keypoints", "matches"):
                    connection.execute(f"CREATE TABLE {table} (id INTEGER)")
                connection.executemany("INSERT INTO matches VALUES (?)", [(1,), (2,)])
            before = hashlib.sha256(db.read_bytes()).digest()
            data = sample_activity(processed, 123, ["colmap", "transitive_matcher"])
            self.assertEqual(data["phase"], "Transitive feature matching")
            self.assertEqual(data["pairs"], 2)
            self.assertEqual(data["stageStarted"], 123)
            self.assertEqual(before, hashlib.sha256(db.read_bytes()).digest())
            save_activity(processed, data)
            self.assertTrue((processed.parent / "preview/train.json").exists())


if __name__ == "__main__":
    unittest.main()
