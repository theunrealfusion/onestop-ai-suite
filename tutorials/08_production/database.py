import sqlite3
from contextlib import closing
from threading import RLock


class Store:
    """Serialize reads and index replacement in the single-process teaching API."""
    def __init__(self, path):
        self.path = path
        self.lock = RLock()
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS passages (id INTEGER PRIMARY KEY, text TEXT)")

    def replace(self, passages):
        with self.lock, closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM passages")
            db.executemany("INSERT INTO passages(text) VALUES (?)", [(s,) for s in passages])

    def read(self):
        with self.lock, closing(sqlite3.connect(self.path)) as db:
            return [row[0] for row in db.execute("SELECT text FROM passages ORDER BY id")]
