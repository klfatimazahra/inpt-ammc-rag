"""Accès PostgreSQL. Le SQL reste visible dans le code qui l'utilise : ici, seulement la connexion."""
from contextlib import contextmanager
from pathlib import Path
from psycopg import OperationalError
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

ENVIRONMENTS = ("dev", "main")


class Database:
    def __init__(self, url, environment="dev"):
        if not url:
            raise ValueError("Configurer DATABASE_URL")
        if environment not in ENVIRONMENTS:
            raise ValueError("AMMC_ENV doit être dev ou main")
        self.environment = environment
        # autocommit : une lecture seule = un aller-retour. Les écritures ouvrent leur transaction ci-dessous.
        self.pool = ConnectionPool(url, min_size=0, max_size=3, open=True, timeout=30,
                                   configure=self._use_schema,
                                   kwargs={"row_factory": dict_row, "connect_timeout": 15, "autocommit": True})

    def _use_schema(self, conn):
        # Les mêmes requêtes fonctionnent en dev et en main : seul le schéma change.
        conn.execute(f"set search_path to {self.environment}, public")

    @contextmanager
    def transaction(self):
        """with db.transaction() as conn: … → tout est validé ensemble, ou rien."""
        self.pool.check()                # une écriture ne se rejoue pas : on vérifie la connexion avant
        with self.pool.connection() as conn, conn.transaction():
            yield conn

    def rows(self, sql, params=None):
        """Lecture seule. Si la connexion a été coupée pendant une pause, on la remplace et on relit."""
        try:
            return self._read(sql, params)
        except PoolTimeout:              # base injoignable : inutile d'insister
            raise
        except OperationalError:
            self.pool.check()
            return self._read(sql, params)

    def _read(self, sql, params):
        with self.pool.connection() as conn:
            return conn.execute(sql, params).fetchall()

    def row(self, sql, params=None):
        found = self.rows(sql, params)
        return found[0] if found else None

    def run(self, sql, params=None):
        with self.transaction() as conn:
            return conn.execute(sql, params).rowcount

    def install(self):
        with self.transaction() as conn:
            conn.execute(f"create schema if not exists {self.environment}")
            conn.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))

    def close(self):
        self.pool.close()
