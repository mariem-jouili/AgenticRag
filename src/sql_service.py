import re
import time
import sqlite3

from contextlib import closing

from src.config import (
    SQL_DB_PATH,
    SQL_MAX_ROWS,
    SQL_TIMEOUT_SECONDS,
    SQL_MAX_QUERY_LENGTH
)


class SQLService:

    def __init__(self):

        if not SQL_DB_PATH.is_file():

            raise FileNotFoundError(
                "SQL database not found."
            )

        self.db_path = SQL_DB_PATH.resolve()

        self.allowed_tables = {
            "datasets",
            "models",
            "experiments"
        }

        self.allowed_functions = {
            "count",
            "avg",
            "sum",
            "min",
            "max",
            "round",
            "abs",
            "lower",
            "upper",
            "length",
            "like",
            "coalesce",
            "ifnull",
            "nullif"
        }

    # ==============================
    # SQL authorization
    # ==============================

    def authorize(
        self,
        action,
        arg1,
        arg2,
        db_name,
        source
    ):

        if action == sqlite3.SQLITE_SELECT:

            return sqlite3.SQLITE_OK

        if action == sqlite3.SQLITE_READ:

            if arg1 in self.allowed_tables:

                if db_name == "main":

                    return sqlite3.SQLITE_OK

                if db_name is None and arg2 == "":

                    return sqlite3.SQLITE_OK

        if action == sqlite3.SQLITE_FUNCTION:

            if (arg2 or "").lower() in self.allowed_functions:

                return sqlite3.SQLITE_OK

        return sqlite3.SQLITE_DENY

    # ==============================
    # Query execution
    # ==============================

    def execute_query(self, query):

        if not isinstance(query, str) or not query.strip():

            raise ValueError("Invalid SQL query.")

        query = query.strip()

        if len(query) > SQL_MAX_QUERY_LENGTH:

            raise ValueError("SQL query is too long.")

        if not re.match(
            r"^(SELECT|WITH)\b",
            query,
            re.IGNORECASE
        ):

            raise ValueError(
                "Only read-only SQL queries are allowed."
            )

        # Open database in read-only mode
        with closing(
            sqlite3.connect(
                self.db_path.as_uri() + "?mode=ro",
                uri=True,
                timeout=SQL_TIMEOUT_SECONDS
            )
        ) as conn:

            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA trusted_schema = OFF")

            conn.set_authorizer(self.authorize)

            conn.setlimit(
                sqlite3.SQLITE_LIMIT_LENGTH,
                1000000
            )

            conn.setlimit(
                sqlite3.SQLITE_LIMIT_SQL_LENGTH,
                SQL_MAX_QUERY_LENGTH
            )

            deadline = (
                time.monotonic() + SQL_TIMEOUT_SECONDS
            )

            # Interrupt expensive SQL queries
            conn.set_progress_handler(
                lambda: int(time.monotonic() > deadline),
                1000
            )

            cursor = conn.execute(query)

            if cursor.description is None:

                raise ValueError(
                    "Query must return results."
                )

            columns = [
                column[0]
                for column in cursor.description
            ]

            rows = cursor.fetchmany(SQL_MAX_ROWS + 1)

            truncated = len(rows) > SQL_MAX_ROWS

            rows = rows[:SQL_MAX_ROWS]

            return {
                "query": query,
                "columns": columns,
                "rows": [list(row) for row in rows],
                "row_count": len(rows),
                "truncated": truncated
            }