import sqlite3

from pathlib import Path
from contextlib import closing


BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "database" / "agentic_rag.db"


# Open database in read-only mode
with closing(
    sqlite3.connect(
        DB_PATH.as_uri() + "?mode=ro",
        uri=True
    )
) as conn:

    # ==============================
    # Test 1: Filtering
    # ==============================

    print("\n=== TEST 1: FILTER ===")

    rows = conn.execute("""
        SELECT name
        FROM datasets
        WHERE domain = ?
        ORDER BY dataset_id
    """, ("NLP",)).fetchall()

    for row in rows:
        print(row)

    assert len(rows) == 2


    # ==============================
    # Test 2: Join
    # ==============================

    print("\n=== TEST 2: JOIN ===")

    rows = conn.execute("""
        SELECT
            d.name,
            m.name,
            e.accuracy,
            e.f1_score
        FROM experiments e
        JOIN datasets d
            ON e.dataset_id = d.dataset_id
        JOIN models m
            ON e.model_id = m.model_id
        WHERE d.name = ?
        ORDER BY e.accuracy DESC
    """, ("Predictive Maintenance Demo",)).fetchall()

    for row in rows:
        print(row)

    assert len(rows) == 4
    assert rows[0][1] == "Random Forest"


    # ==============================
    # Test 3: Aggregation
    # ==============================

    print("\n=== TEST 3: AGGREGATION ===")

    rows = conn.execute("""
        SELECT
            m.name,
            COUNT(*) AS total_experiments,
            ROUND(AVG(e.f1_score), 4) AS average_f1
        FROM experiments e
        JOIN models m
            ON e.model_id = m.model_id
        GROUP BY m.model_id, m.name
        ORDER BY average_f1 DESC
    """).fetchall()

    for row in rows:
        print(row)

    assert len(rows) == 4


    # ==============================
    # Test 4: Foreign keys
    # ==============================

    print("\n=== TEST 4: FOREIGN KEYS ===")

    violations = conn.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    assert not violations

    print("No foreign key violations.")


print("\nAll database tests passed!")
