import sqlite3

from src.sql_service import SQLService

service = SQLService()

# Test valid query
print("\n=== VALID QUERY ===")

result = service.execute_query(
    "SELECT COUNT(*) AS total FROM experiments"
)

print(result)

assert result["rows"] == [[16]]


# Test forbidden operations
print("\n=== SECURITY TESTS ===")

forbidden_queries = [
    "DELETE FROM datasets",
    "DROP TABLE models",
    "UPDATE experiments SET accuracy = 1",
    "SELECT * FROM sqlite_master",
    "WITH x AS (SELECT 1) DELETE FROM datasets",
    "SELECT * FROM models; SELECT * FROM datasets"
]

for query in forbidden_queries:

    try:

        service.execute_query(query)

    except (ValueError, sqlite3.Error):

        print("Blocked:", query)

    else:

        raise AssertionError(
            f"Unsafe query accepted: {query}"
        )


# Verify database unchanged
result = service.execute_query(
    "SELECT COUNT(*) FROM experiments"
)

assert result["rows"] == [[16]]

print("\nSQL security tests passed!")