import re
import sqlite3

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from src.config import (
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    SQL_MAX_ROWS
)

from src.sql_service import SQLService


class TextToSQL:

    def __init__(self):

        self.sql_service = SQLService()

        self.llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GOOGLE_API_KEY
        )

        self.chain = self.llm | StrOutputParser()

    # ==============================
    # Database schema
    # ==============================

    def get_schema(self):

        datasets = self.sql_service.execute_query(
            "SELECT name FROM datasets ORDER BY name"
        )

        models = self.sql_service.execute_query(
            "SELECT name FROM models ORDER BY name"
        )

        return f"""
        Table: datasets
        - dataset_id: INTEGER, primary key
        - name: TEXT
        - domain: TEXT
        - num_samples: INTEGER

        Table: models
        - model_id: INTEGER, primary key
        - name: TEXT
        - family: TEXT

        Table: experiments
        - experiment_id: INTEGER, primary key
        - dataset_id: INTEGER, foreign key
        - model_id: INTEGER, foreign key
        - accuracy: REAL, between 0 and 1
        - f1_score: REAL, macro-F1 between 0 and 1
        - training_time_seconds: REAL
        - data_origin: TEXT (simulated or measured)

        Relationships:
        experiments.dataset_id = datasets.dataset_id
        experiments.model_id = models.model_id

        Available datasets:
        {datasets['rows']}

        Available models:
        {models['rows']}
        """

    # ==============================
    # Generate SQL query
    # ==============================

    def generate_query(self, question):

        if not isinstance(question, str) or not question.strip():

            raise ValueError("Invalid question.")

        schema = self.get_schema()

        system_prompt = f"""
        You are a Text-to-SQL assistant.

        Generate one SQLite SELECT query based on
        the user's question and the database schema.

        Database schema:
        {schema}

        Rules:
        - Use only the available tables and columns.
        - Generate read-only SQL queries.
        - Never generate INSERT, UPDATE, DELETE or DROP.
        - Use JOIN when necessary.
        - Use WHERE for filtering.
        - Use aggregate functions when requested.
        - Do not combine simulated and measured
          experiments without distinguishing them.
        - Return at most {SQL_MAX_ROWS} rows.
        - Return only the SQL query, without explanations.
        - If the question cannot be answered using
          this database, return NOT_APPLICABLE.
        - For questions combining SQL and conceptual topics,
          answer only the structured database part using SQL.
        """

        response = self.chain.invoke([

            SystemMessage(
                content=system_prompt
            ),

            HumanMessage(
                content=question.strip()
            )

        ]).strip()

        # Remove Markdown SQL fences if present
        match = re.fullmatch(
            r"```(?:sql|sqlite)?\s*(.*?)\s*```",
            response,
            flags=re.DOTALL | re.IGNORECASE
        )

        if match:

            response = match.group(1).strip()

        if response.upper().rstrip(".") == "NOT_APPLICABLE":

            return None

        return response

    # ==============================
    # Execute Text-to-SQL
    # ==============================

    def run(self, question):

        query = None

        try:

            query = self.generate_query(question)

            if query is None:

                return {
                    "success": False,
                    "query": None,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "truncated": False,
                    "error": "Question not applicable to SQL."
                }

            result = self.sql_service.execute_query(
                query
            )

            return {
                **result,
                "success": True,
                "error": None,
                "data_notice": (
                    "Experiment results in the current "
                    "demo database are simulated."
                )
            }

        except (ValueError, sqlite3.Error) as exc:

            return {
                "success": False,
                "query": query,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "truncated": False,
                "error": (
                    f"SQL query rejected or failed: "
                    f"{type(exc).__name__}"
                )
            }