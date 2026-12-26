"""
NL -> SQL tool: turns a question in natural language into a SQL query,
runs it on the NBA database (read-only) and answers in French.
"""

import re

from langchain_community.utilities import SQLDatabase
from langchain_mistralai import ChatMistralAI

from utils.config import MISTRAL_API_KEY, MODEL_NAME, NBA_DB_FILE

from pathlib import Path

# Few-shot examples: similar to the test questions, never the same ones (no data leakage)
FEW_SHOT_EXAMPLES = """
Question: Qui a marqué le plus de paniers à 3 points ?
SQL: SELECT p.name, ps.three_pm FROM player_stats ps JOIN players p ON ps.player_id = p.player_id ORDER BY ps.three_pm DESC LIMIT 1;

Question: Qui a le plus de passes décisives chez les Boston Celtics ?
SQL: SELECT p.name, ps.ast FROM player_stats ps JOIN players p ON ps.player_id = p.player_id JOIN teams t ON ps.teams_code = t.code WHERE t.name LIKE '%Celtics%' ORDER BY ps.ast DESC LIMIT 1;

Question: Qui a le meilleur pourcentage aux lancers francs avec au moins 100 tentatives ?
SQL: SELECT p.name, ps.ft_pct, ps.fta FROM player_stats ps JOIN players p ON ps.player_id = p.player_id WHERE ps.fta >= 100 ORDER BY ps.ft_pct DESC LIMIT 1;
"""

SQL_PROMPT = """You write SQLite queries for an NBA statistics database (season 2024-25).
Rules:
- player_stats has ONE row per player: do not use SUM or GROUP BY to rank players.
- To filter on a team, JOIN teams and use its full name with LIKE; never guess team codes.
- When ranking a percentage, require a minimum number of attempts.

Database schema:
{schema}

Examples:
{examples}

Answer with ONE SQL query only, no explanation, no markdown.
Question: {question}
SQL:"""

ANSWER_PROMPT = """Question: {question}
SQL query: {sql}
SQL result: {result}

Answer the question in French, in one or two sentences, using ONLY the SQL result.
If the result is empty, say that the data does not allow an answer."""

# Read-only connection: the database refuses any write, whatever the query
DB_PATH = Path(__file__).resolve().parent.parent / NBA_DB_FILE  # absolute path: works from any folder
db = SQLDatabase.from_uri(f"sqlite:///file:{DB_PATH}?mode=ro&uri=true")

llm = ChatMistralAI(model=MODEL_NAME, api_key=MISTRAL_API_KEY, temperature=0)

def clean_sql(text: str) -> str:
    """Remove the markdown fences (```sql ... ```) the LLM sometimes adds."""
    return re.sub(r"```(sql)?", "", text).strip()


def is_read_only(sql: str) -> bool:
    """First safety layer: only SELECT queries are executed."""
    return sql.lstrip().upper().startswith("SELECT")


def ask_sql(question: str) -> dict:
    """Question in French -> SQL query -> result -> answer in French."""
    prompt = SQL_PROMPT.format(schema=db.get_table_info(), examples=FEW_SHOT_EXAMPLES, question=question)
    sql = clean_sql(llm.invoke(prompt).content)

    if not is_read_only(sql):
        return {"question": question, "sql": sql, "result": None,
                "answer": "Requête refusée : seules les lectures (SELECT) sont autorisées."}
    try:
        result = db.run(sql)
    except Exception as e:  # invalid SQL written by the LLM
        return {"question": question, "sql": sql, "result": None, "answer": f"Erreur SQL : {e}"}

    answer = llm.invoke(ANSWER_PROMPT.format(question=question, sql=sql, result=result)).content.strip()
    return {"question": question, "sql": sql, "result": result, "answer": answer}
