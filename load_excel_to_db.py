"""
Load the NBA Excel file into a SQLite database.

Pipeline:
    1. Read the "Equipe" sheet (teams) and the "Données NBA" sheet (players).
    2. Validate every player row with Pydantic (utils/schemas.py).
    3. Create the tables from sql/schema.sql (the database is rebuilt from scratch).
    4. Insert teams, players and their statistics.

Usage (from the project root):
    python load_excel_to_db.py
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from utils.config import EXCEL_FILE, NBA_DB_FILE, SEASON, SQL_SCHEMA_FILE
from utils.schemas import read_players_sheet, validate_players
TEAMS_SHEET = "Equipe"

def read_teams(excel_path: str) -> pd.DataFrame:
    """Read the 'teams' sheet and give its columns simple names."""
    df = pd.read_excel(excel_path, sheet_name=TEAMS_SHEET)
    df.columns = ["code", "name"]  # "Code", "Nom complet de l'équipe"
    df["code"] = df["code"].str.strip()
    df["name"] = df["name"].str.strip()
    return df


def create_database(db_path: Path, schema_path: Path) -> sqlite3.Connection:
    """Delete the old database (if any) and create the empty tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)  # rebuild from scratch: running the script twice gives the same result
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite does not check foreign keys unless asked
    conn.executescript(schema_path.read_text(encoding="utf-8"))
    return conn


def main():
    # 1. Read
    teams = read_teams(EXCEL_FILE)
    players_df = read_players_sheet(EXCEL_FILE)

    # 2. Validate with Pydantic
    players, rejected = validate_players(players_df)
    print(f"Players: {len(players)} valid, {len(rejected)} rejected")
    for r in rejected:
        print("  rejected:", r)

    unknown_teams = {p.teams for p in players} - set(teams["code"])
    if unknown_teams:
        sys.exit(f"Team codes missing from the '{TEAMS_SHEET}' sheet: {unknown_teams}")

    # 3. Create the tables
    conn = create_database(Path(NBA_DB_FILE), Path(SQL_SCHEMA_FILE))

    # 4. Insert. "with conn" = one transaction: everything is saved, or nothing if an error occurs.
    with conn:
        conn.executemany(
            "INSERT INTO teams (code, name) VALUES (:code, :name)",
            teams.to_dict("records"),
        )

        for p in players:
            cursor = conn.execute("INSERT INTO players (name) VALUES (?)", (p.player,))
            player_id = cursor.lastrowid  # the id SQLite has just generated

            # model_dump() turns the Pydantic object into a dict {field name: value}.
            # The field names were chosen to match the column names of player_stats.
            stats = p.model_dump(exclude={"player", "teams", "quality_flags"})
            stats.update(
                player_id=player_id,
                teams_code=p.teams,
                season=SEASON,
                quality_flags="; ".join(p.quality_flags) or None,  # None -> NULL when no flag
            )
            columns = ", ".join(stats)
            placeholders = ", ".join(f":{c}" for c in stats)
            conn.execute(f"INSERT INTO player_stats ({columns}) VALUES ({placeholders})", stats)

    # Quick check
    for table in ["teams", "players", "player_stats"]:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"{table}: {count} rows")
    top = conn.execute("""
        SELECT p.name, t.name, s.pts
        FROM player_stats s
        JOIN players p ON p.player_id = s.player_id
        JOIN teams t ON t.code = s.teams_code
        ORDER BY s.pts DESC LIMIT 1
    """).fetchone()
    print(f"Top scorer: {top}")
    conn.close()
    print(f"Database saved to {NBA_DB_FILE}")


if __name__ == "__main__":
    main()