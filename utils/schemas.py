"""
Pydantic models used to validate the NBA player statistics.

Cleaning policy:
    - CERTAIN problems are fixed (commas instead of dots in player names).
    - IMPOSSIBLE values reject the row (e.g. more shots made than attempted).
    - UNCERTAIN inconsistencies are kept as is but listed in `quality_flags`
      (we cannot know which value is wrong without the data owner).
"""

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

PLAYERS_SHEET = "Données NBA"
PCT_TOLERANCE = 1.0  # max gap (in points) between a stored % and the % recomputed from counts


class PlayerStats(BaseModel):
    """One row of the 'Données NBA' sheet (season totals of one player)."""

    # --- Identity ---
    player: str = Field(alias="Player")
    teams: str = Field(alias="Team", pattern=r"^[A-Z]{3}$")  # 3 capital letters, e.g. "LAL"
    age: int = Field(alias="Age", ge=15, le=50)              # wide bounds: only catch typos
    # --- Games (season totals) ---
    gp: int = Field(alias="GP", ge=0)
    w: int = Field(alias="W", ge=0)
    l: int = Field(alias="L", ge=0)
    minutes: float = Field(alias="Min", ge=0)
    # --- Scoring ---
    pts: int = Field(alias="PTS", ge=0)
    fgm: int = Field(alias="FGM", ge=0)
    fga: int = Field(alias="FGA", ge=0)
    fg_pct: float = Field(alias="FG%", ge=0, le=100)
    three_pm: int = Field(alias="3PM", ge=0)
    three_pa: int = Field(alias="3PA", ge=0)
    three_pct: float = Field(alias="3P%", ge=0, le=100)
    ftm: int = Field(alias="FTM", ge=0)
    fta: int = Field(alias="FTA", ge=0)
    ft_pct: float = Field(alias="FT%", ge=0, le=100)
    efg_pct: float = Field(alias="EFG%", ge=0)  # can exceed 100 with tiny samples (1/1 from 3)
    ts_pct: float = Field(alias="TS%", ge=0)
    # --- Other stats ---
    oreb: int = Field(alias="OREB", ge=0)
    dreb: int = Field(alias="DREB", ge=0)
    reb: int = Field(alias="REB", ge=0)
    ast: int = Field(alias="AST", ge=0)
    tov: int = Field(alias="TOV", ge=0)
    stl: int = Field(alias="STL", ge=0)
    blk: int = Field(alias="BLK", ge=0)
    pf: int = Field(alias="PF", ge=0)          # personal fouls
    fp: int = Field(alias="FP", ge=0)          # fantasy points
    dd2: int = Field(alias="DD2", ge=0)        # double-doubles
    td3: int = Field(alias="TD3", ge=0)        # triple-doubles
    plus_minus: float = Field(alias="+/-")     # can be negative
    off_rtg: float = Field(alias="OFFRTG")
    def_rtg: float = Field(alias="DEFRTG")
    net_rtg: float = Field(alias="NETRTG")     # can be negative
    ast_pct: float = Field(alias="AST%", ge=0)
    ast_to: float = Field(alias="AST/TO", ge=0)
    ast_ratio: float = Field(alias="AST RATIO", ge=0)
    oreb_pct: float = Field(alias="OREB%", ge=0)
    dreb_pct: float = Field(alias="DREB%", ge=0)
    reb_pct: float = Field(alias="REB%", ge=0)
    to_ratio: float = Field(alias="TO RATIO", ge=0)
    usg_pct: float = Field(alias="USG%", ge=0)
    pace: float = Field(alias="PACE", ge=0)
    pie: float = Field(alias="PIE")            # can be negative
    poss: int = Field(alias="POSS", ge=0)      # possessions

    # --- Data quality: filled by the validator below, not read from Excel ---
    quality_flags: list[str] = []

    # CERTAIN problem -> we fix it: "Jaren Jackson Jr," -> "Jaren Jackson Jr."
    @field_validator("player")
    @classmethod
    def fix_commas_in_name(cls, v: str) -> str:
        return v.replace(",", ".").strip()

    # IMPOSSIBLE values -> hard error (the row is rejected)
    @model_validator(mode="after")
    def check_impossible_values(self):
        if self.fgm > self.fga:
            raise ValueError("FGM > FGA")
        if self.three_pm > self.three_pa:
            raise ValueError("3PM > 3PA")
        if self.ftm > self.fta:
            raise ValueError("FTM > FTA")
        if self.three_pm > self.fgm:
            raise ValueError("3PM > FGM")  # a 3-pointer is also a field goal
        return self

    # UNCERTAIN inconsistencies -> we keep the values but flag them
    @model_validator(mode="after")
    def flag_inconsistencies(self):
        flags = []
        if self.w + self.l != self.gp:
            flags.append("W + L != GP")
        if self.oreb + self.dreb != self.reb:
            flags.append("REB != OREB + DREB")
        if self.pts != 2 * self.fgm + self.three_pm + self.ftm:
            flags.append("PTS != 2*FGM + 3PM + FTM")

        def check_pct(made, attempted, stored, name):
            if attempted > 0 and abs(made / attempted * 100 - stored) > PCT_TOLERANCE:
                flags.append(f"{name} inconsistent")

        check_pct(self.fgm, self.fga, self.fg_pct, "FG%")
        check_pct(self.three_pm, self.three_pa, self.three_pct, "3P%")
        check_pct(self.ftm, self.fta, self.ft_pct, "FT%")
        if self.fga > 0:
            check_pct(self.fgm + 0.5 * self.three_pm, self.fga, self.efg_pct, "EFG%")
        if self.fga + self.fta > 0:
            check_pct(self.pts, 2 * (self.fga + 0.44 * self.fta), self.ts_pct, "TS%")

        self.quality_flags = flags
        return self


def read_players_sheet(excel_path: str | Path) -> pd.DataFrame:
    """Read the players sheet and fix the column problems found during the audit."""
    df = pd.read_excel(excel_path, sheet_name=PLAYERS_SHEET, header=1)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]  # drop empty columns
    df.columns = [str(c) for c in df.columns]
    return df.rename(columns={"15:00:00": "3PM"})  # Excel turned the "3PM" header into a time


def validate_players(df: pd.DataFrame) -> tuple[list[PlayerStats], list[dict]]:
    """Validate every row. Returns (valid players, rejected rows with their error messages)."""
    valid, rejected = [], []
    for row in df.to_dict("records"):
        try:
            valid.append(PlayerStats.model_validate(row))
        except ValidationError as e:
            rejected.append({"player": row.get("Player"), "errors": [err["msg"] for err in e.errors()]})
    return valid, rejected
