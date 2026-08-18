"""Builds the long-format query layer in memory at app startup.

No .duckdb file is committed — the DB is derived from output_with_weekend.parquet
every time the app boots, and cached for the process lifetime.
"""

from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PARQUET_PATH = DATA_DIR / "output_with_weekend.parquet"
REVISIT_CSV = DATA_DIR / "revisit_output_syn.csv"
GU_CSV = DATA_DIR / "gu_output_syn.csv"

CATEGORY_TYPES = {
    "sex": ["F", "M"],
    "age": ["20", "25", "30", "35", "40", "45", "50", "55",
            "60", "65", "70", "99"],
    "origin": ["foreign", "incheon", "notincheon"],
    "industry": [
        "내구재(가전·가구)", "문화·레저(용품)", "문화·레저(활동)", "뷰티",
        "생활서비스", "식료품", "여행·숙박·교통", "외식(일반)",
        "유통(오프라인)", "유흥", "자동차", "주유",
        "카페·간편식", "패션·잡화", "헬스케어",
    ],
    "day": ["평일", "주말"],
}

CATEGORY_LABELS = {
    "F": "여성", "M": "남성",
    "foreign": "외국인", "incheon": "인천 거주", "notincheon": "타지역 거주",
    "99": "70대 이상 및 미상",
}
for _a in CATEGORY_TYPES["age"]:
    CATEGORY_LABELS.setdefault(_a, f"{_a}대")

PREFIX_TO_TYPE = {p: t for t, ps in CATEGORY_TYPES.items() for p in ps}


def _reshape(df: pd.DataFrame) -> pd.DataFrame:
    id_cols = ["grid_id", "gu_nm", "dong_nm"]
    blocks = []
    for prefix, ctype in PREFIX_TO_TYPE.items():
        cols = (f"{prefix}_amt_sum", f"{prefix}_ratio", f"{prefix}_Gi*")
        if any(c not in df.columns for c in cols):
            continue
        b = df[id_cols].copy()
        b["category"] = prefix
        b["category_label"] = CATEGORY_LABELS.get(prefix, prefix)
        b["category_type"] = ctype
        b["amt_sum"], b["ratio"], b["gi_star"] = (df[c] for c in cols)
        blocks.append(b)
    return pd.concat(blocks, ignore_index=True)


@st.cache_resource(show_spinner="질의용 데이터를 준비 중입니다...")
def get_connection() -> duckdb.DuckDBPyConnection:
    # geometry는 읽지 않는다 — 질의 계층은 좌표를 만질 일이 없고,
    # WKB 컬럼을 들고 있으면 메모리만 잡아먹는다.
    wide = pd.read_parquet(PARQUET_PATH)
    wide = wide.drop(columns=[c for c in wide.columns
                              if c.startswith("None_") or c == "geometry"],
                     errors="ignore")

    long_df = _reshape(wide)

    meta_df = wide[["grid_id", "gu_nm", "dong_nm", "adm_short",
                    "all_amt_sum", "total_Gi*"]].rename(columns={
        "all_amt_sum": "total_amt_sum", "total_Gi*": "total_gi_star"})
    if REVISIT_CSV.exists():
        revisit = pd.read_csv(REVISIT_CSV, dtype={"grid_id": str})
        meta_df = meta_df.merge(revisit, on="grid_id", how="left")

    con = duckdb.connect(":memory:")
    con.register("long_df", long_df)
    con.register("meta_df", meta_df)
    con.execute("CREATE TABLE grid_metric AS SELECT * FROM long_df")
    con.execute("CREATE TABLE grid_meta AS SELECT * FROM meta_df")
    con.execute("CREATE INDEX idx_cat ON grid_metric(category)")
    con.execute("CREATE INDEX idx_grid ON grid_metric(grid_id)")

    if GU_CSV.exists():
        con.execute(
            "CREATE TABLE gu_reference AS SELECT * FROM read_csv_auto(?)",
            [str(GU_CSV)],
        )

    con.unregister("long_df")
    con.unregister("meta_df")
    return con


def execute_fn(sql: str, params: list) -> list:
    """nl_rules.answer()에 넘길 실행 함수."""
    return get_connection().execute(sql, params).df().to_dict("records")
