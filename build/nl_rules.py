"""Rule-based Korean question -> SQL -> Korean answer. No LLM, no API cost.

Works because the question space is closed: 10 gu, 34 categories, 4 metrics.
"""

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------
# 어휘 사전
# --------------------------------------------------

GU_LIST = [
    "중구", "동구", "미추홀구", "연수구", "남동구",
    "부평구", "계양구", "서구", "강화군", "옹진군",
]

# 사용자가 쓸 법한 표현 -> 실제 category 값
CATEGORY_ALIASES = {
    "카페·간편식": ["카페", "커피", "간편식", "베이커리", "디저트"],
    "외식(일반)": ["외식", "음식점", "식당", "레스토랑", "맛집"],
    "식료품": ["식료품", "마트", "장보기", "슈퍼"],
    "유통(오프라인)": ["유통", "백화점", "오프라인유통", "쇼핑몰"],
    "패션·잡화": ["패션", "옷", "의류", "잡화", "신발"],
    "뷰티": ["뷰티", "미용", "화장품", "네일", "헤어"],
    "헬스케어": ["헬스케어", "병원", "약국", "의료", "건강"],
    "문화·레저(활동)": ["레저활동", "여가활동", "공연", "영화", "체육"],
    "문화·레저(용품)": ["레저용품", "문화용품", "취미용품", "스포츠용품"],
    "여행·숙박·교통": ["여행", "숙박", "호텔", "교통", "관광"],
    "생활서비스": ["생활서비스", "세탁", "수리", "이사"],
    "유흥": ["유흥", "술집", "주점", "노래방", "바"],
    "자동차": ["자동차", "차량", "정비", "카센터"],
    "주유": ["주유", "주유소", "기름", "충전소"],
    "내구재(가전·가구)": ["가전", "가구", "내구재", "전자제품"],
}

SEX_ALIASES = {"F": ["여성", "여자", "female"], "M": ["남성", "남자", "male"]}
ORIGIN_ALIASES = {
    "foreign": ["외국인", "외국"],
    "incheon": ["인천거주", "인천 거주", "지역주민", "관내"],
    "notincheon": ["타지역", "외지인", "관외", "외부인"],
}
DAY_ALIASES = {"평일": ["평일", "주중", "위크데이"], "주말": ["주말", "휴일", "위크엔드"]}

METRIC_KEYWORDS = {
    "gi_star": ["핫스팟", "핫스팟", "집중", "몰려", "몰린", "군집", "밀집", "hotspot", "gi"],
    "revisit_rate": ["재방문", "단골", "리텐션", "재구매"],
    "ratio": ["비중", "비율", "퍼센트", "%", "점유"],
    "amt_sum": ["매출", "금액", "결제", "소비", "지출", "거래액"],
}
METRIC_ORDER = ["gi_star", "revisit_rate", "ratio", "amt_sum"]  # 우선순위

METRIC_LABELS = {
    "amt_sum": "결제 금액",
    "ratio": "비중",
    "gi_star": "Gi* (z-score)",
    "revisit_rate": "재방문율",
}

ASC_KEYWORDS = ["낮은", "적은", "최하", "하위", "콜드", "약한", "부진"]
GROUP_GU_KEYWORDS = ["구별", "구 별", "자치구별", "구마다"]
GROUP_DONG_KEYWORDS = ["동별", "동 별", "행정동별", "동네별"]

HOTSPOT_THRESHOLD = 1.96

# 답변 문장에 쓸 표시명. 코드값 그대로 노출하면 '20 비중'처럼 어색해진다.
DISPLAY_LABELS = {
    "F": "여성", "M": "남성",
    "foreign": "외국인", "incheon": "인천 거주자", "notincheon": "타지역 거주자",
    "99": "70대 이상",
}
for _a in ["20", "25", "30", "35", "40", "45", "50", "55", "60", "65", "70"]:
    DISPLAY_LABELS.setdefault(_a, f"{_a}대")


# --------------------------------------------------
# 슬롯
# --------------------------------------------------

@dataclass
class Slots:
    gu: Optional[str] = None
    category: Optional[str] = None
    category_type: Optional[str] = None
    metric: str = "amt_sum"
    limit: int = 10
    group_by: Optional[str] = None       # 'gu' | 'dong' | None(격자 단위)
    hotspot_only: bool = False
    ascending: bool = False
    unresolved: List[str] = field(default_factory=list)


def _find_alias(text: str, alias_map: Dict[str, List[str]]) -> Optional[str]:
    """가장 긴 별칭이 먼저 매칭되도록 정렬 — '레저용품'이 '레저'보다 우선."""
    best: Optional[Tuple[str, int]] = None
    for canonical, aliases in alias_map.items():
        for alias in aliases:
            if alias in text and (best is None or len(alias) > best[1]):
                best = (canonical, len(alias))
    return best[0] if best else None


def parse(question: str) -> Slots:
    q = question.strip()
    q_nospace = q.replace(" ", "")
    s = Slots()

    # 구 — 긴 이름부터 확인해야 '남동구'가 '동구'로 잘리지 않는다.
    for gu in sorted(GU_LIST, key=len, reverse=True):
        if gu in q_nospace:
            s.gu = gu
            break
    else:
        # '연수'처럼 '구'를 뺀 경우 유사도로 보정.
        # 첫 글자 일치를 요구하지 않으면 '비중' -> '중구' 같은 오탐이 난다.
        tokens = re.findall(r"[가-힣]{2,4}", q)
        for tok in tokens:
            hit = difflib.get_close_matches(tok + "구", GU_LIST, n=1, cutoff=0.85)
            if hit and hit[0][0] == tok[0]:
                s.gu = hit[0]
                break

    # 카테고리 (업종 -> 연령 -> 성별 -> 거주지 -> 요일 순으로 탐색)
    cat = _find_alias(q_nospace, CATEGORY_ALIASES)
    if cat:
        s.category, s.category_type = cat, "industry"
    else:
        age = re.search(r"(\d{2})\s*대", q)
        if age and age.group(1) in {
            "20", "25", "30", "35", "40", "45", "50", "55", "60", "65", "70"
        }:
            s.category, s.category_type = age.group(1), "age"
        else:
            for alias_map, ctype in (
                (SEX_ALIASES, "sex"),
                (ORIGIN_ALIASES, "origin"),
                (DAY_ALIASES, "day"),
            ):
                hit = _find_alias(q_nospace, alias_map)
                if hit:
                    s.category, s.category_type = hit, ctype
                    break

    # 지표
    for metric in METRIC_ORDER:
        if any(kw in q_nospace for kw in METRIC_KEYWORDS[metric]):
            s.metric = metric
            break

    if s.metric == "gi_star":
        s.hotspot_only = True

    # ratio / gi_star는 카테고리가 없으면 의미가 없음
    if s.metric in ("ratio", "gi_star") and s.category is None:
        if s.metric == "ratio":
            s.unresolved.append("어떤 카테고리의 비중인지 알 수 없습니다.")
        else:
            s.category, s.category_type = "__total__", None

    # 집계 단위
    if any(kw in q for kw in GROUP_GU_KEYWORDS):
        s.group_by = "gu"
    elif any(kw in q for kw in GROUP_DONG_KEYWORDS):
        s.group_by = "dong"

    # 개수
    n = re.search(r"(?:상위|하위|top|탑)?\s*(\d+)\s*(?:개|곳|군데|위|등)", q, re.I)
    if n:
        s.limit = max(1, min(int(n.group(1)), 100))

    if any(kw in q_nospace for kw in ASC_KEYWORDS):
        s.ascending = True
        s.hotspot_only = False

    return s


# --------------------------------------------------
# SQL 조립
# --------------------------------------------------

def compose_sql(s: Slots) -> Tuple[str, list]:
    """(sql, params) 반환. 컬럼명은 화이트리스트, 값은 파라미터 바인딩."""
    params: list = []

    if s.metric == "revisit_rate":
        select = ["grid_id", "gu_nm", "dong_nm", "total_amt_sum", "revisit_rate"]
        sql = f"SELECT {', '.join(select)} FROM grid_meta WHERE revisit_rate IS NOT NULL"
        if s.gu:
            sql += " AND gu_nm = ?"
            params.append(s.gu)
        order = "revisit_rate"
        table_alias = None

    elif s.category == "__total__":
        sql = ("SELECT grid_id, gu_nm, dong_nm, total_amt_sum, total_gi_star "
               "FROM grid_meta WHERE 1=1")
        if s.gu:
            sql += " AND gu_nm = ?"
            params.append(s.gu)
        if s.hotspot_only:
            sql += f" AND total_gi_star > {HOTSPOT_THRESHOLD}"
        order = "total_gi_star" if s.metric == "gi_star" else "total_amt_sum"
        table_alias = None

    else:
        sql = ("SELECT grid_id, gu_nm, dong_nm, category_label, "
               "amt_sum, ratio, gi_star FROM grid_metric WHERE 1=1")
        if s.category:
            sql += " AND category = ?"
            params.append(s.category)
        if s.gu:
            sql += " AND gu_nm = ?"
            params.append(s.gu)
        if s.hotspot_only:
            sql += f" AND gi_star > {HOTSPOT_THRESHOLD}"
        order = s.metric
        table_alias = None

    # 구별/동별 집계로 감싸기
    if s.group_by:
        key = "gu_nm" if s.group_by == "gu" else "dong_nm"
        agg = "avg" if s.metric in ("ratio", "gi_star", "revisit_rate") else "sum"
        sql = (f"SELECT {key}, {agg}({order}) AS {order}, count(*) AS grid_count "
               f"FROM ({sql}) GROUP BY {key}")

    direction = "ASC" if s.ascending else "DESC"
    sql += f" ORDER BY {order} {direction} LIMIT {s.limit}"
    return sql, params


# --------------------------------------------------
# 답변 생성 (템플릿)
# --------------------------------------------------

def format_amt(v: float) -> str:
    if v is None:
        return "-"
    if v >= 1e8:
        return f"{v / 1e8:,.1f}억원"
    if v >= 1e4:
        return f"{v / 1e4:,.0f}만원"
    return f"{v:,.0f}원"


def describe(s: Slots, rows: List[dict]) -> str:
    if not rows:
        return "조건에 맞는 격자가 없습니다. 지역이나 카테고리를 바꿔서 다시 물어보십시오."

    scope = s.gu or "인천시 전체"
    if s.category in (None, "__total__"):
        cat = ""
    else:
        cat = " " + DISPLAY_LABELS.get(s.category, s.category)
    metric_label = METRIC_LABELS[s.metric]
    rank_word = "하위" if s.ascending else "상위"

    unit = {"gu": "구", "dong": "행정동"}.get(s.group_by, "격자")
    head = f"{scope}{cat} {metric_label} 기준 {rank_word} {len(rows)}개 {unit}입니다."

    if s.hotspot_only:
        head += f" Gi* {HOTSPOT_THRESHOLD} 초과, 즉 95% 신뢰수준에서 통계적으로 유의한 핫스팟만 골랐습니다."

    top = rows[0]
    if s.group_by:
        key = "gu_nm" if s.group_by == "gu" else "dong_nm"
        name = top.get(key, "?")
        val = top.get(s.metric)
    else:
        name = f"{top.get('dong_nm') or top.get('gu_nm')} ({top.get('grid_id')})"
        val = top.get(s.metric) or top.get(f"total_{s.metric}")

    if s.metric == "amt_sum":
        val_str = format_amt(val)
    elif s.metric in ("ratio", "revisit_rate"):
        val_str = f"{val * 100:.1f}%" if val is not None else "-"
    else:
        val_str = f"{val:.2f}" if val is not None else "-"

    tail = f" 1위는 {name}, {metric_label} {val_str}입니다."
    return head + tail


SUGGESTIONS = [
    "연수구 카페 핫스팟 상위 5곳",
    "부평구에서 매출 많은 격자 10개",
    "구별 재방문율 순위",
    "미추홀구 20대 비중 높은 곳",
    "서구 주말 매출 상위 5곳",
]


def answer(question: str, execute_fn) -> dict:
    """execute_fn(sql, params) -> List[dict]"""
    s = parse(question)
    if s.unresolved:
        return {
            "ok": False,
            "message": " ".join(s.unresolved),
            "suggestions": SUGGESTIONS,
            "slots": s,
        }
    sql, params = compose_sql(s)
    rows = execute_fn(sql, params)
    return {
        "ok": True,
        "message": describe(s, rows),
        "sql": sql,
        "params": params,
        "rows": rows,
        "grid_ids": [r["grid_id"] for r in rows if "grid_id" in r],
        "slots": s,
    }
