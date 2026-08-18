# 인천 상권 핫스팟 지도

인천시를 격자로 나눈 카드 결제 데이터를 Getis-Ord Gi\* 통계량으로 시각화하고,
한국어 질문으로 격자를 찾을 수 있는 Streamlit 앱입니다.

## 필요한 데이터 파일

`data/` 폴더에 아래 네 개를 넣으십시오. 저장소에는 코드만 들어 있습니다.

| 파일 | 설명 | 필수 |
|---|---|---|
| `output_with_weekend.parquet` | 격자별 집계 + geometry (6,239행) | 필수 |
| `NanumGothic.ttf` | 차트 한글 폰트 | 필수 |
| `revisit_output_syn.csv` | 격자별 재방문율 | 선택 |
| `gu_output_syn.csv` | 구 단위 비교 기준값 | 선택 |
| `total_output_syn.csv` | 구 단위 요약 기준값 | 선택 |

선택 항목이 없으면 해당 비교 지표만 화면에서 빠지고 앱은 정상 동작합니다.

## 로컬 실행

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

데이터가 제대로 붙었는지 먼저 확인하십시오.

```bash
python -c "from data_layer import get_connection; c=get_connection(); \
print(c.execute('SELECT count(*), count(DISTINCT category) FROM grid_metric').fetchall())"
```

`[(212126, 34)]`에 가까운 값이 나와야 합니다. 카테고리가 34개보다 적으면
`data_layer.py`의 `CATEGORY_TYPES`와 parquet 컬럼명이 어긋난 것입니다.

## Streamlit Community Cloud 배포

1. GitHub에 push
2. share.streamlit.io → Deploy an app
3. 저장소 / 브랜치 / 메인 파일 `app.py` 지정
4. **Advanced settings에서 Python 3.12 선택** — 배포 후에는 변경할 수 없고,
   바꾸려면 앱을 삭제하고 다시 배포해야 합니다
5. Deploy

Secrets는 비워두면 됩니다. 외부 API를 호출하지 않으므로 키가 필요 없습니다.

## 구조

```
app.py           지도 UI (Streamlit + pydeck)
data_layer.py    parquet -> 롱 포맷 DuckDB, 메모리에 캐시
nl_rules.py      한국어 질문 -> SQL -> 한국어 답변 (규칙 기반, LLM 없음)
```

`data_layer.py`는 116열 wide parquet을 8열 롱 포맷으로 변환합니다.
카테고리가 열 이름이 아니라 열 값이 되므로 `WHERE category = '카페·간편식'`
한 줄로 조회할 수 있습니다. geometry는 질의 계층에서 제외했습니다.

## 질문 방식

`nl_rules.py`가 질문에서 지역, 카테고리, 지표, 개수를 뽑아 SQL을 조립합니다.
LLM을 쓰지 않으므로 비용이 없고, 같은 질문에 항상 같은 결과가 나옵니다.

동작하는 형태:

- `연수구 카페 핫스팟 상위 5곳`
- `부평구에서 매출 많은 격자 10개`
- `구별 재방문율 순위`
- `미추홀구 20대 비중 높은 곳`
- `서구 주말 매출 상위 5곳`

동작하지 않는 형태 (규칙 기반의 한계):

- 두 지역 비교 — `연수구랑 부평구 중 어디가 나아?`
- 조건 결합 — `20대 비중도 높고 재방문율도 높은 곳`
- 이유 설명 — `송도가 왜 핫스팟이야?`
- 대화 맥락 참조 — `아까 그중에서 매출 순으로`

### 인식 어휘 늘리기

`nl_rules.py`의 `CATEGORY_ALIASES`에 별칭을 추가하면 됩니다.

```python
"카페·간편식": ["카페", "커피", "간편식", "베이커리", "디저트", "빵집"],
```

파싱에 실패한 질문을 로그로 모아 주기적으로 별칭을 보강하는 것이
이 방식에서 정확도를 올리는 가장 확실한 방법입니다.

## Gi\* 해석 주의

`gi_star`는 금액이 아니라 z-score입니다. 주변 격자를 포함했을 때 값이
공간적으로 유의하게 몰려 있는지를 나타냅니다.

- `> 1.96` 유의한 핫스팟 (95% 신뢰수준)
- `> 2.58` 매우 유의한 핫스팟 (99% 신뢰수준)
- `< -1.96` 유의한 콜드스팟

"Gi\*가 3이면 매출이 3배"라는 식의 해석은 잘못된 것입니다.
