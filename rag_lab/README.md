# rag_lab: 논문 검색 품질 측정

운영 코드(`backend/`)는 그대로 두고, 같은 논문 코퍼스와 같은 평가 질문으로 검색 방식만 바꿔 가며 잰다.
API 비용이 드는 호출은 없다 (임베딩·리랭커는 로컬에서 도는 오픈소스 모델).

## 비교하는 방식

| 이름 | 내용 |
| --- | --- |
| `current` | 지금 운영 코드와 같은 순서: 벡터 상위 10개 → 동의어 사전 단어 개수로 재정렬 → 없으면 전체 키워드 폴백 |
| `dense` | 벡터 검색만 (BAAI/bge-m3) |
| `bm25` | 키워드 검색만 (Kiwi 형태소 + BM25) |
| `hybrid` | dense + bm25 를 RRF(k=60)로 합침 |
| `dense+rerank`, `hybrid+rerank` | 1차 후보 30개를 크로스 인코더(BAAI/bge-reranker-v2-m3)로 재정렬 |

## 데이터: 초록만이 아니라 본문까지

| 단계 | 명령 | 결과 |
| --- | --- | --- |
| 1. 메타데이터 수집 | `python -m rag_lab.collect_openalex` | `data/rag_lab/papers.jsonl` (제목·초록·키워드·학술지·연도·피인용·OA PDF 링크) |
| 2. OA PDF 받기 | `python -m rag_lab.fulltext download --limit 10` → 확인 후 `--limit` 없이 | `data/rag_lab/pdf/` (robots.txt 준수, 사이트당 3초 간격, 서로 다른 사이트는 `--workers` 개까지 동시에) |
| 3. 본문 추출 | `python -m rag_lab.fulltext parse` | `data/rag_lab/fulltext/<id>.json` + 성공률 요약 |
| 4. 비교 측정 | `python -m rag_lab.evaluate --chunking abstract meta paragraph section parent_child` | 청킹 방식 × 검색 방식 표 |

- OpenAlex 는 키 없이 쓰는 공식 API 다 (`OPENALEX_API_KEY`, `OPENALEX_MAILTO` 는 선택). KCI 는 `collect_kci` 로 따로 받을 수 있다.
- 2단 편집 PDF 는 왼쪽 단 → 오른쪽 단 순서로 읽고, 여러 쪽에 반복되는 머리글·쪽 번호와 참고문헌 이후는 버린다.
- 본문이 3,000자 미만(스캔본)이거나 글자가 깨진 논문은 초록 청크만 쓴다.
- 수식 글꼴이 내는 사용자 정의 영역(PUA) 글자는 지우고, 깨진 글자 비율(PUA·U+FFFD)이 15% 를 넘을 때만 본문을 버린다.
- 본문 청크 앞에는 `논문 제목 > 섹션 제목` 을 붙여 청크만 봐도 맥락을 알 수 있게 한다.
- 검색은 청크 단위로 하고, 결과는 논문 단위로 합친다 (한 논문이 상위권을 독점하지 않음).
- PDF·본문 텍스트는 저장소에 올리지 않는다 (`.gitignore`).

| 청킹 | 내용 |
| --- | --- |
| `abstract` | 제목 + 초록 (기존 기준선) |
| `meta` | + 학술지·연도·키워드 |
| `paragraph` | meta + 본문 문단(300~800자) |
| `section` | meta + 본문 섹션(최대 1,500자) |
| `parent_child` | 문단으로 찾고, 리랭커에는 그 문단의 섹션을 넘김 |

## 지표

- Recall@k: 정답 논문이 상위 k 안에 든 질문 비율
- MRR@10, nDCG@5: 정답이 얼마나 위에 있는지
- 질문 종류별 Recall@5: `scope` 가 abstract(초록에 근거)인 질문과 body(본문에만 근거)인 질문을 따로 잰다
- 근거 부족 판단: 1등 점수가 문턱보다 낮으면 "근거 부족". 문턱은 질문을 반으로 나눠 한쪽에서 정하고 다른 쪽에서 재는 2-겹 교차검증
- p50/p95 지연: 질문별로 `--runs`회 잰 중앙값의 백분위수 (모델 로딩·코퍼스 임베딩 제외, 장치는 결과 표에 적힘)

## 실행 (저장소 루트에서)

```bash
pip install -r rag_lab/requirements.txt
python -m rag_lab.collect_kci --per-query 20   # KCI_API_KEY 필요, data/rag_lab/papers.jsonl 생성
python -m rag_lab.evaluate --runs 3            # results/rag_lab/<시각>.md
# GPU: --device cuda (기본 auto). VRAM 이 작으면 --rerank-device cpu. --fp16 은 GPU 에 따라 오히려 느릴 수 있다 (GTX 1650 에서 5배 느림)
python -m pytest tests/rag_lab                 # 모델 없이 도는 단위 테스트
```

평가 질문은 `data/rag_lab/eval_set.jsonl` 한 줄에 하나:

```json
{"qid": "q01", "query": "모멘텀 전략에 거래비용 넣으면 수익 남아?", "relevant": ["W123"], "answerable": true,
 "factor": "momentum", "style": "casual", "scope": "body"}
```
