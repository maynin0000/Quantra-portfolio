# Quantra

> **포트폴리오 공개용 사본입니다.** 원본 저장소는 비공개이고, 여기에는 커밋 기록 없이 `feat/service-bge-m3` 기준 코드만 올렸습니다.
> 본인 담당: FastAPI 추천 API(종목은 재무 규칙으로 고르고 LLM은 이유만 작성), 논문 수집·검색, SSE 단계 전송, 검색 평가 세트 구축과 검색 정확도 개선.

> 자연어 질문을 논문 근거와 재무 데이터로 교차 검증해 주식·ETF 후보와 퀀트 전략을 제안하는 투자 분석 MVP

Quantra는 금융 지식이나 조건식 작성 경험이 적은 사용자도 “배당을 많이 주는 안정적인 종목”, “저평가된 가치주”처럼 자연어로 질문할 수 있도록 만든 서비스입니다. FastAPI 추천 엔진이 KCI 논문 벡터 검색 결과와 정형 재무 데이터를 함께 사용하고, Django가 사용자·전략·포트폴리오·피드백 데이터를 관리합니다.

> 이 프로젝트의 결과는 정보 제공과 시뮬레이션 목적이며 투자 권유가 아닙니다. 최종 투자 판단과 책임은 사용자에게 있습니다.

## 주요 기능

- 자연어 기반 국내 주식 추천 및 종목명·종목코드 직접 검색
- KCI 논문을 ChromaDB에서 검색하는 RAG 파이프라인
- 논문 조건과 현재 재무 지표의 교차 검증
- 추천 처리 상태와 결과를 SSE(Server-Sent Events)로 스트리밍
- 사전 계산된 주식·ETF 전략 백테스트 조회
- 자연어 기반 ETF 추천
- JWT 기반 회원, 전략, 포트폴리오, 관심 종목, 피드백 CRUD
- 외부 데이터나 일부 인프라가 없을 때 저장된 스냅샷·Mock 데이터로 대체

## 시스템 구성

```text
frontend/demo.html
        │
        ├── POST /ai/recommend/stream ── SSE ──┐
        ├── GET  /ai/backtest/strategies       │
        └── GET  /ai/etf/recommend             │
                                                ▼
                                      FastAPI AI 서비스
                                      ├─ OpenAI 임베딩/응답 생성
                                      ├─ ChromaDB 논문 검색
                                      ├─ 재무 스냅샷 교차 검증
                                      └─ 백테스트·ETF JSON 조회

사용자 클라이언트 ── JWT REST API ── Django
                                      ├─ 사용자
                                      ├─ 전략
                                      ├─ 포트폴리오/관심 종목
                                      └─ 추천 피드백

data_pipeline
├─ KCI 논문 수집·전처리·ChromaDB 적재
├─ KRX/DART/FinanceDataReader 수집기
└─ 주식·ETF 스냅샷 및 백테스트 JSON 생성
```

`shared/`에는 FastAPI, Django, 데이터 파이프라인이 함께 사용하는 Pydantic 스키마, 상수, 정규화·검증 로직이 있습니다.

## 기술 스택

| 영역 | 기술 |
|---|---|
| API | FastAPI, Django REST Framework |
| 인증 | Simple JWT |
| AI/RAG | OpenAI API, ChromaDB |
| 데이터 처리 | Pandas, Polars, NumPy |
| 금융 데이터 | pykrx, FinanceDataReader, DART 수집기 |
| 저장소 | PostgreSQL, Redis, ChromaDB, JSON snapshot |
| 프론트엔드 | 단일 HTML/CSS/JavaScript, Fetch API, SSE |
| 실행 환경 | Python 3.10+, Docker Compose, Nginx |

## 디렉터리 구조

```text
.
├─ backend/
│  ├─ fastapi_app/
│  │  ├─ backtest/       # 백테스트 엔진과 지표 계산
│  │  ├─ llm/            # LLM 분석, 검증, fallback
│  │  ├─ rag/            # 임베딩, 검색, 프롬프트 구성
│  │  ├─ routers/        # 추천, 백테스트, ETF API
│  │  └─ services/       # 추천 로직과 데이터 저장소 추상화
│  └─ django_app/
│     ├─ quant_users/
│     ├─ quant_strategy/
│     ├─ quant_portfolio/
│     └─ quant_feedback/
├─ data_pipeline/
│  ├─ collectors/        # KCI, KRX, DART, FDR 수집
│  ├─ processors/        # 논문·재무 데이터 가공
│  ├─ scripts/           # 수집 및 백테스트 실행 진입점
│  └─ data/              # 서비스가 사용하는 JSON 스냅샷
├─ frontend/demo.html    # 데모 UI
├─ infrastructure/       # Dockerfile, Nginx 설정
├─ shared/               # 공통 스키마·상수·유틸리티
├─ docker-compose.yml
├─ DEMO_GUIDE.md
└─ SPEC.md
```

## 빠른 시작

### 1. 환경 변수

저장소 루트에 `.env`를 생성합니다. 현재 `.env.example`은 포함되어 있지 않으므로 아래 값을 환경에 맞게 작성해야 합니다.

```dotenv
OPENAI_API_KEY=your-key
KCI_API_KEY=your-key

OPENAI_CHAT_MODEL=gpt-5.4-mini
OPENAI_PIPELINE_MODEL=gpt-5.4-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

POSTGRES_DB=quantra
POSTGRES_USER=quantra
POSTGRES_PASSWORD=change-me
POSTGRES_HOST=postgres
POSTGRES_PORT=5432
REDIS_URL=redis://redis:6379/0

DJANGO_SECRET_KEY=change-me
DJANGO_DEBUG=True
DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1,django
INTERNAL_SERVICE_TOKEN=change-me
FASTAPI_INTERNAL_URL=http://fastapi:8001

CHROMA_HOST=chromadb
CHROMA_PORT=8000

# 논문 검색 (기본값이면 생략 가능)
EMBEDDING_BACKEND=bge-m3          # openai 로 바꾸면 예전 경로(OpenAI 임베딩 + 초록 컬렉션)
LOCAL_EMBEDDING_DEVICE=cpu        # cpu | cuda | auto
EVIDENCE_MIN_SCORE=0.63           # 1등 논문 유사도가 이보다 낮으면 '관련 논문 근거 부족'
RETRIEVE_CHUNKS=30                # 질문당 가져오는 청크 수 (논문 단위로 합침)
LLM_EXPLANATION=on                # off 면 LLM 설명 없이 규칙 문장으로 응답
```

로컬에서 Docker 없이 Django와 FastAPI를 직접 실행한다면 `POSTGRES_HOST=localhost`, `REDIS_URL=redis://localhost:6379/0`, `CHROMA_HOST=127.0.0.1`, `CHROMA_PORT=8002`로 바꿉니다.

### 2. Docker Compose 실행

```bash
docker compose up -d postgres redis chromadb
docker compose up -d django fastapi
docker compose ps
```

| 서비스 | 주소 |
|---|---|
| Django | `http://localhost:8000` |
| FastAPI | `http://localhost:8001` |
| FastAPI Swagger | `http://localhost:8001/docs` |
| ChromaDB | `http://localhost:8002` |
| Nginx 전체 구성 실행 시 | `http://localhost` |

Django DB를 처음 생성할 때는 마이그레이션이 필요합니다.

```bash
docker compose exec django python manage.py migrate
```

### 3. 로컬 Python 실행

가상 환경을 만든 뒤 필요한 서비스의 의존성을 설치합니다.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r backend/fastapi_app/requirements.txt
pip install -r backend/django_app/requirements.txt

# 데이터 파이프라인까지 실행할 경우 전체 고정 의존성 사용
pip install -r requirements.txt
```

인프라만 Docker로 실행하고 애플리케이션을 로컬에서 실행할 수 있습니다.

```bash
docker compose up -d postgres redis chromadb

uvicorn backend.fastapi_app.main:app --host 0.0.0.0 --port 8001 --reload

cd backend/django_app
python manage.py migrate
python manage.py runserver
```

FastAPI는 반드시 프로젝트 루트에서 실행해야 `backend`와 `shared` 모듈을 찾을 수 있습니다.

### 4. 데모 실행

FastAPI 실행 후 `frontend/demo.html`을 브라우저에서 엽니다. 브라우저의 로컬 파일 제한이 있으면 루트에서 간단한 정적 서버를 실행합니다.

```bash
python -m http.server 3000
```

이후 `http://localhost:3000/frontend/demo.html`에 접속합니다. FastAPI가 연결되지 않으면 프론트엔드는 데모 데이터로 동작할 수 있습니다.

## 데이터 파이프라인

저장소에는 바로 조회할 수 있는 다음 스냅샷이 포함되어 있습니다.

- `financial_snapshot.json`: 주식 재무 데이터
- `strategy_backtests.json`: 주식 전략 백테스트
- `etf_snapshot.json`: ETF 데이터
- `etf_strategy_backtests.json`: ETF 전략 백테스트

외부 API 키와 네트워크가 준비된 경우 데이터를 다시 생성할 수 있습니다.

```bash
# KCI 논문 수집, 전략 추출, ChromaDB 적재
python -m data_pipeline.scripts.run_kci --per-query 10 --max-papers 100

# 주식 재무 스냅샷
python -m data_pipeline.scripts.run_financial --top 50

# 주식 전략 백테스트 데이터
python -m data_pipeline.scripts.run_backtest_data --years 3 --top 5

# ETF 스냅샷과 전략 백테스트
python -m data_pipeline.scripts.run_etf --limit 100
python -m data_pipeline.scripts.run_etf_backtest
```

외부 데이터 소스의 휴장일, 응답 형식 변경, 호출 제한에 따라 수집 결과가 달라질 수 있습니다.

### 논문 검색 컬렉션 (bge-m3 + 본문 섹션)

추천 API의 논문 근거는 `paper_sections_bge_m3` 컬렉션에서 찾습니다. 논문마다 초록 청크 1개와 오픈액세스 본문의 섹션 청크(최대 1,500자, 앞에 `제목 > 섹션명`)를 bge-m3로 임베딩해 넣습니다. 본문 수집은 `rag_lab`(아래 RAG 실험실)에서 하고, 적재는 다음 한 줄입니다.

```bash
# rag_lab 이 계산해 둔 임베딩 캐시가 있으면 다시 계산하지 않는다 (청크 62,845개 적재 약 7분)
python -m data_pipeline.scripts.load_paper_sections --host 127.0.0.1 --port 8002
```

본문 텍스트는 로컬 ChromaDB 데이터에만 들어가고 저장소에는 올라가지 않습니다. 평가 근거와 서비스 경로 측정은 `results/rag_lab/20261214-service.md`에 있습니다.

## API 요약

### FastAPI

| Method | Endpoint | 설명 |
|---|---|---|
| `GET` | `/ai/health` | OpenAI 객체, ChromaDB, 재무 저장소 상태 |
| `POST` | `/ai/recommend/stream` | 자연어 주식 추천 결과 SSE 스트리밍 |
| `GET` | `/ai/backtest/strategies` | 주식·ETF 전략 목록 또는 자연어 추천 |
| `GET` | `/ai/etf/recommend` | 자연어 기반 ETF 추천 |

추천 요청 예시:

```bash
curl -N -X POST http://localhost:8001/ai/recommend/stream \
  -H "Content-Type: application/json" \
  -d "{\"user_input\":\"배당을 많이 주는 안정적인 주식\",\"risk_level\":\"low\",\"top_n\":5}"
```

### Django

| Prefix | 주요 기능 |
|---|---|
| `/api/users/` | 회원가입, 로그인, 로그아웃, 토큰 갱신, 프로필 |
| `/api/strategy/` | 사용자 전략 목록·생성·상세·수정·삭제 |
| `/api/portfolio/` | 포트폴리오와 관심 종목 |
| `/api/feedback/` | 추천 피드백 등록과 통계 |
| `/admin/` | Django 관리자 |

회원가입과 로그인 외 대부분의 Django API는 JWT 인증이 필요합니다.

## 현재 구현 범위와 한계

- 프론트엔드는 React가 아니라 발표·검증용 단일 HTML 데모입니다.
- 백테스트 전략 조회는 사전 생성된 JSON을 중심으로 동작합니다. 사용자 전략을 실시간 최적화해 반복 개선하는 전체 루프는 아직 완성 단계가 아닙니다.
- KCI 논문 RAG는 구현되어 있지만 증권사 리포트, 실시간 시세, 거시경제 데이터까지 통합된 상태는 아닙니다.
- DART 수집기는 존재하지만 현재 추천 데이터는 KRX 기반 지표와 저장된 스냅샷 비중이 큽니다.
- FastAPI의 OpenAI `base_url`이 코드에 고정되어 있어 실행 환경에 따라 수정 또는 환경 변수화가 필요합니다.
- CORS, 기본 비밀키, 내부 서비스 토큰 등은 개발 환경 설정입니다. 운영 배포 전 허용 도메인 제한과 비밀값 교체가 필수입니다.
- Redis와 Celery 설정은 있으나 현재 핵심 추천 API는 FastAPI 비동기 처리와 SSE를 중심으로 동작합니다.
- 자동화 테스트 파일은 골격 위주이므로 추천 품질, 백테스트 재현성, API 통합 테스트를 보강해야 합니다.

## 느낀 점

이 프로젝트의 강점은 단순히 LLM이 종목명을 생성하도록 두지 않고, **논문 근거와 실제 재무 수치를 교차 검증하는 구조**를 잡았다는 점입니다. 추천 결과에 근거, 일치 여부, 위험 요소, 데이터 기준일을 함께 담은 공통 스키마도 금융 서비스에서 중요한 추적 가능성을 고려한 설계로 보입니다.

또한 Django의 사용자 도메인과 FastAPI의 AI 연산 도메인을 분리하고 `shared/`로 계약을 공유한 선택은 기능 확장에 유리합니다. 외부 API나 ChromaDB가 실패해도 스냅샷과 Mock으로 데모 흐름을 유지하도록 한 부분 역시 MVP 발표 환경에서는 실용적입니다.

반면 현재 코드는 **기획 범위가 구현 범위보다 넓습니다.** README에 있던 실시간 전략 최적화, 완전한 NL2JSON, 다양한 리포트 소스, Celery 기반 작업 처리는 아직 목표에 가깝습니다. 다음 단계에서는 기능을 더 늘리기보다 데이터 기준일과 출처를 일관되게 기록하고, 동일 입력의 추천·백테스트 결과가 재현되는지 자동 테스트하는 편이 우선입니다. 금융 서비스에서는 화려한 답변보다 “어떤 데이터로, 언제, 어떤 규칙에 따라 이 결과가 나왔는가”를 설명할 수 있는지가 제품 신뢰도를 좌우하기 때문입니다.

## 관련 문서

- [데모 실행 가이드](DEMO_GUIDE.md)
- [설계 명세](SPEC.md)
