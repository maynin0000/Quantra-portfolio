import os


# Centralized OpenAI model defaults.
# Keep the project on one low-cost reasoning/coding model unless a specific workflow needs a different one.
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-5.4-mini")
OPENAI_PIPELINE_MODEL = os.getenv("OPENAI_PIPELINE_MODEL", OPENAI_CHAT_MODEL)
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


# ---------------------------------------------------------------------------
# 논문 검색(RAG) 설정
# ---------------------------------------------------------------------------
# EMBEDDING_BACKEND=bge-m3 (기본): 로컬 다국어 임베딩 + 본문 섹션 컬렉션.
# EMBEDDING_BACKEND=openai   : 예전 경로(OpenAI 임베딩 + 초록 컬렉션 paper_strategies)로 되돌린다.
# 근거: rag_lab 평가(results/rag_lab/20261209-092306.md, 20261209-143046.md)에서 같은 질문 55개 기준
#       Recall@5 가 OpenAI·초록 0.29 → bge-m3·본문 섹션 0.80. OpenAI 임베딩은 한국어 질문으로
#       영어 논문(코퍼스의 다수)을 거의 찾지 못했다 (영어 정답 논문 Recall@5 0.05).
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "bge-m3").strip().lower()
LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-m3")
LOCAL_EMBEDDING_DEVICE = os.getenv("LOCAL_EMBEDDING_DEVICE", "cpu")  # cpu | cuda | auto
LOCAL_EMBEDDING_MAX_SEQ = int(os.getenv("LOCAL_EMBEDDING_MAX_SEQ", "512"))  # 적재·평가와 같은 값

PAPER_COLLECTION = os.getenv(
    "PAPER_COLLECTION",
    "paper_strategies" if EMBEDDING_BACKEND == "openai" else "paper_sections_bge_m3",
)
# 질문 하나에 가져올 청크 수. 논문 단위로 합친 뒤 상위 논문만 근거로 쓴다.
RETRIEVE_CHUNKS = int(os.getenv("RETRIEVE_CHUNKS", "30"))
EVIDENCE_PAPERS = int(os.getenv("EVIDENCE_PAPERS", "5"))
# 1등 논문 코사인 유사도가 이 값보다 낮으면 '관련 논문 근거 부족'으로 처리한다.
# 근거 (results/rag_lab/20261214-service.md, 서비스 API 2차 측정 70문항):
#   0.63 → 답 없는 질문 거절 80%(12/15), 답 있는 질문 오거절 20%(11/55), 화면 근거 Recall@5 0.69.
#   이전 기본값 0.651(교차검증 문턱 0.668·0.634 의 평균)은 거절 80%, 오거절 33%, Recall@5 0.58 이었다.
#   주의: 0.63 은 같은 70문항으로 고르고 잰 값이라 낙관적이다. 2-겹 교차검증으로 고르면 문턱 0.668/0.634,
#   거절 80%·오거절 40%. 답 없는 질문이 15개뿐이므로 운영 로그가 쌓이면 다시 정한다.
EVIDENCE_MIN_SCORE = float(os.getenv("EVIDENCE_MIN_SCORE", "0.63"))
# LLM 설명 단계를 끄면(off) 규칙 기반 문장으로 대신한다 (측정·오프라인 시연용).
LLM_EXPLANATION = os.getenv("LLM_EXPLANATION", "on").strip().lower() != "off"
