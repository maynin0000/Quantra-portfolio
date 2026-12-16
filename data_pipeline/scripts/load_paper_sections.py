"""논문 본문 섹션·초록 청크를 bge-m3 로 임베딩해 ChromaDB 새 컬렉션에 적재한다.

운영 검색(backend/fastapi_app)이 쓰는 컬렉션을 만든다. 청킹과 임베딩은 rag_lab 평가와 같다:
  - 청크: 논문마다 [제목·학술지·연도·키워드·초록] 1개 + 본문 섹션 묶음(최대 1,500자, 앞에 '제목 > 섹션명')
  - 임베딩: BAAI/bge-m3, 정규화, 최대 512 토큰
  평가(results/rag_lab/20261209-092306.md)에서 이 구성이 Recall@5 0.80 으로 가장 좋았다.

rag_lab 이 이미 계산한 임베딩 캐시(data/rag_lab/cache/BAAI__bge-m3_<지문>.npy)가 있으면 그대로 쓰고,
없으면 새로 계산해 같은 자리에 저장한다. 지문은 청크 id·텍스트로 정해지므로 코퍼스나 청킹이 바뀌면 새로 계산된다.

본문 텍스트는 로컬 ChromaDB(서버의 데이터 폴더)에만 들어간다. 저장소에는 올라가지 않는다
(data/rag_lab/fulltext, cache 는 .gitignore 대상).

사용 (저장소 루트에서, ChromaDB 서버가 떠 있어야 함):
    python -m data_pipeline.scripts.load_paper_sections --host 127.0.0.1 --port 8002
    python -m data_pipeline.scripts.load_paper_sections --dry-run      # 적재 없이 청크·캐시만 확인
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_lab.chunking import build_chunks, paper_of  # noqa: E402
from rag_lab.corpus import DEFAULT_CORPUS, corpus_fingerprint, load_corpus  # noqa: E402
from rag_lab.fulltext import TEXT_DIR, load_fulltext  # noqa: E402
from rag_lab.retrievers import CACHE_DIR  # noqa: E402

logger = logging.getLogger("load_paper_sections")

DEFAULT_COLLECTION = "paper_sections_bge_m3"
MODEL_NAME = "BAAI/bge-m3"
CHILD_CHARS, SECTION_CHARS = 800, 1500  # rag_lab evaluate 기본값과 같아야 캐시를 재사용한다


def chunk_metadata(chunk, paper) -> dict:
    """ChromaDB 메타데이터. 값에 None 을 넣을 수 없어 빈 값은 '' 또는 0 으로 둔다."""
    return {
        "paper_id": paper.paper_id,
        "title": paper.title or "",
        "section": chunk.section or "",
        "role": chunk.role or "",
        "year": int(paper.year or 0),
        "venue": paper.venue or "",
        "doi": paper.doi or "",
        "oa_landing_url": paper.oa_landing_url or "",
        "language": paper.language or "",
    }


def load_or_embed(chunks, device: str) -> np.ndarray:
    fp = corpus_fingerprint(chunks)
    cache = CACHE_DIR / f"{MODEL_NAME.replace('/', '__')}_{fp}.npy"
    if cache.exists():
        matrix = np.load(cache)
        logger.info("임베딩 캐시 재사용: %s %s", cache.name, matrix.shape)
    else:
        from sentence_transformers import SentenceTransformer

        logger.info("캐시 없음 → bge-m3 로 %d개 청크 임베딩 (%s, 오래 걸림)", len(chunks), device)
        model = SentenceTransformer(MODEL_NAME, device=device)
        model.max_seq_length = 512
        matrix = model.encode([c.text for c in chunks], batch_size=16, normalize_embeddings=True,
                              show_progress_bar=True).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, matrix)
    if matrix.shape[0] != len(chunks):
        raise SystemExit(f"캐시 행 수({matrix.shape[0]})가 청크 수({len(chunks)})와 다릅니다")
    return matrix


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--fulltext-dir", type=Path, default=TEXT_DIR)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--device", default="cpu", help="캐시가 없을 때 임베딩에 쓸 장치 (cpu | cuda)")
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--reset", action="store_true", help="같은 이름의 컬렉션을 지우고 새로 만든다")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    papers = load_corpus(args.corpus)
    by_id = {p.paper_id: p for p in papers}
    chunks = build_chunks(papers, lambda pid: load_fulltext(pid, args.fulltext_dir), "section",
                          max_chars=CHILD_CHARS, section_max_chars=SECTION_CHARS)
    n_body = sum(c.section != "abstract" for c in chunks)
    logger.info("논문 %d편 → 청크 %d개 (초록 %d, 본문 섹션 %d)", len(papers), len(chunks), len(chunks) - n_body, n_body)
    matrix = load_or_embed(chunks, args.device)
    if args.dry_run:
        return

    import chromadb

    client = chromadb.HttpClient(host=args.host, port=args.port)
    if args.reset:
        try:
            client.delete_collection(args.collection)
            logger.info("기존 컬렉션 삭제: %s", args.collection)
        except Exception:
            pass
    # 코사인 거리. 근사 검색(HNSW)이 정확 검색과 거의 같도록 탐색 폭을 넉넉히 준다.
    col = client.get_or_create_collection(
        name=args.collection,
        metadata={"hnsw:space": "cosine", "hnsw:construction_ef": 200, "hnsw:search_ef": 200,
                  "embedding_model": MODEL_NAME, "chunking": f"section/{SECTION_CHARS}"},
    )
    t0 = time.time()
    for start in range(0, len(chunks), args.batch):
        part = chunks[start:start + args.batch]
        col.upsert(
            ids=[c.paper_id for c in part],
            embeddings=matrix[start:start + len(part)].tolist(),
            documents=[c.text for c in part],
            metadatas=[chunk_metadata(c, by_id[paper_of(c.paper_id)]) for c in part],
        )
        logger.info("적재 %d / %d", start + len(part), len(chunks))
    logger.info("완료: 컬렉션 %s 에 %d개 (%.0f초)", args.collection, col.count(), time.time() - t0)


if __name__ == "__main__":
    main()
