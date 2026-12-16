import asyncio
import chromadb
import logging
from typing import List, Dict, Any, Optional

from shared.utils.model_config import PAPER_COLLECTION

logger = logging.getLogger(__name__)


def collapse_chunk_hits(
    ids: List[str],
    documents: List[str],
    metadatas: List[Optional[Dict[str, Any]]],
    distances: List[float],
    top_papers: int,
) -> List[Dict[str, Any]]:
    """청크 검색 결과(코사인 거리 오름차순)를 논문 단위로 합친다.

    같은 논문의 청크가 여러 개 걸리면 점수가 가장 높은(거리가 가장 짧은) 청크 하나만 남겨,
    한 논문이 근거 목록을 독점하지 않게 한다. score 는 코사인 유사도(1 - 거리).
    """
    papers: Dict[str, Dict[str, Any]] = {}
    for cid, doc, meta, dist in zip(ids, documents, metadatas, distances):
        meta = meta or {}
        pid = meta.get("paper_id") or str(cid).split("#", 1)[0]
        score = 1.0 - float(dist)
        if pid in papers and papers[pid]["score"] >= score:
            continue
        papers[pid] = {
            "paper_id": pid,
            "chunk_id": cid,
            "title": meta.get("title", ""),
            "section": meta.get("section", ""),
            "role": meta.get("role", ""),
            "year": meta.get("year") if (meta.get("year") or 0) > 0 else None,
            "venue": meta.get("venue", ""),
            "doi": meta.get("doi", ""),
            "url": meta.get("oa_landing_url", ""),
            "score": round(score, 4),
            "text": doc or "",
        }
    ranked = sorted(papers.values(), key=lambda p: -p["score"])
    return ranked[:top_papers]


def assess_evidence(papers: List[Dict[str, Any]], min_score: float) -> bool:
    """근거로 쓸 만한지: 1등 논문의 유사도가 문턱 이상이면 True."""
    return bool(papers) and papers[0]["score"] >= min_score

class ChromaVectorStore:
    """
    ChromaDB 래퍼.

    [데모 안정성] 생성자에서 곧바로 연결하지 않고 '지연 연결(lazy)'한다.
    ChromaDB 서버가 아직 안 떠 있어도 FastAPI lifespan/기동은 성공해야 하므로,
    실제 연결은 컬렉션이 처음 필요할 때 시도하고 실패하면 빈 결과로 폴백한다.
    """
    def __init__(self, host: str = "127.0.0.1", port: int = 8002, collection_name: str = PAPER_COLLECTION):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        # 예전 초록 컬렉션(paper_strategies)에만 데이터 완성도(completeness) 메타데이터가 있다
        self.has_completeness = collection_name == "paper_strategies"
        self._client = None
        self._collection = None
        self._connect()  # 한번 시도하되 실패해도 예외 안 던짐

    def _connect(self):
        if self._collection is not None:
            return self._collection
        try:
            self._client = chromadb.HttpClient(host=self.host, port=self.port)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"✅ [ChromaDB] 연결 성공 ({self.host}:{self.port}, {self.collection_name})")
        except Exception as e:
            logger.warning(f"⚠ [ChromaDB] 연결 실패 — 지연 재시도 모드: {e}")
            self._collection = None
        return self._collection

    @property
    def paper_collection(self):
        """기존 코드 호환: 접근 시 필요하면 재연결 시도."""
        return self._connect()

    async def add_papers_async(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]]
    ):
        col = self._connect()
        if col is None:
            logger.error("🚨 [ChromaDB] 미연결 상태 — 적재 건너뜀")
            return
        try:
            await asyncio.to_thread(
                col.upsert,
                ids=ids, embeddings=embeddings,
                documents=documents, metadatas=metadatas
            )
            logger.info(f"✅ [ChromaDB] {len(ids)}개 논문 청크 적재(upsert) 완료")
        except Exception as e:
            logger.error(f"🚨 [ChromaDB Error] 데이터 적재 실패: {e}")

    async def _query(self, query_embedding, n_results, where_clause):
        col = self._connect()
        if col is None:
            return None
        return await asyncio.to_thread(
            col.query,
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause
        )

    async def search_papers_async(
        self,
        query_embedding: List[float],
        n_results: int = 3,
        sector_filter: Optional[str] = None,
        min_completeness: float = 80.0
    ) -> dict:
        """
        고품질 논문 전략 검색.
        [안전장치] completeness 문턱으로 검색 시 결과가 비면 문턱을 단계적으로
        낮춰 재검색(마지막은 필터 없음). '추천 결과 없음' 방지.
        """
        empty = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        if not query_embedding:
            logger.warning("⚠ 쿼리 벡터가 비어있습니다.")
            return empty

        thresholds = [min_completeness, 40.0, 0.0, None] if self.has_completeness else [None]
        for th in thresholds:
            where_clause = {"completeness": {"$gte": th}} if th is not None else None
            try:
                results = await self._query(query_embedding, n_results, where_clause)
                if results is None:
                    return empty  # 미연결
                docs = results.get("documents") or [[]]
                if docs and docs[0]:
                    if th != min_completeness:
                        logger.info(f"[Retriever] completeness 문턱 완화: {th}")
                    return results
            except Exception as e:
                logger.error(f"🚨 [ChromaDB Error] 검색 실패(th={th}): {e}")
        return empty

    async def search_evidence_async(
        self,
        query_embedding: List[float],
        n_chunks: int = 30,
        top_papers: int = 5,
    ) -> List[Dict[str, Any]]:
        """본문 섹션·초록 청크를 n_chunks 개 가져와 논문 단위로 합친 근거 목록 (유사도 내림차순).

        미연결·오류·빈 벡터면 빈 목록을 돌려준다 (호출 쪽에서 '근거 부족'으로 처리).
        """
        if not query_embedding:
            return []
        try:
            results = await self._query(query_embedding, n_chunks, None)
        except Exception as e:
            logger.error(f"🚨 [ChromaDB Error] 근거 검색 실패: {e}")
            return []
        if not results:
            return []
        first = lambda key: (results.get(key) or [[]])[0] or []
        return collapse_chunk_hits(first("ids"), first("documents"), first("metadatas"),
                                   first("distances"), top_papers)
