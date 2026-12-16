import logging
from typing import List
from openai import AsyncOpenAI
import asyncio

from shared.utils.model_config import (
    EMBEDDING_BACKEND,
    LOCAL_EMBEDDING_DEVICE,
    LOCAL_EMBEDDING_MAX_SEQ,
    LOCAL_EMBEDDING_MODEL,
    OPENAI_EMBEDDING_MODEL,
)

logger = logging.getLogger(__name__)

class QuantEmbedder:
    def __init__(self, client: AsyncOpenAI):
        """
        [사수의 아키텍처 포인트] 
        __init__에서 객체를 직접 생성하지 않고 외부(app.state)에서 주입받는다.
        Connection Pool 낭비를 막는 완벽한 DI(Dependency Injection) 패턴.
        """
        self.client = client
        self.model = OPENAI_EMBEDDING_MODEL

    async def get_embedding(self, text: str) -> List[float]:
        """단일 텍스트를 벡터로 변환"""
        try:
            # 개행 문자를 공백으로 치환하여 임베딩 품질 향상
            cleaned_text = text.replace("\n", " ")
            response = await self.client.embeddings.create(
                input=[cleaned_text],
                model=self.model
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"🚨 [Embedder Error] 단일 벡터 변환 실패: {e}")
            return []  # 폴백을 위한 빈 리스트 반환

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """여러 텍스트를 한 번에 벡터로 변환 (배치 처리 - Phase 3 적재용)"""
        try:
            cleaned_texts = [t.replace("\n", " ") for t in texts]
            response = await self.client.embeddings.create(
                input=cleaned_texts,
                model=self.model
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            logger.error(f"🚨 [Embedder Error] 배치 벡터 변환 실패: {e}")
            return []


class LocalEmbedder:
    """다국어 로컬 임베딩(bge-m3). QuantEmbedder 와 같은 비동기 인터페이스.

    모델은 앱 시작 시 한 번만 올리고, 인코딩은 스레드로 넘겨 이벤트 루프를 막지 않는다.
    적재 스크립트·rag_lab 평가와 같은 설정(정규화, 최대 512 토큰)으로 질문을 인코딩해야
    저장된 문서 벡터와 같은 공간에서 비교된다.
    """

    def __init__(self, model_name: str = LOCAL_EMBEDDING_MODEL, device: str = LOCAL_EMBEDDING_DEVICE,
                 max_seq_length: int = LOCAL_EMBEDDING_MAX_SEQ):
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        logger.info("✅ [Embedder] 로컬 임베딩 모델 로드: %s (%s)", model_name, device)

    def _encode(self, texts: List[str]) -> List[List[float]]:
        cleaned = [t.replace("\n", " ") for t in texts]
        return self.model.encode(cleaned, normalize_embeddings=True, batch_size=16).tolist()

    async def get_embedding(self, text: str) -> List[float]:
        vecs = await self.get_embeddings([text])
        return vecs[0] if vecs else []

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        try:
            return await asyncio.to_thread(self._encode, texts)
        except Exception as e:
            logger.error(f"🚨 [Embedder Error] 로컬 벡터 변환 실패: {e}")
            return []


def build_embedder(openai_client):
    """설정(EMBEDDING_BACKEND)에 따라 임베더를 고른다. openai 로 두면 예전 경로 그대로."""
    if EMBEDDING_BACKEND == "openai":
        return QuantEmbedder(openai_client)
    return LocalEmbedder()
