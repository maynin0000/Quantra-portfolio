"""비교할 검색 방식들. 모두 search(query, top_n) -> [(paper_id, score)] 형태."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Protocol

import numpy as np

from rag_lab.corpus import Paper, corpus_fingerprint
from rag_lab.metrics import rrf_fuse
from rag_lab.tokenize_ko import tokenize

logger = logging.getLogger(__name__)
CACHE_DIR = Path("data/rag_lab/cache")

Hit = tuple[str, float]


class Retriever(Protocol):
    name: str

    def search(self, query: str, top_n: int) -> list[Hit]: ...


_MODELS: dict = {}


def _shared(kind: str, model_name: str, factory):
    """청킹 방식을 여러 개 잴 때 같은 모델을 다시 불러오지 않도록 한 번만 로드한다."""
    key = (kind, model_name)
    if key not in _MODELS:
        _MODELS[key] = factory()
    return _MODELS[key]


HALF_ON_GPU = False  # GTX 16xx 처럼 fp16 이 느린 GPU 가 있어(실측 5배 느림) 기본은 fp32. evaluate --fp16 으로 켠다.


def _half_on_gpu(model, device: str):
    """--fp16 일 때만 GPU 에서 fp16 으로 올린다 (VRAM 절약용). CPU 는 항상 fp32."""
    if HALF_ON_GPU and device.startswith("cuda"):
        (getattr(model, "model", None) if not hasattr(model, "half") else model).half()
    return model


class DenseRetriever:
    """벡터 검색 (뜻이 비슷한 문서 찾기). 코퍼스 임베딩은 파일로 캐시한다."""

    def __init__(self, papers: list[Paper], model_name: str = "BAAI/bge-m3", max_seq_length: int = 512,
                 device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.name = f"dense[{model_name.split('/')[-1]}]"
        self.ids = [p.paper_id for p in papers]
        self.model = _shared("st", model_name, lambda: _half_on_gpu(SentenceTransformer(model_name, device=device), device))
        self.model.max_seq_length = max_seq_length
        cache = CACHE_DIR / f"{model_name.replace('/', '__')}_{corpus_fingerprint(papers)}.npy"
        if cache.exists():
            self.matrix = np.load(cache)
        else:
            logger.info("코퍼스 임베딩 계산 중 (%d개 문서, 최초 1회)", len(papers))
            self.matrix = self.model.encode(
                [p.text for p in papers], batch_size=16, normalize_embeddings=True, show_progress_bar=True
            ).astype(np.float32)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.matrix)

    def search(self, query: str, top_n: int) -> list[Hit]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        sims = self.matrix @ q
        order = np.argsort(-sims)[:top_n]
        return [(self.ids[i], float(sims[i])) for i in order]


class OpenAIDenseRetriever:
    """OpenAI 임베딩 벡터 검색 (운영 서비스와 같은 모델). --dense-model openai:text-embedding-3-small

    - 코퍼스 임베딩은 묶음마다 부분 파일로 저장해, 중간에 끊겨도 이어서 계산한다 (같은 청크를 두 번 사지 않음).
    - 분당 토큰 한도(--openai-tpm)를 넘지 않게 속도를 맞춘다.
    - 질문 임베딩도 파일로 캐시해 평가를 반복해도 다시 호출하지 않는다.
    """

    MAX_TOKENS = 8000  # 모델 입력 한도 8,191 토큰보다 약간 작게 자른다

    def __init__(self, papers: list[Paper], model_name: str = "openai:text-embedding-3-small",
                 tpm: int = 900_000, batch_tokens: int = 60_000):
        import json
        import os
        import time

        import tiktoken
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        self.model = model_name.split(":", 1)[1]
        self.name = f"dense[{self.model}]"
        self.ids = [p.paper_id for p in papers]
        self.client = _shared("openai", "client", lambda: OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=8))
        self.enc = _shared("tiktoken", "cl100k_base", lambda: tiktoken.get_encoding("cl100k_base"))
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.qcache_path = CACHE_DIR / f"openai__{self.model}_queries.json"
        self.qcache = json.loads(self.qcache_path.read_text(encoding="utf-8")) if self.qcache_path.exists() else {}

        cache = CACHE_DIR / f"openai__{self.model}_{corpus_fingerprint(papers)}.npy"
        if cache.exists():
            self.matrix = np.load(cache)
            return
        parts = CACHE_DIR / f"openai__{self.model}_{corpus_fingerprint(papers)}.parts"
        parts.mkdir(exist_ok=True)
        texts = [self._clip(p.text) for p in papers]
        lens = [len(self.enc.encode(t)) for t in texts]
        batches, cur, cur_tok = [], [], 0
        for i, n in enumerate(lens):  # 묶음 = 연속 구간 [start, end)
            if cur and (cur_tok + n > batch_tokens or len(cur) >= 512):
                batches.append((cur[0], cur[-1] + 1, cur_tok)); cur, cur_tok = [], 0
            cur.append(i); cur_tok += n
        if cur:
            batches.append((cur[0], cur[-1] + 1, cur_tok))
        todo = [b for b in batches if not (parts / f"{b[0]:07d}.npy").exists()]
        logger.info("OpenAI 임베딩: %d개 문서, %s 토큰, 묶음 %d개 중 %d개 남음",
                    len(texts), f"{sum(lens):,}", len(batches), len(todo))
        window: list[tuple[float, int]] = []
        for k, (a, b, tok) in enumerate(todo, 1):
            while True:  # 최근 60초 토큰 합이 한도를 넘지 않게 기다린다
                now = time.time()
                window = [(t, n) for t, n in window if now - t < 60]
                if sum(n for _, n in window) + tok <= tpm:
                    break
                time.sleep(1)
            window.append((time.time(), tok))
            resp = self.client.embeddings.create(model=self.model, input=texts[a:b])
            vecs = np.array([d.embedding for d in sorted(resp.data, key=lambda d: d.index)], dtype=np.float32)
            np.save(parts / f"{a:07d}.npy", vecs)
            if k % 20 == 0 or k == len(todo):
                logger.info("  %d/%d 묶음 완료", k, len(todo))
        mat = np.concatenate([np.load(parts / f"{a:07d}.npy") for a, _, _ in batches])
        assert mat.shape[0] == len(texts), (mat.shape, len(texts))
        mat /= np.linalg.norm(mat, axis=1, keepdims=True)
        np.save(cache, mat)
        self.matrix = mat

    def _clip(self, text: str) -> str:
        text = text.replace("\n", " ")
        toks = self.enc.encode(text)
        return text if len(toks) <= self.MAX_TOKENS else self.enc.decode(toks[: self.MAX_TOKENS])

    def _embed_query(self, query: str) -> np.ndarray:
        import json

        if query not in self.qcache:
            resp = self.client.embeddings.create(model=self.model, input=[self._clip(query)])
            self.qcache[query] = resp.data[0].embedding
            self.qcache_path.write_text(json.dumps(self.qcache), encoding="utf-8")
        q = np.array(self.qcache[query], dtype=np.float32)
        return q / np.linalg.norm(q)

    def search(self, query: str, top_n: int) -> list[Hit]:
        sims = self.matrix @ self._embed_query(query)
        order = np.argsort(-sims)[:top_n]
        return [(self.ids[i], float(sims[i])) for i in order]


class BM25Retriever:
    """키워드 검색 (단어가 겹치는 문서 찾기). 한국어 형태소 단위."""

    def __init__(self, papers: list[Paper], k1: float = 1.2, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        self.name = "bm25[kiwi]"
        self.ids = [p.paper_id for p in papers]
        self.bm25 = BM25Okapi([tokenize(p.text) for p in papers], k1=k1, b=b)

    def search(self, query: str, top_n: int) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:top_n]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


class CurrentLogicRetriever:
    """지금 운영 코드(recommender.generate_recommendation)의 검색 순서를 그대로 재현.

    1) 벡터 검색 상위 10개
    2) 질문에서 뽑은 팩터의 동의어가 문서에 몇 종류 들어있는지 세어 재정렬 (동점은 벡터 순서)
    3) 팩터가 있는데 1등의 겹침이 0이면 전체 문서를 같은 방식으로 훑는 키워드 폴백
    """

    def __init__(self, papers: list[Paper], dense: DenseRetriever, synonyms: dict[str, list[str]]):
        self.name = "current[dense+synonym-count]"
        self.papers = papers
        self.dense = dense
        self.synonyms = synonyms
        self.text_by_id = {p.paper_id: p.text.lower() for p in papers}

    def _factors(self, query: str) -> list[str]:
        q = query.lower()
        return [f for f, syns in self.synonyms.items() if any(s in q for s in syns)]

    def _overlap(self, doc_lower: str, factors: list[str]) -> int:
        return sum(1 for f in factors if any(s in doc_lower for s in self.synonyms[f]))

    def search(self, query: str, top_n: int) -> list[Hit]:
        factors = self._factors(query)
        hits = self.dense.search(query, 10)
        ranked = sorted(
            ((pid, self._overlap(self.text_by_id[pid], factors), i) for i, (pid, _) in enumerate(hits)),
            key=lambda t: (-t[1], t[2]),
        )
        if factors and ranked and ranked[0][1] == 0:
            lexical = sorted(
                ((p.paper_id, self._overlap(self.text_by_id[p.paper_id], factors), i) for i, p in enumerate(self.papers)),
                key=lambda t: (-t[1], t[2]),
            )
            if lexical and lexical[0][1] > 0:
                ranked = lexical
        return [(pid, float(score)) for pid, score, _ in ranked[:top_n]]


class HybridRetriever:
    """벡터 + 키워드 결과를 RRF 로 합친다."""

    def __init__(self, dense: DenseRetriever, bm25: BM25Retriever, candidates: int = 50, k: int = 60,
                 weights: tuple[float, float] = (1.0, 1.0)):
        self.name = f"hybrid[rrf k={k} w={weights[0]:g}/{weights[1]:g}]"
        self.dense, self.bm25 = dense, bm25
        self.candidates, self.k, self.weights = candidates, k, weights

    def search(self, query: str, top_n: int) -> list[Hit]:
        d = self.dense.search(query, self.candidates)
        b = self.bm25.search(query, self.candidates)
        fused = rrf_fuse([[pid for pid, _ in d], [pid for pid, _ in b]], k=self.k, weights=self.weights)
        dense_score = dict(d)
        # 점수 칸에는 해당 문서의 벡터 유사도를 남긴다 (근거 부족 판단용, 없으면 0).
        return [(pid, dense_score.get(pid, 0.0)) for pid in fused[:top_n]]


class RerankRetriever:
    """1차 검색 후보를 크로스 인코더로 다시 줄 세운다. 점수는 0~1 (sigmoid)."""

    def __init__(self, base: Retriever, papers: list[Paper], model_name: str = "BAAI/bge-reranker-v2-m3",
                 candidates: int = 30, max_length: int = 512, device: str = "cpu"):
        import torch
        from sentence_transformers import CrossEncoder

        self.name = f"{base.name}+rerank[{model_name.split('/')[-1]} top{candidates}]"
        self.base = base
        # parent_child 청크는 넓은 문맥(부모 섹션)으로 재정렬한다
        self.text_by_id = {p.paper_id: (getattr(p, "parent_text", "") or p.text) for p in papers}
        # 라이브러리 버전에 따라 기본 활성화 함수가 다르므로 로짓을 그대로 받고 sigmoid 는 직접 적용한다.
        def load():
            try:
                return CrossEncoder(model_name, device=device, max_length=max_length,
                                    activation_fn=torch.nn.Identity())
            except TypeError:
                return CrossEncoder(model_name, device=device, max_length=max_length,
                                    default_activation_function=torch.nn.Identity())

        self.model = _shared("ce", model_name, lambda: _half_on_gpu(load(), device))
        self.candidates = candidates

    def search(self, query: str, top_n: int) -> list[Hit]:
        cands = [pid for pid, _ in self.base.search(query, self.candidates)]
        if not cands:
            return []
        logits = self.model.predict([(query, self.text_by_id[pid]) for pid in cands], batch_size=16)
        scored = sorted(zip(cands, (1 / (1 + math.exp(-float(x))) for x in logits)), key=lambda t: -t[1])
        return scored[:top_n]


class PaperLevel:
    """청크 검색 결과를 논문 단위로 합친다 (논문당 가장 높은 청크 하나). 평가 정답이 논문 ID 이므로 필요."""

    def __init__(self, base: Retriever, label: str, fanout: int = 5):
        from rag_lab.chunking import collapse_to_papers

        self.name = f"{label} / {base.name}"
        self.base, self.fanout, self._collapse = base, fanout, collapse_to_papers

    def search(self, query: str, top_n: int) -> list[Hit]:
        return self._collapse(self.base.search(query, top_n * self.fanout), top_n)
