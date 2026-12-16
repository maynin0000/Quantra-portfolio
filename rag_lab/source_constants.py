"""운영 코드에 있는 상수를 복사하지 않고 소스에서 직접 읽어 온다.

run_kci.py 는 chromadb·openai 를, recommender.py 는 pydantic 스키마를 import 하므로
실험 환경에서 모듈째 import 하지 않고 AST 로 리터럴만 꺼낸다.
운영 코드의 값이 바뀌면 실험도 자동으로 같은 값을 쓴다.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_KCI = REPO_ROOT / "data_pipeline" / "scripts" / "run_kci.py"
RECOMMENDER = REPO_ROOT / "backend" / "fastapi_app" / "services" / "recommender.py"


def _find_literal(tree: ast.AST, name: str) -> Any:
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found")


def load_default_kci_queries() -> list[str]:
    tree = ast.parse(RUN_KCI.read_text(encoding="utf-8"))
    return list(_find_literal(tree, "DEFAULT_QUERIES"))


def load_factor_synonyms() -> dict[str, list[str]]:
    tree = ast.parse(RECOMMENDER.read_text(encoding="utf-8"))
    return dict(_find_literal(tree, "FACTOR_SYNONYMS"))
