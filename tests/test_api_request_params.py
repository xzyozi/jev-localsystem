"""REST API におけるリクエスト指定値の検証・反映テスト (Issue #19)

get_pipeline を偽バックエンドに差し替えるため、Ollama は不要。
"""

import math
from typing import Dict, Iterator, List, Tuple

from fastapi.testclient import TestClient
import pytest

from jev import JudgePipeline, ZeroDecodeClient
from jev.server.api.v1.judge import get_pipeline
from jev.server.app import app
from jev.zero_decode import InferenceBackend


class _FixedBackend(InferenceBackend):
    def __init__(self, logprobs: Dict[str, float]):
        self._logprobs = logprobs

    @property
    def is_cloud(self) -> bool:
        return False

    def forward(
        self, model: str, messages: List[Dict[str, str]], top_logprobs: int = 10
    ) -> Tuple[Dict[str, float], float]:
        return self._logprobs, 1.0


def _override(logprobs: Dict[str, float]) -> TestClient:
    pipeline = JudgePipeline(client=ZeroDecodeClient(backend=_FixedBackend(logprobs)))
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    return TestClient(app)


@pytest.fixture(autouse=True)
def _clear_overrides() -> Iterator[None]:
    yield
    app.dependency_overrides.clear()


_P70 = {"Yes": math.log(0.7), "No": math.log(0.3)}  # Sigmoid 確率 0.7


def test_evaluate_multilabel_threshold_is_applied():
    client = _override(_P70)

    def run(threshold: float):
        payload = {
            "state": "x",
            "questions": {"c": {"type": "multilabel", "criteria": ["Security"], "threshold": threshold}},
        }
        resp = client.post("/api/v1/evaluate", json=payload)
        assert resp.status_code == 200, resp.text
        return resp.json()["answers"]["c"]

    assert run(0.5)["matched_labels"] == ["Security"]
    assert run(0.9)["matched_labels"] == []


def test_multilabel_endpoint_threshold_is_applied():
    client = _override(_P70)
    resp = client.post(
        "/api/v1/multilabel", json={"context_text": "x", "labels": ["Security"], "threshold": 0.9}
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["verdict"] == []


def test_evaluate_score_levels_follow_criteria_length():
    client = _override({"1": math.log(0.1), "2": math.log(0.2), "3": math.log(0.7)})
    payload = {
        "state": "x",
        "questions": {"s": {"type": "score", "criteria": ["Low", "Medium", "High"]}},
    }
    resp = client.post("/api/v1/evaluate", json=payload)
    assert resp.status_code == 200, resp.text
    answer = resp.json()["answers"]["s"]
    assert answer["status"] == "SUCCESS"
    assert list(answer["probabilities"]) == ["1", "2", "3"]
    assert answer["score"] == pytest.approx(2.6, abs=1e-3)


def test_evaluate_choice_over_limit_is_422():
    client = _override(_P70)
    payload = {
        "state": "x",
        "questions": {"q": {"type": "choice", "criteria": [f"L{i}" for i in range(9)]}},
    }
    assert client.post("/api/v1/evaluate", json=payload).status_code == 422


def test_choice_endpoint_over_limit_is_422():
    client = _override(_P70)
    resp = client.post("/api/v1/choice", json={"context_text": "x", "labels": [f"L{i}" for i in range(9)]})
    assert resp.status_code == 422


def test_judge_endpoint_choice_over_limit_is_422():
    client = _override(_P70)
    resp = client.post(
        "/api/v1/judge",
        json={"task_type": "choice", "context_text": "x", "labels": [f"L{i}" for i in range(9)]},
    )
    assert resp.status_code == 422


def test_extended_params_forwarded_on_individual_and_evaluate_endpoints():
    """prompt_template / choice_symbols / score_levels / offset が個別・バッチAPIで反映されること (Issue #91)"""
    recorded_prompts: List[str] = []

    class _CaptureBackend(InferenceBackend):
        @property
        def is_cloud(self) -> bool:
            return False

        def forward(
            self, model: str, messages: List[Dict[str, str]], top_logprobs: int = 10
        ) -> Tuple[Dict[str, float], float]:
            recorded_prompts.append(messages[1]["content"])
            return {
                "Yes": math.log(0.6),
                "No": math.log(0.4),
                "1": math.log(0.1),
                "2": math.log(0.2),
                "3": math.log(0.7),
                "X": math.log(0.9),
                "Y": math.log(0.1),
            }, 1.0

    pipeline = JudgePipeline(client=ZeroDecodeClient(backend=_CaptureBackend()))
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    client = TestClient(app)

    # /api/v1/noul: prompt_template="en"
    r_noul = client.post("/api/v1/noul", json={"context_text": "hello", "prompt_template": "en"})
    assert r_noul.status_code == 200
    assert recorded_prompts[-1].startswith("[Target Text]\nhello")

    # /api/v1/choice: choice_symbols + prompt_template
    r_choice = client.post(
        "/api/v1/choice",
        json={
            "context_text": "hello",
            "labels": ["Alpha", "Beta"],
            "swap_verify": False,
            "prompt_template": "en",
            "choice_symbols": ["X", "Y"],
        },
    )
    assert r_choice.status_code == 200
    assert r_choice.json()["verdict"] == "Alpha"
    assert r_choice.json()["details"]["symbol"] == "X"
    assert "Selected Symbol (X, Y):" in recorded_prompts[-1]

    # /api/v1/score: score_levels=3 + prompt_template
    r_score = client.post(
        "/api/v1/score",
        json={"context_text": "hello", "score_levels": 3, "prompt_template": "en"},
    )
    assert r_score.status_code == 200
    assert list(r_score.json()["details"]["distribution"]) == ["1", "2", "3"]
    assert "Evaluation Score (1-3):" in recorded_prompts[-1]

    # /api/v1/multilabel: offset=-5.0 -> Yes の採用が抑制される
    r_ml = client.post(
        "/api/v1/multilabel",
        json={"context_text": "hello", "labels": ["Sec"], "threshold": 0.5, "offset": -5.0, "prompt_template": "en"},
    )
    assert r_ml.status_code == 200
    assert r_ml.json()["verdict"] == []
    assert "[Target Category]" in recorded_prompts[-1]

    # /api/v1/evaluate: prompt_template="en"
    r_eval = client.post(
        "/api/v1/evaluate",
        json={"state": "hello", "prompt_template": "en", "questions": {"q": {"type": "noul"}}},
    )
    assert r_eval.status_code == 200
    assert recorded_prompts[-1].startswith("[Target Text]\nhello")
