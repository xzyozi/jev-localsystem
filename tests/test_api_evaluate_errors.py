"""/evaluate の非 SUCCESS 応答テスト (Issue #21)

バックエンド障害や判定不能のとき、中立値(noul=0.5 など)を作らず、
status と error_message を返すことを検証する。Ollama は不要（偽バックエンド）。
"""

from typing import Dict, Iterator, List, Tuple

from fastapi.testclient import TestClient
import pytest

from jev import BackendConnectionError, JudgePipeline, ZeroDecodeClient
from jev.dto import JudgeResponseDTO
from jev.server.api.v1.judge import get_pipeline
from jev.server.app import app
from jev.zero_decode import InferenceBackend


class _Backend(InferenceBackend):
    def __init__(self, logprobs: Dict[str, float], fail: bool = False):
        self._logprobs = logprobs
        self._fail = fail

    @property
    def is_cloud(self) -> bool:
        return False

    def forward(
        self, model: str, messages: List[Dict[str, str]], top_logprobs: int = 10
    ) -> Tuple[Dict[str, float], float]:
        if self._fail:
            raise BackendConnectionError("backend down")
        return self._logprobs, 1.0


def _client(backend: InferenceBackend) -> TestClient:
    pipeline = JudgePipeline(client=ZeroDecodeClient(backend=backend))
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    return TestClient(app)


@pytest.fixture(autouse=True)
def _clear_overrides() -> Iterator[None]:
    yield
    app.dependency_overrides.clear()


_PAYLOAD = {
    "state": "x",
    "questions": {
        "n": {"type": "noul"},
        "c": {"type": "choice", "criteria": ["a", "b"]},
        "s": {"type": "score"},
        "m": {"type": "multilabel", "criteria": ["x"]},
    },
}


def test_backend_failure_returns_502():
    """バックエンド障害発生時は HTTP 502 Bad Gateway が返ること (Issue #21)"""
    resp = _client(_Backend({}, fail=True)).post("/api/v1/evaluate", json=_PAYLOAD)
    assert resp.status_code == 502, resp.text
    data = resp.json()
    assert data["error_type"] == "BackendConnectionError"
    assert "backend down" in data["detail"]


def test_pipeline_error_does_not_fabricate_neutral_values():
    """パイプライン内部エラー（status=ERROR）時、中立値を作らず null と error_message を返すこと (Issue #21)"""

    class _ErrorPipeline(JudgePipeline):
        def judge(self, request, client=None):
            return JudgeResponseDTO(
                task_type=request.task_type,
                status="ERROR",
                verdict=None,
                latency_ms=1.0,
                error_message="mock internal pipeline error",
            )

    app.dependency_overrides[get_pipeline] = lambda: _ErrorPipeline()
    resp = TestClient(app).post("/api/v1/evaluate", json=_PAYLOAD)
    assert resp.status_code == 200, resp.text
    answers = resp.json()["answers"]
    for name in ("n", "c", "s", "m"):
        assert answers[name]["status"] == "ERROR"
        assert "mock internal pipeline error" in answers[name]["error_message"]
    assert answers["n"]["noul"] is None
    assert answers["n"]["margin"] is None
    assert answers["c"]["choice"] is None
    assert answers["s"]["score"] is None


def test_inconclusive_noul_has_no_probability():
    resp = _client(_Backend({"The": -0.1})).post("/api/v1/evaluate", json=_PAYLOAD)
    assert resp.status_code == 200, resp.text
    noul = resp.json()["answers"]["n"]
    assert noul["status"] == "INCONCLUSIVE"
    assert noul["noul"] is None
    assert noul["error_message"]


def test_success_response_keeps_values_and_has_null_error_message():
    import math

    backend = _Backend({"Yes": math.log(0.9), "No": math.log(0.1), "A": -0.1, "B": -3.0})
    payload = {"state": "x", "questions": {"n": {"type": "noul"}}}
    noul = _client(backend).post("/api/v1/evaluate", json=payload).json()["answers"]["n"]
    assert noul["status"] == "SUCCESS"
    assert noul["noul"] == pytest.approx(0.9, abs=1e-3)
    assert noul["error_message"] is None


@pytest.mark.parametrize("bad_temperature", [0.0, -0.5, -1.0])
def test_evaluate_rejects_non_positive_temperature(bad_temperature: float):
    """temperature <= 0.0 は HTTP 422 で拒否されること (Issue #97)"""
    payload = {
        "state": "x",
        "questions": {"s": {"type": "score"}},
        "temperature": bad_temperature,
    }
    resp = _client(_Backend({"3": -0.1})).post("/api/v1/evaluate", json=payload)
    assert resp.status_code == 422, resp.text


def test_evaluate_uses_single_vram_lock_and_metrics_uses_di_manager():
    """/api/v1/evaluate の質問ループ全体が1回のロックで保護され、/vram/metrics が DI 参照されること (Issue #88)"""
    from jev.vram_manager import VRAMManager

    vm = VRAMManager()
    pipe = JudgePipeline(client=ZeroDecodeClient(backend=_Backend({"Yes": -0.1, "No": -3.0})), vram_manager=vm)
    app.dependency_overrides[get_pipeline] = lambda: pipe
    client = TestClient(app)

    resp = client.post(
        "/api/v1/evaluate",
        json={
            "state": "test state",
            "questions": {
                "q1": {"type": "noul"},
                "q2": {"type": "noul"},
                "q3": {"type": "noul"},
            },
        },
    )
    assert resp.status_code == 200, resp.text
    assert vm.get_metrics()["total_processed"] == 1

    metrics_resp = client.get("/api/v1/vram/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["total_processed"] == 1


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://169.254.169.254/latest/meta-data",
        "http://127.0.0.1:8080/v1",
        "http://10.0.0.5/v1",
        "http://localhost:11434/v1",
        "http://metadata.google.internal/computeMetadata/v1",
        "file:///etc/passwd",
    ],
)
def test_evaluate_blocks_ssrf_base_urls(blocked_url: str, monkeypatch: pytest.MonkeyPatch):
    """許可リスト未指定時に危険な base_url を HTTP 400 で拒否すること (Issue #90)"""
    from jev.server.api.v1 import evaluate as eval_module
    from jev.server.config import ServerSettings

    monkeypatch.setattr(
        eval_module,
        "settings",
        ServerSettings(allow_custom_base_url=True, allowed_base_url_hosts=[]),
    )
    resp = _client(_Backend({"Yes": -0.1, "No": -3.0})).post(
        "/api/v1/evaluate",
        json={"state": "x", "base_url": blocked_url, "questions": {"n": {"type": "noul"}}},
    )
    assert resp.status_code == 400, resp.text


def test_evaluate_custom_base_url_policy_allowlist_and_disable(monkeypatch: pytest.MonkeyPatch):
    """JEV_ALLOW_CUSTOM_BASE_URL=false と JEV_ALLOWED_BASE_URL_HOSTS が機能すること (Issue #90)"""
    from jev.server.api.v1 import evaluate as eval_module
    from jev.server.config import ServerSettings

    monkeypatch.setattr(eval_module, "settings", ServerSettings(allow_custom_base_url=False))
    resp_disabled = _client(_Backend({"Yes": -0.1})).post(
        "/api/v1/evaluate",
        json={"state": "x", "base_url": "https://api.openai.com/v1", "questions": {"n": {"type": "noul"}}},
    )
    assert resp_disabled.status_code == 400
    assert "disabled" in resp_disabled.json()["detail"]

    monkeypatch.setattr(
        eval_module,
        "settings",
        ServerSettings(allow_custom_base_url=True, allowed_base_url_hosts=["trusted.internal:8000"]),
    )
    # 許可リスト外は 400
    resp_denied = _client(_Backend({"Yes": -0.1})).post(
        "/api/v1/evaluate",
        json={"state": "x", "base_url": "https://api.openai.com/v1", "questions": {"n": {"type": "noul"}}},
    )
    assert resp_denied.status_code == 400
    # 許可リスト一致なら検証を通過
    eval_module._validate_custom_base_url("http://trusted.internal:8000/v1")
    eval_module._validate_custom_base_url("https://trusted.internal:8000/v1")
