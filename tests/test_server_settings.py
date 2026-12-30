"""サーバー設定とパイプライン生成のテスト (Issue #23)

環境変数は ServerSettings() の生成時に読み込まれること、
パイプラインのキャッシュを明示的に破棄・再生成できることを検証する。
Ollama は不要。
"""

import pytest

from jev.server.api.v1 import judge as judge_module
from jev.server.api.v1.system import _extract_ollama_base_url
from jev.server.config import ServerSettings
from jev.zero_decode import OllamaBackend


def test_settings_read_environment_at_instantiation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JEV_DEFAULT_MODEL", "custom-model:1b")
    monkeypatch.setenv("JEV_PORT", "9001")
    monkeypatch.setenv("JEV_CORS_ORIGINS", "http://a.example,http://b.example")
    s = ServerSettings()
    assert s.default_model == "custom-model:1b"
    assert s.port == 9001
    assert s.cors_origins == ["http://a.example", "http://b.example"]


def test_settings_defaults_when_environment_is_empty(monkeypatch: pytest.MonkeyPatch):
    for key in ("JEV_HOST", "JEV_PORT", "JEV_CORS_ORIGINS", "JEV_DEFAULT_MODEL", "JEV_LIGHTWEIGHT_MODEL"):
        monkeypatch.delenv(key, raising=False)
    s = ServerSettings()
    assert s.default_model == "qwen3:8b"
    assert s.lightweight_model == "phi4-mini:latest"
    assert s.port == 8000
    assert s.cors_origins == ["*"]


def test_get_pipeline_is_cached_and_reset_recreates():
    judge_module.reset_pipeline()
    first = judge_module.get_pipeline()
    assert judge_module.get_pipeline() is first
    judge_module.reset_pipeline()
    second = judge_module.get_pipeline()
    assert second is not first
    judge_module.reset_pipeline()


def test_create_pipeline_does_not_cache():
    judge_module.reset_pipeline()
    a = judge_module.create_pipeline()
    b = judge_module.create_pipeline()
    assert a is not b
    assert a.default_model == judge_module.settings.default_model


def test_backend_endpoint_priority_and_pipeline_wiring(monkeypatch: pytest.MonkeyPatch):
    for key in ("JEV_BACKEND_ENDPOINT", "OLLAMA_ENDPOINT", "JEV_OLLAMA_ENDPOINT"):
        monkeypatch.delenv(key, raising=False)
    assert ServerSettings().backend_endpoint == "http://localhost:11434/v1/chat/completions"

    monkeypatch.setenv("OLLAMA_ENDPOINT", "http://ollama.local:11434/v1/chat/completions")
    assert ServerSettings().backend_endpoint == "http://ollama.local:11434/v1/chat/completions"

    monkeypatch.setenv("JEV_BACKEND_ENDPOINT", "http://custom.local:11434/v1/chat/completions")
    s = ServerSettings()
    assert s.backend_endpoint == "http://custom.local:11434/v1/chat/completions"

    monkeypatch.setattr(judge_module, "settings", s)
    pipe = judge_module.create_pipeline()
    assert isinstance(pipe.client.backend, OllamaBackend)
    assert pipe.client.backend.endpoint_url == "http://custom.local:11434/v1/chat/completions"


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("http://localhost:11434/v1/chat/completions", "http://localhost:11434"),
        ("http://localhost:11434/v1/", "http://localhost:11434"),
        ("http://localhost:11434/v1", "http://localhost:11434"),
        ("http://localhost:11434/", "http://localhost:11434"),
        ("http://localhost:11434", "http://localhost:11434"),
    ],
)
def test_extract_ollama_base_url(endpoint: str, expected: str):
    assert _extract_ollama_base_url(endpoint) == expected


def test_cors_settings_safe_defaults_and_trimming(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("JEV_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("JEV_CORS_ALLOW_CREDENTIALS", raising=False)
    s_default = ServerSettings()
    assert s_default.cors_origins == ["*"]
    assert s_default.cors_allow_credentials is False

    monkeypatch.setenv("JEV_CORS_ORIGINS", " http://a.example , , http://b.example , ")
    monkeypatch.setenv("JEV_CORS_ALLOW_CREDENTIALS", "true")
    s_custom = ServerSettings()
    assert s_custom.cors_origins == ["http://a.example", "http://b.example"]
    assert s_custom.cors_allow_credentials is True

    monkeypatch.setenv("JEV_CORS_ORIGINS", " , ")
    assert ServerSettings().cors_origins == ["*"]


def test_cors_middleware_disables_credentials_for_wildcard(monkeypatch: pytest.MonkeyPatch):
    import importlib

    from fastapi.middleware.cors import CORSMiddleware

    app_module = importlib.import_module("jev.server.app")

    wildcard_settings = ServerSettings(cors_origins=["*"], cors_allow_credentials=True)
    monkeypatch.setattr(app_module, "settings", wildcard_settings)
    test_app = app_module.create_app()
    cors_mw = next(mw for mw in test_app.user_middleware if mw.cls is CORSMiddleware)
    assert cors_mw.kwargs["allow_credentials"] is False
    assert cors_mw.kwargs["allow_origins"] == ["*"]

    explicit_settings = ServerSettings(cors_origins=["https://app.example"], cors_allow_credentials=True)
    monkeypatch.setattr(app_module, "settings", explicit_settings)
    test_app_explicit = app_module.create_app()
    cors_mw_explicit = next(mw for mw in test_app_explicit.user_middleware if mw.cls is CORSMiddleware)
    assert cors_mw_explicit.kwargs["allow_credentials"] is True
    assert cors_mw_explicit.kwargs["allow_origins"] == ["https://app.example"]
