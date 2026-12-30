"""JEV REST API サーバー設定モジュール"""

import os

from pydantic import BaseModel, Field


def _parse_csv_list(env_name: str) -> list[str]:
    """カンマ区切り環境変数をトリムしてリスト化する。"""
    raw = os.environ.get(env_name, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_cors_origins() -> list[str]:
    """JEV_CORS_ORIGINS をパースし、空白・空要素を除去する。"""
    raw = os.environ.get("JEV_CORS_ORIGINS", "*")
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["*"]


class ServerSettings(BaseModel):
    """JEV REST API サーバー環境設定

    環境変数は、クラス定義時ではなく ServerSettings() の生成時に読み込む。
    （モジュール末尾の ``settings`` はインポート時に生成されるため、通常の挙動は従来と同じ。
    テストなどで環境変数を差し替えたうえで ServerSettings() を作り直せる。）
    """

    host: str = Field(default_factory=lambda: os.environ.get("JEV_HOST", "0.0.0.0"), description="バインド先ホスト")
    port: int = Field(default_factory=lambda: int(os.environ.get("JEV_PORT", "8000")), description="リッスンポート番号")
    cors_origins: list[str] = Field(
        default_factory=_parse_cors_origins,
        description="CORS許可オリジン一覧",
    )
    cors_allow_credentials: bool = Field(
        default_factory=lambda: os.environ.get("JEV_CORS_ALLOW_CREDENTIALS", "false").lower() in ("1", "true", "yes"),
        description="CORSで認証情報（Cookie/Authorization）を許可するか（'*'指定時は常に無効）",
    )
    default_model: str = Field(
        default_factory=lambda: os.environ.get("JEV_DEFAULT_MODEL", "qwen3:8b"),
        description="本番主軸モデル (Tier 1 Primary)",
    )
    lightweight_model: str = Field(
        default_factory=lambda: os.environ.get("JEV_LIGHTWEIGHT_MODEL", "phi4-mini:latest"),
        description="本番常駐軽量モデル (Tier 2 Lightweight)",
    )
    backend_endpoint: str = Field(
        default_factory=lambda: (
            os.environ.get("JEV_BACKEND_ENDPOINT")
            or os.environ.get("OLLAMA_ENDPOINT")
            or os.environ.get("JEV_OLLAMA_ENDPOINT")
            or "http://localhost:11434/v1/chat/completions"
        ),
        description="Ollama / OpenAI互換エンドポイントURL",
    )
    log_level: str = Field(default_factory=lambda: os.environ.get("JEV_LOG_LEVEL", "info"), description="ログレベル")
    allow_custom_base_url: bool = Field(
        default_factory=lambda: os.environ.get("JEV_ALLOW_CUSTOM_BASE_URL", "true").lower() in ("1", "true", "yes"),
        description="リクエストボディでの base_url 指定を許可するか",
    )
    allowed_base_url_hosts: list[str] = Field(
        default_factory=lambda: [h.lower() for h in _parse_csv_list("JEV_ALLOWED_BASE_URL_HOSTS")],
        description="カスタム base_url で許可するホスト一覧（空時はプライベート/メタデータIP・localhostを拒否）",
    )


settings = ServerSettings()
