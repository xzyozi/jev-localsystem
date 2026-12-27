"""JEV REST API サーバー設定モジュール"""

import os

from pydantic import BaseModel, Field


class ServerSettings(BaseModel):
    """JEV REST API サーバー環境設定

    環境変数は、クラス定義時ではなく ServerSettings() の生成時に読み込む。
    （モジュール末尾の ``settings`` はインポート時に生成されるため、通常の挙動は従来と同じ。
    テストなどで環境変数を差し替えたうえで ServerSettings() を作り直せる。）
    """

    host: str = Field(default_factory=lambda: os.environ.get("JEV_HOST", "0.0.0.0"), description="バインド先ホスト")
    port: int = Field(default_factory=lambda: int(os.environ.get("JEV_PORT", "8000")), description="リッスンポート番号")
    cors_origins: list[str] = Field(
        default_factory=lambda: os.environ.get("JEV_CORS_ORIGINS", "*").split(","),
        description="CORS許可オリジン一覧",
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


settings = ServerSettings()
