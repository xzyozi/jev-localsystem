"""JEV (Judge & Evaluation via Vectorized-logits) Zero-Decode Inference モジュール

詳細設計書 (JEV-DD-001) 2.3節のバックエンド接続仕様に基づく。
1サイクル推論（max_tokens=1, logprobs=True, top_logprobs=10）を実行し、
生成ループを行わずに最初の1トークンのTop-Logprobsを高速抽出する。
ローカル (Ollama) および クラウド (OpenAI互換) のマルチバックエンドをサポート (Issue #15)。
"""

from abc import ABC, abstractmethod
import logging
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

from jev.exceptions import BackendConnectionError

_http_thread_local = threading.local()


def _get_http_session() -> requests.Session:
    """スレッドローカルの requests.Session を取得する（Keep-Alive再利用・スレッド安全）。"""
    session: Optional[requests.Session] = getattr(_http_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        _http_thread_local.session = session
    return session

logger = logging.getLogger("jev.zero_decode")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _parse_logprobs(response_data: Dict[str, Any]) -> Dict[str, float]:
    """レスポンスJSONから top_logprobs をパースして {token: logprob} に変換する (Ollama/OpenAI共通)"""
    choices = response_data.get("choices", [])
    if not choices:
        return {}

    choice = choices[0]
    logprobs_obj = choice.get("logprobs")
    if not logprobs_obj:
        return {}

    content_list = logprobs_obj.get("content", [])
    if not content_list:
        return {}

    top_candidates = content_list[0].get("top_logprobs", [])
    result = {}
    for item in top_candidates:
        token = item.get("token")
        logprob = item.get("logprob")
        if token is not None and logprob is not None:
            result[token] = float(logprob)

    return result


UsageDict = Dict[str, Optional[int]]


def _to_int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _parse_usage(response_data: Dict[str, Any]) -> Optional[UsageDict]:
    """レスポンス JSON からトークン消費量（usage）を抽出する。"""
    usage = response_data.get("usage")
    if not isinstance(usage, dict):
        return None

    in_tokens = _to_int_or_none(usage.get("prompt_tokens"))
    if in_tokens is None:
        in_tokens = _to_int_or_none(usage.get("input_tokens"))

    out_tokens = _to_int_or_none(usage.get("completion_tokens"))
    if out_tokens is None:
        out_tokens = _to_int_or_none(usage.get("output_tokens"))

    if in_tokens is None and out_tokens is None:
        return None
    return {"input_tokens": in_tokens, "output_tokens": out_tokens}


def merge_usage(usages: Sequence[Optional[UsageDict]]) -> Optional[UsageDict]:
    """複数回の Forward から得られた usage を合算する。"""
    in_values = [u["input_tokens"] for u in usages if u and u.get("input_tokens") is not None]
    out_values = [u["output_tokens"] for u in usages if u and u.get("output_tokens") is not None]

    in_sum = sum(v for v in in_values if v is not None) if in_values else None
    out_sum = sum(v for v in out_values if v is not None) if out_values else None

    if in_sum is None and out_sum is None:
        return None
    return {"input_tokens": in_sum, "output_tokens": out_sum}


def _post_chat_completion(
    endpoint_url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_sec: float,
    connect_error_prefix: str,
    http_error_prefix: str,
    session: Optional[requests.Session] = None,
) -> Tuple[Dict[str, float], float, Optional[UsageDict]]:
    """OpenAI 互換 chat/completions API へ 1 サイクル推論を送信し、logprobs・遅延・usage を返す。"""
    t_start = time.perf_counter()
    http_session = session or _get_http_session()
    try:
        resp = http_session.post(
            endpoint_url,
            json=payload,
            headers=headers,
            timeout=timeout_sec,
        )
    except Exception as e:
        msg = f"{connect_error_prefix} at {endpoint_url}: {e}"
        logger.error(msg)
        raise BackendConnectionError(msg) from e

    latency_ms = (time.perf_counter() - t_start) * 1000.0

    if resp.status_code != 200:
        msg = f"{http_error_prefix} returned HTTP {resp.status_code}: {resp.text}"
        logger.error(msg)
        raise BackendConnectionError(msg)

    try:
        data = resp.json()
    except ValueError as e:
        msg = f"{http_error_prefix} returned invalid JSON at {endpoint_url}: {e}"
        logger.error(msg)
        raise BackendConnectionError(msg) from e

    return _parse_logprobs(data), latency_ms, _parse_usage(data)


# クラウド API のモデル識別名に使われる接頭辞（/evaluate がバックエンドを自動選択する際の目安）
CLOUD_MODEL_PREFIXES = ("gpt-", "o1-", "o3-", "text-embedding", "claude-", "gemini-")


def is_cloud_model_name(model_name: Optional[str]) -> bool:
    """モデル名がクラウド API のモデル識別名らしいかを判定する。

    Ollama のローカルモデルは ``name:tag`` 形式（例: ``gpt-oss:20b``）で、クラウド API の識別名には
    ``:`` が含まれないため、``:`` を含む名前はクラウドとみなさない。
    この判定はバックエンド自動選択の目安であり、VRAM 保護のバイパス可否には使わない
    （それは実際に使うバックエンドの ``is_cloud`` で決まる）。
    """
    name = (model_name or "").lower()
    if ":" in name:
        return False
    return name.startswith(CLOUD_MODEL_PREFIXES)


class InferenceBackend(ABC):
    """Zero-Decode 推論バックエンド抽象基底クラス (Issue #15)"""

    @abstractmethod
    def forward(
        self,
        model: str,
        messages: List[Dict[str, str]],
        top_logprobs: int = 10,
    ) -> Tuple[Dict[str, float], float]:
        """1サイクル推論 (Forwardパス) を実行し、Top-Logprobs辞書と所要時間(ms)を返却する"""
        pass

    def forward_constrained(
        self,
        model: str,
        messages: List[Dict[str, str]],
        target_tokens: Sequence[str],
        top_logprobs: int = 10,
    ) -> Tuple[Dict[str, float], float]:
        """対象トークン群を伝えたうえで1サイクル推論を実行する（拡張ポイント）。

        既定実装は target_tokens を使わず forward() を呼ぶ（現行の Ollama / OpenAI 互換バックエンドと同じ挙動）。
        ``logit_bias`` や ``allowed_token_ids`` による語彙制限に対応するバックエンドは、これをオーバーライドする。
        既存のサブクラス（forward のみ実装）は変更なしで動作する。
        """
        return self.forward(model, messages, top_logprobs=top_logprobs)

    def forward_with_usage(
        self,
        model: str,
        messages: List[Dict[str, str]],
        target_tokens: Optional[Sequence[str]] = None,
        top_logprobs: int = 10,
    ) -> Tuple[Dict[str, float], float, Optional[UsageDict]]:
        """usage 情報付きで 1 サイクル推論を実行する（後方互換拡張ポイント）。

        既定実装は target_tokens の有無に応じて forward_constrained() または forward() を呼び、
        usage には None を返すため、既存サブクラスは変更なしで動作する。
        """
        if target_tokens:
            logprobs, latency_ms = self.forward_constrained(
                model, messages, target_tokens, top_logprobs=top_logprobs
            )
        else:
            logprobs, latency_ms = self.forward(model, messages, top_logprobs=top_logprobs)
        return logprobs, latency_ms, None

    @property
    @abstractmethod
    def is_cloud(self) -> bool:
        """ローカルGPU管理 (VRAMManager) をバイパスすべきクラウドバックエンドか"""
        pass


def _build_chat_payload(
    model: str,
    messages: List[Dict[str, str]],
    top_logprobs: int,
) -> Dict[str, Any]:
    return {
        "model": model,
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }


class OllamaBackend(InferenceBackend):
    """ローカル Ollama 用 Zero-Decode バックエンド"""

    DEFAULT_ENDPOINT = "http://localhost:11434/v1/chat/completions"

    def __init__(self, endpoint_url: Optional[str] = None, timeout_sec: float = 30.0):
        self.endpoint_url = (
            endpoint_url
            or os.environ.get("OLLAMA_ENDPOINT")
            or os.environ.get("JEV_OLLAMA_ENDPOINT")
            or self.DEFAULT_ENDPOINT
        )
        self.timeout_sec = timeout_sec

    @property
    def is_cloud(self) -> bool:
        return False

    def forward(
        self,
        model: str,
        messages: List[Dict[str, str]],
        top_logprobs: int = 10,
    ) -> Tuple[Dict[str, float], float]:
        logprobs_dict, latency_ms, _ = self.forward_with_usage(model, messages, top_logprobs=top_logprobs)
        return logprobs_dict, latency_ms

    def forward_with_usage(
        self,
        model: str,
        messages: List[Dict[str, str]],
        target_tokens: Optional[Sequence[str]] = None,
        top_logprobs: int = 10,
    ) -> Tuple[Dict[str, float], float, Optional[UsageDict]]:
        if target_tokens and type(self).forward_constrained is not InferenceBackend.forward_constrained:
            logprobs, latency_ms = self.forward_constrained(
                model, messages, target_tokens, top_logprobs=top_logprobs
            )
            return logprobs, latency_ms, None
        return _post_chat_completion(
            endpoint_url=self.endpoint_url,
            payload=_build_chat_payload(model, messages, top_logprobs),
            headers={"Content-Type": "application/json"},
            timeout_sec=self.timeout_sec,
            connect_error_prefix="Failed to connect to local Ollama",
            http_error_prefix="Ollama backend",
        )


class OpenAIBackend(InferenceBackend):
    """クラウド OpenAI 互換用 Zero-Decode バックエンド (Issue #15)"""

    DEFAULT_BASE_URL = "https://api.openai.com/v1"
    _PROVIDER_ENV_SPECS: Tuple[Tuple[str, str], ...] = (
        ("OPENAI_API_KEY", "https://api.openai.com/v1"),
        ("OPENJEV_API_KEY", "https://api.openai.com/v1"),
        ("CEREBRAS_API_KEY", "https://api.cerebras.ai/v1"),
        ("GROQ_API_KEY", "https://api.groq.com/openai/v1"),
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_sec: float = 30.0,
    ):
        resolved_key = api_key or ""
        inferred_base_url = self.DEFAULT_BASE_URL
        if not resolved_key:
            for env_name, provider_base_url in self._PROVIDER_ENV_SPECS:
                env_val = os.environ.get(env_name)
                if env_val:
                    resolved_key = env_val
                    inferred_base_url = provider_base_url
                    break

        self.api_key = resolved_key
        base = base_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENJEV_BASE_URL") or inferred_base_url
        self.endpoint_url = f"{base.rstrip('/')}/chat/completions"
        self.timeout_sec = timeout_sec

    @property
    def is_cloud(self) -> bool:
        return True

    def forward(
        self,
        model: str,
        messages: List[Dict[str, str]],
        top_logprobs: int = 10,
    ) -> Tuple[Dict[str, float], float]:
        logprobs_dict, latency_ms, _ = self.forward_with_usage(model, messages, top_logprobs=top_logprobs)
        return logprobs_dict, latency_ms

    def forward_with_usage(
        self,
        model: str,
        messages: List[Dict[str, str]],
        target_tokens: Optional[Sequence[str]] = None,
        top_logprobs: int = 10,
    ) -> Tuple[Dict[str, float], float, Optional[UsageDict]]:
        if target_tokens and type(self).forward_constrained is not InferenceBackend.forward_constrained:
            logprobs, latency_ms = self.forward_constrained(
                model, messages, target_tokens, top_logprobs=top_logprobs
            )
            return logprobs, latency_ms, None
        if not self.api_key:
            raise BackendConnectionError(
                "OpenAI API key is missing. Set OPENAI_API_KEY in environment or pass api_key."
            )

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        return _post_chat_completion(
            endpoint_url=self.endpoint_url,
            payload=_build_chat_payload(model, messages, top_logprobs),
            headers=headers,
            timeout_sec=self.timeout_sec,
            connect_error_prefix="Failed to connect to cloud backend",
            http_error_prefix="Cloud backend",
        )


class ZeroDecodeClient:
    """Ollama / OpenAI互換エンドポイントに対して1サイクル推論を実行するファサード (JEV-DD-001 2.3)"""

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        timeout_sec: float = 30.0,
        backend: Optional[InferenceBackend] = None,
    ):
        """
        Args:
            endpoint_url: 互換用エンドポイントURL (None時はデフォルト)
            timeout_sec: HTTPリクエストタイムアウト秒数
            backend: 明示的な推論バックエンド。省略時はOllamaBackend
        """
        if backend is not None:
            self.backend = backend
        else:
            self.backend = OllamaBackend(endpoint_url=endpoint_url, timeout_sec=timeout_sec)
        self.timeout_sec = timeout_sec

    @property
    def is_cloud(self) -> bool:
        """現在のバックエンドがクラウドであるか"""
        return self.backend.is_cloud

    def forward(
        self,
        model: str,
        messages: List[Dict[str, str]],
        top_logprobs: int = 10,
        target_tokens: Optional[Sequence[str]] = None,
    ) -> Tuple[Dict[str, float], float]:
        """1サイクル推論 (Forwardパス) を実行し、Top-Logprobs辞書と所要時間を返却する

        Args:
            target_tokens: 判定対象のトークン群（省略可）。指定された場合は
                ``InferenceBackend.forward_constrained`` を呼ぶ。
        """
        if target_tokens:
            return self.backend.forward_constrained(
                model, messages, target_tokens, top_logprobs=top_logprobs
            )
        return self.backend.forward(model, messages, top_logprobs=top_logprobs)

    def forward_with_usage(
        self,
        model: str,
        messages: List[Dict[str, str]],
        top_logprobs: int = 10,
        target_tokens: Optional[Sequence[str]] = None,
    ) -> Tuple[Dict[str, float], float, Optional[UsageDict]]:
        """usage 情報付きで 1 サイクル推論を実行する（Issue #70）。"""
        return self.backend.forward_with_usage(
            model,
            messages,
            target_tokens=target_tokens,
            top_logprobs=top_logprobs,
        )

