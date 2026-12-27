"""JEV REST API Jev互換バッチ評価ルーターモジュール (v1 / 互換エイリアス)

TypeSafe Jev / OpenJev 風の 1リクエスト複数質問バッチ評価 API を提供します (Issue #14)。
完全互換ではなく、パス・Score の段数と値・confidence の定義などは上流と異なります。
"""

import ipaddress
import json
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends

from jev import JudgePipeline
from jev.dto import (
    EvaluateRequestDTO,
    EvaluateResponseDTO,
    _empty_usage,
)
from jev.exceptions import JevError
from jev.server.api.v1.judge import get_pipeline
from jev.server.config import settings
from jev.zero_decode import OpenAIBackend, UsageDict, ZeroDecodeClient, is_cloud_model_name, merge_usage

router = APIRouter(tags=["JEV Batch Evaluation"])

_BLOCKED_HOSTNAMES = frozenset({"localhost", "metadata", "metadata.google.internal"})


def _validate_custom_base_url(base_url: str) -> None:
    """リクエスト指定の base_url に対する SSRF 保護検証を行う (Issue #90)。

    注意: ホスト名指定時の DNS リバインディングを完全に防ぐ場合は
    JEV_ALLOWED_BASE_URL_HOSTS で許可ホストを明示指定するか、
    JEV_ALLOW_CUSTOM_BASE_URL=false で無効化すること。
    """
    if not settings.allow_custom_base_url:
        raise JevError("Custom base_url is disabled by server policy", status_code=400)

    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise JevError("Invalid base_url: only http/https URLs with a valid host are allowed", status_code=400)

    hostname = parsed.hostname.lower().rstrip(".")
    netloc_host = f"{hostname}:{parsed.port}" if parsed.port is not None else hostname

    if settings.allowed_base_url_hosts:
        allowed = {h.lower().rstrip(".") for h in settings.allowed_base_url_hosts}
        if hostname not in allowed and netloc_host not in allowed:
            raise JevError(f"Custom base_url host '{hostname}' is not in the allowed host list", status_code=400)
        return

    if hostname in _BLOCKED_HOSTNAMES:
        raise JevError(f"Custom base_url host '{hostname}' is blocked for security reasons", status_code=400)

    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        return

    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        raise JevError(f"Custom base_url IP '{hostname}' is blocked for security reasons", status_code=400)


def _format_state(state: Any) -> str:
    """state を文字列表現へ正規化する"""
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, indent=2)


def _resolve_client(request: EvaluateRequestDTO) -> ZeroDecodeClient | None:
    """リクエスト情報から明示的なクラウドクライアントが必要かを判定・構築する (Issue #15)"""
    # api_key または base_url が明示指定されたか、モデル名がクラウド API の識別名らしい場合
    # (Ollama の name:tag 形式はクラウドとみなさない)
    if request.base_url:
        _validate_custom_base_url(request.base_url)
    if request.api_key or request.base_url or is_cloud_model_name(request.model):
        backend = OpenAIBackend(api_key=request.api_key, base_url=request.base_url)
        return ZeroDecodeClient(backend=backend)
    return None


@router.post(
    "/api/v1/evaluate",
    response_model=EvaluateResponseDTO,
    summary="Jev互換バッチ評価 (v1正規ルート)",
    description="stateと複数のtyped questionsを受け取り、各判定結果を一括返却します。",
)
def evaluate_batch(
    request: EvaluateRequestDTO,
    pipeline: JudgePipeline = Depends(get_pipeline),
) -> EvaluateResponseDTO:
    """単一のstateに対して複数の質問（choice, score, noul, multilabel）を順次評価します。"""
    t_start = time.perf_counter()
    state_str = _format_state(request.state)
    target_model = request.model or pipeline.default_model

    # クラウドクライアントの動的解決 (Issue #15)
    custom_client = _resolve_client(request)
    is_cloud = custom_client.is_cloud if custom_client is not None else pipeline.client.is_cloud

    # バッチ全体の事前検証と単一 VRAM ロックで質問間の割り込みを防ぐ (Issue #88)
    pipeline.vram_manager.validate_payload_limits(state_str, bypass=is_cloud)

    answers: Dict[str, Any] = {}
    usages: List[Optional[UsageDict]] = []

    with pipeline.hold_vram(bypass=is_cloud):
        for q_name, q in request.questions.items():
            answer, usage = pipeline.task_registry.execute_batch_question(
                q, state_str, request, pipeline, target_model, custom_client
            )
            answers[q_name] = answer
            usages.append(usage)

    total_latency_ms = (time.perf_counter() - t_start) * 1000.0

    return EvaluateResponseDTO(
        model=target_model,
        answers=answers,
        usage=merge_usage(usages) or _empty_usage(),
        meta={
            "mode": "zero_decode",
            "latency_ms": round(total_latency_ms, 2),
            "total_questions": len(request.questions),
        },
    )
