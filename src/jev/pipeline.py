"""JEV (Judge & Evaluation via Vectorized-logits) パイプライン統合モジュール

詳細設計書 (JEV-DD-001) 第4章の処理シーケンスに基づく。
5大機能ブロック（Task Interface, VRAM Manager, Prompt Builder, Zero-Decode Client, Result Mapper）を
統合したエンドツーエンドの判定エンジンファサード。
"""

from contextlib import contextmanager
from contextvars import ContextVar
import logging
import sys
import time
from typing import Any, Iterator, List, Optional, Tuple, Union

from jev.dto import JudgeRequestDTO, JudgeResponseDTO
from jev.exceptions import (
    BackendConnectionError,
    PayloadTooLargeError,
    QueueTimeoutError,
)
from jev.prompt_templates import PromptTemplate, scoped_default_prompt_template
from jev.task_registry import TaskRegistry, default_task_registry
from jev.vram_manager import VRAMManager, default_vram_manager
from jev.zero_decode import ZeroDecodeClient

# 同一コンテキスト内で既にロック保持中の VRAMManager インスタンスID群（バッチ評価時の二重ロック防止）
_held_vram_managers: ContextVar[Tuple[int, ...]] = ContextVar("_held_vram_managers", default=())

logger = logging.getLogger("jev.pipeline")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


class JudgePipeline:
    """JEV 推論判定パイプライン公開クラス (JEV-DD-001 第4章)"""

    DEFAULT_PRIMARY_MODEL = "qwen3:8b"
    DEFAULT_LIGHTWEIGHT_MODEL = "phi4-mini:latest"

    def __init__(
        self,
        default_model: str = DEFAULT_PRIMARY_MODEL,
        lightweight_model: str = DEFAULT_LIGHTWEIGHT_MODEL,
        client: Optional[ZeroDecodeClient] = None,
        vram_manager: Optional[VRAMManager] = None,
        task_registry: Optional[TaskRegistry] = None,
        default_prompt_template: Optional[Union[str, PromptTemplate]] = None,
    ):
        """
        Args:
            default_model: 本番主軸モデル (Tier 1 Primary: qwen3:8b)
            lightweight_model: 本番軽量モデル (Tier 2 Lightweight: phi4-mini:latest)
            client: Zero-Decode クライアント (省略時はデフォルト)
            vram_manager: VRAMリソースマネージャー (省略時はシングルトン)
            task_registry: タスク種別レジストリ (省略時はデフォルトレジストリ)
            default_prompt_template: 既定のプロンプトテンプレート名または PromptTemplate (省略時は 'ja')
        """
        self.default_model = default_model
        self.lightweight_model = lightweight_model
        self.client = client or ZeroDecodeClient()
        self.vram_manager = vram_manager or default_vram_manager
        self.task_registry = task_registry if task_registry is not None else default_task_registry
        self.default_prompt_template = default_prompt_template

    @contextmanager
    def hold_vram(self, bypass: bool = False) -> Iterator[None]:
        """複数質問バッチ処理の全体を通じて単一の VRAM ロックを保持する (Issue #88)。

        内側の judge() 呼び出しは同一コンテキスト内で既にロックを保持していれば再入せずそのまま実行する。
        """
        vm_id = id(self.vram_manager)
        held = _held_vram_managers.get()
        if bypass or vm_id in held:
            yield
            return
        with self.vram_manager.acquire(bypass=False):
            token = _held_vram_managers.set((*held, vm_id))
            try:
                yield
            finally:
                _held_vram_managers.reset(token)

    def judge(
        self,
        request: JudgeRequestDTO,
        client: Optional[ZeroDecodeClient] = None,
    ) -> JudgeResponseDTO:
        """型安全な JudgeRequestDTO を受け取り判定を実行する (メインエントリーポイント)

        Args:
            request: 判定リクエストDTO
            client: オプションの推論クライアント (クラウド動的切替等)

        Returns:
            JudgeResponseDTO: 型安全な判定結果DTO
        """
        active_client = client or self.client
        model_name = request.model or self.default_model

        # クラウド推論かどうかは、実際に使うバックエンドで決める (Issue #15, #20)。
        # モデル名からは推測しない（ローカルの gpt-oss:20b 等で VRAM 保護が外れるため）。
        is_cloud = active_client.is_cloud

        # 1. コンテキスト長リミッター契約の事前検証 (クラウド時はバイパス)
        self.vram_manager.validate_payload_limits(request.context_text, bypass=is_cloud)

        t_start = time.perf_counter()

        # 2. VRAM Manager による直列実行ロック (クラウド時またはバッチ外枠で保持済みならバイパス)
        already_held = id(self.vram_manager) in _held_vram_managers.get()
        fallback_template = self.default_prompt_template if request.prompt_template is None else None
        try:
            with (
                self.vram_manager.acquire(bypass=is_cloud or already_held),
                scoped_default_prompt_template(fallback_template),
            ):
                return self.task_registry.execute(request, model_name, t_start, active_client)

        except (PayloadTooLargeError, QueueTimeoutError, BackendConnectionError):
            raise
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            logger.exception("Pipeline execution failed: %s", e)
            return JudgeResponseDTO(
                task_type=request.task_type,
                status="ERROR",
                verdict=None,
                latency_ms=round(elapsed_ms, 2),
                error_message=str(e),
            )

    # ==========================================
    # ヘルパーショートカットメソッド
    # ==========================================

    def _build_request(self, **kwargs: Any) -> JudgeRequestDTO:
        """パイプライン自身の task_registry コンテキストで JudgeRequestDTO を構築・検証する"""
        if self.task_registry is default_task_registry:
            return JudgeRequestDTO(**kwargs)
        return JudgeRequestDTO.model_validate(kwargs, context={"task_registry": self.task_registry})

    def judge_noul(
        self,
        context_text: str,
        rule_definition: str = "",
        model: Optional[str] = None,
        client: Optional[ZeroDecodeClient] = None,
        prompt_template: Optional[str] = None,
    ) -> JudgeResponseDTO:
        """Noul (真偽判定) のショートカットメソッド"""
        req = self._build_request(
            task_type="noul",
            context_text=context_text,
            rule_definition=rule_definition,
            model=model,
            prompt_template=prompt_template,
        )
        return self.judge(req, client=client)

    def judge_choice(
        self,
        context_text: str,
        labels: List[str],
        rule_definition: str = "",
        swap_verify: bool = False,
        model: Optional[str] = None,
        client: Optional[ZeroDecodeClient] = None,
        prompt_template: Optional[str] = None,
        choice_symbols: Optional[List[str]] = None,
    ) -> JudgeResponseDTO:
        """Choice (単一選択) のショートカットメソッド"""
        req = self._build_request(
            task_type="choice",
            context_text=context_text,
            labels=labels,
            rule_definition=rule_definition,
            swap_verify=swap_verify,
            model=model,
            prompt_template=prompt_template,
            choice_symbols=choice_symbols,
        )
        return self.judge(req, client=client)

    def judge_score(
        self,
        context_text: str,
        rule_definition: str = "",
        temperature: float = 1.0,
        model: Optional[str] = None,
        client: Optional[ZeroDecodeClient] = None,
        score_levels: int = 5,
        prompt_template: Optional[str] = None,
    ) -> JudgeResponseDTO:
        """Score (段階評価) のショートカットメソッド（score_levels: 段数 2〜9、既定 5）"""
        req = self._build_request(
            task_type="score",
            context_text=context_text,
            rule_definition=rule_definition,
            temperature=temperature,
            model=model,
            score_levels=score_levels,
            prompt_template=prompt_template,
        )
        return self.judge(req, client=client)

    def judge_multilabel(
        self,
        context_text: str,
        labels: List[str],
        rule_definition: str = "",
        model: Optional[str] = None,
        client: Optional[ZeroDecodeClient] = None,
        threshold: float = 0.5,
        offset: float = 0.0,
        prompt_template: Optional[str] = None,
    ) -> JudgeResponseDTO:
        """Multi-Label (複数選択) のショートカットメソッド（threshold: 採用閾値、offset: Logit差分オフセット）"""
        req = self._build_request(
            task_type="multilabel",
            context_text=context_text,
            labels=labels,
            rule_definition=rule_definition,
            model=model,
            threshold=threshold,
            offset=offset,
            prompt_template=prompt_template,
        )
        return self.judge(req, client=client)

