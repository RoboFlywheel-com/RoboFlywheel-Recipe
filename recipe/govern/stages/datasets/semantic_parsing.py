# ruff: noqa: E501
"""OpenAI-compatible LeRobot dataset semantic parsing."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import statistics
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from numbers import Real
from pathlib import Path
from typing import Any, Protocol, cast
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from recipe.common.core import ConfigurationError, DataInvariantError, DatasetManifest, DatasetTask
from recipe.common.core.operator import OperatorProperties
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import Stage, StageRole
from recipe.common.storage import ArtifactRef, StorageNotFoundError
from recipe.govern.stages.lerobot_format import LeRobotV21Format

from ._common import format_for_manifest

_LOGGER = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "请依据用户提供的 Parquet 样本、统计信息和视频上下文输出语义 JSON。"
    "列号只能来自 Parquet schema，切片为左闭右开；不要把 info.json 的字段索引当作列号。"
    "一维数组只用一个切片，例如 shape=[7] 的完整末端位姿使用 col_arr_idx=[0,7]。"
    "只输出符合用户模板的 JSON，不要补充说明。"
)
DEFAULT_USER_PROMPT_TEMPLATE = '''已知lerobot的info.json如下:
"""
${dataset.meta}
"""

parquet文件的第一行如下
"""
${dataset.sample}
"""

"""
${dataset.stat}
"""

各个视频key，以及对应帧截图如下：
"""
${dataset.video_keys}
${sys.imageList}
"""

额外信息为:
"""
${dataset.extra}
"""

请依据上述信息，将parquet数据文件元信息提取。
用json输出，格式如下：

{"ee_pose": [{
      "side": left or right, // 单臂未有其他注明信息则默认为right
      "rotation_type":  string,  // axis_angle（轴角）、euler（欧拉角）、quaternion（四元数）或 rotation_6d
      "rotation_order": string, // 如 xyz、zyx、xyzw、wxyz
      "rotation_confidence": string, // 旋转分量识别置信程度，high、medium、low
      "action": [{"pair_id": str | null, "data": [{"col_idx": int, "col_name": str, "shape": [n, m], "col_arr_idx": [[n0, n1], [m0, m1]]}, ...]},  // action数据块。当字段为array时，col_idx记录该字段对应parquet列的index，arr_idx记录该列数组index范围。可能array的shape为多维数组，此时col_arr_idx为多维数组index slice（左闭右开），默认取到的是连续常规数据块。注意，记录末端位姿时，请按空间坐标-&gt;转角的顺序，尽量连续地组织数据块置于同一个data对应的list下，不允许末端位姿的多个组成部分分散在不同的data list。
//  对位的action和observation数据块的pair_id相同，pair_id全局唯一；通常可以通过列名，列的数组结构相似性以及col_arr_idx相似性等线索来找到可对位的数据块；有时名为action和obeservation.state的两列有相同的col_arr_idx配置，也是对位的；若无对位，pair_id为null。
                  {"pair_id": str | null, "data": [{"col_idx": int, "col_name": str, "shape": [1], "col_arr_idx": 0}, ...]},  // 当字段为数值(float、double、int等)时，shape为[1], col_arr_idx为0
       ...],
      "observation": [{"pair_id": str | null, "data": [{"col_idx": int, "col_name": str, "col_arr_idx":  [n, m]}, ...]},  // observation数据块。同上
                       {"pair_id": str | null, "data": [{"col_idx": int, "col_name": str, "col_arr_idx": 0}]}, ...] //同上
    }, {...}],  // 单/双侧末端位姿
 "gripper": [{...}, {...}],  // 单/双侧夹爪，按夹爪 开闭-&gt;位置 顺序组织，最有可能表示夹爪开闭的放在起始
 "hands": [{...}, {...}],  // 单/双侧灵巧手
 "arm_joint": [{...}],  // 单/双侧臂关节，position顺序优先于velocity
 "head": {...},  // 头部
 "waist": {...},  // 腰部
 "mobile_base": {...},  // 移动底盘
 "mano": [{...}],  // 人手识别mano，仅用于ego-centric视频，只有observation
 "others": [{...}], // 其他action和observation的key对应信息，可选side为left、right或unknown
 "main_video_view":  [  //主视角视频，主视角一般为鸟瞰或者正面能完整看到整个任务执行过程的视角，顺序表示优先级排序，越靠前优先级越高
  {
      "key_name": string,  //视角的key名称
      "camera_extrinsics": {rotation_type, rotation_order, rotation_confidence, "observation": {"data": [...]}},  //视角相机的外参，包含col_idx、shape、col_arr_idx、col_name
      "camera_intrinsics": {"type": eucm | equidistant | opencv_fisheye | pinhole, ...}, //相机内参，采用EUCM、Equidistant、OpenCV fisheye、Pinhole等格式，如果没有则camera_intrinsics的value为null
      "side": left | right | front | top | back | bottom | top_front | top_left | top_right | unknown,
      "type": image | depth | tactile,  //类型，普通图像、深度图、触觉视频文件
      "distort": fisheye | pinhole | common, //畸变类型，鱼眼、针孔、无畸变
      "undistorted_from": string // 去畸画面源自哪个video key，若有则写，若没有则为null
  }, ...],
 "wrist_video_view": [  //腕部视角视频，如果区分左右腕则需要标注
   {
     "key_name": string,  //同上
     "camera_extrinsics": {rotation_type, rotation_order, rotation_confidence, "observation": {"data": [...]}},  // 同上
      "camera_intrinsics": {"type": eucm | equidistant | opencv_fisheye | pinhole, ...},  //同上
     "side": left | right, // 只有 左腕 or 右腕
      "type": image | depth | tactile,   //同上
      "distort": fisheye | pinhole | common, //同上
      "undistorted_from": string //同上
 }, ...],
"other_video_view": [{...}]  // 其他视角信息，内容同main_video_view中item
}

注意：
1、抽取的信息不是info.json中的信息，而是从parquet文件的元信息中抽取，不要出现任何info.json中的索引号和字段名！！！
2、所有双臂结构，都按照side自左向右组织。
3、只输出json结果，不要有多余的话。'''
_PROMPT_VALUES = (
    "${dataset.meta}",
    "${dataset.sample}",
    "${dataset.stat}",
    "${dataset.video_keys}",
    "${dataset.extra}",
    "${sys.imageList}",
)
_LIST_GROUP_FIELDS = {"ee_pose", "gripper", "hands", "arm_joint", "mano", "others"}
_OBJECT_GROUP_FIELDS = {"head", "waist", "mobile_base"}
_VIDEO_VIEW_FIELDS = {"main_video_view", "wrist_video_view", "other_video_view"}
_ALLOWED_MAPPING_FIELDS = _LIST_GROUP_FIELDS | _OBJECT_GROUP_FIELDS | _VIDEO_VIEW_FIELDS
_VIDEO_ENTRY_FIELDS = {
    "key_name",
    "side",
    "type",
    "distort",
    "camera_extrinsics",
    "camera_intrinsics",
    "undistorted_from",
}
_VIDEO_SIDES = {
    "left",
    "right",
    "front",
    "top",
    "back",
    "bottom",
    "top_front",
    "top_left",
    "top_right",
    "unknown",
}


class LLMClient(Protocol):
    def call(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        temperature: float,
        max_completion_tokens: int,
        enable_thinking: bool,
    ) -> str: ...


ClientFactory = Callable[..., LLMClient]


def _load_api_key(api_key_env: str | None) -> str | None:
    if api_key_env is None:
        return None
    key = os.environ.get(api_key_env, "")
    if not key:
        key_file = os.environ.get(f"{api_key_env}_FILE", "")
        if key_file:
            key = Path(key_file).read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"Ray worker environment must define {api_key_env} or {api_key_env}_FILE")
    if any(not 33 <= ord(char) <= 126 for char in key):
        raise ValueError(f"{api_key_env} must contain a single printable API token")
    return key


def _http_error_summary(error: HTTPError, api_key: str | None) -> str:
    try:
        body = json.loads(error.read(4096))
    except (OSError, UnicodeDecodeError, ValueError):
        body = {}
    if not isinstance(body, dict):
        body = {}
    details = body.get("error")
    if not isinstance(details, dict):
        details = body
    headers = error.headers
    header_request_id = (
        headers.get("X-Request-Id") or headers.get("x-request-id") if headers is not None else None
    )
    values = {
        "code": details.get("code"),
        "request_id": (details.get("request_id") or body.get("request_id") or header_request_id),
        "message": details.get("message"),
    }
    summary = [f"HTTP {error.code}"]
    for name, value in values.items():
        if not isinstance(value, str) or not value:
            continue
        safe = " ".join(value.split())
        if api_key:
            safe = safe.replace(api_key, "[redacted]")
        if "data:" in safe.lower():
            safe = "[redacted]"
        summary.append(f"{name}={safe[:512]}")
    return " ".join(summary)


class LLMPermanentError(RuntimeError):
    """Non-retryable LLM request failure (HTTP 4xx other than 408/429)."""

    def __init__(self, summary: str, *, status_code: int | None = None) -> None:
        super().__init__(summary)
        self.status_code = status_code


class OpenAIChatClient:
    """Small standard-library client for OpenAI-compatible Chat Completions."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key_env: str | None = "OPENAI_API_KEY",
        timeout: float = 600.0,
        max_retries: int = 3,
        _opener: Callable[..., Any] = urlopen,
        _sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = _load_api_key(api_key_env)
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.timeout = timeout
        self.max_retries = max_retries
        self._opener = _opener
        self._sleep = _sleep

    def call(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        temperature: float,
        max_completion_tokens: int,
        enable_thinking: bool,
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_completion_tokens": max_completion_tokens,
                "enable_thinking": enable_thinking,
                "response_format": {"type": "json_object"},
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            self.url,
            data=payload,
            headers=headers,
            method="POST",
        )
        delay = 2.0
        last_error: Exception | None = None
        last_error_summary = ""
        for attempt in range(self.max_retries + 1):
            try:
                with self._opener(request, timeout=self.timeout) as response:
                    status = int(getattr(response, "status", 200))
                    body = json.loads(response.read().decode("utf-8"))
                if status != 200:
                    raise RuntimeError(f"LLM returned HTTP {status}")
                choices = body.get("choices", [])
                content = (
                    choices[0].get("message", {}).get("content")
                    if isinstance(choices, list) and choices
                    else None
                )
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("LLM response choices[0].message.content is empty")
                return content
            except Exception as error:
                last_error_summary = (
                    _http_error_summary(error, self.api_key)
                    if isinstance(error, HTTPError)
                    else str(error)
                )
                if (
                    isinstance(error, HTTPError)
                    and 400 <= error.code < 500
                    and error.code not in (408, 429)
                    and not (
                        error.code == 400
                        and "Model output became abnormal while generating a JSON response"
                        in last_error_summary
                    )
                ):
                    # Client errors (bad request, auth, payload too large, ...)
                    # are deterministic for the same payload; retrying them can
                    # never succeed, so fail fast instead of burning the budget.
                    raise LLMPermanentError(
                        "LLM request failed (non-retryable): " + last_error_summary,
                        status_code=error.code,
                    ) from error
                last_error = error
                if attempt == self.max_retries:
                    break
                _LOGGER.warning(
                    "LLM request attempt=%d/%d failed: %s; retrying in %.1fs",
                    attempt + 1,
                    self.max_retries + 1,
                    last_error_summary,
                    delay,
                )
                self._sleep(delay)
                delay *= 2
        raise RuntimeError(
            f"LLM request failed after {self.max_retries} retries: {last_error_summary}"
        ) from last_error


@dataclass(frozen=True, slots=True)
class _SemanticContext:
    info: dict[str, Any]
    sampled_episode_index: int
    parquet_schema: dict[str, str]
    column_names: tuple[str, ...]
    column_shapes: tuple[tuple[int, ...] | None, ...]
    video_keys: tuple[str, ...]
    sample: dict[str, Any]
    statistics: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class _VideoSample:
    video_key: str
    episode_index: int
    frame_index: int | None
    data_url: str | None


@component(
    name="dataset_semantic_parsing",
    kind=ComponentKind.STAGE,
    inject=("dataset_root_resolver", "dataset_artifact_loader"),
)
class DatasetSemanticParsingStage(Stage[DatasetTask, DatasetTask]):
    """Resolve a dataset semantic mapping from its local schema or an LLM."""

    dataset_plan_parallel_safe = True

    @staticmethod
    def validate_configuration(
        *,
        model: str,
        base_url: str,
        api_key_env: str | None = "OPENAI_API_KEY",
        temperature: float = 0.1,
        max_completion_tokens: int = 8192,
        enable_thinking: bool = False,
        sample_episode_index: int | None = None,
        stats_max_rows: int = 2048,
        timeout: float = 600.0,
        max_retries: int = 3,
        max_validation_attempts: int = 3,
        on_validation_failure: str = "skip",
        is_ego: bool = False,
        system_prompt: str | None = None,
        user_prompt_template: str | None = None,
        extra: str = "",
        dataset_root_resolver: Callable[[str], Path] | None = None,
        dataset_artifact_loader: Callable[[str, str], Path] | None = None,
    ) -> tuple[str, str]:
        _require_non_empty(model, "model")
        _validate_base_url(base_url)
        if api_key_env is not None:
            _require_non_empty(api_key_env, "api_key_env")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0 <= temperature < 2
        ):
            raise ValueError("temperature must be a finite number in [0, 2)")
        _require_positive_integer(max_completion_tokens, "max_completion_tokens")
        if not isinstance(enable_thinking, bool):
            raise TypeError("enable_thinking must be a boolean")
        if sample_episode_index is not None:
            _require_non_negative_integer(sample_episode_index, "sample_episode_index")
        _require_positive_integer(stats_max_rows, "stats_max_rows")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be a positive number")
        _require_non_negative_integer(max_retries, "max_retries")
        _require_positive_integer(max_validation_attempts, "max_validation_attempts")
        if not isinstance(on_validation_failure, str) or on_validation_failure not in {
            "skip",
            "terminate",
        }:
            raise ValueError("on_validation_failure must be 'skip' or 'terminate'")
        if not isinstance(is_ego, bool):
            raise TypeError("is_ego must be a boolean")
        effective_system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        effective_user_prompt = user_prompt_template or DEFAULT_USER_PROMPT_TEMPLATE
        _require_non_empty(effective_system_prompt, "system_prompt")
        _require_non_empty(effective_user_prompt, "user_prompt_template")
        missing_values = [value for value in _PROMPT_VALUES if value not in effective_user_prompt]
        if missing_values:
            raise ValueError(
                "user_prompt_template must contain placeholders: " + ", ".join(missing_values)
            )
        if dataset_root_resolver is not None and not callable(dataset_root_resolver):
            raise TypeError("dataset_root_resolver must be callable or null")
        if dataset_artifact_loader is not None and not callable(dataset_artifact_loader):
            raise TypeError("dataset_artifact_loader must be callable or null")
        if not isinstance(extra, str):
            raise TypeError("extra must be a string")
        return (effective_system_prompt, effective_user_prompt)

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key_env: str | None = "OPENAI_API_KEY",
        temperature: float = 0.1,
        max_completion_tokens: int = 8192,
        enable_thinking: bool = False,
        sample_episode_index: int | None = None,
        stats_max_rows: int = 2048,
        timeout: float = 600.0,
        max_retries: int = 3,
        max_validation_attempts: int = 3,
        on_validation_failure: str = "skip",
        is_ego: bool = False,
        system_prompt: str | None = None,
        user_prompt_template: str | None = None,
        extra: str = "",
        dataset_root_resolver: Callable[[str], Path] | None = None,
        dataset_artifact_loader: Callable[[str, str], Path] | None = None,
        _client_factory: ClientFactory | None = None,
    ) -> None:
        (effective_system_prompt, effective_user_prompt) = (
            DatasetSemanticParsingStage.validate_configuration(
                model=model,
                base_url=base_url,
                api_key_env=api_key_env,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
                enable_thinking=enable_thinking,
                sample_episode_index=sample_episode_index,
                stats_max_rows=stats_max_rows,
                timeout=timeout,
                max_retries=max_retries,
                max_validation_attempts=max_validation_attempts,
                on_validation_failure=on_validation_failure,
                is_ego=is_ego,
                system_prompt=system_prompt,
                user_prompt_template=user_prompt_template,
                extra=extra,
                dataset_root_resolver=dataset_root_resolver,
                dataset_artifact_loader=dataset_artifact_loader,
            )
        )

        super().__init__(name="dataset_semantic_parsing", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(
            deterministic=False,
            idempotent=False,
            has_side_effects=True,
            allows_retry=False,
        )
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.temperature = float(temperature)
        self.max_completion_tokens = max_completion_tokens
        self.enable_thinking = enable_thinking
        self.sample_episode_index = sample_episode_index
        self.stats_max_rows = stats_max_rows
        self.timeout = float(timeout)
        self.max_retries = max_retries
        self.max_validation_attempts = max_validation_attempts
        self.on_validation_failure = on_validation_failure
        self.is_ego = is_ego
        self.system_prompt = effective_system_prompt
        self.user_prompt_template = effective_user_prompt
        self.extra = extra
        self._dataset_root_resolver = dataset_root_resolver
        self._dataset_artifact_loader = dataset_artifact_loader
        self._client_factory = _client_factory
        self._client: LLMClient | None = None
        self._schema_publisher: (
            Callable[[DatasetManifest, Mapping[str, Any]], ArtifactRef] | None
        ) = None
        self._setup_complete = False

    def bind_schema_publisher(
        self, publisher: Callable[[DatasetManifest, Mapping[str, Any]], ArtifactRef]
    ) -> None:
        if not callable(publisher):
            raise TypeError("schema publisher must be callable")
        self._schema_publisher = publisher

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        # Dataset planning publishes on the Driver; Episode workers only need its results.
        state["_schema_publisher"] = None
        return state

    def setup(self) -> None:
        self._setup_complete = True

    def process(self, task: DatasetTask) -> DatasetTask:
        if not self._setup_complete:
            raise RuntimeError("dataset_semantic_parsing setup() must run before processing")
        context: _SemanticContext | None = None
        local_mapping = _load_dataset_schema(
            task,
            is_ego=self.is_ego,
            dataset_root_resolver=self._dataset_root_resolver,
            dataset_artifact_loader=self._dataset_artifact_loader,
        )
        if local_mapping is not None:
            context = _load_semantic_context(
                task,
                sample_episode_index=self.sample_episode_index,
                stats_max_rows=self.stats_max_rows,
                dataset_root_resolver=self._dataset_root_resolver,
                dataset_artifact_loader=self._dataset_artifact_loader,
            )
            try:
                validated_mapping = _attach_column_names(
                    local_mapping,
                    context.column_names,
                    context.column_shapes,
                    context.video_keys,
                )
            except DataInvariantError as error:
                _LOGGER.warning(
                    "dataset_semantic_parsing ignored invalid local schema dataset_id=%s error=%s",
                    task.dataset_id,
                    error,
                )
            else:
                return task.with_operator_result("dataset_semantic_parsing", validated_mapping)
        if self._client is None:
            factory = self._client_factory or OpenAIChatClient
            self._client = factory(
                base_url=self.base_url,
                api_key_env=self.api_key_env,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        if context is None:
            context = _load_semantic_context(
                task,
                sample_episode_index=self.sample_episode_index,
                stats_max_rows=self.stats_max_rows,
                dataset_root_resolver=self._dataset_root_resolver,
                dataset_artifact_loader=self._dataset_artifact_loader,
            )
        video_samples = _sample_video_frames(
            task,
            episode_index=context.sampled_episode_index,
            video_keys=context.video_keys,
            dataset_root_resolver=self._dataset_root_resolver,
            dataset_artifact_loader=self._dataset_artifact_loader,
        )
        user_text = _render_user_prompt(
            self.user_prompt_template, context, video_samples, self.extra
        )
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        user_content.extend(
            {"type": "image_url", "image_url": {"url": sample.data_url}}
            for sample in video_samples
            if sample.data_url is not None
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]
        initial_messages = messages
        mapping: dict[str, Any] | None = None
        last_error: DataInvariantError | None = None
        for attempt in range(1, self.max_validation_attempts + 1):
            response = self._client.call(
                messages,
                model=self.model,
                temperature=self.temperature,
                max_completion_tokens=self.max_completion_tokens,
                enable_thinking=self.enable_thinking,
            )
            try:
                mapping = _attach_column_names(
                    _parse_json_response(response),
                    context.column_names,
                    context.column_shapes,
                    context.video_keys,
                )
            except DataInvariantError as error:
                # The VLM is stochastic and emits different contract violations
                # across identical calls; only validation failures are retried
                # here, while infrastructure errors stay with the client's own
                # retry budget.
                last_error = error
                _LOGGER.warning(
                    "dataset_semantic_parsing response failed validation dataset_id=%s attempt=%d/%d error=%s",
                    task.dataset_id,
                    attempt,
                    self.max_validation_attempts,
                    error,
                )
                messages = [
                    *initial_messages,
                    {"role": "assistant", "content": response},
                    {
                        "role": "user",
                        "content": (
                            f"上一份 JSON 校验失败：{error}。请修正并重新输出完整 JSON。"
                            "每个 shape 必须等于原始 Parquet 列的完整数组形状，"
                            "col_arr_idx 才表示其中的切片；长度大于 1 的一维数组"
                            "必须用 [起点, 终点]，不能用标量索引。"
                            "每个 action 和 observation 项必须显式包含 pair_id；"
                            "无法配对时填 null。"
                        ),
                    },
                ]
                continue
            break
        if mapping is None:
            assert last_error is not None
            if self.on_validation_failure == "terminate":
                raise last_error
            _LOGGER.error(
                "dataset_semantic_parsing skipped dataset_id=%s after %d validation attempts: %s",
                task.dataset_id,
                self.max_validation_attempts,
                last_error,
            )
            return task.with_operator_result(
                "dataset_semantic_parsing_status",
                {
                    "success": False,
                    "source": "llm",
                    "attempts": self.max_validation_attempts,
                    "error_type": type(last_error).__name__,
                    "error": str(last_error),
                },
            )
        result = task.with_operator_result("dataset_semantic_parsing", mapping)
        if self._schema_publisher is not None:
            ref = self._schema_publisher(task.manifest, mapping)
            result = result.with_operator_result("dataset_semantic_schema", ref.to_dict())
        return result


def _load_dataset_schema(
    task: DatasetTask,
    *,
    is_ego: bool,
    dataset_root_resolver: Callable[[str], Path] | None = None,
    dataset_artifact_loader: Callable[[str, str], Path] | None = None,
) -> dict[str, Any] | None:
    dataset_format = format_for_manifest(
        task.manifest,
        dataset_root_resolver=dataset_root_resolver,
    )
    path = dataset_format.root / LeRobotV21Format.SCHEMA_PATH
    if dataset_artifact_loader is not None:
        try:
            path = dataset_artifact_loader(
                task.manifest.dataset_uri,
                LeRobotV21Format.SCHEMA_PATH.as_posix(),
            )
        except StorageNotFoundError:
            return None
    elif not path.is_file():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        _LOGGER.warning(
            "dataset_semantic_parsing ignored unreadable local schema dataset_id=%s error=%s",
            task.dataset_id,
            error,
        )
        return None
    if not isinstance(document, dict):
        _LOGGER.warning(
            "dataset_semantic_parsing ignored non-object local schema dataset_id=%s",
            task.dataset_id,
        )
        return None
    # Source schemas may use [] for absent object groups; model validation stays strict.
    for field in _OBJECT_GROUP_FIELDS:
        if document.get(field) == []:
            document[field] = {}
    mano = document.get("mano")
    if is_ego and isinstance(mano, list):
        for group in mano:
            if isinstance(group, dict) and group.get("action") == []:
                del group["action"]
    return cast(dict[str, Any], document)


def _load_semantic_context(
    task: DatasetTask,
    *,
    sample_episode_index: int | None,
    stats_max_rows: int,
    dataset_root_resolver: Callable[[str], Path] | None = None,
    dataset_artifact_loader: Callable[[str, str], Path] | None = None,
) -> _SemanticContext:
    dataset_format = format_for_manifest(
        task.manifest,
        dataset_root_resolver=dataset_root_resolver,
    )
    info_document = dataset_format.load_info_document()
    info = dataset_format.load_info()
    sampled_ref = None
    sampled_path = None
    for ref in dataset_format.iter_episode_refs(keep_first_duplicate=True, allow_index_gaps=True):
        if sample_episode_index is not None and ref.source_ref.source_order != sample_episode_index:
            continue
        path = dataset_format.episode_data_path(ref.source_ref.source_order, info=info)
        if dataset_artifact_loader is not None:
            try:
                path = dataset_artifact_loader(
                    task.manifest.dataset_uri,
                    path.relative_to(dataset_format.root).as_posix(),
                )
            except StorageNotFoundError:
                continue
        if path.is_file():
            sampled_ref = ref
            sampled_path = path
            break
    if sampled_ref is None:
        suffix = (
            "" if sample_episode_index is None else f" for episode_index={sample_episode_index}"
        )
        raise DataInvariantError(
            f"dataset semantic parsing found no readable episode Parquet{suffix}"
        )
    assert sampled_path is not None
    path = sampled_path
    try:
        parquet = import_module("pyarrow.parquet")
    except ModuleNotFoundError as error:  # pragma: no cover - optional dependency boundary
        raise ConfigurationError("dataset_semantic_parsing requires the 'lerobot' extra") from error
    try:
        parquet_file = parquet.ParquetFile(path)
        schema = parquet_file.schema_arrow
        batch = next(parquet_file.iter_batches(batch_size=stats_max_rows), None)
    except Exception as error:
        raise DataInvariantError(f"failed to sample episode Parquet: {path}") from error
    if batch is None or batch.num_rows < 1:
        raise DataInvariantError(f"sampled episode Parquet is empty: {path}")

    column_names = tuple(field.name for field in schema)
    values_by_column = batch.to_pydict()
    sample_columns = [
        {
            "col_idx": index,
            "col_name": name,
            "dtype": str(schema.field(name).type),
            "value": values_by_column[name][0],
        }
        for index, name in enumerate(column_names)
    ]
    column_shapes = tuple(
        _infer_column_shape(values_by_column[name], schema.field(name).type)
        for name in column_names
    )
    statistics_records = [
        record
        for index, name in enumerate(column_names)
        if (
            record := _array_statistics(
                index,
                name,
                str(schema.field(name).type),
                values_by_column[name],
                column_shapes[index],
            )
        )
        is not None
    ]
    video_keys = tuple(
        name
        for name, feature in info.features.items()
        if isinstance(feature, dict) and feature.get("dtype") == "video"
    )
    episode_index = sampled_ref.source_ref.source_order
    return _SemanticContext(
        info={
            key: info_document[key]
            for key in (
                "codebase_version",
                "robot_type",
                "total_episodes",
                "total_frames",
                "total_tasks",
                "total_videos",
                "total_chunks",
                "chunks_size",
                "fps",
                "splits",
                "data_path",
                "video_path",
                "features",
            )
            if key in info_document
        },
        sampled_episode_index=episode_index,
        parquet_schema={field.name: str(field.type) for field in schema},
        column_names=column_names,
        column_shapes=column_shapes,
        video_keys=video_keys,
        sample={"episode_index": episode_index, "columns": sample_columns},
        statistics=statistics_records,
    )


def _sample_video_frames(
    task: DatasetTask,
    *,
    episode_index: int,
    video_keys: tuple[str, ...],
    dataset_root_resolver: Callable[[str], Path] | None = None,
    dataset_artifact_loader: Callable[[str, str], Path] | None = None,
) -> tuple[_VideoSample, ...]:
    dataset_format = format_for_manifest(
        task.manifest,
        dataset_root_resolver=dataset_root_resolver,
    )
    info = dataset_format.load_info()
    if info.video_path is None or not video_keys:
        return tuple(_VideoSample(key, episode_index, None, None) for key in video_keys)
    video_paths: list[Path | None] = [
        dataset_format.episode_video_path(key, episode_index, info=info) for key in video_keys
    ]
    if dataset_artifact_loader is not None:
        for index, path in enumerate(video_paths):
            assert path is not None
            try:
                video_paths[index] = dataset_artifact_loader(
                    task.manifest.dataset_uri,
                    path.relative_to(dataset_format.root).as_posix(),
                )
            except StorageNotFoundError:
                video_paths[index] = None
    if not any(path is not None and path.is_file() for path in video_paths):
        return tuple(_VideoSample(key, episode_index, None, None) for key in video_keys)
    try:
        cv2 = import_module("cv2")
    except ModuleNotFoundError as error:  # pragma: no cover - optional dependency boundary
        raise ConfigurationError(
            "dataset_semantic_parsing video context requires the 'lerobot' extra"
        ) from error

    samples: list[_VideoSample] = []
    for video_key, path in zip(video_keys, video_paths, strict=True):
        if path is None or not path.is_file():
            samples.append(_VideoSample(video_key, episode_index, None, None))
            continue
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                samples.append(_VideoSample(video_key, episode_index, None, None))
                continue
            total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
            frame_index = total_frames // 2
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if not success:
                samples.append(_VideoSample(video_key, episode_index, None, None))
                continue
            encoded, buffer = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            if not encoded:
                samples.append(_VideoSample(video_key, episode_index, None, None))
                continue
            data = base64.b64encode(buffer.tobytes()).decode("ascii")
            samples.append(
                _VideoSample(
                    video_key=video_key,
                    episode_index=episode_index,
                    frame_index=frame_index,
                    data_url=f"data:image/jpeg;base64,{data}",
                )
            )
        finally:
            capture.release()
    return tuple(samples)


def _array_statistics(
    col_idx: int,
    col_name: str,
    dtype: str,
    values: list[Any],
    shape: tuple[int, ...] | None,
) -> dict[str, Any] | None:
    rows = [value for value in values if value is not None]
    if not rows or shape is None or not all(isinstance(row, (list, tuple)) for row in rows):
        return None
    numeric_rows: list[list[float]] = []
    for row in rows:
        flattened = list(_flatten_values(row))
        if any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            for value in flattened
        ):
            return None
        numeric_rows.append([float(value) for value in flattened])
    if not numeric_rows or not numeric_rows[0]:
        return None
    width = len(numeric_rows[0])
    dimensions = [
        {"index": index, **_numeric_summary([row[index] for row in numeric_rows])}
        for index in range(width)
    ]
    norms = [math.sqrt(sum(value * value for value in row)) for row in numeric_rows]
    return {
        "col_idx": col_idx,
        "col_name": col_name,
        "dtype": dtype,
        "shape": list(shape),
        "array_length": width,
        "rows_used": len(numeric_rows),
        "dimensions": dimensions,
        "l2_norm": _numeric_summary(norms),
    }


def _flatten_values(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple)):
        return [item for child in value for item in _flatten_values(child)]
    return [value]


def _infer_column_shape(values: list[Any], arrow_type: Any) -> tuple[int, ...] | None:
    shapes = {_infer_rectangular_shape(value) for value in values if value is not None}
    if not shapes:
        return (1,) if import_module("pyarrow.types").is_primitive(arrow_type) else None
    if None in shapes:
        return None
    if len(shapes) != 1:
        raise DataInvariantError("sampled Parquet column has inconsistent row shapes")
    return next(iter(shapes))


def _infer_rectangular_shape(value: Any, *, nested: bool = False) -> tuple[int, ...] | None:
    if not isinstance(value, (list, tuple)):
        return () if nested else (1,)
    child_shapes = {_infer_rectangular_shape(item, nested=True) for item in value}
    if not child_shapes:
        return (0,)
    if None in child_shapes or len(child_shapes) != 1:
        return None
    child_shape = next(iter(child_shapes))
    return (len(value), *cast(tuple[int, ...], child_shape))


def _numeric_summary(values: list[float]) -> dict[str, float]:
    return {
        "min": _round(min(values)),
        "max": _round(max(values)),
        "mean": _round(statistics.fmean(values)),
        "std": _round(statistics.pstdev(values)),
    }


def _round(value: float) -> float:
    return round(value, 6)


def _render_user_prompt(
    template: str,
    context: _SemanticContext,
    video_samples: tuple[_VideoSample, ...],
    extra: str,
) -> str:
    video_text = (
        "无视频"
        if not video_samples
        else "\n".join(
            f"{sample.video_key}: "
            + (
                f"episode={sample.episode_index}, frame_index={sample.frame_index}"
                if sample.data_url is not None
                else "无截图"
            )
            for sample in video_samples
        )
    )
    values = {
        "${dataset.meta}": context.info,
        "${dataset.sample}": context.sample,
        "${dataset.stat}": context.statistics,
        "${dataset.video_keys}": video_text,
        "${dataset.extra}": extra,
    }
    rendered = template
    for placeholder, value in values.items():
        rendered = rendered.replace(
            placeholder,
            value
            if isinstance(value, str)
            else json.dumps(value, ensure_ascii=False, indent=2, default=str),
        )
    return rendered.replace("${sys.imageList}", "")


def _parse_json_response(value: str) -> dict[str, Any]:
    stripped = value.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1])
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as error:
        raise DataInvariantError("LLM semantic response is not valid JSON") from error
    if not isinstance(parsed, dict):
        raise DataInvariantError("LLM semantic response must be a JSON object")
    return cast(dict[str, Any], parsed)


def _attach_column_names(
    mapping: dict[str, Any],
    columns: tuple[str, ...],
    column_shapes: tuple[tuple[int, ...] | None, ...],
    video_keys: tuple[str, ...],
) -> dict[str, Any]:
    if mapping.keys() != _ALLOWED_MAPPING_FIELDS:
        raise DataInvariantError(
            "LLM semantic response must contain exactly the required top-level fields"
        )
    for key in _LIST_GROUP_FIELDS:
        value = mapping[key]
        if key in _LIST_GROUP_FIELDS:
            if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
                raise DataInvariantError(f"LLM semantic field {key!r} must be a list of objects")
            groups = value
        for group in groups:
            if key == "ee_pose" and len(groups) == 1:
                group.setdefault("side", "right")
            _validate_group(group, key, columns, column_shapes)
        if {group.get("side") for group in groups} >= {"left", "right"}:
            groups.sort(key=lambda group: {"left": 0, "right": 1}.get(group.get("side"), 2))
    for key in _OBJECT_GROUP_FIELDS:
        value = mapping[key]
        if value is None:
            value = mapping[key] = {}
        if not isinstance(value, dict):
            raise DataInvariantError(f"LLM semantic field {key!r} must be an object")
        _validate_group(value, key, columns, column_shapes)
    _validate_pair_ids(mapping)
    _validate_video_views(mapping, video_keys, columns, column_shapes)
    return mapping


def _validate_group(
    group: dict[str, Any],
    group_name: str,
    columns: tuple[str, ...],
    column_shapes: tuple[tuple[int, ...] | None, ...],
) -> None:
    if group_name == "ee_pose":
        _validate_ee_pose(group)
    elif "side" in group:
        allowed_sides = (
            ("left", "right", "unknown") if group_name == "others" else ("left", "right")
        )
        if group["side"] not in allowed_sides:
            raise DataInvariantError(f"LLM semantic {group_name} side is invalid")
    for field_name in ("action", "observation"):
        if group_name == "mano" and field_name == "action" and field_name in group:
            raise DataInvariantError("LLM semantic mano entries may contain observation only")
        entries = group.get(field_name, [])
        if not isinstance(entries, list):
            raise DataInvariantError(f"LLM semantic field {field_name!r} must be a list")
        for pair in entries:
            if not isinstance(pair, dict):
                raise DataInvariantError("LLM semantic pair group must be an object")
            if "pair_id" not in pair:
                raise DataInvariantError("LLM semantic pair_id is required")
            pair_id = pair.get("pair_id")
            if pair_id is not None and (not isinstance(pair_id, str) or not pair_id):
                raise DataInvariantError("LLM semantic pair_id must be a non-empty string")
            data = pair.get("data")
            if not isinstance(data, list):
                raise DataInvariantError("LLM semantic pair data must be a list")
            for entry in data:
                _validate_column_entry(entry, field_name, columns, column_shapes)


def _validate_ee_pose(group: dict[str, Any]) -> None:
    for field_name, allowed in {
        "side": {"left", "right"},
        "rotation_type": {"axis_angle", "euler", "quaternion", "rotation_6d"},
        "rotation_confidence": {"high", "medium", "low"},
    }.items():
        value = group.get(field_name)
        if not isinstance(value, str) or value not in allowed:
            raise DataInvariantError(f"LLM semantic ee_pose {field_name!r} is invalid")
    order = group.get("rotation_order")
    allowed_orders = {
        "quaternion": {"xyzw", "wxyz"},
        "euler": {"xyz", "xzy", "yxz", "yzx", "zxy", "zyx"},
        "axis_angle": {"xyz"},
    }
    rotation_type = group["rotation_type"]
    if (
        not isinstance(order, str)
        or not order.strip()
        or (rotation_type in allowed_orders and order not in allowed_orders[rotation_type])
    ):
        raise DataInvariantError("LLM semantic ee_pose 'rotation_order' is invalid")


def _validate_column_entry(
    entry: Any,
    field_name: str,
    columns: tuple[str, ...],
    column_shapes: tuple[tuple[int, ...] | None, ...],
) -> None:
    if not isinstance(entry, dict):
        raise DataInvariantError("LLM semantic column entry must be an object")
    index = entry.get("col_idx")
    col_name = entry.get("col_name")
    if isinstance(col_name, str) and col_name in columns:
        index = columns.index(col_name)
        entry["col_idx"] = index
    elif not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(columns):
        raise DataInvariantError(f"LLM semantic col_idx is outside sampled schema: {index!r}")
    shape = column_shapes[index]
    if shape is None:
        raise DataInvariantError("LLM semantic column shape cannot be inferred from sampled rows")
    if len(shape) == 1:
        arr_index = entry.get("col_arr_idx")
        if (
            shape != (1,)
            and isinstance(arr_index, int)
            and not isinstance(arr_index, bool)
            and 0 <= arr_index < shape[0]
        ):
            entry["col_arr_idx"] = [arr_index, arr_index + 1]
        # Adjacent slices of one 1-D field describe the same contiguous range.
        arr_index = entry.get("col_arr_idx")
        if (
            isinstance(arr_index, list)
            and bool(arr_index)
            and all(
                isinstance(axis, list)
                and len(axis) == 2
                and all(isinstance(value, int) and not isinstance(value, bool) for value in axis)
                for axis in arr_index
            )
            and all(
                left[1] == right[0] for left, right in zip(arr_index, arr_index[1:], strict=False)
            )
        ):
            entry["col_arr_idx"] = [arr_index[0][0], arr_index[-1][1]]
    supplied_shape = entry.get("shape")
    if field_name == "action" and "shape" not in entry:
        raise DataInvariantError("LLM semantic action entries must provide shape")
    if field_name == "observation" and "shape" not in entry:
        entry["shape"] = list(shape)
    elif (
        not isinstance(supplied_shape, list)
        or not _is_shape(supplied_shape)
        or tuple(supplied_shape) != shape
    ):
        if (
            isinstance(supplied_shape, list)
            and _is_shape(supplied_shape)
            and _matches_slice_lengths(supplied_shape, entry.get("col_arr_idx"), shape)
        ):
            # VLMs systematically fill shape with the slice length while
            # col_arr_idx already uses full-column coordinates; downstream
            # consumers expand entries row-major against the full sampled
            # column shape, so normalize this specific misreading.
            entry["shape"] = list(shape)
        else:
            raise DataInvariantError(
                "LLM semantic shape does not match sampled column shape: "
                f"column={columns[index]!r} col_idx={index} "
                f"supplied={supplied_shape!r} expected={list(shape)!r}"
            )
    try:
        _validate_array_range(entry.get("col_arr_idx"), shape)
    except DataInvariantError as error:
        raise DataInvariantError(
            f"column={columns[index]!r} col_idx={index} expected_shape={list(shape)!r}: {error}"
        ) from error
    entry["col_name"] = columns[index]


def _matches_slice_lengths(
    supplied: list[Any],
    index: Any,
    shape: tuple[int, ...],
) -> bool:
    """Whether supplied dims equal the per-axis col_arr_idx slice lengths in full-column coordinates."""
    if len(supplied) != len(shape):
        return False
    axes: list[Any]
    if len(shape) == 1:
        if isinstance(index, int) and not isinstance(index, bool):
            return False
        axes = [index]
    else:
        if not isinstance(index, list) or len(index) != len(shape):
            return False
        axes = list(index)
    for axis_index, dim, size in zip(axes, supplied, shape, strict=True):
        if (
            not isinstance(axis_index, list)
            or len(axis_index) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in axis_index)
        ):
            return False
        start, stop = axis_index
        if not 0 <= start < stop <= size or dim != stop - start:
            return False
    return True


def _is_shape(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(size, int) and not isinstance(size, bool) and size >= 0 for size in value
        )
    )


def _validate_array_range(index: Any, shape: tuple[int, ...]) -> None:
    if isinstance(index, int) and not isinstance(index, bool):
        valid = index == 0 and shape == (1,)
    elif len(shape) == 1:
        valid = (
            isinstance(index, list)
            and len(index) == 2
            and all(isinstance(value, int) and not isinstance(value, bool) for value in index)
            and 0 <= index[0] < index[1] <= shape[0]
        )
    else:
        valid = (
            isinstance(index, list)
            and len(index) == len(shape)
            and all(
                isinstance(axis, list)
                and len(axis) == 2
                and all(isinstance(value, int) and not isinstance(value, bool) for value in axis)
                and 0 <= axis[0] < axis[1] <= size
                for axis, size in zip(index, shape, strict=True)
            )
        )
    if not valid:
        raise DataInvariantError(
            f"LLM semantic col_arr_idx is outside sampled column shape: {index!r}"
        )


def _validate_pair_ids(mapping: dict[str, Any]) -> None:
    owners: dict[str, tuple[str, int]] = {}
    for field_name in _LIST_GROUP_FIELDS | _OBJECT_GROUP_FIELDS:
        value = mapping[field_name]
        groups = value if isinstance(value, list) else [value]
        for index, group in enumerate(groups):
            owner = field_name, index
            for role in ("action", "observation"):
                seen_role: set[str] = set()
                for pair in group.get(role, []):
                    pair_id = pair["pair_id"]
                    if pair_id is None:
                        continue
                    if pair_id in seen_role or (pair_id in owners and owners[pair_id] != owner):
                        raise DataInvariantError("LLM semantic pair_id must be globally unique")
                    seen_role.add(pair_id)
                    owners[pair_id] = owner


def _validate_camera_extrinsics(
    extrinsics: Any,
    columns: tuple[str, ...],
    column_shapes: tuple[tuple[int, ...] | None, ...],
) -> None:
    if extrinsics is None or extrinsics == {}:
        return
    if not isinstance(extrinsics, dict) or extrinsics.keys() != {
        "rotation_type",
        "rotation_order",
        "rotation_confidence",
        "observation",
    }:
        raise DataInvariantError("LLM semantic camera_extrinsics is invalid")
    _validate_ee_pose({"side": "right", **extrinsics})
    observation = extrinsics["observation"]
    if not isinstance(observation, dict) or observation.keys() != {"data"}:
        raise DataInvariantError("LLM semantic camera_extrinsics observation is invalid")
    if not isinstance(observation["data"], list):
        raise DataInvariantError("LLM semantic camera_extrinsics data must be a list")
    for entry in observation["data"]:
        _validate_column_entry(entry, "observation", columns, column_shapes)


def _validate_video_views(
    mapping: dict[str, Any],
    video_keys: tuple[str, ...],
    columns: tuple[str, ...],
    column_shapes: tuple[tuple[int, ...] | None, ...],
) -> None:
    declared_keys: list[str] = []
    for field_name in _VIDEO_VIEW_FIELDS:
        views = mapping[field_name]
        if not isinstance(views, list):
            raise DataInvariantError(f"LLM semantic field {field_name!r} must be a list")
        for view in views:
            if not isinstance(view, dict) or view.keys() != _VIDEO_ENTRY_FIELDS:
                raise DataInvariantError(
                    "LLM semantic video view must contain exactly seven fields"
                )
            side_values = {"left", "right"} if field_name == "wrist_video_view" else _VIDEO_SIDES
            if not isinstance(view["side"], str) or view["side"] not in side_values:
                raise DataInvariantError("LLM semantic video view side is invalid")
            if not isinstance(view["type"], str) or view["type"] not in {
                "image",
                "depth",
                "tactile",
            }:
                raise DataInvariantError("LLM semantic video view type is invalid")
            if not isinstance(view["distort"], str) or view["distort"] not in {
                "fisheye",
                "pinhole",
                "common",
            }:
                raise DataInvariantError("LLM semantic video view distort is invalid")
            key_name = view["key_name"]
            if not isinstance(key_name, str) or key_name not in video_keys:
                raise DataInvariantError("LLM semantic video key is unknown")
            _validate_camera_extrinsics(view["camera_extrinsics"], columns, column_shapes)
            intrinsics = view["camera_intrinsics"]
            if intrinsics is not None and (
                not isinstance(intrinsics, dict)
                or not isinstance(intrinsics.get("type"), str)
                or intrinsics.get("type")
                not in {"eucm", "equidistant", "opencv_fisheye", "pinhole"}
            ):
                raise DataInvariantError("LLM semantic camera_intrinsics is invalid")
            undistorted_from = view["undistorted_from"]
            if undistorted_from is not None and (
                not isinstance(undistorted_from, str) or undistorted_from not in video_keys
            ):
                raise DataInvariantError("LLM semantic undistorted_from video key is unknown")
            declared_keys.append(key_name)
        if field_name == "wrist_video_view":
            views.sort(key=lambda view: {"left": 0, "right": 1}[view["side"]])
    if sorted(declared_keys) != sorted(video_keys):
        raise DataInvariantError("each known video key must appear exactly once in a video view")


def _validate_base_url(value: str) -> None:
    _require_non_empty(value, "base_url")
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("base_url must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain credentials, query, or fragment")


def _require_non_empty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _require_non_negative_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
