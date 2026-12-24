"""Trajectory keyframes followed by parent-scoped subtask annotations."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib import import_module
from typing import Any, NamedTuple

from recipe.common.core import Episode, EpisodeTask
from recipe.common.core.errors import ContractError, DataInvariantError, EpisodeDataError
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media import MediaAccessor
from recipe.govern.governance.annotation import (
    DerivationProducer,
    DerivationResult,
    DerivedEpisodeSpec,
    EpisodeDerivation,
    EpisodeViewRef,
)
from recipe.govern.stages.datasets.semantic_parsing import (
    ClientFactory,
    LLMClient,
    LLMPermanentError,
    OpenAIChatClient,
    _require_non_empty,
    _require_non_negative_integer,
    _require_positive_integer,
    _validate_base_url,
)
from recipe.govern.stages.operators._video import load_media_dependencies, open_video_capture
from recipe.govern.stages.operators.derivation import DerivationTask
from recipe.govern.stages.operators.episode_tagging import _jpeg_data_url

_SUBTASK_SYSTEM_PROMPT = "\n".join(
    (
        "You are an expert in robot action segmentation and video understanding.",
        "Your task is to analyze the provided robotic arm manipulation video frames and "
        "generate a detailed natural language instruction for the given time segment.",
        "",
        "**Action Definitions & Recognition Logic (Core Knowledge Base):**",
        "",
        "**1. Gripper Interaction (Object State = HOLDING)**",
        "*Constraint: Object moves synchronously with the gripper (rigid connection).*",
        "- **grasp**: Transition from EMPTY to HOLDING. Fingers close and secure the object.",
        "- **place**: Transition from HOLDING to EMPTY. Fingers open to detach the object.",
        "- **lift**: Vertical upward movement while HOLDING.",
        "- **lower**: Vertical downward movement while HOLDING.",
        "- **transport**: Horizontal (XY-plane) movement while HOLDING to transfer object.",
        "- **rotate_wrist**: Axial rotation of the gripper (Z-axis) while HOLDING "
        "(e.g., screwing).",
        "- **reorient**: Non-axial rotation (Roll/Pitch) while HOLDING to change object "
        "orientation.",
        "",
        "**2. Contact Interaction (Object State = EMPTY + Contact)**",
        "*Constraint: Gripper touches object without enclosing/holding it.*",
        "- **push / pull**: Apply horizontal force to slide an object while maintaining "
        "continuous contact.",
        "- **press**: Apply pressure along a specific direction with no obvious displacement.",
        "",
        "**3. Free Motion (Object State = EMPTY)**",
        "*Constraint: Robot moves/adjusts without holding anything.*",
        "- **move**: Spatial translation (XYZ) while EMPTY to reach the next operation position.",
        "- **rotate_free / reorient_free**: Adjusting gripper wrist or angle while EMPTY.",
        "",
        "**4. Wait**",
        "- **wait**: Robot remains motionless for a duration.",
        "",
        "**Natural Language Instruction Rules:**",
        "- Core Format: **[ Action + Direction + Object State ]**",
        '- **NO Object Names**: Never say "grasp cup" — only "grasp" or "grasp object". '
        "Specific nouns (cup, bowl, plate, basket, etc.) are strictly forbidden.",
        "- **No Appearance Description**: Do not describe color, material, or visual appearance.",
        "- **No Environment Names**: Do not mention background elements or destination objects "
        "by name.",
        "- Subject is always the **Robot Arm's End-Effector**.",
        '- Bad: "transport right holding cup" / "Move backward to approach the bowl"',
        '- Good: "transport to the right with object held" / "Move forward and downward to '
        'approach the target while holding nothing"',
        "",
        "**Output Format:**",
        "Return a JSON object with exactly two fields:",
        '- "subaction": (string) The identified action primitive name(s), e.g. "move", '
        '"lift + transport".',
        '- "instruction": (object) Natural language description following the rules above. '
        'It should be bilingual in Chinese and English, e.g. {"zh": "...", "en": "..."}',
        "",
    )
)


def _read_rgb_frames(
    capture: Any,
    indices: list[int],
    stream: str,
    *,
    resize: tuple[int, int] | None = None,
) -> list[Any]:
    cv2, _ = load_media_dependencies()
    image_module = import_module("PIL.Image") if resize is not None else None
    frames: list[Any] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = capture.read()
        if not success or frame is None:
            raise EpisodeDataError(f"cannot decode frame {index} from stream {stream!r}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if resize is not None:
            assert image_module is not None
            rgb = image_module.fromarray(rgb).resize(
                resize,
                resample=image_module.Resampling.LANCZOS,
            )
        frames.append(rgb)
    return frames


def _parse_subtask_response(raw: str) -> tuple[str, dict[str, str]]:
    parsed: dict[str, Any] = {}
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match is not None:
        try:
            value = json.loads(match.group())
            if isinstance(value, dict):
                parsed = value
        except json.JSONDecodeError:
            pass
    subaction = str(parsed.get("subaction", "")).strip()
    instruction_raw = parsed.get("instruction", {})
    if isinstance(instruction_raw, dict):
        instruction = {str(key): str(value).strip() for key, value in instruction_raw.items()}
    elif instruction_raw:
        instruction = {"en": str(instruction_raw).strip()}
    else:
        subaction_match = re.search(r'"subaction"\s*:\s*"([^"]+)"', raw)
        subaction = subaction_match.group(1).strip() if subaction_match else ""
        instruction_match = re.search(r'"instruction"\s*:\s*(\{[^}]+\}|"[^"]+")', raw, re.DOTALL)
        if instruction_match is None:
            instruction = {}
        else:
            try:
                value = json.loads(instruction_match.group(1))
            except json.JSONDecodeError:
                instruction = {}
            else:
                instruction = (
                    {str(key): str(item).strip() for key, item in value.items()}
                    if isinstance(value, dict)
                    else {"en": str(value).strip()}
                )
    return subaction, instruction


def _view_label(index: int, total: int) -> str:
    if total == 1:
        return "Main Camera"
    labels = ("Wrist Camera", "Third-Person Camera", "Side Camera", "Top Camera")
    return labels[index] if index < len(labels) else f"Camera View {index + 1}"


def _keyframe_result(episode: Episode) -> dict[str, Any]:
    results = episode.metadata.get("operator_results", {})
    matches = (
        [
            value
            for name, value in results.items()
            if isinstance(name, str) and name.rsplit(".", 1)[-1] == "video_keyframe_detection"
        ]
        if isinstance(results, Mapping)
        else []
    )
    if len(matches) != 1 or not isinstance(matches[0], dict):
        raise EpisodeDataError("subtask_annotation requires video_keyframe_detection output")
    return matches[0]


class _SegmentPayload(NamedTuple):
    start: int
    end: int
    messages: list[dict[str, Any]]
    num_frames_per_view: list[int]


class _SegmentOutcome(NamedTuple):
    start: int
    end: int
    num_frames_per_view: list[int]
    subaction: str
    instruction: dict[str, str]


@component(
    name="subtask_annotation", kind=ComponentKind.OPERATOR, inject=("media_accessor_factory",)
)
class SubtaskAnnotationOperator(Operator):
    """Describe each keyframe-bounded segment and emit Annotation sidecar rows."""

    @staticmethod
    def validate_configuration(
        *,
        model: str,
        base_url: str,
        stream: str | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        sample_fps: float = 2.0,
        max_retries: int = 2,
        max_images_per_request: int = 240,
        max_segment_concurrency: int = 1,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        _client_factory: ClientFactory | None = None,
    ) -> None:
        _require_non_empty(model, "model")
        _validate_base_url(base_url)
        if stream is not None:
            _require_non_empty(stream, "stream")
        if api_key_env is not None:
            _require_non_empty(api_key_env, "api_key_env")
        _require_non_negative_integer(max_retries, "max_retries")
        _require_positive_integer(max_images_per_request, "max_images_per_request")
        _require_positive_integer(max_segment_concurrency, "max_segment_concurrency")
        if (
            isinstance(sample_fps, bool)
            or not isinstance(sample_fps, (int, float))
            or not math.isfinite(sample_fps)
            or sample_fps <= 0
        ):
            raise ValueError("sample_fps must be a finite positive number")

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        stream: str | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        sample_fps: float = 2.0,
        max_retries: int = 2,
        max_images_per_request: int = 240,
        max_segment_concurrency: int = 1,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        _client_factory: ClientFactory | None = None,
    ) -> None:
        SubtaskAnnotationOperator.validate_configuration(
            model=model,
            base_url=base_url,
            stream=stream,
            api_key_env=api_key_env,
            sample_fps=sample_fps,
            max_retries=max_retries,
            max_images_per_request=max_images_per_request,
            max_segment_concurrency=max_segment_concurrency,
            media_accessor_factory=media_accessor_factory,
            _client_factory=_client_factory,
        )
        super().__init__(
            name="subtask_annotation",
            properties=OperatorProperties(
                deterministic=False,
                idempotent=False,
                has_side_effects=True,
                allows_retry=False,
            ),
            fusion_barrier=True,
        )
        self.model = model
        self.base_url = base_url
        self.stream = stream
        self.api_key_env = api_key_env
        self.sample_fps = float(sample_fps)
        self.max_retries = max_retries
        self.max_images_per_request = max_images_per_request
        self.max_segment_concurrency = max_segment_concurrency
        self._media_accessor_factory = media_accessor_factory
        self._media_accessor: MediaAccessor | None = None
        self._client_factory = _client_factory
        self._client: LLMClient | None = None
        self._producer_parameters = {
            "model": model,
            "base_url": base_url,
            "api_key_env": api_key_env,
            "stream": stream,
            "sample_fps": self.sample_fps,
            "max_images_per_request": max_images_per_request,
            "max_segment_concurrency": max_segment_concurrency,
            "frame_resize": [336, 336],
            "temperature": 0.2,
            "max_completion_tokens": 512,
        }

    def _ensure_client(self) -> None:
        if self._client is None:
            factory = self._client_factory or OpenAIChatClient
            self._client = factory(
                base_url=self.base_url,
                api_key_env=self.api_key_env,
                max_retries=self.max_retries,
            )

    def _call(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float,
        max_completion_tokens: int,
    ) -> str:
        self._ensure_client()
        client = self._client
        assert client is not None
        return client.call(
            messages,
            model=self.model,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            enable_thinking=False,
        )

    def process(self, task: EpisodeTask) -> DerivationTask:
        if not isinstance(task, EpisodeTask):
            raise TypeError("subtask_annotation expects an EpisodeTask")
        existing = task.derivations if isinstance(task, DerivationTask) else ()
        produced: list[EpisodeDerivation] = []
        for episode in self.iter_episodes(task):
            if not episode.is_active:
                episode.record_skipped(self.name, "episode is inactive")
                continue
            previous_record_count = len(episode.governance)
            try:
                result = self._annotate_episode(episode)
            except (EpisodeDataError, LLMPermanentError) as error:
                if isinstance(error, LLMPermanentError) and error.status_code in (401, 403):
                    # Auth/quota misconfiguration is run-level; keep it
                    # task-fatal instead of failing episodes one by one.
                    raise
                if len(episode.governance) != previous_record_count or not episode.is_active:
                    raise ContractError(
                        "subtask_annotation changed governance before a validation failure"
                    ) from error
                episode.mark_failed(self.name, str(error).strip() or "subtask annotation failed")
                continue
            if len(episode.governance) != previous_record_count:
                raise ContractError("subtask_annotation must not mutate governance directly")
            keyframe_data = _keyframe_result(episode)
            annotation = result.children[0].metadata_patch.get("annotation")
            if not isinstance(annotation, Mapping) or not isinstance(
                annotation.get("streams"), list
            ):
                raise ContractError("subtask_annotation produced invalid stream metadata")
            producer = DerivationProducer.from_parameters(
                name=self.name,
                version="1",
                parameters={
                    **self._producer_parameters,
                    "resolved_streams": annotation["streams"],
                    "keyframe_producer": keyframe_data["producer"],
                },
            )
            episode.add_tag("derived", stage_name=self.name)
            episode.record_passed(self.name, f"annotation_rows={len(result.children)}")
            produced.append(
                EpisodeDerivation(
                    parent_episode_uid=episode.episode_uid,
                    parent_episode_index=episode.source_ref.source_episode_index,
                    dataset_uri=episode.source_ref.dataset_uri,
                    producer=producer,
                    result=result,
                )
            )
        return DerivationTask(
            episodes=task.episodes,
            derivations=(*existing, *produced),
            publication_results=task.publication_results,
        )

    def process_episode(self, episode: Episode) -> None:
        del episode
        raise ContractError("subtask_annotation must be invoked through process()")

    def _annotate_episode(self, episode: Episode) -> DerivationResult:
        keyframe_data = _keyframe_result(episode)
        frame_count = keyframe_data.get("frame_count")
        fps = keyframe_data.get("fps")
        stream = keyframe_data.get("stream")
        indices = keyframe_data.get("keyframe_indices")
        events = keyframe_data.get("events")
        if (
            not isinstance(frame_count, int)
            or isinstance(frame_count, bool)
            or frame_count <= 0
            or (episode.ref.frame_count is not None and frame_count != episode.ref.frame_count)
            or not isinstance(fps, (int, float))
            or isinstance(fps, bool)
            or not math.isfinite(fps)
            or fps <= 0
            or not isinstance(stream, str)
            or stream not in episode.media
            or (self.stream is not None and self.stream != stream)
            or not isinstance(indices, list)
            or any(not isinstance(i, int) or isinstance(i, bool) for i in indices)
            or indices != sorted(set(indices))
            or any(not 0 < i < frame_count for i in indices)
            or not isinstance(events, list)
            or any(
                not isinstance(event, dict)
                or not isinstance(event.get("frame_index"), int)
                or isinstance(event.get("frame_index"), bool)
                or not 0 <= event["frame_index"] < frame_count
                or event.get("type")
                not in {"static", "gripper_open", "gripper_close", "hands_change"}
                for event in events
            )
        ):
            raise EpisodeDataError("invalid video_keyframe_detection output")
        producer_data = keyframe_data.get("producer")
        if not isinstance(producer_data, dict):
            raise EpisodeDataError("invalid video_keyframe_detection producer")
        try:
            keyframe_producer = DerivationProducer.from_dict(producer_data)
        except (TypeError, ValueError) as error:
            raise EpisodeDataError("invalid video_keyframe_detection producer") from error
        if keyframe_producer.name != "video_keyframe_detection" or keyframe_producer.version != "2":
            raise EpisodeDataError("subtask_annotation requires trajectory keyframes version 2")
        if self._media_accessor is None and self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()
        cv2, _ = load_media_dependencies()
        streams = (
            (stream,)
            if self.stream is not None
            else (stream, *(name for name in episode.media if name != stream))
        )
        if len(streams) > self.max_images_per_request:
            raise EpisodeDataError(
                "max_images_per_request must allow at least one frame per selected video stream"
            )
        pending: list[_SegmentPayload] = []
        description = episode.metadata.get("task_description")
        try:
            with ExitStack() as stack:
                captures = [
                    stack.enter_context(open_video_capture(episode, name, self._media_accessor))
                    for name in streams
                ]
                view_metadata: list[tuple[float, int]] = []
                for name, capture in zip(streams, captures, strict=True):
                    view_fps = float(capture.get(cv2.CAP_PROP_FPS))
                    view_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                    if not math.isfinite(view_fps) or view_fps <= 0 or view_frames <= 0:
                        raise EpisodeDataError(f"video stream {name!r} has invalid fps or frames")
                    view_metadata.append((view_fps, view_frames))
                if view_metadata[0] != (float(fps), frame_count):
                    raise EpisodeDataError(
                        "video frame count or fps changed after keyframe detection"
                    )
                duration = min(count / view_fps for view_fps, count in view_metadata)
                effective_frame_count = min(frame_count, int(duration * fps))
                if effective_frame_count <= 0:
                    raise EpisodeDataError("video views have no common frame interval")
                boundaries = [
                    0,
                    *(index for index in indices if index < effective_frame_count),
                    effective_frame_count,
                ]
                for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
                    start_time, end_time = start / fps, end / fps
                    segment_events = "\n".join(
                        f"{event['frame_index'] / fps:.3f}s: {event['type']}"
                        for event in events
                        if start <= event["frame_index"] <= end
                    )
                    frames_per_view: list[list[Any]] = []
                    view_descriptions: list[str] = []
                    indices_per_view: list[list[int]] = []
                    for view_fps, view_frames in view_metadata:
                        first = min(view_frames - 1, int(start_time * view_fps))
                        last = min(view_frames, max(first + 1, int(end_time * view_fps)))
                        step = max(1, int(round(view_fps / self.sample_fps)))
                        indices_per_view.append(list(range(first, last, step)))
                    if sum(map(len, indices_per_view)) > self.max_images_per_request:
                        # Providers cap data-URI images per request (DashScope:
                        # 250, enforced as HTTP 400). The aidata reference never
                        # faced such a limit, so this bound is an I/O adaptation:
                        # over-long segments are re-strided evenly across views,
                        # keeping the first and last frame of each view.
                        per_view = self.max_images_per_request // len(streams)
                        quotas = [min(len(indices), per_view) for indices in indices_per_view]
                        remaining = self.max_images_per_request - sum(quotas)
                        for view_index in sorted(
                            range(len(streams)),
                            key=lambda index: len(indices_per_view[index]) - quotas[index],
                            reverse=True,
                        ):
                            extra = min(
                                remaining, len(indices_per_view[view_index]) - quotas[view_index]
                            )
                            quotas[view_index] += extra
                            remaining -= extra
                        indices_per_view = [
                            indices
                            if len(indices) <= quota
                            else [
                                indices[index * (len(indices) - 1) // (quota - 1)]
                                for index in range(quota)
                            ]
                            if quota > 1
                            else indices[:1]
                            for indices, quota in zip(indices_per_view, quotas, strict=True)
                        ]
                    for view_index, (name, capture, selected) in enumerate(
                        zip(streams, captures, indices_per_view, strict=True)
                    ):
                        frames = _read_rgb_frames(
                            capture,
                            selected,
                            name,
                            resize=(336, 336),
                        )
                        frames_per_view.append(frames)
                        label = _view_label(view_index, len(streams))
                        view_descriptions.append(f"{label} ({len(frames)} frames)")
                    keyframe_section = ""
                    if segment_events:
                        keyframe_section = (
                            "\n**Keyframe Constraints (CRITICAL HINTS):**\n"
                            "We provide key frames as auxiliary references, not mandatory "
                            "segmentation points.\n"
                            "Key frames are detected from state trajectories:\n"
                            "- Gripper open / close key frames indicate gripper state "
                            "transitions.\n"
                            "- Hands change key frames indicate significant finger joint "
                            "motion.\n"
                            "- Static key frames indicate the middle of a near-static "
                            "end-effector interval.\n"
                            "Important interpretations:\n"
                            "- Grasp / release / place are short action phases (approx. 0.5s), "
                            "typically beginning before and ending after gripper open/close key "
                            "frames, not exactly at them.\n"
                            "- A static key frame may occur within an action or at a transition, "
                            "and does not imply an action boundary.\n"
                            "Segmentation rule: Determine action boundaries based on vision "
                            "information, using key frames only as supporting cues.\n"
                            f"\nDetected robot state events in this segment:\n{segment_events}\n"
                        )
                    user_prompt = (
                        "**Overall Task:** "
                        f'"{description if isinstance(description, str) else ""}"\n\n'
                        f"**Current Segment:** {start_time:.2f}s to {end_time:.2f}s\n"
                        f"Camera views: {', '.join(view_descriptions)}.\n"
                        f"{keyframe_section}\n"
                        "The frames above correspond to this segment. "
                        "Please analyze them and return a JSON object with "
                        '"subaction" and "instruction" fields.'
                    )
                    flat_frames = [frame for frames in frames_per_view for frame in frames]
                    if not flat_frames:
                        raise EpisodeDataError("subtask segment contains no sampled frames")
                    content = [
                        {"type": "text", "text": user_prompt},
                        *(
                            {
                                "type": "image_url",
                                "image_url": {"url": _jpeg_data_url(frame, quality=85)},
                            }
                            for frame in flat_frames
                        ),
                    ]
                    pending.append(
                        _SegmentPayload(
                            start=start,
                            end=end,
                            messages=[
                                {
                                    "role": "system",
                                    "content": [{"type": "text", "text": _SUBTASK_SYSTEM_PROMPT}],
                                },
                                {"role": "user", "content": content},
                            ],
                            num_frames_per_view=[len(frames) for frames in frames_per_view],
                        )
                    )
        except DataInvariantError as error:
            raise EpisodeDataError(str(error)) from error
        # The provider account's concurrency budget is the real ceiling; this
        # pool only overlaps an episode's own segment requests. Decoding and
        # JPEG encoding stay serial above so a worker never exceeds its single
        # CPU allocation. pool.map preserves segment order and re-raises the
        # first failure, matching the serial path.
        if self.max_segment_concurrency > 1 and len(pending) > 1:
            self._ensure_client()
            with ThreadPoolExecutor(
                max_workers=self.max_segment_concurrency,
                thread_name_prefix="subtask-segment",
            ) as pool:
                outcomes = list(pool.map(self._annotate_segment, pending))
        else:
            outcomes = [self._annotate_segment(payload) for payload in pending]
        children = [
            DerivedEpisodeSpec(
                child_key=f"subtask:{outcome.start:08d}-{outcome.end:08d}",
                order=order,
                view_ref=EpisodeViewRef(episode.episode_uid, outcome.start, outcome.end),
                field_patch={},
                media_patch={},
                metadata_patch={
                    "annotation": {
                        "track": {"kind": "segment", "name": "subtask"},
                        "time_ref": {"type": "frame"},
                        "fps": fps,
                        "num_frames": effective_frame_count,
                        "streams": list(streams),
                        "num_frames_per_view": outcome.num_frames_per_view,
                        "source_range": {"start": outcome.start, "end": outcome.end - 1},
                        "label": outcome.instruction,
                        "subaction": outcome.subaction.strip(),
                    }
                },
            )
            for order, outcome in enumerate(outcomes)
        ]
        return DerivationResult(children=tuple(children))

    def _annotate_segment(self, payload: _SegmentPayload) -> _SegmentOutcome:
        raw = self._call(
            payload.messages,
            temperature=0.2,
            max_completion_tokens=512,
        )
        subaction, instruction = _parse_subtask_response(raw)
        if (
            not subaction
            or not instruction
            or any(
                not isinstance(value, str) or not value.strip() for value in instruction.values()
            )
        ):
            raise EpisodeDataError("subtask response has invalid annotation")
        return _SegmentOutcome(
            start=payload.start,
            end=payload.end,
            num_frames_per_view=payload.num_frames_per_view,
            subaction=subaction,
            instruction=instruction,
        )
