"""Whole-episode bilingual captions from ordered video streams."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from typing import Any

from recipe.common.core import Episode, EpisodeTask
from recipe.common.core.errors import DataInvariantError, EpisodeDataError
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media import MediaAccessor
from recipe.govern.governance.annotation import DerivationProducer, DerivedEpisodeSpec
from recipe.govern.stages.datasets.semantic_parsing import (
    ClientFactory,
    LLMClient,
    OpenAIChatClient,
    _parse_json_response,
    _require_non_empty,
    _require_non_negative_integer,
    _require_positive_integer,
    _validate_base_url,
)
from recipe.govern.stages.operators._dataset_semantics import semantic_streams
from recipe.govern.stages.operators._derivation_emission import append_episode_derivation
from recipe.govern.stages.operators._video import SampledVideoFrames, sample_caption_rgb_frames
from recipe.govern.stages.operators.derivation import DerivationTask
from recipe.govern.stages.operators.episode_tagging import _jpeg_data_url


@component(name="video_caption", kind=ComponentKind.OPERATOR, inject=("media_accessor_factory",))
class VideoCaptionOperator(Operator):
    """Generate one bilingual caption for a complete multi-view episode."""

    @staticmethod
    def validate_configuration(
        *,
        streams: Sequence[str] | None = None,
        model: str,
        base_url: str,
        api_key_env: str | None = "OPENAI_API_KEY",
        sample_fps: float = 2.0,
        max_sampled_frames: int | None = None,
        frame_resize: Sequence[int] | None = (336, 336),
        temperature: float = 0.3,
        max_completion_tokens: int = 512,
        enable_thinking: bool = False,
        timeout: float = 120.0,
        max_retries: int = 2,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        _client_factory: ClientFactory | None = None,
    ) -> None:
        _validate_streams(streams)
        _require_non_empty(model, "model")
        _validate_base_url(base_url)
        if api_key_env is not None:
            _require_non_empty(api_key_env, "api_key_env")
        if (
            isinstance(sample_fps, bool)
            or not isinstance(sample_fps, (int, float))
            or not math.isfinite(sample_fps)
            or sample_fps <= 0
        ):
            raise ValueError("sample_fps must be a finite positive number")
        if frame_resize is not None and (
            isinstance(frame_resize, (str, bytes))
            or not isinstance(frame_resize, Sequence)
            or len(frame_resize) != 2
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in frame_resize
            )
        ):
            raise ValueError("frame_resize must contain two positive integers or be null")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0 <= temperature < 2
        ):
            raise ValueError("temperature must be a finite number in [0, 2)")
        _require_positive_integer(max_completion_tokens, "max_completion_tokens")
        if max_sampled_frames is not None:
            _require_positive_integer(max_sampled_frames, "max_sampled_frames")
        if not isinstance(enable_thinking, bool):
            raise TypeError("enable_thinking must be a boolean")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a finite positive number")
        _require_non_negative_integer(max_retries, "max_retries")
        if media_accessor_factory is not None and not callable(media_accessor_factory):
            raise TypeError("media_accessor_factory must be callable or null")
        if _client_factory is not None and not callable(_client_factory):
            raise TypeError("_client_factory must be callable or null")

    def __init__(
        self,
        *,
        streams: Sequence[str] | None = None,
        model: str,
        base_url: str,
        api_key_env: str | None = "OPENAI_API_KEY",
        sample_fps: float = 2.0,
        max_sampled_frames: int | None = None,
        frame_resize: Sequence[int] | None = (336, 336),
        temperature: float = 0.3,
        max_completion_tokens: int = 512,
        enable_thinking: bool = False,
        timeout: float = 120.0,
        max_retries: int = 2,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        _client_factory: ClientFactory | None = None,
    ) -> None:
        VideoCaptionOperator.validate_configuration(
            streams=streams,
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            sample_fps=sample_fps,
            max_sampled_frames=max_sampled_frames,
            frame_resize=frame_resize,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            enable_thinking=enable_thinking,
            timeout=timeout,
            max_retries=max_retries,
            media_accessor_factory=media_accessor_factory,
            _client_factory=_client_factory,
        )

        super().__init__(
            name="video_caption",
            properties=OperatorProperties(
                deterministic=False,
                idempotent=False,
                has_side_effects=True,
                allows_retry=False,
            ),
        )
        self.streams = tuple(streams) if streams is not None else None
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.sample_fps = float(sample_fps)
        self.max_sampled_frames = max_sampled_frames
        self.frame_resize = (
            (int(frame_resize[0]), int(frame_resize[1])) if frame_resize is not None else None
        )
        self.temperature = float(temperature)
        self.max_completion_tokens = max_completion_tokens
        self.enable_thinking = enable_thinking
        self.timeout = float(timeout)
        self.max_retries = max_retries
        self._media_accessor_factory = media_accessor_factory
        self._client_factory = _client_factory
        self._media_accessor: MediaAccessor | None = None
        self._client: LLMClient | None = None
        self._setup_complete = False
        self._producer_parameters = {
            "model": model,
            "base_url": base_url,
            "api_key_env": api_key_env,
            "streams": list(streams) if streams is not None else None,
            "sample_fps": self.sample_fps,
            "max_sampled_frames": max_sampled_frames,
            "frame_resize": list(self.frame_resize) if self.frame_resize is not None else None,
            "temperature": self.temperature,
            "max_completion_tokens": max_completion_tokens,
            "enable_thinking": enable_thinking,
            "prompt_sha256": hashlib.sha256(USER_PROMPT.encode("utf-8")).hexdigest(),
        }

    def setup(self) -> None:
        if self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()
        self._setup_complete = True

    def process(self, task: EpisodeTask) -> DerivationTask:
        return append_episode_derivation(self, task, derive=self._derive_annotation)

    def process_episode(self, episode: Episode) -> None:
        self._derive_annotation(episode)

    def _derive_annotation(self, episode: Episode) -> tuple[DerivedEpisodeSpec, DerivationProducer]:
        if not self._setup_complete:
            raise RuntimeError("video_caption setup() must run before processing")
        stream_names = self.streams
        if stream_names is None:
            stream_names = semantic_streams(episode, "main")
        stream_names = stream_names or tuple(sorted(episode.media))[:1]
        if not stream_names:
            raise EpisodeDataError("episode provides no video stream for captioning")
        frame_limits: list[int | None] = [None] * len(stream_names)
        if self.max_sampled_frames is not None:
            if self.max_sampled_frames < len(stream_names):
                raise EpisodeDataError("max_sampled_frames must cover every video stream")
            per_stream, remainder = divmod(self.max_sampled_frames, len(stream_names))
            frame_limits = [per_stream + (index < remainder) for index in range(len(stream_names))]
        if self._client is None:
            factory = self._client_factory or OpenAIChatClient
            self._client = factory(
                base_url=self.base_url,
                api_key_env=self.api_key_env,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )

        samples: list[SampledVideoFrames] = []
        content: list[dict[str, Any]] = []
        description = episode.metadata.get("task_description")
        extra_context = description.strip() if isinstance(description, str) else ""
        content.append({"type": "text", "text": USER_PROMPT})
        try:
            for stream, frame_limit in zip(stream_names, frame_limits, strict=True):
                sampled = sample_caption_rgb_frames(
                    episode,
                    stream,
                    sample_fps=self.sample_fps,
                    max_sampled_frames=frame_limit,
                    media_accessor=self._media_accessor,
                )
                samples.append(sampled)
                content.extend(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": _jpeg_data_url(
                                _resize_frame(frame, self.frame_resize),
                                quality=85,
                            )
                        },
                    }
                    for frame in sampled.frames
                )
        except (DataInvariantError, EpisodeDataError) as error:
            raise EpisodeDataError(str(error)) from error

        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        response = self._client.call(
            messages,
            model=self.model,
            temperature=self.temperature,
            max_completion_tokens=self.max_completion_tokens,
            enable_thinking=self.enable_thinking,
        )
        try:
            caption = _validate_caption_result(_parse_json_response(response))
        except DataInvariantError as error:
            raise EpisodeDataError(str(error)) from error

        primary = samples[0]
        if primary.fps is None:
            raise EpisodeDataError("primary caption stream has no frame rate")
        report = {
            "model_name": self.model,
            "mode": "whole",
            "segment_duration": None,
            "extra_context": extra_context,
            "streams": list(stream_names),
            "total_segments": 1,
            "segments": [
                {
                    "segment_index": 0,
                    "start_time": 0.0,
                    "end_time": primary.total_frames / primary.fps,
                    "start_frame": 0,
                    "end_frame": int((primary.total_frames / primary.fps) * primary.fps),
                    "caption": caption,
                    "raw_output": response,
                    "num_frames_per_view": [len(sample.frames) for sample in samples],
                }
            ],
        }
        store_operator_result(episode, self.name, report)
        episode.add_tag("video_caption_available", stage_name=self.name)
        episode.record_attribute(
            "video_caption_stream_count", len(stream_names), stage_name=self.name
        )
        episode.record_attribute(
            "video_caption_sampled_frame_count",
            sum(len(sample.frames) for sample in samples),
            stage_name=self.name,
        )
        episode.record_passed(
            self.name,
            f"streams={len(stream_names)}; sampled_frames={sum(len(s.frames) for s in samples)}",
        )
        frame_count = primary.total_frames
        spec = DerivedEpisodeSpec(
            child_key="caption",
            order=0,
            # Episode-level rows carry no sample window so frame queries only
            # match time-scoped segment tracks.
            view_ref=None,
            field_patch={},
            metadata_patch={
                "annotation": {
                    "track": {"kind": "episode", "name": "caption"},
                    "time_ref": {"type": "frame"},
                    "fps": primary.fps,
                    "num_frames": frame_count,
                    "streams": list(stream_names),
                    "num_frames_per_view": [len(sample.frames) for sample in samples],
                    "source_range": {"start": 0, "end": frame_count - 1},
                    "label": dict(caption),
                    "raw_output": response,
                }
            },
            media_patch={},
        )
        producer = DerivationProducer.from_parameters(
            name=self.name,
            version="1",
            parameters={**self._producer_parameters, "resolved_streams": list(stream_names)},
        )
        return spec, producer


def _resize_frame(frame: Any, size: tuple[int, int] | None) -> Any:
    if size is None:
        return frame
    image_module = __import__("PIL.Image", fromlist=["Image"])
    np = __import__("numpy")
    image = image_module.fromarray(np.asarray(frame)).convert("RGB")
    return np.asarray(image.resize(size, image_module.Resampling.LANCZOS))


def _validate_streams(streams: Sequence[str] | None) -> None:
    if streams is None:
        return
    if (
        isinstance(streams, (str, bytes))
        or not isinstance(streams, Sequence)
        or not streams
        or any(not isinstance(stream, str) or not stream.strip() for stream in streams)
        or len(set(streams)) != len(streams)
    ):
        raise ValueError("streams must contain ordered unique non-empty strings or be null")


def _validate_caption_result(value: dict[str, Any]) -> dict[str, str]:
    if set(value) != {"caption"}:
        raise DataInvariantError(
            "VLM caption response must contain exactly one caption object with no extra fields"
        )
    if not isinstance(value["caption"], dict):
        raise DataInvariantError("VLM caption response must contain exactly one caption object")
    caption = value["caption"]
    if set(caption) != {"zh", "en"} or any(
        not isinstance(caption.get(field), str) or not caption[field].strip()
        for field in ("zh", "en")
    ):
        raise DataInvariantError("VLM caption response caption must contain non-empty zh and en")
    return {field: caption[field].strip() for field in ("zh", "en")}


USER_PROMPT = """# Role
You are an expert **Video Caption Analyst** specialized in describing videos for world model training. The videos may be filmed from **any perspective** — first-person (ego-centric), third-person, or a mix of both. Your goal is to produce captions that precisely describe **what happens over time** in the video, so that a generative model — given only the first frame — can predict the subsequent visual dynamics.

# Core Principle: Delta-from-First-Frame
The downstream model already sees the **first frame** as its input. Your caption must therefore focus on **temporal changes and dynamics** — what evolves, moves, appears, or disappears after the first frame. Do NOT waste tokens describing static elements already visible in the first frame (e.g., background layout, object appearances, wall color) unless they undergo change.

# Analysis Dimensions

1.  **Human Actions (HIGHEST PRIORITY):**
    * Describe whatever human body parts are visible and their movements — this could be hands only, upper body, full body, or any combination depending on the shot.
    * **Always specify "the left hand" or "the right hand"** — never write just "the hand" or "a hand". Same applies to other limbs (left/right arm, left/right leg) when distinguishable.
    * Describe grasps, manipulations, posture changes, limb motions, and interactions with objects in precise temporal order.
    * If multiple people are visible, disambiguate by position or appearance (e.g., "the person on the left," "the person in the red shirt").

2.  **Object State Changes:**
    * Track objects that change state: opened/closed, picked up/put down, assembled/disassembled, deformed, turned on/off.
    * Note new objects entering the field of view and existing objects leaving it.

3.  **Camera Movement:**
    * Describe camera motion: panning left/right, tilting up/down, rotating, zooming in/out, tracking a subject, moving forward/backward.
    * Distinguish between camera rotation (direction changes while position stays) and camera translation (position moves through space).
    * Note perspective switches if the video cuts between ego and third-person viewpoints.

4.  **Subject Motion & Navigation:**
    * Describe the subject's movement through space: walking, running, jumping, crouching, turning, ascending stairs, entering rooms, moving toward/away from camera.
    * If the subject's body is not visible (ego-centric shot), infer locomotion from the shifting visual field and camera translation.

5.  **Environmental Dynamics:**
    * Note changes in the environment not caused by the main subject: other people/animals moving, doors opening, lights changing, weather shifts, vehicles passing.

6.  **Temporal Structure:**
    * If the video contains distinct phases or sub-actions, describe them in chronological order.

# Strict Constraints

1.  **Action Completeness Rule (CRITICAL):**
    * You MUST describe **every distinct action** that occurs in the video, no matter how brief or minor. Do not skip, merge, or summarize multiple actions into one vague statement.
    * Watch the video carefully from beginning to end. For each visible action, ask: "Did I describe this?" If not, add it.
    * Completeness is more important than brevity. A longer caption that covers all actions is far better than a short caption that omits actions.
    * *Bad:* "The right hand manipulates objects on the table." (Vague summary that hides multiple distinct actions)
    * *Good:* "The right hand picks up the knife, cuts the vegetable, sets the knife down, then picks up the spoon and stirs the pot." (Each action explicitly described)

2.  **Static Suppression Rule:**
    * Do NOT describe static scene attributes (room layout, wall color, furniture appearance, lighting conditions) that are already established in the first frame and remain unchanged.
    * *Bad:* "In a bright kitchen with white cabinets, the person reaches for the cup." (Static scene waste)
    * *Good:* "The right hand reaches forward and grasps the cup from the shelf, then pulls it back toward the body." (Pure dynamics)

3.  **Perspective-Consistent Description:**
    * Describe what is actually visible in the frame. Do not invent elements that are not shown.
    * If the subject's body/limbs are visible, describe their actions directly (e.g., "the person steps forward," "the right hand grabs the handle").
    * If only the environment is shifting with no visible subject, describe through camera motion (e.g., "the camera moves forward").
    * *Bad:* "A person walks across the room." (No person visible — it's an ego shot with only environment shifting)
    * *Good:* "The camera moves forward across the room." (Accurately describes what is observed)

4.  **Objective & Physical Description Only:**
    * Describe visible physical events. No intentions, emotions, or inferred goals.
    * *Bad:* "The person seems to be looking for something." (Speculation)
    * *Good:* "The camera pans left, then right, sweeping across the countertop." (Observable motion)

5.  **Precision Over Ambiguity:**
    * **Always** specify left/right for hands and limbs when distinguishable.
    * Specify directions relative to the frame (left/right/up/down/forward/backward).
    * Specify object names concretely (not "a thing" but "the red mug," "the screwdriver").
    * *Bad:* "The hand picks up the cup." (Which hand?)
    * *Good:* "The right hand picks up the cup."

6.  **Definite Reference Rule (First-Frame Awareness):**
    * The model already sees the first frame, so all objects visible in it are **known entities**. Use **definite references** (the/这个/那个) instead of **indefinite references** (a/an/一个) when referring to them.
    * If there is only one instance of an object in the scene, refer to it directly: "the white bowl" / "白色碗".
    * If there are multiple similar objects, disambiguate by location or attribute: "the white bowl on the left" / "左侧的白色碗".
    * Only use indefinite references for objects that are truly **new** — entering the field of view for the first time after the first frame.
    * *Bad:* "将蔬菜块放入一个白色碗中" / "places the vegetables into a white bowl" (Treats a known object as unknown)
    * *Good:* "将蔬菜块放入白色碗中" / "places the vegetables into the white bowl" (Definite reference to a known object)

7.  **Bilingual Output Rule:**
    * The `"en"` field must be written entirely in English.
    * The `"zh"` field must be written entirely in Chinese.
    * The two versions must convey the same meaning with equal detail.
    * *Bad (zh):* "右手向前伸出，reach forward抓住架子上的cup，然后将其拉回身前。" (Mixed languages)
    * *Good (zh):* "右手向前伸出，抓住架子上的杯子，然后将其拉回身前。"

# Output Format
Output a **single JSON object** with exactly one `"caption"` object containing exactly two fields. Do not include any text outside the JSON.

```json
{
  "caption": {
    "en": "A fluent English paragraph describing the temporal dynamics of the video. Focus on human actions, object state changes, camera movement, subject motion, and environmental dynamics in chronological order.",
    "zh": "一段流畅的中文描述，内容与英文完全对应，描述视频中的时序动态变化。聚焦于人物动作、物体状态变化、相机运动、主体运动和环境动态，按时间顺序组织。"
  }
}
```

# Task
Analyze the provided video and generate the JSON response. Focus exclusively on what changes over time — the first frame is already known to the model. Output only the JSON, no other text.
"""
