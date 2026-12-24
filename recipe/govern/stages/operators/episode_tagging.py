"""Episode tagging with four uniformly sampled frames and an OpenAI-compatible VLM."""

from __future__ import annotations

import base64
import hashlib
import logging
import math
from collections.abc import Callable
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
from recipe.govern.stages.operators._video import load_media_dependencies, sample_uniform_rgb_frames
from recipe.govern.stages.operators.derivation import DerivationTask

_LOGGER = logging.getLogger(__name__)


@component(name="episode_tagging", kind=ComponentKind.OPERATOR, inject=("media_accessor_factory",))
class EpisodeTaggingOperator(Operator):
    """Generate action, environment, and object tags for one episode."""

    @staticmethod
    def validate_configuration(
        *,
        stream: str | None = None,
        model: str,
        base_url: str,
        api_key_env: str | None = "OPENAI_API_KEY",
        temperature: float = 0.1,
        max_completion_tokens: int = 4096,
        enable_thinking: bool = False,
        timeout: float = 600.0,
        max_retries: int = 3,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
    ) -> None:
        if stream is not None:
            _require_non_empty(stream, "stream")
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
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be a positive number")
        _require_non_negative_integer(max_retries, "max_retries")
        if media_accessor_factory is not None and not callable(media_accessor_factory):
            raise TypeError("media_accessor_factory must be callable or null")

    def __init__(
        self,
        *,
        stream: str | None = None,
        model: str,
        base_url: str,
        api_key_env: str | None = "OPENAI_API_KEY",
        temperature: float = 0.1,
        max_completion_tokens: int = 4096,
        enable_thinking: bool = False,
        timeout: float = 600.0,
        max_retries: int = 3,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        _client_factory: ClientFactory | None = None,
    ) -> None:
        EpisodeTaggingOperator.validate_configuration(
            stream=stream,
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            enable_thinking=enable_thinking,
            timeout=timeout,
            max_retries=max_retries,
            media_accessor_factory=media_accessor_factory,
        )

        super().__init__(
            name="episode_tagging",
            properties=OperatorProperties(
                deterministic=False,
                idempotent=False,
                has_side_effects=True,
                allows_retry=False,
            ),
        )
        self.stream = stream
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.temperature = float(temperature)
        self.max_completion_tokens = max_completion_tokens
        self.enable_thinking = enable_thinking
        self.timeout = float(timeout)
        self.max_retries = max_retries
        self._media_accessor_factory = media_accessor_factory
        self._media_accessor: MediaAccessor | None = None
        self._client_factory = _client_factory
        self._client: LLMClient | None = None
        self._setup_complete = False
        self._producer_parameters = {
            "model": model,
            "base_url": base_url,
            "api_key_env": api_key_env,
            "stream": stream,
            "temperature": self.temperature,
            "max_completion_tokens": max_completion_tokens,
            "enable_thinking": enable_thinking,
            "sample_count": 4,
            "prompt_sha256": hashlib.sha256(
                f"{SYSTEM_PROMPT}\n{USER_PROMPT_TEMPLATE}".encode()
            ).hexdigest(),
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
            raise RuntimeError("episode_tagging setup() must run before processing")
        description = episode.metadata.get("task_description")
        if not isinstance(description, str) or not description.strip():
            raise EpisodeDataError("episode task_description is missing")

        if self._client is None:
            factory = self._client_factory or OpenAIChatClient
            self._client = factory(
                base_url=self.base_url,
                api_key_env=self.api_key_env,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        try:
            stream = self.stream
            if stream is None:
                main_streams = semantic_streams(
                    episode,
                    "main",
                )
                stream = (
                    main_streams[0] if main_streams else next(iter(sorted(episode.media)), None)
                )
            if stream is None:
                raise EpisodeDataError("episode provides no video stream for tagging")
            sampled = sample_uniform_rgb_frames(
                episode, stream, count=4, media_accessor=self._media_accessor
            )
            image_items = [
                {
                    "type": "image_url",
                    "image_url": {"url": _jpeg_data_url(frame)},
                }
                for frame in sampled.frames
            ]
        except DataInvariantError as error:
            raise EpisodeDataError(str(error)) from error

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": USER_PROMPT_TEMPLATE.replace(
                            "{{description}}", description.strip()
                        ),
                    },
                    *image_items,
                ],
            },
        ]
        response = self._client.call(
            messages,
            model=self.model,
            temperature=self.temperature,
            max_completion_tokens=self.max_completion_tokens,
            enable_thinking=self.enable_thinking,
        )
        try:
            result = _validate_tagging_result(_parse_json_response(response))
        except DataInvariantError as error:
            raise EpisodeDataError(str(error)) from error
        if not result["action_tag"]:
            # Empty action_tag passes structural validation but degrades downstream
            # diversity reports; keep the raw model response for post-run forensics.
            _LOGGER.warning(
                "episode_tagging returned empty action_tag episode_uid=%s stream=%s "
                "raw_response=%s",
                episode.episode_uid,
                stream,
                response,
            )
        store_operator_result(episode, self.name, result)
        episode.add_tag("episode_tagging_available", stage_name=self.name)
        episode.record_attribute(
            "episode_action_tag_count", len(result["action_tag"]), stage_name=self.name
        )
        episode.record_attribute(
            "episode_environment_tag_count", len(result["env_tag"]), stage_name=self.name
        )
        episode.record_attribute(
            "episode_object_tag_count",
            sum(len(values) for values in result["object_tag"].values()),
            stage_name=self.name,
        )
        episode.record_passed(
            self.name,
            f"stream={stream}; sampled_frames={len(sampled.frames)}; "
            f"action_tags={len(result['action_tag'])}",
        )
        frame_count = sampled.total_frames
        spec = DerivedEpisodeSpec(
            child_key="tagging",
            order=0,
            # Episode-level rows carry no sample window so frame queries only
            # match time-scoped segment tracks.
            view_ref=None,
            field_patch={},
            metadata_patch={
                "annotation": {
                    "track": {"kind": "episode", "name": "tagging"},
                    "time_ref": {"type": "frame"},
                    "fps": sampled.fps,
                    "num_frames": frame_count,
                    "streams": [stream],
                    "source_range": {"start": 0, "end": frame_count - 1},
                    "tags": {
                        "action": list(result["action_tag"]),
                        "environment": list(result["env_tag"]),
                        "object": result["object_tag"],
                    },
                    "raw_output": response,
                }
            },
            media_patch={},
        )
        producer = DerivationProducer.from_parameters(
            name=self.name,
            version="1",
            parameters={**self._producer_parameters, "resolved_stream": stream},
        )
        return spec, producer


def _jpeg_data_url(frame: Any, *, quality: int = 90) -> str:
    cv2, np = load_media_dependencies()
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise DataInvariantError("sampled VLM frame must be an RGB image")
    success, encoded = cv2.imencode(
        ".jpg",
        cv2.cvtColor(array, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    if not success:
        raise DataInvariantError("failed to JPEG-encode sampled VLM frame")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def _validate_tagging_result(value: dict[str, Any]) -> dict[str, Any]:
    expected = {"action_tag", "env_tag", "object_tag"}
    if set(value) != expected:
        missing = sorted(expected - set(value))
        unexpected = sorted(set(value) - expected)
        raise DataInvariantError(
            f"VLM tagging response fields are invalid; missing={missing}, unexpected={unexpected}"
        )
    action_tags = _string_list(value["action_tag"], "action_tag")
    env_tags = _string_list(value["env_tag"], "env_tag")
    object_value = value["object_tag"]
    if not isinstance(object_value, dict):
        raise DataInvariantError("VLM tagging response object_tag must be an object")
    object_fields = {"physical", "functional", "difficulty"}
    if set(object_value) != object_fields:
        raise DataInvariantError(
            "VLM tagging response object_tag must contain physical, functional, difficulty"
        )
    object_tags = {
        field: _string_list(object_value[field], f"object_tag.{field}")
        for field in ("physical", "functional", "difficulty")
    }
    return {
        "action_tag": action_tags,
        "env_tag": env_tags,
        "object_tag": object_tags,
    }


def _string_list(value: object, name: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise DataInvariantError(f"VLM tagging response {name} must be a list of strings")
    return [item.strip() for item in value]


SYSTEM_PROMPT = """
你是一个具身数据标注师，请根据任务描述，将当前的任务打上动作、环境、交互对象标签。允许多个标签，如果已知的标签都不匹配，则归为“其他”，但是类目一定要匹配（如环境标签一定分成 领域-场景-子场景-任务 四个类目，交互对象标签一定分成 大类-子类-细项 三个类目），请用json输出，输出格式如下：
{
"action_tag": list,
"env_tag": list,
"object_tag": {"physical": list, "functional": list, "difficulty": list}
}
""".strip()

USER_PROMPT_TEMPLATE = """
# 已知动作标签如下，需要抽取多个中文和对应英文标签，英文用括号附在中文标签之后（如：抓取（Pick））：
| 中文 | 英文 | 定义/说明 |
| :--- | :--- | :--- |
| 抓取 | Pick | 抓取物体，pick-and-place的前半段 |
| 放置 | Place | 放置到目标位置，pick-and-place的后半段 |
| 放入 | Put | 将物体放入容器/目标位置 |
| 推 | Push | 非抓取式推动物体 |
| 移动/搬运 | Move / Transport | 将物体从A点移动至B点（含搬运） |
| 滑动 | Slide | 使物体沿表面滑动 |
| 开 | Open | 开门、抽屉、箱盖等铰接或滑动机构 |
| 关 | Close | 关门、抽屉、箱盖等铰接或滑动机构 |
| 插入 | Insert | 将物体插入孔/槽/容器 |
| 擦拭 | Wipe | 用布、海绵等擦拭表面 |
| 扫/拢 | Sweep | 将散落物体（如豆子）扫拢成堆 |
| 堆叠/拆叠 | Stack / Unstack | 将物体垂直堆叠或从堆叠中取出 |
| 折叠 | Fold | 折叠布料、毛巾等柔性物体 |
| 开启 | Turn On | 旋转旋钮、把手、开关等 |
| 拉链操作 | Zip / Unzip | 拉开或拉上拉链 |
| 倒 | Pour | 将液体或颗粒物从容器倒入另一容器 |
| 导航 | Navigate | 移动机器人到达目标位置 |
| 拖拽 | Drag | 拖动物体沿表面移动（如拖水管） |
| 轻推/微调 | Nudge | 微小位移的精细调整 |
| 击倒 | Knock | 将直立物体推倒 |
| 指向/到达 | Point | 末端执行器指向或到达目标位置 |
| 掉落/放下 | Drop | 释放物体使其落下 |
| 装配 | Assemble | 组装多个零件 |
| 保持 | Keep | 维持物体在某状态 |
| 分离 | Separate | 将物体分开/拆分 |
| 舀 | Scoop | 从容器底部用工具舀起 |
| 按压 | Press | 按按钮、压面团、压平物体 |
| 旋转/重定向 | Rotate | KAIST Nonprehensile数据集核心任务 |
| 搅拌 | Stir | 烹饪场景常见，圆周运动 |
| 切/剁 | Cut | 食材处理的核心动作 |
| 拿取 | Take | 从某位置拿起物体或从他人手中接过（与 Pick 的区别：Take 更通用，含接收） |
| 清洗 | Wash | 用水或清洁剂冲洗物体表面以去除污渍 |
| 翻转 | Flip | 将物体翻面或翻转方向（如煎饼翻面、翻书） |
| 混合 | Mix | 将多种物料搅匀融合成均质混合物 |
| 转动 | Turn | 将物体或部件绕轴转动（如方向盘、把手） |
| 移除 | Remove | 取下或移走物体（如移除盖子、贴纸） |
| 投掷 | Throw | 将物体抛出至目标方向或位置 |
| 擦干/烘干 | Dry | 通过擦拭或加热去除物体表面水分 |
| 摇晃 | Shake | 反复晃动容器或物体（如摇匀饮品） |
| 挤压 | Squeeze | 挤压软容器使内容物挤出（如挤牙膏、挤瓶） |
| 调整 | Adjust | 微调物体位置/姿态/参数至目标状态 |
| 剥/去皮 | Peel | 剥除外皮、贴膜或包装层（如水果削皮） |
| 清空 | Empty | 将容器中的内容物全部倒出或取出 |
| 检查 | Check | 视觉或触觉确认物体状态/数量/位置 |
| 刮 | Scrape | 用工具刮除表面附着物（如刮鱼鳞、刮油漆） |
| 填充/装满 | Fill | 向容器中加入物质至预定容量 |
| 涂抹/施加 | Apply | 在表面均匀涂抹物质或施加力/压力 |
| 折叠 | Fold | 折叠柔性物体（与 #13 重复，可合并） |
| 擦洗 | Scrub | 用刷子或粗糙物用力擦洗表面以去污 |
| 弄碎/打破 | Break | 施加外力使物体破裂、断开或分块 |
| 拉 | Pull | 对物体施加方向性拉力（与 Drag 区别：Pull 不要求沿表面） |
| 轻拍 | Pat | 用手或工具轻拍物体表面（如拍打灰尘） |
| 抛举 | Loft | 将物体向上轻抛或托举 |
| 握持 | Hold | 稳定握住物体维持其位姿不脱落 |
| 进食 | Eat | 将食物送入口中 |
| 包裹 | Wrap | 用包装材料包裹物体（如包礼物、裹保鲜膜） |
| 过滤 | Filter | 通过滤网或筛分离固液混合物 |
| 注视/观察 | Look | 视觉注视目标并保持关注 |
| 展开 | Unroll | 将卷起的柔性物体平铺展开（如卷尺、瑜伽垫） |
| 分拣 | Sort | 按属性将物体分类摆放 |
| 悬挂 | Hang | 将物体挂到挂钩、横杆或衣架上 |
| 撒 | Sprinkle | 均匀撒布粉末、颗粒或液滴 |
| 撕开 | Rip | 徒手或用工具撕裂物体（与 Tear 同义） |
| 喷洒 | Spray | 通过喷雾器喷洒液体或气体 |
| 烹饪 | Cook | 通过加热、炒、煮、烤等方式加工食材 |
| 添加 | Add | 向容器或现有物料中加入新成分 |
| 压碎 | Crush | 通过外力将物体压碎或碾碎 |
| 滚动/卷起 | Roll | 使物体滚动，或将柔性物卷成卷状 |
| 搜寻 | Search | 在场景中寻找指定目标 |
| 揉捏 | Knead | 反复揉搓塑形（如揉面、捏橡皮泥） |
| 拉伸 | Stretch | 对柔性物体两端施力使其延展 |
| 分割 | Divide | 将一整体分成多份 |
| 摆放/设定 | Set | 将物体放置到指定位置或将设备调到指定状态 |
| 触觉感知 | Feel | 通过触觉感知物体材质/温度/形态 |
| 摩擦 | Rub | 来回摩擦表面（如搓手、擦拭） |
| 浸泡 | Soak | 将物体浸入液体中保持一定时间 |
| 刷 | Brush | 用刷子涂抹、清扫或上色 |
| 削尖/磨利 | Sharpen | 使工具或铅笔尖端变锋利 |
| 滑动 | Slide | 使物体沿表面滑动（与 #6 重复，可合并） |
| 饮用 | Drink | 将容器内液体送入口中 |
| 浇水 | Water | 向植物或表面浇灌水 |
| 聚集 | Gather | 将分散物体归拢到一起 |
| 附着/粘附 | Attach | 将物体粘贴或固定到另一物体上 |
| 穿戴 | Wear | 穿戴衣物、护具或装饰物 |
| 调低 | Turn Down | 将旋钮或滑块调向较低档位（音量/温度等） |
| 涂层 | Coat | 在表面均匀涂上一层物质（如上釉、刷油） |
| 切换 | Transition | 状态或步骤之间的转换 |
| 测量 | Measure | 用工具测量长度/重量/容量等数值 |
| 调高 | Increase | 将旋钮或参数调向较高档位 |
| 旋出 | Unscrew | 逆向旋转使螺纹件松出 |
| 等待 | Wait | 保持静止等待状态变化或计时结束 |
| 下降 | Lower | 将物体沿垂直方向降下 |
| 塑形 | Form | 将柔性材料塑造成特定形状 |
| 嗅闻 | Smell | 通过气味感知物体属性 |
| 使用 | Use | 使用工具完成特定任务（高层动作） |
| 擦丝/磨碎 | Grate | 用擦丝器将食材擦成丝或粉末 |
| 旋入 | Screw | 正向旋转使螺纹件拧入 |
| 释放 | Let Go | 松开抓握使物体脱离末端执行器（与 Drop 同义） |
| 完成 | Finish | 标志一次操作流程结束 |
| 戳/刺 | Stab | 用尖锐物体刺入目标（如叉子取食） |
| 盛装 | Serve | 把食物或液体盛入器皿 |
| 揭开 | Uncover | 揭开盖子、布罩或覆盖物 |
| 拆封 | Unwrap | 拆开包装或封口 |
| 选择 | Choose | 从多个候选中选取目标 |
| 锁定 | Lock | 通过钥匙、密码或机械装置上锁 |
| 压平 | Flatten | 使物体变平整无凸起 |
| 切换 | Switch | 切换状态、模式或位置 |
| 携带 | Carry | 抱持或托举物体移动（与 Move/Transport 相关） |
| 调味 | Season | 向食物添加调味料 |
| 解锁 | Unlock | 通过钥匙、密码或机械装置解锁 |
| 准备 | Prepare | 为后续操作做物料/工具准备 |
| 烘烤 | Bake | 通过烤箱加热烹饪食物 |
| 标记 | Mark | 在物体上做标识（笔标、贴纸） |
| 弯曲 | Bend | 使刚性细长物体产生弯折 |
| 解冻 | Unfreeze | 将冷冻物加热至常温状态 |
| 抓握 | Grasp | 紧握物体使其牢固（与 #1 抓取 强相关） |
| 捏 | Pinch | 用拇指与食指捏起小型物体 |
| 交接 | Hand Over | 把物体从一只手交到另一只手或人手 |
| 拧紧 | Tighten | 拧紧螺丝、瓶盖或紧固件 |
| 撕裂 | Tear | 徒手或用工具撕裂物体（与 Rip 同义） |
| 缝纫 | Sew | 用针线缝合织物或材料 |
| 研磨 | Grind | 研磨成粉或打磨表面 |
| 系结 | Tie | 用绳带打结固定 |
| 读取 | Read | 识读文字、仪表或屏幕数值 |

# 已知环境标签如下，抽取多个对应的领域、场景、子场景、任务，一串有从属关系的标签用“-”连接（如：家居服务-卧室-整理-整理缝纫用品）：
| L1 领域 | L2 场景 | L3 子场景 | L4 任务 |
| :--- | :--- | :--- | :--- |
| 家居服务 | 阳台 | 生活操作 | 解鞋带 |
| 家居服务 | 卫生间 | 清洁 | 清洁马桶 |
| 家居服务 | 卫生间 | 整理 | 整理浴巾 |
| 家居服务 | 卫生间 | 整理 | 整理洗手台 |
| 家居服务 | 卫生间 | 整理 | 整理护肤品 |
| 家居服务 | 卫生间 | 垃圾清理 | 收集垃圾 |
| 家居服务 | 卧室 | 衣物整理 | 折叠收纳衣物 |
| 家居服务 | 卧室 | 衣物整理 | 折叠收纳小件衣物 |
| 家居服务 | 卧室 | 衣物整理 | 折叠衣物 |
| 家居服务 | 卧室 | 拉开窗帘 | 拉上窗帘 |
| 家居服务 | 卧室 | 拉开窗帘 | 拉开窗帘 |
| 家居服务 | 卧室 | 拉开窗帘 | 打开窗帘 |
| 家居服务 | 卧室 | 生活操作 | 皮带扣佩戴收纳 |
| 家居服务 | 卧室 | 生活操作 | 换床单 |
| 家居服务 | 卧室 | 生活操作 | 叠被子 |
| 家居服务 | 卧室 | 生活操作 | 睡前准备 |
| 家居服务 | 卧室 | 生活操作 | 晾挂衣物 |
| 家居服务 | 卧室 | 生活操作 | 粘毛器去毛 |
| 家居服务 | 卧室 | 生活操作 | 铺床 |
| 家居服务 | 卧室 | 生活操作 | 手工缝补衣物 |
| 家居服务 | 卧室 | 生活操作 | 更换粘毛器替芯 |
| 家居服务 | 卧室 | 生活操作 | 开灯 |
| 家居服务 | 卧室 | 整理 | 折叠收纳小件衣物 |
| 家居服务 | 卧室 | 整理 | 整理缝纫用品 |
| 家居服务 | 卧室 | 整理 | 整理充电线 |
| 家居服务 | 卧室 | 整理 | 整理床头柜 |
| 家居服务 | 卧室 | 整理 | 整理缝纫用品 |
| 家居服务 | 卧室 | 整理 | 整理桌面 |
| 家居服务 | 卧室 | 整理 | 整理充电线 |
| 家居服务 | 卧室 | 整理 | 将衣物放入抽屉 |
| 家居服务 | 卧室 | 整理 | 将领带收纳入收纳盒 |
| 家居服务 | 卧室 | 整理 | 整理抽屉 |
| 家居服务 | 卧室 | 整理 | 打开抽屉放置物品 |
| 家居服务 | 卧室 | 其他 | 缝纫工具组装 |
| 家居服务 | 餐厅 | 清洁 | 清洁桌子 |
| 家居服务 | 餐厅 | 其他 | 摆放餐具 |
| 家居服务 | 玄关 | 生活操作 | 换鞋 |
| 家居服务 | 玄关 | 生活操作 | 晾挂衣物 |
| 家居服务 | 玄关 | 生活操作 | 存放雨伞 |
| 家居服务 | 厨房 | 烹饪与厨房 | 洗碗 |
| 家居服务 | 厨房 | 烹饪与厨房 | 切食物 |
| 家居服务 | 厨房 | 烹饪与厨房 | 炒菜 |
| 家居服务 | 厨房 | 烹饪与厨房 | 备菜 |
| 家居服务 | 厨房 | 烹饪与厨房 | 洗食物 |
| 家居服务 | 厨房 | 厨房清洁 | 清洁冰箱 |
| 家居服务 | 厨房 | 厨房清洁 | 清洁厨房地面 |
| 家居服务 | 厨房 | 生活操作 | 微波加热食物 |
| 家居服务 | 厨房 | 整理 | 整理食物 |
| 家居服务 | 厨房 | 整理 | 整理调料 |
| 家居服务 | 厨房 | 整理 | 整理油烟机 |
| 家居服务 | 厨房 | 整理 | 整理碗盘 |
| 家居服务 | 厨房 | 整理 | 整理灶台 |
| 家居服务 | 厨房 | 整理 | 整理桌面 |
| 家居服务 | 厨房 | 整理 | 整理杯子 |
| 家居服务 | 厨房 | 整理 | 整理餐具 |
| 家居服务 | 厨房 | 整理 | 冷藏存放剩菜 |
| 家居服务 | 厨房 | 垃圾清理 | 收集垃圾 |
| 家居服务 | 厨房 | 垃圾清理 | 清空垃圾桶 |
| 家居服务 | 图书馆 | 日常工作 | 日常工作 |
| 家居服务 | 客厅 | 垃圾清理 | 收集垃圾 |
| 家居服务 | 客厅 | 清洁 | 扫地 |
| 家居服务 | 客厅 | 衣物整理 | 折叠收纳小件衣物 |
| 家居服务 | 客厅 | 衣物整理 | 熨烫衣物 |
| 家居服务 | 客厅 | 家庭清洁 | 擦窗户 |
| 家居服务 | 客厅 | 家庭清洁 | 清空烟灰缸并归位 |
| 家居服务 | 客厅 | 家庭清洁 | 扫地 |
| 家居服务 | 客厅 | 家庭清洁 | 洗床单 |
| 家居服务 | 客厅 | 家庭清洁 | 擦拭家具 |
| 家居服务 | 客厅 | 家庭清洁 | 擦拭椅子 |
| 家居服务 | 客厅 | 生活操作 | 连接电视线缆 |
| 家居服务 | 客厅 | 生活操作 | 拉开窗帘 |
| 家居服务 | 客厅 | 生活操作 | 将照片放入相册 |
| 家居服务 | 客厅 | 生活操作 | 安装平板保护壳 |
| 家居服务 | 客厅 | 生活操作 | 泡茶 |
| 家居服务 | 客厅 | 生活操作 | 开箱 |
| 家居服务 | 客厅 | 生活操作 | 整理零食 |
| 家居服务 | 客厅 | 生活操作 | 整理毛线球 |
| 家居服务 | 客厅 | 生活操作 | 安装手机壳 |
| 家居服务 | 客厅 | 生活操作 | 餐前准备 |
| 家居服务 | 客厅 | 生活操作 | 更换遥控器电池 |
| 家居服务 | 客厅 | 生活操作 | 换花瓶水 |
| 家居服务 | 客厅 | 生活操作 | 退包裹 |
| 家居服务 | 客厅 | 生活操作 | 密封打开的零食袋 |
| 家居服务 | 客厅 | 生活操作 | 穿工牌挂绳 |
| 家居服务 | 客厅 | 生活操作 | 系窗帘绑带 |
| 家居服务 | 客厅 | 生活操作 | 浇花 |
| 家居服务 | 客厅 | 生活操作 | 用气泡膜包裹易碎品 |
| 家居服务 | 客厅 | 整理 | 对齐餐椅和餐桌 |
| 家居服务 | 客厅 | 整理 | 摆放装饰品 |
| 家居服务 | 客厅 | 整理 | 填充茶叶罐 |
| 家居服务 | 客厅 | 整理 | 折叠收纳小件衣物 |
| 家居服务 | 客厅 | 整理 | 整理线缆 |
| 家居服务 | 客厅 | 整理 | 整理衣架 |
| 家居服务 | 客厅 | 整理 | 将物品整理入抽屉 |
| 家居服务 | 客厅 | 整理 | 整理药品 |
| 家居服务 | 客厅 | 整理 | 整理碗盘 |
| 家居服务 | 客厅 | 整理 | 整理软物品 |
| 家居服务 | 客厅 | 整理 | 整理桌面 |
| 家居服务 | 客厅 | 整理 | 整理充电线 |
| 家居服务 | 客厅 | 整理 | 整理鞋柜 |
| 家居服务 | 客厅 | 整理 | 整理玩具 |
| 家居服务 | 客厅 | 整理 | 收拾行李 |
| 家居服务 | 客厅 | 整理 | 收纳牌/麻将 |
| 家居服务 | 客厅 | 整理 | 整理书桌 |
| 家居服务 | 客厅 | 整理 | 整理抽屉 |
| 家居服务 | 客厅 | 整理 | 整理沙发 |
| 家居服务 | 客厅 | 其他 | 缝纫工具组装 |
| 家居服务 | 客厅 | 其他 | 插花 |
| 家居服务 | 客厅 | 其他 | 换桌布 |
| 家居服务 | 客厅 | 其他 | 开关抽屉 |
| 家居服务 | 客厅 | 其他 | 倒一杯水 |
| 家居服务 | 客厅 | 其他 | 拆开包裹 |
| 家居服务 | 客厅 | 鞋子处理 | 清洁鞋子 |
| 家居服务 | 客厅 | 鞋子处理 | 系鞋带 |
| 家居服务 | 客厅 | 鞋子处理 | 整理鞋柜 |
| 家居服务 | 客厅 | 污渍清理 | 桌面清理 |
| 家居服务 | 客厅 | 垃圾清理 | 清空垃圾桶 |
| 家居服务 | 其他 | 拆包裹 | 剪封条 |
| 家居服务 | 其他 | 其他 | 其他 |
| 家居服务 | 庭院 | 日常工作 | 清洁鞋子 |
| 家居服务 | 庭院 | 日常工作 | 浇花 |
| 家居服务 | 随机 | 日常工作 | 日常工作 |
| 家居服务 | 书房 | 生活操作 | 补充自动铅笔芯 |
| 家居服务 | 书房 | 整理 | 清洁键盘 |
| 家居服务 | 书房 | 整理 | 整理桌面 |
| 家居服务 | 书房 | 整理 | 将书放入硬封套 |
| 家居服务 | 卫生间 | 生活操作 | 整理洗手台 |
| 家居服务 | 卫生间 | 生活操作 | 更换电动剃须刀头 |
| 家居服务 | 卫生间 | 厕所清洁 | 收集垃圾 |
| 工业 | 服装厂 | 其他 | 日常工作 |
| 工业 | 代工厂 | 整理 | 整理桌面 |
| 工业 | 电子厂 | 装配线 | 日常工作 |
| 工业 | 电子厂 | 质检线 | 日常工作 |
| 工业 | 农场 | 采摘 | 日常工作 |
| 工业 | 手工厂 | 整理 | 整理 |
| 工业 | 实验室 | 其他 | 打扫房间 |
| 工业 | 实验室 | 其他 | 清洁设备 |
| 工业 | 物流 | 操作 | 分拣 |
| 工业 | 物流 | 分拣打包 | 日常工作 |
| 工业 | 物流 | 仓储码垛 | 日常工作 |
| 工业 | 物流 | 仓库拣选 | 日常工作 |
| 工业 | 医疗器械厂 | 装配线 | 管道 |
| 工业 | 塑料厂 | 清洁线 | 日常工作 |
| 工业 | 塑料厂 | 日常工作 | 贴标签 |
| 工业 | 塑料厂 | 日常工作 | 检验工厂物料 |
| 工业 | 塑料厂 | 日常工作 | 分拣物料 |
| 工业 | 塑料厂 | 日常工作 | 擦拭工厂物料 |
| 工业 | 塑料厂 | 整理 | 整理 |
| 农业 | 种植 | 种植 | 日常工作 |
| 农业 | 农场 | 喂养 | 日常工作 |
| 农业 | 农场 | 工作 | 清理 |
| 农业 | 农场 | 工作 | 日常工作 |
| 农业 | 农场 | 工作 | 喂养动物 |
| 农业 | 农场 | 工作 | 采摘 |
| 农业 | 农场 | 工作 | 除草 |
| 办公 | 会议室 | 日常工作 | 日常工作 |
| 办公 | 会议室 | 整理 | 整理会议室 |
| 办公 | 办公室 | 整理 | 日常工作 |
| 办公 | 办公室 | 整理 | 物品收纳 |
| 办公 | 办公室 | 整理 | 擦拭物品 |
| 办公 | 办公室 | 整理 | 整理桌面 |
| 商业 | 汽车与交通 | 汽车修理店 | 日常工作 |
| 商业 | 烘焙店 | 日常工作 | 日常工作 |
| 商业 | 理发店 | 日常工作 | 日常工作 |
| 商业 | 美容个护 | 理发店 | 日常工作 |
| 商业 | 美容个护 | 美容院 | 日常工作 |
| 商业 | 美容个护 | 美甲店 | 日常工作 |
| 商业 | 台球室 | 日常工作 | 日常工作 |
| 商业 | 台球室 | 日常工作 | 摆球 |
| 商业 | 书店 | 整理 | 日常工作 |
| 商业 | 建筑五金 | 公共建筑装修 | 日常工作 |
| 商业 | 棋牌室 | 日常工作 | 日常工作 |
| 商业 | 棋牌室 | 日常工作 | 上茶饮 |
| 商业 | 棋室 | 日常工作 | 日常工作 |
| 商业 | 服装店 | 整理 | 整理 |
| 商业 | 咖啡店 | 制作咖啡 | 制作咖啡 |
| 商业 | 咖啡店 | 整理 | 整理盘子 |
| 商业 | 便利店 | 整理 | 日常工作 |
| 商业 | 创意工坊 | 手工编织 | 日常工作 |
| 商业 | 教育培训 | 书法 | 日常工作 |
| 商业 | 教育培训 | 棋室 | 日常工作 |
| 商业 | 教育培训 | 音乐 | 日常工作 |
| 商业 | 时装 | 服装店 | 日常工作 |
| 商业 | 花店 | 日常工作 | 日常工作 |
| 商业 | 水果店 | 日常工作 | 日常工作 |
| 商业 | 医疗健康 | 医美 | 日常工作 |
| 商业 | 医院 | 诊所 | 日常工作 |
| 商业 | 医院 | 牙科 | 日常工作 |
| 商业 | 酒店 | 公寓酒店 | 日常工作 |
| 商业 | 酒店 | 酒店客房 | 换床单 |
| 商业 | 酒店 | 酒店客房 | 清洁水槽 |
| 商业 | 酒店 | 酒店客房 | 日常工作 |
| 商业 | 酒店 | 酒店客房 | 铺床 |
| 商业 | 实验室 | 日常工作 | 日常工作 |
| 商业 | 生活服务 | 裁缝店 | 日常工作 |
| 商业 | 生活服务 | 干洗店 | 日常工作 |
| 商业 | 生活服务 | 驿站 | 日常工作 |
| 商业 | 驿站 | 整理 | 日常工作 |
| 商业 | 驿站 | 快递存放 | 存放包裹 |
| 商业 | 宠物店 | 日常工作 | 日常工作 |
| 商业 | 药店 | 整理 | 日常工作 |
| 商业 | 药店 | 整理 | 上架 |
| 商业 | 琴房 | 日常工作 | 日常工作 |
| 商业 | 整形医院 | 日常工作 | 日常工作 |
| 商业 | 维修服务 | 数码电子维修 | 日常工作 |
| 商业 | 维修服务 | 皮具维修店 | 日常工作 |
| 商业 | 餐厅 | 后厨 | 日常工作 |
| 商业 | 餐厅 | 烘焙店 | 日常工作 |
| 商业 | 餐厅 | 中餐厅 | 日常工作 |
| 商业 | 餐厅 | 咖啡店 | 日常工作 |
| 商业 | 餐厅 | 快餐店 | 日常工作 |
| 商业 | 餐厅 | 夜市 | 日常工作 |
| 商业 | 餐厅 | 整理 | 整理盘子 |
| 商业 | 餐厅 | 餐厅大堂 | 服务 |
| 商业 | 餐厅 | 小吃轻食 | 日常工作 |
| 商业 | 零售商业 | 书店 | 日常工作 |
| 商业 | 零售商业 | 花店 | 日常工作 |
| 商业 | 零售商业 | 水果店 | 日常工作 |
| 商业 | 零售商业 | 眼镜店 | 日常工作 |
| 商业 | 零售商业 | 鞋店 | 日常工作 |
| 商业 | 零售商业 | 超市 | 日常工作 |
| 商业 | 运动休闲 | 健身房 | 日常工作 |
| 商业 | 超市 | 整理 | 日常工作 |
| 商业 | 超市 | 整理 | 打包称重 |
| 商业 | 超市 | 整理 | 糕点制作 |
| 商业 | 超市 | 整理 | 上架 |
| 商业 | 超市 | 整理 | 货架管理 |
| 商业 | 超市 | 收银 | 收银结算 |
| 商业 | 寿司店 | 日常工作 | 日常工作 |
| 商业 | 瑜伽馆 | 日常工作 | 日常工作 |
| 户外 | 运动 | 玩球 | 投篮 |
| 户外 | 运动 | 玩球 | 踢球 |
| 户外 | 运动 | 玩球 | 接球 |
| 户外 | 运动 | 跑步 | 直线跑步 |
| 户外 | 运动 | 跑步 | 变向跑步 |
| 户外 | 运动 | 跑步 | 越障跑步 |
| 户外 | 运动 | 骑行 | 平路骑行 |
| 户外 | 运动 | 骑行 | 上下坡骑行 |
| 户外 | 导航 | 路径规划 | 室外路径规划 |
| 户外 | 导航 | 路径规划 | 动态重规划 |
| 户外 | 导航 | 避障 | 行人避障 |
| 户外 | 导航 | 避障 | 车辆避障 |
| 户外 | 导航 | 避障 | 低矮障碍跨越 |
| 户外 | 导航 | 定位 | GNSS定位 |
| 户外 | 导航 | 定位 | 视觉SLAM |
| 户外 | 导航 | 跟随 | 人员跟随 |
| 户外 | 导航 | 跟随 | 车辆跟随 |
| 户外 | 巡逻 | 园区巡逻 | 固定路线巡逻 |
| 户外 | 巡逻 | 园区巡逻 | 随机点位巡逻 |
| 户外 | 巡逻 | 安防巡查 | 人员身份核验 |
| 户外 | 巡逻 | 安防巡查 | 可疑物品识别 |
| 户外 | 巡逻 | 异常报警 | 入侵检测 |
| 户外 | 巡逻 | 异常报警 | 火情烟雾识别 |
| 户外 | 巡逻 | 夜间巡查 | 红外巡检 |
| 户外 | 巡逻 | 夜间巡查 | 低光照导航 |
| 户外 | 配送 | 末端配送 | 取件揽收 |
| 户外 | 配送 | 末端配送 | 送达签收 |
| 户外 | 配送 | 楼宇配送 | 电梯交互 |
| 户外 | 配送 | 楼宇配送 | 门禁通行 |
| 户外 | 配送 | 园区配送 | 跨楼栋配送 |
| 户外 | 配送 | 园区配送 | 室外路口通过 |
| 户外 | 配送 | 物品交接 | 人手交接 |
| 户外 | 配送 | 物品交接 | 寄存柜投递 |
| 特种作业 | 消防辅助 | 火场侦查 | 热成像探测 |
| 特种作业 | 消防辅助 | 火场侦查 | 被困人员搜寻 |
| 特种作业 | 消防辅助 | 水带敷设 | 水带铺设 |
| 特种作业 | 消防辅助 | 水带敷设 | 水带连接 |
| 特种作业 | 消防辅助 | 破拆辅助 | 门窗破拆 |
| 特种作业 | 消防辅助 | 破拆辅助 | 障碍清除 |
| 特种作业 | 消防辅助 | 人员搜救 | 担架搬运 |
| 特种作业 | 消防辅助 | 人员搜救 | 伤员转移 |
| 特种作业 | 矿山救援 | 井下巡检 | 巷道巡检 |
| 特种作业 | 矿山救援 | 井下巡检 | 支护检查 |
| 特种作业 | 矿山救援 | 有毒气体检测 | 瓦斯浓度采样 |
| 特种作业 | 矿山救援 | 有毒气体检测 | 一氧化碳监测 |
| 特种作业 | 矿山救援 | 被困人员搜寻 | 生命探测 |
| 特种作业 | 矿山救援 | 被困人员搜寻 | 通信中继 |
| 特种作业 | 矿山救援 | 物资输送 | 应急物资运送 |
| 特种作业 | 矿山救援 | 物资输送 | 救援工具递送 |
| 特种作业 | 核电检修 | 反应堆周边巡检 | 设备状态巡视 |
| 特种作业 | 核电检修 | 反应堆周边巡检 | 温度巡检 |
| 特种作业 | 核电检修 | 辐射监测 | 剂量率测量 |
| 特种作业 | 核电检修 | 辐射监测 | 污染区采样 |
| 特种作业 | 核电检修 | 阀门操作 | 开关阀门 |
| 特种作业 | 核电检修 | 阀门操作 | 阀位记录 |
| 特种作业 | 核电检修 | 管道检查 | 焊缝探伤 |
| 特种作业 | 核电检修 | 管道检查 | 泄漏排查 |
| 特种作业 | 水下作业 | 水下检测 | 水下结构检测 |
| 特种作业 | 水下作业 | 水下检测 | 水质采样 |
| 特种作业 | 水下作业 | 船体检修 | 船底清污 |
| 特种作业 | 水下作业 | 船体检修 | 螺旋桨检查 |
| 特种作业 | 水下作业 | 水下打捞 | 沉物搜寻 |
| 特种作业 | 水下作业 | 水下打捞 | 吊点连接 |
| 特种作业 | 水下作业 | 管道巡检 | 管线跟踪 |
| 特种作业 | 水下作业 | 管道巡检 | 管道腐蚀检测 |
| 特种作业 | 高空作业 | 风电叶片巡检 | 叶片裂纹检测 |
| 特种作业 | 高空作业 | 风电叶片巡检 | 叶片表面清洁 |
| 特种作业 | 高空作业 | 电力杆塔巡检 | 绝缘子检查 |
| 特种作业 | 高空作业 | 电力杆塔巡检 | 导线缺陷识别 |
| 特种作业 | 高空作业 | 高空清洗 | 幕墙清洗 |
| 特种作业 | 高空作业 | 高空清洗 | 玻璃擦拭 |
| 特种作业 | 高空作业 | 外墙检测 | 空鼓检测 |
| 特种作业 | 高空作业 | 外墙检测 | 渗漏排查 |
| 特种作业 | 危化品处置 | 泄漏围堵 | 吸附材料铺设 |
| 特种作业 | 危化品处置 | 泄漏围堵 | 围堰构筑 |
| 特种作业 | 危化品处置 | 试剂搬运 | 危险品搬运 |
| 特种作业 | 危化品处置 | 试剂搬运 | 装卸入库 |
| 特种作业 | 危化品处置 | 容器封堵 | 泄漏点封堵 |
| 特种作业 | 危化品处置 | 容器封堵 | 阀门紧固 |
| 特种作业 | 危化品处置 | 污染物采样 | 液体采样 |
| 特种作业 | 危化品处置 | 污染物采样 | 气体采样 |
| 医疗健康 | 医疗康复 | 手术辅助 | 器械传递 |
| 医疗健康 | 医疗康复 | 手术辅助 | 术中影像辅助 |
| 医疗健康 | 医疗康复 | 手术辅助 | 吸引器操作 |
| 医疗健康 | 医疗康复 | 手术辅助 | 无菌区维护 |
| 医疗健康 | 医疗康复 | 康复训练 | 步态训练 |
| 医疗健康 | 医疗康复 | 康复训练 | 上肢康复 |
| 医疗健康 | 医疗康复 | 康复训练 | 平衡训练 |
| 医疗健康 | 医疗康复 | 康复训练 | 认知训练 |
| 医疗健康 | 医疗康复 | 护理辅助 | 翻身辅助 |
| 医疗健康 | 医疗康复 | 护理辅助 | 体征监测 |
| 医疗健康 | 医疗康复 | 护理辅助 | 导管护理 |
| 医疗健康 | 医疗康复 | 护理辅助 | 伤口换药 |
| 医疗健康 | 医疗康复 | 辅助诊疗 | 采血辅助 |
| 医疗健康 | 医疗康复 | 辅助诊疗 | B超引导 |
| 医疗健康 | 医疗康复 | 辅助诊疗 | 听诊辅助 |
| 医疗健康 | 医疗康复 | 辅助诊疗 | 标本采集 |
| 医疗健康 | 医疗康复 | 药品管理 | 配药 |
| 医疗健康 | 医疗康复 | 药品管理 | 发药 |
| 医疗健康 | 医疗康复 | 药品管理 | 药品盘点 |
| 医疗健康 | 医疗康复 | 药品管理 | 取药入库 |
| 医疗健康 | 养老助残 | 助行 | 搀扶站立 |
| 医疗健康 | 养老助残 | 助行 | 上下楼梯辅助 |
| 医疗健康 | 养老助残 | 助行 | 轮椅推行 |
| 医疗健康 | 养老助残 | 助行 | 步行陪伴 |
| 医疗健康 | 养老助残 | 助浴 | 洗澡辅助 |
| 医疗健康 | 养老助残 | 助浴 | 擦身护理 |
| 医疗健康 | 养老助残 | 助浴 | 洗头辅助 |
| 医疗健康 | 养老助残 | 助浴 | 口腔清洁 |
| 医疗健康 | 养老助残 | 物品递送 | 取餐递送 |
| 医疗健康 | 养老助残 | 物品递送 | 取药递送 |
| 医疗健康 | 养老助残 | 物品递送 | 取水递送 |
| 医疗健康 | 养老助残 | 物品递送 | 取衣递送 |
| 医疗健康 | 养老助残 | 情感陪护 | 谈话陪伴 |
| 医疗健康 | 养老助残 | 情感陪护 | 读报朗读 |
| 医疗健康 | 养老助残 | 情感陪护 | 视频通话辅助 |
| 医疗健康 | 养老助残 | 情感陪护 | 娱乐互动 |
| 建筑/基建 | 测量放线 | 全站仪测量 | 坐标采集 |
| 建筑/基建 | 测量放线 | 全站仪测量 | 点位放样 |
| 建筑/基建 | 测量放线 | 水平校核 | 楼面找平 |
| 建筑/基建 | 测量放线 | 水平校核 | 标高传递 |
| 建筑/基建 | 测量放线 | 边线标记 | 墙体边线放样 |
| 建筑/基建 | 测量放线 | 边线标记 | 门窗洞口标记 |
| 建筑/基建 | 测量放线 | 标高放样 | 柱顶标高 |
| 建筑/基建 | 测量放线 | 标高放样 | 地坪标高 |
| 建筑/基建 | 材料配送 | 钢筋搬运 | 钢筋上料 |
| 建筑/基建 | 材料配送 | 钢筋搬运 | 钢筋摆放 |
| 建筑/基建 | 材料配送 | 砂石输送 | 砂石入料 |
| 建筑/基建 | 材料配送 | 砂石输送 | 料斗装载 |
| 建筑/基建 | 材料配送 | 工具递送 | 工具取送 |
| 建筑/基建 | 材料配送 | 工具递送 | 工具归位 |
| 建筑/基建 | 材料配送 | 楼层运料 | 楼层垂直运输 |
| 建筑/基建 | 材料配送 | 楼层运料 | 水平转运 |
| 建筑/基建 | 砌筑浇筑 | 砌砖 | 上砖 |
| 建筑/基建 | 砌筑浇筑 | 砌砖 | 挂线砌筑 |
| 建筑/基建 | 砌筑浇筑 | 抹灰 | 墙面打底 |
| 建筑/基建 | 砌筑浇筑 | 抹灰 | 收光抹面 |
| 建筑/基建 | 砌筑浇筑 | 混凝土浇筑 | 布料浇筑 |
| 建筑/基建 | 砌筑浇筑 | 混凝土浇筑 | 混凝土摊铺 |
| 建筑/基建 | 砌筑浇筑 | 振捣 | 插入式振捣 |
| 建筑/基建 | 砌筑浇筑 | 振捣 | 平板振捣 |
| 建筑/基建 | 装饰装修 | 刮腻子 | 满刮腻子 |
| 建筑/基建 | 装饰装修 | 刮腻子 | 阴阳角处理 |
| 建筑/基建 | 装饰装修 | 刷漆 | 滚涂面漆 |
| 建筑/基建 | 装饰装修 | 刷漆 | 喷涂 |
| 建筑/基建 | 装饰装修 | 贴瓷砖 | 铺贴墙砖 |
| 建筑/基建 | 装饰装修 | 贴瓷砖 | 铺贴地砖 |
| 建筑/基建 | 装饰装修 | 铺地板 | 木地板铺装 |
| 建筑/基建 | 装饰装修 | 铺地板 | 地板收边 |
| 建筑/基建 | 巡检维护 | 结构巡检 | 梁柱外观检查 |
| 建筑/基建 | 巡检维护 | 结构巡检 | 沉降观测 |
| 建筑/基建 | 巡检维护 | 裂缝检测 | 裂缝宽度测量 |
| 建筑/基建 | 巡检维护 | 裂缝检测 | 裂缝走向标记 |
| 建筑/基建 | 巡检维护 | 管线巡查 | 水电管线检查 |
| 建筑/基建 | 巡检维护 | 管线巡查 | 燃气管线巡检 |
| 建筑/基建 | 巡检维护 | 隐患排查 | 安全隐患识别 |
| 建筑/基建 | 巡检维护 | 隐患排查 | 消防设施核查 |
| 公共服务 | 政务大厅 | 取号叫号 | 叫号引导 |
| 公共服务 | 政务大厅 | 取号叫号 | 取号机操作 |
| 公共服务 | 政务大厅 | 表单递交 | 材料收取 |
| 公共服务 | 政务大厅 | 表单递交 | 签字盖章 |
| 公共服务 | 政务大厅 | 证件核验 | 证件扫描 |
| 公共服务 | 政务大厅 | 证件核验 | 身份比对 |
| 公共服务 | 政务大厅 | 咨询引导 | 业务问询 |
| 公共服务 | 政务大厅 | 咨询引导 | 动线引导 |
| 公共服务 | 银行网点 | 柜台业务 | 现金交接 |
| 公共服务 | 银行网点 | 柜台业务 | 回单递送 |
| 公共服务 | 银行网点 | ATM协助 | 密码键盘引导 |
| 公共服务 | 银行网点 | ATM协助 | 卡券取放 |
| 公共服务 | 银行网点 | 理财咨询 | 资料发放 |
| 公共服务 | 银行网点 | 理财咨询 | 签约引导 |
| 公共服务 | 银行网点 | 大堂引导 | 客户接待 |
| 公共服务 | 银行网点 | 大堂引导 | 排队疏导 |
| 公共服务 | 邮政网点 | 收寄包裹 | 包裹称重 |
| 公共服务 | 邮政网点 | 收寄包裹 | 面单粘贴 |
| 公共服务 | 邮政网点 | 邮票/印章 | 邮票粘贴 |
| 公共服务 | 邮政网点 | 邮票/印章 | 邮戳盖印 |
| 公共服务 | 邮政网点 | 信件投递 | 分拣投箱 |
| 公共服务 | 邮政网点 | 信件投递 | 挂号签收 |
| 公共服务 | 社区服务中心 | 老人助餐 | 送餐入户 |
| 公共服务 | 社区服务中心 | 老人助餐 | 餐盘回收 |
| 公共服务 | 社区服务中心 | 事项受理 | 居住证办理 |
| 公共服务 | 社区服务中心 | 事项受理 | 社保咨询 |
| 公共服务 | 社区服务中心 | 活动组织 | 物料布置 |
| 公共服务 | 社区服务中心 | 活动组织 | 签到引导 |
| 公共服务 | 图书馆 | 借还书 | 借书扫码 |
| 公共服务 | 图书馆 | 借还书 | 还书归库 |
| 公共服务 | 图书馆 | 上架理书 | 按号上架 |
| 公共服务 | 图书馆 | 上架理书 | 排齐整列 |
| 公共服务 | 图书馆 | 查询引导 | 检索辅助 |
| 公共服务 | 图书馆 | 查询引导 | 取书指引 |
| 公共服务 | 博物馆 | 展品讲解 | 语音讲解 |
| 公共服务 | 博物馆 | 展品讲解 | 多语言导览 |
| 公共服务 | 博物馆 | 动线引导 | 分流疏导 |
| 公共服务 | 博物馆 | 动线引导 | 展厅引导 |
| 公共服务 | 博物馆 | 票务核验 | 门票扫码 |
| 公共服务 | 博物馆 | 票务核验 | 团队验证 |
| 交通枢纽 | 机场 | 值机引导 | 自助值机辅助 |
| 交通枢纽 | 机场 | 值机引导 | 行李托运 |
| 交通枢纽 | 机场 | 安检辅助 | 物品分类摆放 |
| 交通枢纽 | 机场 | 安检辅助 | 人身复检 |
| 交通枢纽 | 机场 | 登机引导 | 登机口引导 |
| 交通枢纽 | 机场 | 登机引导 | 老幼优先引导 |
| 交通枢纽 | 机场 | 行李搬运 | 推车协助 |
| 交通枢纽 | 机场 | 行李搬运 | 行李上下取 |
| 交通枢纽 | 高铁车站 | 检票引导 | 闸机刷证 |
| 交通枢纽 | 高铁车站 | 检票引导 | 人工通道引导 |
| 交通枢纽 | 高铁车站 | 咨询问询 | 车次问询 |
| 交通枢纽 | 高铁车站 | 咨询问询 | 失物招领 |
| 交通枢纽 | 高铁车站 | 候车陪伴 | 老幼陪同 |
| 交通枢纽 | 高铁车站 | 候车陪伴 | 座位引导 |
| 交通枢纽 | 地铁站 | 闸机引导 | 票卡帮扶 |
| 交通枢纽 | 地铁站 | 闸机引导 | 扫码进站 |
| 交通枢纽 | 地铁站 | 应急疏导 | 突发疏散 |
| 交通枢纽 | 地铁站 | 应急疏导 | 设备故障引导 |
| 交通枢纽 | 地铁站 | 清洁巡检 | 站台清洁 |
| 交通枢纽 | 地铁站 | 清洁巡检 | 电梯巡查 |
| 交通枢纽 | 港口码头 | 集装箱堆场 | 箱位核对 |
| 交通枢纽 | 港口码头 | 集装箱堆场 | 堆叠引导 |
| 交通枢纽 | 港口码头 | 装卸辅助 | 吊装信号指挥 |
| 交通枢纽 | 港口码头 | 装卸辅助 | 货物绑扎 |
| 交通枢纽 | 港口码头 | 车辆引导 | 集卡引导 |
| 交通枢纽 | 港口码头 | 车辆引导 | 出入闸口核验 |
| 交通枢纽 | 加油充电站 | 加油操作 | 加油枪取放 |
| 交通枢纽 | 加油充电站 | 加油操作 | 油箱盖开闭 |
| 交通枢纽 | 加油充电站 | 充电操作 | 充电枪插拔 |
| 交通枢纽 | 加油充电站 | 充电操作 | 充电口对位 |
| 交通枢纽 | 加油充电站 | 付款交互 | 扫码支付 |
| 交通枢纽 | 加油充电站 | 付款交互 | 小票递送 |
| 交通枢纽 | 加油充电站 | 设备清洁 | 枪头擦拭 |
| 交通枢纽 | 加油充电站 | 设备清洁 | 场地清扫 |
| 交通枢纽 | 停车场 | 引导停车 | 车位引导 |
| 交通枢纽 | 停车场 | 引导停车 | 倒车提示 |
| 交通枢纽 | 停车场 | 收费交互 | 岗亭收费 |
| 交通枢纽 | 停车场 | 收费交互 | 电子缴费 |
| 交通枢纽 | 停车场 | 车辆巡检 | 占道排查 |
| 交通枢纽 | 停车场 | 车辆巡检 | 车辆划线核对 |
| 文娱休闲 | 影院 | 检票引导 | 票务核验 |
| 文娱休闲 | 影院 | 检票引导 | 座位引导 |
| 文娱休闲 | 影院 | 清洁场地 | 影厅清扫 |
| 文娱休闲 | 影院 | 清洁场地 | 座椅整理 |
| 文娱休闲 | 影院 | 小吃饮料 | 爆米花制作 |
| 文娱休闲 | 影院 | 小吃饮料 | 饮料倒装 |
| 文娱休闲 | 剧场 | 检票引座 | 检票放行 |
| 文娱休闲 | 剧场 | 检票引座 | 引座入位 |
| 文娱休闲 | 剧场 | 节目单发放 | 入口发放 |
| 文娱休闲 | 剧场 | 节目单发放 | 签名册递送 |
| 文娱休闲 | 剧场 | 谢幕鲜花 | 献花递送 |
| 文娱休闲 | 剧场 | 谢幕鲜花 | 舞台清场 |
| 文娱休闲 | 游乐园 | 项目引导 | 排队引导 |
| 文娱休闲 | 游乐园 | 项目引导 | 安全带辅助 |
| 文娱休闲 | 游乐园 | 表演互动 | 吉祥物互动 |
| 文娱休闲 | 游乐园 | 表演互动 | 巡游表演 |
| 文娱休闲 | 游乐园 | 巡场清洁 | 垃圾收集 |
| 文娱休闲 | 游乐园 | 巡场清洁 | 地面冲洗 |
| 文娱休闲 | 展览会展 | 展品讲解 | 产品讲解 |
| 文娱休闲 | 展览会展 | 展品讲解 | 互动演示 |
| 文娱休闲 | 展览会展 | 流量疏导 | 动线引导 |
| 文娱休闲 | 展览会展 | 流量疏导 | 签到引导 |
| 文娱休闲 | 展览会展 | 礼品发放 | 礼品袋递送 |
| 文娱休闲 | 展览会展 | 礼品发放 | 抽奖互动 |
| 文娱休闲 | KTV酒吧 | 酒水服务 | 上酒倒酒 |
| 文娱休闲 | KTV酒吧 | 酒水服务 | 酒杯回收 |
| 文娱休闲 | KTV酒吧 | 点歌辅助 | 点歌机操作 |
| 文娱休闲 | KTV酒吧 | 点歌辅助 | 麦克风递送 |
| 文娱休闲 | KTV酒吧 | 收尾清洁 | 桌面清理 |
| 文娱休闲 | KTV酒吧 | 收尾清洁 | 包厢整理 |
| 文娱休闲 | 电竞馆 | 设备交付 | 外设交接 |
| 文娱休闲 | 电竞馆 | 设备交付 | 帐号登录辅助 |
| 文娱休闲 | 电竞馆 | 餐饮上桌 | 送餐到位 |
| 文娱休闲 | 电竞馆 | 餐饮上桌 | 餐盒回收 |
| 文娱休闲 | 电竞馆 | 外设维护 | 键鼠清洁 |
| 文娱休闲 | 电竞馆 | 外设维护 | 耳机消毒 |
| 能源电力 | 变电站 | 设备巡视 | 开关柜巡检 |
| 能源电力 | 变电站 | 设备巡视 | 变压器巡视 |
| 能源电力 | 变电站 | 表计抄录 | 电度表抄读 |
| 能源电力 | 变电站 | 表计抄录 | 油位记录 |
| 能源电力 | 变电站 | 红外测温 | 触点测温 |
| 能源电力 | 变电站 | 红外测温 | 热缺陷识别 |
| 能源电力 | 输电线路 | 线路巡视 | 导线巡检 |
| 能源电力 | 输电线路 | 线路巡视 | 塔基检查 |
| 能源电力 | 输电线路 | 绝缘子检查 | 污秽检测 |
| 能源电力 | 输电线路 | 绝缘子检查 | 破损识别 |
| 能源电力 | 输电线路 | 走廊清障 | 树木修剪 |
| 能源电力 | 输电线路 | 走廊清障 | 异物清除 |
| 能源电力 | 油气站场 | 阀门操作 | 开关阀门 |
| 能源电力 | 油气站场 | 阀门操作 | 阀位检查 |
| 能源电力 | 油气站场 | 泄漏检测 | 可燃气体检测 |
| 能源电力 | 油气站场 | 泄漏检测 | 液体渗漏检查 |
| 能源电力 | 油气站场 | 罐区巡检 | 储罐外观检查 |
| 能源电力 | 油气站场 | 罐区巡检 | 液位监测 |
| 能源电力 | 风电场 | 塔筒巡检 | 塔筒外观检查 |
| 能源电力 | 风电场 | 塔筒巡检 | 螺栓紧固 |
| 能源电力 | 风电场 | 机舱巡视 | 齿轮箱检查 |
| 能源电力 | 风电场 | 机舱巡视 | 油液取样 |
| 能源电力 | 风电场 | 备件搬运 | 高空递送 |
| 能源电力 | 风电场 | 备件搬运 | 工具上下 |
| 能源电力 | 光伏电站 | 组件清洁 | 组件擦拭 |
| 能源电力 | 光伏电站 | 组件清洁 | 冲洗作业 |
| 能源电力 | 光伏电站 | 热斑检测 | 红外扫描 |
| 能源电力 | 光伏电站 | 热斑检测 | 缺陷标记 |
| 能源电力 | 光伏电站 | 逆变器巡检 | 运行参数读取 |
| 能源电力 | 光伏电站 | 逆变器巡检 | 风扇滤网清理 |
| 能源电力 | 燃气管网 | 管线巡查 | 地面巡线 |
| 能源电力 | 燃气管网 | 管线巡查 | 占压排查 |
| 能源电力 | 燃气管网 | 井下检查 | 井盖开启 |
| 能源电力 | 燃气管网 | 井下检查 | 阀井检测 |
| 能源电力 | 燃气管网 | 流量抄表 | 抄表录入 |
| 能源电力 | 燃气管网 | 流量抄表 | 远传校核 |
| 安防 | 安检通道 | X光机操作 | 行李上下机 |
| 安防 | 安检通道 | X光机操作 | 图像研判 |
| 安防 | 安检通道 | 人身复检 | 手持金属探测 |
| 安防 | 安检通道 | 人身复检 | 触体复检 |
| 安防 | 安检通道 | 违禁品识别 | 液体检测 |
| 安防 | 安检通道 | 违禁品识别 | 开包检查 |
| 安防 | 园区监控 | 监控巡视 | 画面巡查 |
| 安防 | 园区监控 | 监控巡视 | 云台调度 |
| 安防 | 园区监控 | 异常追踪 | 目标跟踪 |
| 安防 | 园区监控 | 异常追踪 | 事件录像取证 |
| 安防 | 园区监控 | 电子围栏 | 围栏告警核验 |
| 安防 | 园区监控 | 电子围栏 | 夜间联动巡查 |
| 安防 | 押运 | 现金交接 | 装袋封箱 |
| 安防 | 押运 | 现金交接 | 出入库签收 |
| 安防 | 押运 | 车辆护送 | 前导跟车 |
| 安防 | 押运 | 车辆护送 | 路线异常预警 |
| 安防 | 押运 | 保险箱开闭 | 密码开箱 |
| 安防 | 押运 | 保险箱开闭 | 生物识别开箱 |
| 安防 | 巡更巡检 | 定点打卡 | NFC打卡 |
| 安防 | 巡更巡检 | 定点打卡 | 人脸打卡 |
| 安防 | 巡更巡检 | 门禁核验 | 通行权限核验 |
| 安防 | 巡更巡检 | 门禁核验 | 尾随检测 |
| 安防 | 巡更巡检 | 消防巡查 | 灭火器检查 |
| 安防 | 巡更巡检 | 消防巡查 | 消防通道核验 |
| 教育 | 基准测试 | 标准任务执行 | 抓取放置测试 |
| 教育 | 基准测试 | 标准任务执行 | 开关门测试 |
| 教育 | 基准测试 | 性能评测 | 成功率统计 |
| 教育 | 基准测试 | 性能评测 | 执行时延评测 |
| 教育 | 基准测试 | 数据采集 | 遥操作数据采集 |
| 教育 | 基准测试 | 数据采集 | 仿真数据采集 |
| 教育 | 基准测试 | 对比测试 | 模型对比 |
| 教育 | 基准测试 | 对比测试 | 硬件平台对比 |
| 教育 | 教学演示 | 课堂演示 | 示教重现 |
| 教育 | 教学演示 | 课堂演示 | 原理演示 |
| 教育 | 教学演示 | 实验示范 | 操作流程示范 |
| 教育 | 教学演示 | 实验示范 | 设备使用示范 |
| 教育 | 教学演示 | 交互问答 | 语音问答 |
| 教育 | 教学演示 | 交互问答 | 手势识别交互 |
| 教育 | 教学演示 | 作品展示 | 作品搬运摆放 |
| 教育 | 教学演示 | 作品展示 | 展览讲解 |
| 教育 | 实验室操作 | 试管搬运 | 试管架取放 |
| 教育 | 实验室操作 | 试管搬运 | 试管分发 |
| 教育 | 实验室操作 | 移液操作 | 单通道移液 |
| 教育 | 实验室操作 | 移液操作 | 多通道移液 |
| 教育 | 实验室操作 | 离心机操作 | 样品上下机 |
| 教育 | 实验室操作 | 离心机操作 | 参数设定 |
| 教育 | 实验室操作 | 称量 | 粉末称量 |
| 教育 | 实验室操作 | 称量 | 液体称量 |
| 教育 | 科研实验 | 样本预处理 | 样品分装 |
| 教育 | 科研实验 | 样本预处理 | 样品稀释 |
| 教育 | 科研实验 | 化学反应观察 | 颜色变化记录 |
| 教育 | 科研实验 | 化学反应观察 | 反应计时 |
| 教育 | 科研实验 | 数据记录 | 实验日志记录 |
| 教育 | 科研实验 | 数据记录 | 仪器读数录入 |
| 教育 | 科研实验 | 仪器校准 | 标准品校准 |
| 教育 | 科研实验 | 仪器校准 | 零点校正 |
| 教育 | 幼儿园 | 餐饮协助 | 分餐发放 |
| 教育 | 幼儿园 | 餐饮协助 | 餐具收纳 |
| 教育 | 幼儿园 | 玩具整理 | 玩具归类 |
| 教育 | 幼儿园 | 玩具整理 | 玩具消毒 |
| 教育 | 幼儿园 | 活动陪伴 | 游戏互动 |
| 教育 | 幼儿园 | 活动陪伴 | 故事讲述 |
| 教育 | 幼儿园 | 午睡看护 | 盖被整理 |
| 教育 | 幼儿园 | 午睡看护 | 巡视看护 |
| 教育 | 小学课堂 | 教具发放 | 学具下发 |
| 教育 | 小学课堂 | 教具发放 | 学具回收 |
| 教育 | 小学课堂 | 作业收发 | 作业本收集 |
| 教育 | 小学课堂 | 作业收发 | 批改后下发 |
| 教育 | 小学课堂 | 板书辅助 | 擦黑板 |
| 教育 | 小学课堂 | 板书辅助 | 挂图辅助 |
| 教育 | 小学课堂 | 课间整队 | 队列引导 |
| 教育 | 小学课堂 | 课间整队 | 进出教室引导 |
| 教育 | 中学课堂 | 实验器材发放 | 实验器具准备 |
| 教育 | 中学课堂 | 实验器材发放 | 试剂分装 |
| 教育 | 中学课堂 | 试卷收发 | 试卷分发 |
| 教育 | 中学课堂 | 试卷收发 | 试卷收集 |
| 教育 | 中学课堂 | 考试监督 | 巡视监考 |
| 教育 | 中学课堂 | 考试监督 | 答题卡核验 |
| 教育 | 中学课堂 | 自习陪伴 | 答疑互动 |
| 教育 | 中学课堂 | 自习陪伴 | 纪律提醒 |
| 教育 | 高校教学 | 实验室引导 | 安全须知讲解 |
| 教育 | 高校教学 | 实验室引导 | 设备操作演示 |
| 教育 | 高校教学 | 教材发放 | 教材清点 |
| 教育 | 高校教学 | 教材发放 | 教材签领 |
| 教育 | 高校教学 | 答辩协助 | 投影展示协助 |
| 教育 | 高校教学 | 答辩协助 | 资料分发 |
| 教育 | 课后托管 | 作业辅导 | 答疑解惑 |
| 教育 | 课后托管 | 作业辅导 | 错题讲解 |
| 教育 | 课后托管 | 点心发放 | 加餐准备 |
| 教育 | 课后托管 | 点心发放 | 过敏核对 |
| 教育 | 课后托管 | 家长交接 | 签到接送 |
| 教育 | 课后托管 | 家长交接 | 当日反馈 |
| 极端环境 | 极地科考 | 装备搬运 | 冰面拖运 |
| 极端环境 | 极地科考 | 装备搬运 | 低温防护装卸 |
| 极端环境 | 极地科考 | 采样辅助 | 冰芯采样 |
| 极端环境 | 极地科考 | 采样辅助 | 生物样本采集 |
| 极端环境 | 极地科考 | 营地搭建 | 帐篷搭建 |
| 极端环境 | 极地科考 | 营地搭建 | 电力布设 |
| 极端环境 | 沙漠野外 | 物资输送 | 长距离运输 |
| 极端环境 | 沙漠野外 | 物资输送 | 水/燃料补给 |
| 极端环境 | 沙漠野外 | 地形勘察 | 沙丘测绘 |
| 极端环境 | 沙漠野外 | 地形勘察 | 路径侦察 |
| 极端环境 | 沙漠野外 | 设备维护 | 沙尘清理 |
| 极端环境 | 沙漠野外 | 设备维护 | 高温降温 |
| 极端环境 | 丛林山地 | 越障行进 | 复杂地形通过 |
| 极端环境 | 丛林山地 | 越障行进 | 陡坡攀爬 |
| 极端环境 | 丛林山地 | 地形测绘 | 点云扫描 |
| 极端环境 | 丛林山地 | 地形测绘 | 林冠通透性测量 |
| 极端环境 | 丛林山地 | 生物样本采集 | 植被取样 |
| 极端环境 | 丛林山地 | 生物样本采集 | 动物痕迹采集 |
| 极端环境 | 海洋表面 | 浮标巡检 | 浮标位置核验 |
| 极端环境 | 海洋表面 | 浮标巡检 | 设备清洁 |
| 极端环境 | 海洋表面 | 海上搜救 | 落水人员搜寻 |
| 极端环境 | 海洋表面 | 海上搜救 | 救生设备投放 |
| 极端环境 | 海洋表面 | 采样回收 | 海水采样 |
| 极端环境 | 海洋表面 | 采样回收 | 设备回收 |
| 极端环境 | 空间模拟 | 失重抓取 | 漂浮物抓取 |
| 极端环境 | 空间模拟 | 失重抓取 | 工具固定 |
| 极端环境 | 空间模拟 | 舱内整理 | 物品归位 |
| 极端环境 | 空间模拟 | 舱内整理 | 设备绑扎 |
| 极端环境 | 空间模拟 | 舱外维修 | 面板拆装 |
| 极端环境 | 空间模拟 | 舱外维修 | 管路连接 |

# 已知交互对象标签如下，抽取多个对应的大类、子类、细项标签，一串有从属关系的标签用“-”连接（如：物理特性-刚体-规则几何体），输出的多个标签尽量包含所有的大类：
| 大类 | 子类 | 细项 |
| :--- | :--- | :--- |
| 物理特性 | 刚体 | 规则几何体, 不规则刚体, 易碎品 |
| 物理特性 | 铰接体 | 旋转关节(门/微波炉), 棱柱关节(抽屉), 复合铰接(笔记本) |
| 物理特性 | 柔性/可变形 | 衣物/织物, 绳索/线缆, 纸张, 海绵/泡沫, 塑料袋 |
| 物理特性 | 流体/颗粒 | 液体, 粉末/颗粒, 凝胶 |
| 功能类别 | 容器 | 杯子, 碗, 锅, 瓶子, 盒子 |
| 功能类别 | 工具 | 厨具(刀/铲/勺), 手工具(锤/扳手), 清洁工具(扫帚/拖把) |
| 功能类别 | 食材/食品 | 水果/蔬菜, 加工食品, 调味品 |
| 功能类别 | 日用品 | 遥控器, 手机, 钥匙, 书本, 眼镜 |
| 功能类别 | 工业件 | 螺栓/螺母, PCB, 齿轮, 线缆接头 |
| 难度属性 | 透明/反光 | 玻璃杯, 金属表面, 镜面物 |
| 难度属性 | 极小物体 | <2cm(芯片/药片/螺丝) |
| 难度属性 | 极大/重物 | >50cm或>5kg |
| 难度属性 | 相似物体 | 同类不同实例(多种杯子/多种水果) |

# 任务描述为:
{{description}}

# 该任务视频中抽帧图像如下:

注意：环境标签和交互对象标签中多个类目枚举值间必须用“-”连接
现在请输出，只输出json
""".strip()
