# 统一标注格式 `raw_annotations.jsonl`（v3）

> 一套格式无损容纳 AgiBotWorld / Galaxea / RoboCOIN / RoboMIND / RoboSet 的全部
> 标注：high-level task、subtask 时序段、逐帧低层语义、关键帧事件。
> 文件名必须是 `raw_annotations.jsonl`（约定 #5），避免和后续二次处理产出的
> `annotations.jsonl` 重名。

## 1. 各数据集的标注能力差异

| 能力 | AgiBot | Galaxea | RoboCOIN | RoboMIND | RoboSet |
|---|:--:|:--:|:--:|:--:|:--:|
| high-level 任务 | ✔ | ✔ | ✔ | ✔ | ✔ |
| 场景 scene | – | – | ✔ | – | ✔ |
| activity（比 task 更粗）| – | – | – | – | ✔ |
| subtask 时序段 | ✔ | ✔ | ✔ | 部分 | – |
| 多轨（subtask/技能/分手）| ✔ | – | – | – | – |
| 技能分类 skill | ✔ | – | – | – | – |
| 成功标记 success | ✔ | – | – | – | ✔ |
| 逐帧低层语义（eef/gripper）| – | – | ✔ | – | – |
| 关键帧事件（错误帧/bbox/接管）| ✔ | – | – | – | – |
| 时间基准 | 帧号 | epoch | 帧号 | 帧号 | 帧号 |

## 2. 格式

**一行一个 episode**，UTF-8 `ensure_ascii=False`。核心思路：所有标注组织成
命名 `tracks`，每轨一个 `kind`：

- **`segment`**：有 label 的帧区间（subtask、技能、Galaxea 段）
- **`dense`**：逐帧类别（RoboCOIN eef/gripper）——逐帧数据留在 parquet，
  这里只登记列名 + 词表
- **`event`**：关键帧事件（错误帧 / 边界框 / 接管 / 任务结果）

| 字段 | 必填 | 说明 |
|---|:--:|---|
| `episode_index` | ✔ | 对齐 `episodes.jsonl` |
| `fps` / `num_frames` | ✔ | 使文件自洽，帧↔秒可换算（故不再冗余存秒）|
| `time_ref` | ✔ | `{type: frame\|relative\|epoch}`；epoch 时加 `start_epoch`（落盘首帧 epoch）+ `tz` |
| `source_file` | 可选 | 源 h5/bag 路径，溯源用 |
| `high_level_task` | 有则填 | `{cn, en}`；多条用数组 |
| `scene` | 有则填 | `{cn, en}` |
| `activity` | 有则填 | `{cn, en}`，比 task 更粗的活动归类 |
| `quality` | 有则填 | `{label: qualified\|unqualified\|null, success: bool\|null}` |
| `tracks[]` | ✔ | **无标注时 `[]`**，但这一行仍要写 |

**track 通用**：`name`、`kind`。按 kind：

- `segment` → `segments[]`：`{label{cn,en,en_source?}, skill?, start, end, success?}`
- `dense` → `parquet_column`（列名）、`vocab`（内联 `{"0":..}`）或 `vocab_file`
- `event` → `events[]`：`{type, start, end, camera?, box?, detail?}`
  - `type` ∈ `error` / `bbox` / `task_result` / `takeover`
  - `box` = `[x, y, w, h]`（归一化）

**约定**：

- 帧区间一律**闭区间 `[start, end]`**
- `label.en` 若为机翻加 `"en_source": "mt"`（人工为 `"human"`）
- parquet 保持标准 lerobot，`dense` 逐帧列是唯一例外，**必须在此登记**，
  不留"隐藏非标准列"
- **质量 / 场景 / 技能不得塞进 `episodes.jsonl` 的 `tasks`**——
  `tasks` 只放自然语言指令，相同指令合并为同一 `task_index`
- 每个 episode 都要有一行，即使 `tracks: []`（validate 会核对行数）

## 3. 真实示例

### 3.1 AgiBot —— 多轨 + 技能 + 事件

```json
{
  "episode_index": 0,
  "fps": 30,
  "num_frames": 4837,
  "time_ref": { "type": "frame" },
  "source_file": "proprio_stats/3402/375260/proprio_stats.h5",
  "high_level_task": { "cn": null, "en": "Grocery section" },
  "quality": { "label": null, "success": true },
  "tracks": [
    {
      "name": "subtask", "kind": "segment",
      "segments": [
        { "label": { "cn": null, "en": "Restocking." }, "skill": "Other", "start": 0, "end": 2604, "success": 2604 },
        { "label": { "cn": null, "en": "Restocking." }, "skill": "Other", "start": 2604, "end": 4836, "success": 4836 }
      ]
    },
    {
      "name": "skill", "kind": "segment",
      "segments": [
        { "label": { "cn": null, "en": "Decrease height." }, "skill": "Lower height", "start": 0, "end": 91, "success": 91 },
        { "label": { "cn": null, "en": "Bend over." }, "skill": "Bend waist forward", "start": 160, "end": 220, "success": 220 }
      ]
    },
    {
      "name": "events", "kind": "event",
      "events": [
        { "type": "task_result", "start": 0, "end": 2604, "detail": { "success": true, "comment": "Hang the gray rubber band on the hook." } },
        { "type": "bbox", "start": 866, "end": 1025, "camera": "head_color", "box": [0.3917, 0.7291, 0.0770, 0.1108], "detail": { "subject": "right arm" } },
        { "type": "error", "start": 3066, "end": 3165, "detail": { "error_cause": "Robotic arm stuck", "restorable": true } }
      ]
    }
  ]
}
```

### 3.2 Galaxea —— epoch 时基，仅中文

```json
{
  "episode_index": 0,
  "fps": 15,
  "num_frames": 1098,
  "time_ref": { "type": "epoch", "start_epoch": 1755569632.501, "tz": "+08:00" },
  "source_file": ".../RB250319012_20250819101352501_RAW.bag",
  "high_level_task": { "cn": "摆放水果", "en": "arrange fruits" },
  "quality": { "label": null, "success": null },
  "tracks": [
    {
      "name": "subtask", "kind": "segment",
      "segments": [
        { "label": { "cn": "右手拿起果篮中的苹果，放入盘子中", "en": "Pick up the apple and place it on the plate.", "en_source": "mt" }, "start": 7, "end": 273 }
      ]
    }
  ]
}
```

> 段 `start/end` 由 `(annotation_epoch − start_epoch) × fps` 换算得到。

### 3.3 RoboCOIN —— 逐帧 dense 轨

```json
{
  "episode_index": 0,
  "fps": 30,
  "num_frames": 250,
  "time_ref": { "type": "frame" },
  "high_level_task": { "cn": null, "en": "airbot mmk2 close the computer" },
  "scene": { "cn": null, "en": "The computer is located at the front right position." },
  "tracks": [
    {
      "name": "subtask", "kind": "segment",
      "segments": [
        { "label": { "cn": null, "en": "Static" }, "start": 0, "end": 32 },
        { "label": { "cn": null, "en": "Press the laptop with the left gripper" }, "start": 34, "end": 82 }
      ]
    },
    { "name": "eef_velocity", "kind": "dense", "parquet_column": "eef_velocity_state",
      "vocab": { "0": "still", "1": "slow", "2": "fast" } },
    { "name": "gripper_mode", "kind": "dense", "parquet_column": "gripper_mode_state",
      "vocab_file": "annotations/gripper_mode_annotation.jsonl" }
  ]
}
```

### 3.4 RoboSet —— 无子任务标注（`tracks: []`）

```json
{
  "episode_index": 0,
  "fps": 5.0,
  "num_frames": 42,
  "time_ref": { "type": "frame" },
  "source_file": "teleoperation/baking_close_oven_scene_2_20230329-142712.h5#Trial0",
  "high_level_task": { "cn": "关上烤箱。", "en": "Close the oven." },
  "activity": { "cn": "烘焙", "en": "baking" },
  "scene": { "cn": "厨房场景 2", "en": "kitchen scene 2" },
  "quality": { "label": null, "success": true },
  "tracks": []
}
```

## 4. 字段速查

```
episode_index                                  int
fps, num_frames                                int
time_ref = {type: frame|relative|epoch, start_epoch?, tz?}
source_file?                                   str
high_level_task? = {cn,en} 或 [{cn,en}, ...]
scene?    = {cn,en}
activity? = {cn,en}
quality?  = {label: qualified|unqualified|null, success: bool|null}
tracks[]  = {
  name, kind: segment|dense|event,
  # kind=segment:
  segments[] = {label:{cn,en,en_source?}, skill?, start, end, success?}
  # kind=dense:
  parquet_column, (vocab:{idx:label} 或 vocab_file)
  # kind=event:
  events[] = {type: error|bbox|task_result|takeover, start, end,
              camera?, box?:[x,y,w,h], detail?:{}}
}
```

## 5. 转换时的两个坑

- **标注帧号的坐标系**：RoboMIND2.0 的 segment 帧号在 **VLM 采样帧空间**，
  必须用 `sampled_frame_mapping` 映射回原始轨迹帧空间才能用。
  接手任何标注前先确认帧号基准。
- **标注覆盖率往往远低于预期**：RoboMIND2.0 的 11444 条子任务标注里，
  只有 ~36 条能匹配到实际导出的 episode（其余对应的完整数据根本没拿到）。
  先做匹配率统计，再决定要不要花时间做这一路。
