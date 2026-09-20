# LeRobot v2.1 输出格式规范

## 一、本流水线的七条约定

规范本身没规定这些，但它们决定了产出好不好用。逐条都有代价来源。

1. 统一转成 **LeRobot v2.1**（`codebase_version: "v2.1"`，逐 episode 统计）
2. **绝不原地修改源数据**，产物一律写到独立的输出根目录
3. **info.json 的 features key 必须有语义、并标注左右**（`leftGripper`、
   `armJoint`、`eePose`…），不可以是无意义字母数字；前缀符合 lerobot 规范
   （`observation.state.xx` / `action.xx` / `observation.images.xx`）
4. **尽量合并同本体、相近任务到一个数据集**，避免一堆只有几条数据的碎片数据集
5. 有原始 annotation 的，存成 **`raw_annotations.jsonl`**
   （避免和后续二次处理产出的 `annotations.jsonl` 重名）——详见
   `annotation-format.md`
6. 每个数据集的转换代码放**各自独立的目录**，附 README 记录：分了几个数据集
   及理由、schema 决策、fps 来源、已知坑
7. 溯源文件（`manifest.jsonl` / `manifest_info.json`）**跟着产物一起留下**。
   它们不是 lerobot 标准，但「这条 episode 来自哪个源文件的哪条轨迹、源 fps
   是多少」是事后唯一能自证的东西

---

## 二、目录布局

```
<OUT_ROOT>/<dataset>/
├── meta/
│   ├── info.json                # codebase_version=v2.1 + features + 统计口径
│   ├── episodes.jsonl           # {episode_index, tasks[], length}
│   ├── episodes_stats.jsonl     # v2.1 逐 episode 统计
│   ├── tasks.jsonl              # {task_index, task}
│   ├── raw_annotations.jsonl    # 原始标注（约定 #5）
│   └── camera_calibration.jsonl # 可选：相机内外参
├── data/chunk-XXX/episode_XXXXXX.parquet
├── videos/chunk-XXX/observation.images.<cam>/episode_XXXXXX.mp4
│
├── manifest.jsonl               # 溯源：episode ↔ 源文件（非 lerobot 标准，保留）
├── manifest_info.json           # 数据集级 schema / 分片单元
└── episodes_meta/               # 逐 ep meta（finalize 的输入 + 完成标志）
```

`chunk-XXX` = `episode_index // 1000`，三位补零。

---

## 三、info.json

```json
{
  "codebase_version": "v2.1",
  "robot_type": "franka_panda",
  "total_episodes": 4780,
  "total_frames": 478000,
  "total_tasks": 23,
  "total_videos": 38240,
  "total_chunks": 5,
  "chunks_size": 1000,
  "fps": 12.5,
  "splits": {"train": "0:4780"},
  "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
  "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
  "features": { ... }
}
```

**`fps` 数据集内唯一** —— 控制频率不同的子集必须拆成不同数据集。

### features

三类 key，外加五个记账列。

**视觉**（每路相机一个）：
```json
"observation.images.wrist": {
  "dtype": "video",
  "shape": [240, 424, 3],
  "names": ["height", "width", "channel"],
  "info": {
    "video.fps": 12.5, "video.height": 240, "video.width": 424,
    "video.channels": 3, "video.codec": "h264", "video.pix_fmt": "yuv420p",
    "video.is_depth_map": false, "has_audio": false
  }
}
```

**状态 / 动作**（语义拆分后的子特征，逐维命名）：
```json
"observation.state.armJoint": {
  "dtype": "float32", "shape": [7],
  "names": ["joint1","joint2","joint3","joint4","joint5","joint6","joint7"]
}
```

**记账列**（五个，必须有，`shape: [1]`，`names: null`）：
`timestamp`(float32) / `frame_index`(int64) / `episode_index`(int64) /
`index`(int64) / `task_index`(int64)

### 语义命名参考（约定 #3）

单臂本体左右之分落在**相机**上；双臂本体按 `[左, 右]` 拆：

```
observation.state.{armJoint, gripper, eePose, endPosition, endRotationMatrix,
                   leftArmJoint, rightArmJoint, leftGripper, rightGripper,
                   leftEePose, rightEePose, leftHand, rightHand,
                   leftArmEffort, leftArmVelocity, leftEndWrench,
                   headPosition, waistPosition, robotPosition, robotOrientation,
                   chassisPose, chassisTwist}
action.{同构}
observation.images.{top, left, right, front, head, wrist, wristLeft, wristRight,
                    chest, handLeft, handRight, headLeft, headRight,
                    topHead, headBackFisheye, handeye,
                    <任意上述>+Depth}
```

逐维 `names`：`joint1..joint7`、`x/y/z`、四元数 `qw/qx/qy/qz`、
旋转矩阵行主序 `r00..r22`、`gripper`。

---

## 四、parquet

每条 episode 一个文件，行数 = 该 episode 帧数。

- 向量列用 **fixed-size list of float32**（`pa.list_(pa.float32(), D)`）
- `timestamp = frame_index / fps`，float32
- `index` 是**全局累计**行号（跨 episode 连续 0..total_frames-1）
- `episode_index` / `task_index` 全局一致

⚠️ `index` 是分片转换最容易错的地方：worker 写入时只能"假设"自己的起始 base
（按 manifest 预估长度累计），实际长度一旦不同，后面全部错位。
`finalize.py` 会用真实长度重算并回写差异的 parquet。

---

## 五、视频

### 编码

- **RGB**：h264 / yuv420p，`crf=23`、`g=2`（小 GOP 让下游随机取帧便宜）
- **深度**：**PNG-in-MP4 无损**（uint16 → `gray16be`，uint8 → `gray`）。
  h264 会毁掉深度值。这个容器不需要下游装新解码器。
- 源已是编码好的 mp4 且 fps 一致时：**字节拷贝**，不要重编码
- 源是 mp4 但需要改时间戳：**PyAV 逐包 remux（stream copy）**，不重编码

### 时间戳（最容易踩的精度坑）

lerobot 校验 parquet `timestamp` 与容器时间戳的偏差，容差 **1e-4 s**。

- 帧 i 必须精确落在 `i/fps`，用**整数 tick 时基**：
  `1/90000 s`（对 12.5/25/30/50 fps 都整除）或 `1/(fps*512)`
- ⚠️ **不要用 `ffmpeg -itsscale` 改时间戳**：它按继承的源时基量化，
  误差 ~1e-4 s，正好卡在容差线上
- remux 时用容器的 `average_rate`（精确有理数）把 pts 映射回帧号，
  这样 B 帧也能各自独立正确映射

### ⚠️ 深度视频的 3 通道声明

info.json 里深度**声明为 3 通道**，即使实际存的是单平面 gray/gray16be：

- lerobot 的 `compute_stats._assert_type_and_shape` 硬性要求任何含 `"image"`
  的 key 统计量为 `(3,1,1)`
- lerobot 的视频通路一律把视觉特征解码成 RGB

所以走 lerobot 标准通路读深度会被压成 8 bit。`video.pix_fmt` 记录真实存储格式，
**要原始 16 bit 请直接用 PyAV 解 mp4**——文件里的数据是无损的。
validate 应当断言这个往返无损。

---

## 六、episodes_stats.jsonl（v2.1 特有）

一行一个 episode：`{"episode_index": i, "stats": {...}}`

每个 feature key 都要有 `min/max/mean/std/count`：

- 向量特征：逐维数组，长度 = 特征维度；`count` = `[帧数]`
- 视觉特征：**必须 `(3,1,1)`**，值归一化到 [0,1]，抽样若干帧计算即可
  （单通道深度广播到 3 通道）
- 记账列：标量，`[1]` 长数组

---

## 七、常见校验失败与成因

| 症状 | 成因 |
|---|---|
| `moov atom not found` / 视频读不出 | 直接往目的路径写 mp4，进程中途被 kill；或输出在不支持 seek 回写的网络盘上 |
| 时间戳同步失败（~1e-4 s） | 用了 `ffmpeg -itsscale`；或 fps 非整数而时基未对齐 |
| `stats shape != (3,1,1)` | 图像统计没广播到 3 通道 |
| loader 报 episode 缺失 / 编号跳变 | 分片没跑全就 finalize 了（用了 `;` 而非 `&&`）|
| feature 维度冲突 | 同一 dataset 混了不同硬件配置，manifest 阶段没拆 |
| `invalid value in divide` 警告 | 源里某路相机统计 count=0（继承自源，无害）|
| `stack(): ... not Column` | lerobot 0.3.3 + datasets 4.2.0 版本冲突，**与数据无关**；`LeRobotDatasetMetadata` 和 `decode_video_frames` 正常，validate 用前者 |
