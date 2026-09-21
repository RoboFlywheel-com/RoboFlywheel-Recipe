---
name: raw2lerobot
description: "把机器人/VLA 原始数据集转换成 LeRobot v2.1 格式（含 meta/schema.json 维度语义映射），本地多进程并行跑完（可选多机分片）。Use when the user says 转 lerobot, convert to lerobot, lerobot v2.1, 数据集转换, raw2lerobot, schema.json, 维度语义, 末端位姿旋转表示, or names a robot dataset (如RoboSet、RoboMIND、RoboCOIN、AgiBotWorld、Galaxea) to be converted, sharded, finalized, validated, or given a dimension schema."
argument-hint: "[数据集名或源路径]"
allowed-tools: Bash(*), Read, Write, Edit, Grep, Glob
---

# raw2lerobot：原始数据集 → LeRobot v2.1

从多次真实转换（合计 ~25 万 episode / 十几 TB）沉淀出的流水线，全程在本地磁盘上跑。

**核心设计**：把「每个数据集都不一样」的部分压缩到两个脚本
（`build_manifest.py` + `convert_shard.py`），其余全部数据集无关、直接复制。
通用代码在 `templates/`，只依赖 `numpy/pandas/pyarrow/av`。

## 目标产物

```
<OUT_ROOT>/<dataset>/
├── meta/{info.json, episodes.jsonl, episodes_stats.jsonl, tasks.jsonl,
│         raw_annotations.jsonl, schema.json}
├── data/chunk-XXX/episode_XXXXXX.parquet
├── videos/chunk-XXX/observation.images.<cam>/episode_XXXXXX.mp4
├── manifest.jsonl / manifest_info.json     # 溯源与决策记录（非 lerobot 标准，保留）
├── schema_evidence/                        # schema.json 的证据包（列统计 + 抽帧）
└── episodes_meta/                          # 逐 ep meta（finalize 输入 + 完成标志）
```

---

## 流水线：七个阶段

| # | 阶段 | 脚本 | 每个数据集要改吗 |
|---|---|---|:--:|
| 0 | 源普查 | `scan_source.py` | ✍️ 写 |
| 1 | 建 manifest（分组/编号/schema/tasks）| `build_manifest.py` | ✍️ 写 |
| 2 | 分片转换（parquet + 视频 + 逐 ep meta）| `convert_shard.py` | ✍️ 写 |
| 3 | 汇总 meta + 全局不变量 + 修 index | `finalize.py` | 📋 **直接复制** |
| 4 | 标注 | `convert_annotations.py` | ✍️ 写（无标注则跳过）|
| 5 | 校验 | `validate.py` | 📋 **复制** + 加往返比对 |
| 6 | 维度语义 `meta/schema.json` | `schema_probe.py` `validate_schema.py` | 📋 **复制** + 人工判读一次 |
| — | 串起来跑 / 分片调度 / 进度观测 | `run_local.py` `monitor.sh` | 📋 **直接复制** |
| — | IO / 视频 / 统计工具层 | `lerobot_io.py` | 📋 **直接复制** |

### 阶段 0：源普查 → `source_scan.jsonl`

**最高杠杆的一步，不要跳过。**「同一本体的源数据是同构的」这个假设在五个
数据集里没有一次成立过，而转完再拆 = 重排编号 = 全量 parquet 改写 + 视频 rename。

必须测：相机集合与分辨率、关键特征维度、退化/恒零/NaN 信号、重复轨迹、
真实 fps 分布、源可达性。做法与实测数据见 **`references/source-survey.md`**。

### 阶段 1：build_manifest → `manifest.jsonl` + `manifest_info.json` + `meta/tasks.jsonl`

读普查结果**自动判定**分组与 schema，不要把结论写死在代码里。这一步定下：
拆几个数据集、canonical schema、canonical fps、全局 episode 编号、任务表、
分片单元。

### 阶段 2：convert_shard → parquet + 视频 + `episodes_meta/`

按 `--start/--end` 处理一段连续 episode，**幂等**：`episodes_meta/*.json`
最后落盘，既是 finalize 的输入，也是该 episode 的完成标志。
失败的记进 `failed_<start>_<end>.jsonl`，不阻塞其它 episode。

### 阶段 3–5

`finalize.py` / `validate.py` 直接复制；validate 里补一段针对本数据集的
**源→输出往返比对**（这是唯一能抓到"映射整体搞错"的检查）。

### 阶段 6：schema_probe → 人工判读 → `meta/schema.json`

`info.json` 只说 `action` 是 `float32[14]`，不说哪几维是左臂、第 3–6 维是
`wxyz` 还是 `xyzw`。跨数据集 co-train 要的就是这层映射，所以每个数据集配一份
**`meta/schema.json`**：物理语义（`ee_pose`/`gripper`/`arm_joint`/`head`/…）
→ **parquet 物理坐标**（列序号 + 数组下标切片），详见
**`references/schema-json.md`**。

```bash
python3 selftest_schema.py                                  # 自检，几秒
python3 schema_probe.py    --dataset <ds> --out-root $OUT   # 证据包 + 抽帧
#   看 schema_evidence/evidence.json 和 frames/*.jpg，写 meta/schema.json
python3 validate_schema.py --dataset <ds> --out-root $OUT   # 用真实数值反验
```

只有两件事需要人（或多模态模型）判断：**截图里的视角语义**，和**证据包没判死的
旋转类型**。其余都是抄证据包 —— 旋转表示是算出来的，不是猜的（单位模长、
`|r| ≤ π` 界、6D 正交归一、`R Rᵀ = I`）。注意 `|r| > π` 只**排除**轴角，
并不证明那三维是旋转：7 自由度关节向量的多数 3 维窗口同样超过 π。

⚠️ 这一步依赖一条新的全局不变量：**所有 episode 的 parquet 列顺序必须一致**。
`finalize` 只校验 feature *集合*，顺序错乱本流水线其它检查一个都发现不了，
但会让 `col_idx` 整体失效。`schema_probe.py` 读全部 footer 核对，不过直接判 fatal。

---

## 文件契约（通用代码全靠它）

复制来的 `finalize.py` / `validate.py` / `run_local.py` 只认这三个契约。
自己写的两个脚本按这个产出，其余就能不改一行直接用。

### `manifest_info.json`

```json
{
  "dataset": "roboset_kinesthetic",
  "robot_type": "franka_panda",
  "fps": 12.5,
  "total_episodes": 4780,
  "src_root": "/data/raw/RoboSet",
  "index_base": "manifest",
  "features": {
    "observation.images.top":     {"dtype":"video","shape":[240,424,3],"names":["height","width","channel"],"info":{...}},
    "observation.state.armJoint": {"dtype":"float32","shape":[7],"names":["joint1","...","joint7"]},
    "action.armJoint":            {"dtype":"float32","shape":[7],"names":[...]}
  },
  "unit_ranges": [
    {"unit": "kinesthetic/xxx.h5", "start": 0, "end": 25, "bytes": 2200000000}
  ]
}
```

- `features` **不含**五个记账列（finalize 自动补）；用
  `lerobot_io.video_feature()` / `motor_feature()` 构造
- `unit_ranges` 是**源单元**（通常一个源文件）到 episode 区间的映射，
  `bytes` 供代价均分；分片边界只会落在单元边界上
- `index_base`：`"manifest"` = convert_shard 按 manifest 长度累计写 `index`；
  `"zero"` = 写 0 基局部 index 由 finalize 全量回填（源无法便宜地拿到长度时用）
- 可选：`chunks_size`（默认 1000）、`splits`

### `manifest.jsonl`（一行一个输出 episode，按 `episode_index` 升序）

```json
{"episode_index": 0, "length": 100, "task": "Close the drawer.", "task_index": 3,
 "src_file": "...", "src_trial": "Trial0", "src_fps": 12.46}
```

必需 `episode_index` / `length` / `task` / `task_index`；其余字段自便，
用于溯源（**务必记源文件与真实 fps**）。

> episode 必须按 `src_file` 分组连续编号，这样每个源单元对应一段连续区间，
> 分片才能对齐到单元边界、不重复读同一个源文件。

### `episodes_meta/episode_NNNNNN.json`（convert_shard 产出，最后落盘）

```json
{"episode_index": 0, "length": 100, "tasks": ["Close the drawer."],
 "task_index": 3, "video_keys": ["observation.images.top"], "stats": {...}}
```

`stats` 的 key 集合必须**恰好等于** `manifest_info.features` + 五个记账列，
且所有 episode 一致——finalize 会强校验，不一致直接报错并提示去 manifest 阶段拆。

---

## 不可协商的规则

违反任何一条都会产出「看起来正常但是坏的」数据集。

1. **视频先写 scratch 再原子搬过去**（`lerobot_io` 的三个写视频函数已内置）。
   mp4 的 moov atom 要 seek 回文件头写，进程中途被 kill 会留下「存在、大小正常、
   解不开」的文件，而下一次幂等重跑**会跳过它**。输出在网络盘上时，
   这条从"稳妥"升级为"必须"。
2. **源在慢盘/网络盘上时先 `stage_source()` 顺序拷到本地再读**，不要在上面做
   HDF5 随机读（打开 2.2 GB 的 h5 要 ~10 s，顺序拷是链路速度）。
   源本来就在本地 SSD 上则不要开 stage，纯浪费。
3. **全流程幂等**。长跑会被 OOM、被抢占、被你 kill，唯一always有效的恢复是
   重跑同一条命令。每条 episode 以 meta 文件最后落盘为完成标志。
4. **多阶段用 `&&` 不用 `;`**。半成品数据上跑 finalize 会生成"看起来正常"的 meta。
5. **校验查全局不变量，不能只抽样**。曾经抽样恰好没抽到坏区，排查很久。
6. **帧 i 精确落在 i/fps**（整数 tick 时基）。lerobot 容差 1e-4 s，
   `ffmpeg -itsscale` 的量化误差正好卡在这条线上——用 PyAV。
7. **worker 数按内存定，不是按核数定**。每个进程持有一整条 episode 的原始帧，
   1000 帧 720p ≈ 2.7 GB/进程/相机。OOM kill 会留下半个 mp4。
8. **HDF5 相关并行一律用进程**（h5py 有全局锁，线程池完全不并行）。
9. **深度用 PNG-in-MP4 无损**，不要 h264；但 info.json 里仍声明 3 通道
   （lerobot 的统计校验硬性要求）。
10. **先拿最小的数据集 / 2 个 worker 跑通全链路**，再放大。因为幂等，重跑零成本。
11. **`schema.json` 里声明的旋转类型必须过数值自检**。四元数验模长、6D 验正交
    归一、轴角验 `|r| ≤ π`。这是全流程唯一由模型判读而非计算产出的文件，
    错了之后下游会把「三个欧拉角 + 一个夹爪宽度」当四元数训练，**不报任何错**。
    `validate_schema.py` 用真实 parquet 数值反验，猜错的在这里被打回。

完整踩坑清单见 **`references/pitfalls.md`**。

---

## 开工步骤

### 1. 先问清楚（这些决定了流水线形状，猜错代价很大）

- **源在哪、输出在哪、各自多大？** 先估输出总量和 scratch 水位；
  源在网络盘上就要开 `--stage-dir`
- **源是什么形态？** raw 像素 HDF5 / 已是 lerobot / 已渲染 mp4 + 原始信号
  → 见 `references/worked-examples.md` 挑对标
- **怎么分数据集？** 默认按约定 #4 尽量合并同本体近似任务；
  但 fps 不同、相机集合不同、关键维度不同的**必须拆**
- **有没有原始标注？** 有则按 `references/annotation-format.md` 转成
  `raw_annotations.jsonl`

### 2. 建目录、复制模板

```bash
WORK=~/work/<name>_to_lerobot
SKILL=~/.claude/skills/raw2lerobot
mkdir -p $WORK && cp $SKILL/templates/* $WORK/ && cd $WORK
pip install -r requirements.txt     # 按源格式解注释 h5py / opencv
# lerobot_io.py finalize.py validate.py run_local.py monitor.sh 不用改
```

`scan_source.py` / `build_manifest.py` / `convert_shard.py` 按上面的**文件契约**
自己写，照 `worked-examples.md` 里最接近的那个形态改。

### 3. 跑

```bash
RAW=/data/raw/<dataset>
OUT=/data/lerobot/<project>

python3 scan_source.py    --src-root $RAW --out $OUT/source_scan.jsonl   # 阶段 0
python3 build_manifest.py --scan $OUT/source_scan.jsonl --out-root $OUT \
                          --src-root $RAW                               # 阶段 1

# 先跑 2 条验证 schema 对不对，再放全量
python3 convert_shard.py --dataset <ds> --out-root $OUT --src-root $RAW \
                         --start 0 --end 2 --workers 2 \
  && python3 finalize.py --dataset <ds> --out-root $OUT --allow-missing \
  && python3 validate.py --dataset <ds> --out-root $OUT --episodes 2

# 全量：转换 → finalize → 标注 → 校验，一条命令，失败即中断
python3 run_local.py --dataset <ds> --out-root $OUT --src-root $RAW --workers 16
```

长跑挂后台 + 旁路观测：

```bash
nohup python3 run_local.py --dataset <ds> --out-root $OUT --workers 16 \
      > $OUT/<ds>.log 2>&1 &
./monitor.sh $OUT "<ds1> <ds2>"        # 数 episodes_meta，能看出"活着但不产出"
```

多机 / SLURM array（各机一片，0 号等齐后 finalize）：

```bash
python3 run_local.py --dataset <ds> --out-root $OUT --plan          # 先看切分
python3 run_local.py --dataset <ds> --out-root $OUT \
                     --num-shards 4 --shard-id $I --workers 16 --wait
```

输出根目录必须是所有机器都能写的同一路径（共享盘 / NFS），
协同只靠 `.done_shard_*` 标记文件，没有网络 rendezvous。

### 4. 收尾

```bash
python3 validate.py --dataset <ds> --out-root $OUT --episodes 20 --full-index
```

`--full-index` 读全部 parquet 核对全局 index 连续性，跑完必做一次。

然后补 `meta/schema.json`（阶段 6，需要人看一眼证据包和截图）：

```bash
python3 schema_probe.py    --dataset <ds> --out-root $OUT   # 证据包 + 抽帧
#   照 references/schema-json.md 写 $OUT/<ds>/meta/schema.json
python3 validate_schema.py --dataset <ds> --out-root $OUT --strict-coverage
```

最后把转换代码留在**独立目录**（约定 #6）并写 README 记录：
分了几个数据集及理由、schema 决策、fps 来源、已知坑。

---

## 参考

| 文件 | 内容 |
|---|---|
| `references/source-survey.md` | 阶段 0 要测什么、五个数据集的实测异构数据 |
| `references/lerobot-v21-format.md` | 输出格式完整规范 + 七条约定 + 校验失败对照表 |
| `references/schema-json.md` | 阶段 6：`meta/schema.json` 字段规范 + **旋转表示判别表** + 校验规则 |
| `references/pitfalls.md` | 并行/长跑的 18 条踩坑（分片代价模型、内存、磁盘、幂等等）|
| `references/annotation-format.md` | `raw_annotations.jsonl` 统一格式 v3 + 五个数据集的真实示例 |
| `references/worked-examples.md` | 五个已完成转换的决策与坑，用来挑对标 |
| `templates/lerobot_io.py` | 原子写、stage、视频编码/remux、统计、parquet 组装 |
| `templates/finalize.py` `validate.py` `run_local.py` | 数据集无关，直接复制 |
| `templates/schema_probe.py` `validate_schema.py` `selftest_schema.py` | 阶段 6，数据集无关，直接复制 |
