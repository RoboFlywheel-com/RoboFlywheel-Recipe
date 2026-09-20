# 五个已完成转换的案例（用来给新数据集找对标）

新数据集先判断属于哪一类，再照抄最接近的那个的决策。

---

## 三种源形态，决定整个流水线的形状

| 形态 | 源 | 主要成本 | 案例 |
|---|---|---|---|
| **A. 从 raw 重建** | HDF5 里是未编码像素数组 | **视频编码**（CPU 密集）| RoboSet、RoboMIND v1.x |
| **B. 改造 + 合并** | 源已是 lerobot v2.1 | **大量文件拷贝**（IO 密集）| AgiBotWorld2026、RoboCOIN |
| **C. 混合** | 有已渲染 mp4 + 原始 HDF5 信号 | remux + 少量编码回退 | RoboMIND2.0 |

形态 B 最省：视频**字节拷贝**不重编码，逐 episode 统计直接沿用源的。
形态 C 用 **PyAV 逐包 remux** 复用已渲染 mp4，只在缺相机时才编码。

---

## 1. RoboSet（形态 A，最完整的参考实现）

`kinesthetic` 1032 GB + `teleoperation` 258 GB，900 个 HDF5 → 2 个数据集
（4780 + 2600 episode）。**新项目优先照抄这一份**——它是最后做的，
把前四个的经验都吸收了。

关键决策：
- 本体相同（Franka Panda 7 轴 + 平行夹爪，4 路相机）但**不能合并**：
  控制频率不同（12.5 vs 5 Hz，lerobot 要求数据集内 fps 唯一）、
  深度位深与量纲不同（uint16 毫米 vs uint8 已缩放）
- 各子集把**全部任务合并进一个数据集**（约定 #4）
- 8 路视频：4 RGB（h264）+ 4 深度（PNG-in-MP4 无损）
- 去重是设计核心：md5 指纹去重后 17250 trial → 7380 episode
- 分片按**代价模型**均分（去重后每字节产出的 episode 差 25 倍）

踩到的：h5py 全局锁、并发 mkdir 在网络盘上非原子、libx264 不吃 rgb24、
`np.array_equal` 遇 NaN 恒 False。

## 2. AgiBotWorld2026（形态 B）

11.4 TB，源已是 lerobot v2.1 → 3 个数据集（283 + 1395 + 7159 = 8837 episode，
4.6 TB 产出）。

关键决策：
- 扁平 `observation.state`/`action` 向量**拆成语义化、标注左右**的子特征
  （`STATE_SPLIT`/`ACTION_SPLIT` 映射表），丢弃 72 维相机外参
  → 移到 `meta/camera_calibration.jsonl`
- state 维度差异（真机 162 vs 仿真 169）用**语义拆分 + 补零**统一到并集 schema
- 视频**原样复制**，不重编码（含深度）
- 双臂按 `[左, 右]` 对半拆，已由数据静态位姿镜像对称确认
- worker **不探测源目录结构**：源单元路径与相机集合在 manifest 阶段就定好、
  写进 `manifest_info.json`，转换阶段只认 manifest

踩到的：lite 与 lite_depth_patch 视频嵌套层数不同；
真机 head_depth 的视频统计源里就是 count=0（原样保留，lerobot 会警告，无害）。

## 3. RoboCOIN（形态 B，合并型）

398 个任务目录本身已是 lerobot v2.1 → 按 signature 合并成 **18 个数据集**
（101576 episode / 76.8M frame），避免碎片化。

合并 signature = `robot_type + fps + 相机集 + 非视频 feature schema + state/action 维名`。

合并时重写的内容：
- `episode_index` / `index` / `task_index`：按 manifest 预分配偏移全局重编号
- **词表类 int 列**（subtask/scene/eef_*/gripper_* 共 12 列）：各源目录词表不同，
  文本级去重合并为数据集级词表，parquet 中的 int 值经 LUT 重映射，
  负数 padding 保留
- `meta/tasks.jsonl`：文本去重合并
- 视频：**字节拷贝**
- episodes_stats：源逐 episode 统计直接沿用，仅重算被重编号/重映射的列

踩到的：目录名前缀与 robot_type **不一一对应**（`Split_aloha_*` 实为
agilex_cobot_decoupled_magic 采集），分组必须以 info.json 的 robot_type + schema
为准，不能看目录名。

## 4. RoboMIND2.0（形态 C，规模最大）

25 万 episode、数 TB → 按本体拆，10 个本体可转、2 个源数据缺失。

关键决策：
- episode 清单/指令/fps 来自 `caption.json`，状态与动作来自清单里的 key
  指向的原始 HDF5
- sim 本体的 key 指向实际不存在的路径 → 用下载清单
  （行号 N ↔ 本地文件 `{N:010d}_<原名>`）建 `source_index.tsv` 映射
- 视频复用 `mp4/` 已渲染的每相机 mp4，**PyAV 逐包重写时间戳不重编码**；
  无 mp4 时从 HDF5 的 JPEG 帧编码
- 同本体相机集合不一致 → 自动拆 `franka` + `franka_4cam` 等

踩到的（这是踩坑记录的主要来源）：直接往目的路径写 mp4 产出坏文件、
`ffmpeg -itsscale` 量化误差卡容差线、sim caption 的 fps/length 损坏、
标注 segment 帧号在采样帧空间需 `sampled_frame_mapping` 还原。

## 5. RoboMIND v1.x（形态 A）

~106k 成功轨迹 + failure_data，按本体拆 8 个主数据集 + `*_fail`。

关键决策：
- **帧格式二态**：`rgb_images` 元素既可能是 JPEG 字节，也可能是未压缩原始
  uint8（如 franka_1rgb，size=H*W*3）→ 先 `cv2.imdecode`，失败按 size 还原
- **BGR/RGB**：真实相机 imdecode 得到自然 BGR（编码时交换→RGB）；
  Isaac-Sim 渲染已是 RGB（**不交换，否则发蓝**）——逐帧目视确认过
- **空相机占位**：franka_1rgb 有 left/right 空帧占位数据集 → 按首帧字节判空剔除
- **sim 帧率**：sim state 采样率 ≈ 相机 4×；取相机帧数 N 为长度，
  state 用 `round(linspace(0,L-1,N))` 下采样对齐；sim 无 master → action=state 副本
- failure_data 按 HDF5 签名**自动判本体**
- manifest **按 task 探测**（open 次数是瓶颈，见 source-survey.md）
- manifest 不含每条帧数（避免逐条 open）→ convert_shard 写 0 基局部 index，
  finalize 用实际长度**并行回填**全局 index

---

## 挑对标的速查

| 新数据集的特征 | 照抄 |
|---|---|
| 源是未编码像素的 HDF5 | RoboSet |
| 源已是 lerobot，要拆语义 feature | AgiBotWorld2026 |
| 源已是 lerobot，一堆碎目录要合并 | RoboCOIN |
| 有已渲染 mp4 + 原始信号文件 | RoboMIND2.0 |
| 源里帧是 JPEG 字节 / 需判 BGR | RoboMIND v1.x |
| 一个源文件里有很多条重复轨迹 | RoboSet（md5 指纹去重）|
| 同本体但相机集合 / 维度不齐 | RoboMIND2.0（自动拆数据集）|
