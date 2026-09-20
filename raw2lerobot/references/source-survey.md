# 阶段 0：源数据普查（最高杠杆的一步）

> **为什么必须先普查**：数据集怎么拆、schema 长什么样，一旦转完再改就是
> 重排 episode 编号 = 全量 parquet 改写 + 视频 rename，代价极大。
> 而"同一本体的源数据是同构的"这个假设，在五个数据集里**没有一次成立过**。

普查是一个独立的、可断点续跑的扫描阶段，产出 `source_scan.jsonl`（每个源单元
一行），后续 `build_manifest.py` 只读扫描结果做决策，**不把结论写死在代码里**——
换一批源数据，结论自动跟着变。

---

## 一、必须测的六件事

### 1. 相机集合 + 每相机分辨率

LeRobot 要求数据集内视觉 feature 集合与形状严格统一。实测分布：

- RoboMIND2.0 `franka`：**38% 的 episode 没有腕部相机**
- RoboMIND2.0 `tienkung`：**85% 只有 camera_top**，其余 3 相机
- RoboMIND v1.x：同一 dataset 内分辨率不一致（720p vs 480p）

→ 按 `(相机集合, 每相机分辨率)` 签名分组，**在 manifest 阶段就拆成多个数据集**。
命名惯例：主组保留本名，其余加后缀（`franka` / `franka_4cam` / `franka_1cam`
/ `tienkung_gello_720p`）。

### 2. 关键特征的维度

- RoboMIND2.0 `tienkung`：**15% 是 6 维灵巧手**，其余 1 维夹爪
- RoboMIND2.0 `agilex`：**3% 的 hdf5 缺 EePose 信号**
- AgiBotWorld2026：真机 state 162 维 vs 仿真 169 维（差 `robot/position+orientation`）

→ 两条路，按缺失比例选：
- **补零 + 并集 schema**（缺失比例低、语义上可视作"该本体没有这个信号"），
  另加一个 `observation.<x>Valid` 标量特征标记有效性
- **拆数据集**（缺失比例高或语义不同）

### 3. 退化 / 恒零 / NaN 信号

不要假设源里存在的字段就是有用的。RoboSet 全语料普查结果：

| 信号 | 实测 | 处理 |
|---|---|---|
| `qv_arm` / `qv_ee` | 全语料 absmax **恒为 0** | 丢弃速度特征 |
| `derived/pose_ee`（kinesthetic）| 12 维俱在，但**位置方差全为 0**（冻结的 reset 位姿，非轨迹）| 丢弃 |
| `derived/pose_ee`（teleoperation）| 40/440 文件有真实轨迹 | 保留；无效的补零 + `endPoseValid=0` |
| `ctrl_arm` / `ctrl_ee`（teleoperation）| 2599/2600 条**末尾 2 帧为 NaN** | 用最后一个有限行前向填充，**不截断帧数**（这两帧的观测有效）|

判据要具体："存在" ≠ "有效"。检查 `absmax`、`std`、有限性，而不只是 key 是否存在。

### 4. 重复轨迹

RoboSet 的 `.h5` 里有若干 `TrialK` 组，但**很多文件把同一条轨迹存了 N 份**——
不是硬链接，是逐份重新 gzip 的物理副本（2.2 GB 的文件里其实只有 1 条 100 帧的
episode）。分布不按子集划分，而是逐文件不同：

| 子集 | 文件 | 原始 trial | 去重后 | 每文件唯一 trial 数分布 |
|---|--:|--:|--:|---|
| kinesthetic | 460 | 11500 | **4780** | 280 个文件→1 条，180 个→25 条 |
| teleoperation | 440 | 5750 | **2600** | 350 个文件→1 条，90 个→25 条 |

去重做法：对每条 trial 的**小信号**（关节/夹爪/时间戳拼接）算 md5 指纹，
按指纹去重（文件内 + 跨文件）。抽样验证指纹相同的 trial 图像栈也逐字节相同。

> ⚠️ `np.array_equal` 在有 NaN 时**恒为 False**，早期排查一度误判信号不同。
> 判重必须走**字节 hash**。

### 5. fps

lerobot 要求数据集内 fps 唯一，但源里每条 episode 的真实 fps 往往不同：

- RoboMIND2.0：franka ≈13、agilex ≈100，同本体 ±5%
  → 取本体内有效 fps（1~240 之间）的**中位数**取整为 canonical fps
- RoboSet：`time` 是 float16，单条 `(n-1)/(t_last-t_first)` 只能精确到 ~0.5%，
  且 `t0` 最大到 669 s（float16 在那里 ulp=0.5）
  → 取全子集中位数并对齐到 0.5 Hz：12.4611 → **12.5**，5.1200 → **5.0**
- RoboMIND v1.x：HDF5 里**根本没有时间戳**
  → 采用约定的 canonical fps（franka/ur 15、agilex/tienkung/sim 30），
  记录在 manifest_info，说明是播放速度用途
- RoboMIND2.0 sim：caption 的 fps 是**坏值**（0.03/0.04）且 `trajectory_length=0`
  → 视频容器封装 fps 同为 0.03 但帧数据完好，remux 用容器 `average_rate`
  （精确有理数）映射帧号，canonical 回退为 30

**每条 episode 的真实 fps 保留在 `manifest.jsonl` 的 `src_fps` 里备查。**

### 6. 源数据的可达性

不要假设清单里的 episode 都能拿到。RoboMIND2.0 实测：

| 本体 | mp4 数量 | 状态 |
|---|--:|---|
| ark | 14857 | ❌ 对应的源 HDF5 根本没下载到 |
| tienkung_sim | 8015 | ❌ 对应批次缺失（清单存在，数据不在）|

→ 普查阶段就要核对"清单里有" vs "磁盘上真有"，**坏 / 缺失的 episode 在
scan 阶段剔除**，避免编号空洞。

---

## 二、普查实现要点

- **用进程池，不用线程池**：h5py 有全局锁，线程对 HDF5 读完全不并行
  （48 线程跑 5 分钟 0 产出）。纯小文件 IO（读 json）才用线程池，
  16 线程能把 11 万个 caption.json 从 3 小时降到 30 分钟。
- **可断点续扫**：扫描结果逐行 append 到 `source_scan.jsonl`，
  重跑时跳过已扫的文件。900 个文件多进程约 4 分钟。
- **能少开文件就少开**：源在网络盘上时 `h5py.File` open 只有 ~5–10 次/s，
  逐条打开 10 万+ 文件要数小时。对策是**按 task 探测**——相机/分辨率/指令在同一
  task 内恒定，每个 task 只开 1 条。
- **源在慢盘上就先顺序拷到本地再读**：网络盘上打开 2.2 GB 的 h5 要 ~10 s，
  顺序 copy 到本地是链路速度。源本来就在本地 SSD 上则不必。
- **一个文件读不出来不能让整次扫描挂掉**：worker 里 try/except，坏单元也写一行
  （`ok: false`），这样重跑不会反复去撞它。

---

## 三、普查产出怎么用

`build_manifest.py` 读 `source_scan.jsonl`，**自动判定**并写进 `manifest_info.json`：

```
scan → 分组签名（相机集合 + 分辨率 + 关键维度）→ 拆几个数据集
     → 各组的 canonical schema（哪些特征保留 / 丢弃 / 补零）
     → canonical fps
     → 去重后的 episode 列表 + 全局编号
     → tasks.jsonl（全局去重的指令表）
     → unit_ranges（分片单元 + 字节数，供代价均分）
```

这样代码里没有 magic number，`manifest_info.json` 就是这次转换的完整决策记录。
