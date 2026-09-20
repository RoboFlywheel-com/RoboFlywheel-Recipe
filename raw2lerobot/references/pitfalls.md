# 大规模转换的并行、长跑与踩坑

> 来源：五次真实转换（RoboMIND / RoboMIND2.0 / RoboCOIN / AgiBotWorld2026 /
> RoboSet，合计 ~25 万 episode、十几 TB）的排查记录，去掉了平台相关部分。
> 这里的每一条都对应一次「产出看起来正常、其实是坏的」。

---

## 一、分片与并行

### 1. 分片要按代价均分，不能按 episode 数

各 worker 的耗时常由**读入量**主导而非 episode 数。RoboSet 去重后「每字节产出的
episode 数」在文件间差 25 倍：按 episode 数均分会让某个 worker 读 297 GB
而另一个只读 59 GB。代价模型：

```
cost(unit) = bytes/1e9 * SEC_PER_GB + n_episodes * SEC_PER_EPISODE
```

两个常数从第一次真跑的耗时反推，`run_local.py --plan` 会打印切分方案和预估时长。

### 2. 分片边界必须对齐到源文件

否则同一个 `.h5` 被两个 worker 各读一遍（源在慢盘/网络盘上时这是主要成本）。
`manifest_info.json` 的 `unit_ranges` 就是为此存在：每个源单元对应一段**连续**
的 episode 区间，切分只在单元边界上落刀。

### 3. HDF5 相关一律用进程，不要用线程

h5py 有全局锁，线程池对 HDF5 读**完全不并行**——RoboSet 的普查一开始用 48 线程
跑了 5 分钟 0 产出。纯小文件 IO（读 json）才用线程池：11 万个 caption.json
逐个读单线程 ~3 小时，16 线程降到 ~30 分钟。

### 4. worker 数按内存定，不是按核数定

每个 worker 进程会同时持有一整条 episode 的原始帧（`(T,H,W,3) uint8`）。
1000 帧 720p 就是 ~2.7 GB/进程，32 核机器开 32 个进程会直接 OOM，而 OOM kill
掉的那条 episode 会留下半个 mp4。先算 `峰值帧数 × H × W × 3 × 相机数`，
再除可用内存。

### 5. 多机协同：标记文件 + 幂等，不要做 rendezvous

各 worker 写各自的 episode（天然无冲突，无需锁），完成后 touch
`.done_shard_<i>_of_<N>`，0 号轮询等齐后 finalize。这套在 SLURM array、几个
tmux 窗口、几台机器 ssh 之间都一样能用，且任何一片死了都可以用**同一条命令**
重跑。

### 6. 全流程幂等，这是唯一可靠的恢复手段

长跑会被 OOM、被抢占、被你自己 kill。唯一always有效的恢复是「kill 掉重跑」，
而它只在每条 episode 有**单一、最后落盘的完成标志**时才成立——
`episodes_meta/episode_NNNNNN.json` 就是这个标志。

---

## 二、文件系统与磁盘

### 7. ⚠️ 视频先写 scratch 再原子搬到目的路径

mp4 的 moov atom 要在 close 时**seek 回文件头**写。进程中途被 kill 会留下一个
「存在、大小看着正常、解不开」的文件，而下一次幂等重跑会**跳过它**。
`lerobot_io` 的三个写视频函数都是「写 tmp → `publish()` 原子 rename」。

输出目录在网络盘（NFS/SMB/s3fs/sshfs）上时这条从"稳妥"升级为"必须"：
多数网络文件系统不支持这种随机回写，**部分实现还会返回成功**。

### 8. 磁盘水位要提前算

转换的中间态很占地：scratch 里的 mp4、stage 下来的源文件、加上已产出的部分。
开跑前先估 `输出总量 ≈ 帧数 × 相机数 × 每帧压缩后字节`，再确认 scratch 分区
和输出分区各自够用。跑崩在 ENOSPC 上比跑崩在别的地方更浪费——它常常是在
写了几小时之后才发生。

`--stage-dir` 拷下来的源文件**用完立刻删**（`convert_shard` 的 finally 里）。

### 9. 源在慢盘/网络盘上时先顺序拷到本地再读

HDF5 的元数据访问是随机读，B 树每跳一次就是一个往返：网络盘上打开一个 2.2 GB
的 h5 要 ~10 s，而顺序拷同一个文件是链路速度。**先 stage 再处理**。
同理，网络盘上 `h5py.File` open 只有 ~5–10 次/s，提高并发无效——
RoboMIND v1.x 的对策是**按 task 探测**（相机/分辨率/指令在同一 task 内恒定，
每个 task 只开 1 条），把 10 万+ 次 open 降到几百次。

源本来就在本地 SSD 上时，stage 是纯浪费，别开。

### 10. 大规模小文件操作极慢，能省则省

`os.listdir` 十万级目录要几分钟；反复 `stat` 同一路径会把时间全耗在元数据上。
读后立即消费，测试场景给遍历逻辑加 early-stop。

### 11. 网络盘上的 mkdir / rename 不保证 POSIX 语义

并发 mkdir 可能报 EEXIST 而紧接着的 `isdir` 仍返回 False，于是
`os.makedirs(exist_ok=True)` **会抛异常**；`os.replace` 覆盖已存在文件也可能报
`FileExistsError`。`lerobot_io.ensure_dir()` / `publish()` 已经兜住这两种。
本地文件系统上这两条都不会发生，保留只是为了输出目录挂在网络盘的情形。

---

## 三、被并行放大的数据逻辑坑

### 12. ⚠️ 长链命令用 `&&` 不要用 `;`

一个转换脚本被 kill 之后，后续 finalize 因为用 `;` 连接照常执行，基于半成品
数据生成了「看起来正常」的 meta（episode 编号有跳变），而抽样校验恰好没抽到
坏区——排查花了很久。

**多阶段链上一步失败必须阻断下一步。** `run_local.py` 里 finalize 失败直接
`sys.exit`，绝不继续跑 validate。

### 13. 校验查全局不变量，不能只抽样

见上条。`validate.py` 的 1–6 项是全量检查，7–10 项才是抽样；
`--full-index` 读全部 parquet 核对全局 `index` 连续性，收尾必做一次。

### 14. 全局一致性要在 manifest 阶段一次定死

LeRobot 要求 `episode_index` 全局连续、`index` 列全局累计。并行转换下：

- **先跑单独的 manifest 阶段**（扫描一次、全局编号一次），转换只认 manifest，
  编号永远一致；坏 / 缺失的 episode 在扫描阶段就剔除，避免编号空洞
- 全局累计列先按 manifest 预估长度写入，最后 finalize 单进程校验、修正
- 任务表（`tasks.jsonl`）也在 manifest 阶段全局生成，避免各分片各建一套

### 15. 不要假设镜像/环境里有 ffmpeg CLI

探测（分辨率/帧数/codec）、编码、remux 全部走 **PyAV**（`pip install av` 自带
FFmpeg 库）。顺带解决了 `ffmpeg -itsscale` 的时间戳量化误差问题（见
`lerobot-v21-format.md`）。

### 16. 只装真正需要的依赖

`numpy/pandas/pyarrow/av` + 源格式所需的 `h5py`/`opencv-python-headless` 就够了。
转换是纯 CPU 任务，别装 torch。

---

## 四、调试与观测

### 17. 用输出目录做旁路观测，别只看日志

日志区分不了「在跑」和「活着但不产出」。数 `episodes_meta/` 的文件数两者都能
看出来：产出速率一目了然，卡住也是第一时间发现。`monitor.sh` 就是干这个的。

长跑用 `nohup` / tmux，把 stdout 落到文件，`print(..., flush=True)`。

### 18. 先用最小的数据集 / 最少 worker 跑通全链路，再放大

分片是否正确、依赖是否齐、内存够不够、磁盘够不够——**只有真跑一次才知道**。
因为幂等，**重跑零成本**。

顺序建议：本地 2 条 → `finalize --allow-missing` → `validate --episodes 2`，
schema 确认无误后再放全量。
