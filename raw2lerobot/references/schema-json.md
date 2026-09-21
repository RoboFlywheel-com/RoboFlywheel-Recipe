# meta/schema.json —— 维度语义映射

> `info.json` 说 `action` 是 `float32[14]`。它不说第 7 维是左夹爪还是右臂第一关节，
> 也不说第 3–6 维那四个数是 `wxyz` 还是 `xyzw`。
> 这份文件就是回答「第 i 维是什么」的，一个数据集一份。

---

## 一、为什么需要它

跨数据集 co-train 的第一道坎不是模型，是**每家的维度约定都不一样**。同一批
RoboCOIN 子集里，臂/夹爪的排布、旋转表示、左右顺序六个维度上没有一次是一致的。
只要下游想把 A 的 14 维和 B 的 16 维拼到同一个 action space，就必须先有一张
「物理语义 → 存储位置」的对照表，否则每接一个数据集就得手写一份转换代码。

schema.json 就是这张表。它把 `ee_pose` / `gripper` / `arm_joint` / `head` /
`waist` / `mobile_base` / `hands` / `mano` 这些**物理概念**，映射到
**parquet 的物理坐标**（第几列、列内数组的哪几个下标）。

### 为什么用列序号而不是列名

因为下游是按 parquet 的物理布局取数的，而**列名是 info.json 的说法，列序是文件的事实**。
两者可以不一致，也确实出现过不一致。更实际的原因是：这份 schema 要能在没有
info.json 的情况下单独把 parquet 读对。

所以规则是：**除了视频的 `key_name`，输出里不出现任何 feature 名和 info.json 的索引号。**
视频是例外，因为一路视频除了 key 名没有别的寻址方式。

### 前置条件：列顺序必须全局一致

`col_idx` 只有在「每条 episode 的列顺序都相同」时才成立。
`finalize.py` 校验的是 feature **集合**一致，不查顺序；顺序错乱不会被本流水线
其它任何一项检查发现，但会让 schema.json 整体失效。
`schema_probe.py` 会读所有 parquet 的 footer 核对这一点，不通过直接判 fatal。

---

## 二、三步生成

```bash
python3 selftest_schema.py                                    # 先自检（几秒）

# a. 提证据（确定性，不需要模型）
python3 schema_probe.py --dataset <ds> --out-root $OUT --emit-prompt

# b. 看证据 + 看截图，写 <OUT>/<ds>/meta/schema.json

# c. 用真实数据反验
python3 validate_schema.py --dataset <ds> --out-root $OUT
```

`selftest_schema.py` 造一个 layout 已知的合成数据集，验证 probe 能推出正确布局、
validate 能抓住 13 种写错法。跑一次就知道本机 PyAV/pyarrow 齐不齐、两个脚本对不对，
没有理由跳过。

**a** 产出 `<ds>/schema_evidence/`：

| 文件 | 内容 |
|---|---|
| `evidence.json` | 物理列清单（序号/名字/arrow 类型/shape）、逐维统计、**旋转候选**、恒定维 |
| `frames/*.jpg` | 每路相机 2 帧（深度做了对比度拉伸，否则截图全黑看不出是深度图）|
| `prompt.txt` | `--emit-prompt` 时生成，供外部 VLM 管线直接用 |

**b** 这一步需要判断的只有两类东西：截图里的视角语义，和证据包没能判死的旋转类型。
其余都是抄证据包。

**c** 不是格式检查，是**用 parquet 里的真实数值反推**：声明四元数就验模长，
声明 6D 就验正交归一。猜错的在这里会被打回来。

---

## 三、字段规范

顶层：

```
ee_pose[]  gripper[]  hands[]  arm_joint[]  head{}  waist{}  mobile_base{}
mano[]  others[]  main_camera_extrinsics{}
main_video_view[]  wrist_video_view[]  other_video_view[]
```

⚠️ 形状不统一是规范本身的事实：`ee_pose`/`gripper` 是数组，`head`/`waist`/
`mobile_base` 是单对象。写解析器时两种都要兼容
（`validate_schema.py` 的 `as_list()` 就是干这个的）。

### 信号组

```json
{"side": "right",
 "rotation_type": "quaternion", "rotation_order": "xyzw",
 "rotation_confidence": "high",
 "action":      [{"col_idx": 3, "shape": [7], "col_arr_idx": [0, 3]},
                 {"col_idx": 3, "shape": [7], "col_arr_idx": [3, 7]}],
 "observation": [{"col_idx": 1, "shape": [7], "col_arr_idx": [0, 3]},
                 {"col_idx": 1, "shape": [7], "col_arr_idx": [3, 7]}]}
```

- `col_idx`：parquet 物理列序号，0 基
- `col_arr_idx`：**左闭右开**
  - 标量列 → `0`，配 `"shape": [1]`
  - 1-D 数组列 → `[lo, hi)`
  - 多维列 → 逐轴 `[[lo,hi), [lo,hi)]`，按行主序展平寻址
- `shape`：该列的完整 shape，**不是切片宽度**
- 只有 `ee_pose` 带三个 `rotation_*` 字段
- `side` 单臂默认 `right`

**本 skill 的两条裁决**（原始模板在这两处不自洽，不定死会导致每次转换产出不同）：

1. **`observation` 的条目同样带 `shape`**。原模板的 observation 示例省了它。
   多这个字段不影响任何下游解析，但少了它就无法做越界校验。
2. **9 维旋转矩阵**（`endRotationMatrix` 这类）不在允许的四个
   `rotation_type` 值里。如实写 `"rotation_matrix"` 并标注，
   `validate_schema.py` 会给一条 WARN 提醒去和下游确认，不要硬塞成 `rotation_6d`。

### 两条顺序约定

都是下游按位置取数的前提，也都能被数值校验：

- **`ee_pose` 先平移后转角**。把 `action` 数组里的条目按声明顺序拼起来，
  应该是 `xyz` + 旋转块。旋转块跑到前面去会被 validate 抓到
  （dims 0:4 自己就是单位模长 = 顺序反了）。
- **`gripper` 开合度排第一，且单独一维**。

### 视角组

```json
{"key_name": "observation.images.top", "side": "top", "type": "image",
 "distort": "pinhole", "camera_intrinsics": null, "undistorted_from": null}
```

- 三个 bucket 的 `key_name` 并集必须**恰好等于**全部视频 key，不重不漏
- `main_video_view` **有序**，越靠前优先级越高；下游单视角训练取第一个
- `wrist_video_view` 的 `side` 只能 `left`/`right`
- `camera_intrinsics`：本流水线的可选 `meta/camera_calibration.jsonl` 存在时从那里填，
  否则写 `null`（不要省略字段）
- `undistorted_from`：某路是另一路去畸变来的才填，否则 `null`。
  漏填会让下游把同一个物理相机当成两个独立视角

---

## 四、旋转表示判别

**这一节的判据都是可计算的**，`schema_probe.py` 已经在所有 3/4/6/9 宽滑窗上跑完了，
结果在 `evidence.json` 的 `rotation_candidates` 里。不要凭 min/max 表猜。

| 宽度 | 判据 | 结论 |
|---|---|---|
| 4 | 逐帧 `‖q‖ = 1`（容差 2e-2）| **quaternion**，确定 |
| 9 | `R Rᵀ = I` 且 `det = +1` | **rotation_matrix**，确定 |
| 6 | 前 3 后 3 各自单位模长**且**点积为 0 | **rotation_6d**，确定 |
| 3 | `max‖r‖ > π` | **排除 axis_angle**（`euler_not_axis_angle`）|
| 3 | `max‖r‖ ≤ π` | axis_angle 与小角度 euler **无法区分** |
| 任意 | 绝对值上界落在 (4, 180] | 疑似**度制**，不是弧度 |

几个要点：

- ⚠️ **`euler_not_axis_angle` 只是排除，不是确认**。`max‖r‖ > π` 说明这三维不可能是
  轴角，但不说明它是旋转 —— **7 自由度关节向量的大多数 3 维窗口也超过 π**，
  照样会被判上。这一条判定要结合列的角色看：如果整列是关节角，直接忽略。
- **6 维块的默认答案不是 rotation_6d**。`[x,y,z,rx,ry,rz]`（位置 + 轴角）
  常见得多，它会在单位模长这关直接挂掉。两条判据必须同时成立才算 6D。
- **四元数分不出 `wxyz`/`xyzw` 时不要硬填 high**。判据是：实部
  `w = cos(θ/2)` 在转角小于 180° 时绝对值最大，且多数管线会做符号规范化让
  `w > 0`。`evidence.json` 给了 `abs_mean_per_dim` 和 `frac_positive_per_dim`
  两列，两者指向同一端才算 high；`order_margin` 很小（两端差不多大）就是 medium。
- **`max‖r‖ ≤ π` 时不能标 high**。数值上 axis_angle 和 euler 完全兼容，
  这时候唯一的证据来自源数据的约定（控制器文档、原始字段名），
  没有就老实写 medium/low。validate 会对「≤ π 却标 high」给 WARN。
- **同一个块在多个偏移上都通过**是常态（`[2:5)`、`[3:6)`、`[4:7)` 都判 euler）。
  `alt_offsets` 列出全部可能，代表偏移按两条物理理由挑：避开恒定维，
  以及**窗口内各维量纲要接近**（`[z, roll, pitch]` 跨 0.25 m 和 3.1 rad，
  离散度 12×；`[roll, pitch, yaw]` 只有 1.07×）。挑出来的仍然要人确认。
- **恒零维**：`evidence.json` 的 `const_dims` 标出了 std=0 的维度。
  这些通常是「该任务用不到的那只手」的占位，归一化时会被零方差炸掉。
  它们仍然要被 schema 覆盖（进 `others` 或对应组），只是下游要知道能丢。

### 规范的一个局限：action 和 observation 旋转表示不同

`rotation_type` 是**条目级**的，一个 `ee_pose` 条目里 action 和 observation
共用一个值。真实数据集里「observation 存四元数、action 下发轴角」是存在的，
这时唯一的表达办法是**拆成两个条目**：一个只带 `action`，一个只带 `observation`，
`side` 相同。`validate_schema.py` 允许这种同 side 拆分，但两个条目都带
`action`（或都带 `observation`）仍然报错。

---

## 五、视角判断

只看截图，**不要照搬 key 名**——`cam_2` / `top` / `head` 都见过名不副实的。

- `side`：镜头相对工作台的位置。俯视 → `top`，正对 → `front`，
  斜上方 → `top_front` / `top_left` / `top_right`
- `type`：`evidence.json` 的 `depth_video_keys` 已经按视频流的 `pix_fmt`
  判好了（`gray`/`gray16be` = 深度），比声明可靠——v2.1 的深度也声明成 3 通道，
  所以光看 shape 区分不出来
- `distort`：画面直线在边缘明显弯曲 → `fisheye`；正常透视 → `pinhole`；
  已经去过畸变 → `common`
- `main_video_view` 的排序标准是**能不能完整看到整个任务执行过程**，
  一般鸟瞰或正面视角优先；腕部视角永远不进 main

---

## 六、校验规则（validate_schema.py）

| # | 检查 | 失败的含义 |
|---|---|---|
| 1 | 组名、list/object 形状、枚举值合法 | 格式错 |
| 2 | `col_idx` 存在、`col_arr_idx` 不越界、`shape` 与真实列一致 | 寻址错 |
| 3 | 没有语义条目指向五个记账列 | 把 `index` 当信号了 |
| 4 | 同一 `(col, dim)` 不被两个条目认领 | 重复声明 |
| 5 | **覆盖性**：每个非记账维度都被某个条目认领 | 漏描述，该进 `others` |
| 6 | **旋转自证**：声明什么就验什么的代数性质 | 猜错了 |
| 7 | 平移在前旋转在后；夹爪开合单独一维排第一 | 顺序错 |
| 8 | 三个视角 bucket 恰好划分全部视频 key；深度类型与流格式一致 | 漏/重/类型错 |
| — | 列顺序全局一致（复用 schema_probe 的检查）| `col_idx` 整体失效 |

第 5 项默认是 WARN，`--strict-coverage` 升级为 FAIL。
第 6 项是这套校验存在的理由：**别的检查只能证明 schema.json 自洽，
只有它能证明 schema.json 是对的**。

---

## 七、外部 VLM 管线的 prompt

`schema_probe.py --emit-prompt` 生成的 `prompt.txt` 已经把证据包拼好了，
截图需要以图片形式随 prompt 一并输入（列表在文件末尾）。

如果对接的是上游那套 `${...}` 模板管线，对应关系是：

| 模板变量 | 本流水线的来源 |
|---|---|
| `meta` | `meta/info.json` |
| `sample` | parquet 第一行 → 已被 `evidence.json` 的 `columns[]` 取代（更全） |
| `stat` | 数组列维度与数值范围 → `evidence.json` 的 `columns[].dims` |
| `video_keys` + 图片 | `evidence.json` 的 `video_keys` + `frames/*.jpg` |

`evidence.json` 比原模板的 `sample` + `stat` 多给了三样东西，也是主要价值所在：
**物理列序号**、**算完的旋转候选**、**恒定维标记**。
拿模型去猜前两样，是这份 schema 最容易出错的地方。
