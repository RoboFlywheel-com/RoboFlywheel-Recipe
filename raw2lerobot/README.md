# raw2lerobot

把机器人/VLA 原始数据集转换成 **LeRobot v2.1** 格式的 Claude Code skill，
外加一份 `meta/schema.json` 维度语义映射。

从多次真实转换（合计 ~25 万 episode / 十几 TB）沉淀出来，全程在本地磁盘上跑，可选多机分片。

## 安装

解压到 Claude Code 的 skills 目录即可：

```bash
mkdir -p ~/.claude/skills
tar xzf raw2lerobot-skill.tar.gz -C ~/.claude/skills/
```

装好后在 Claude Code 里说「转 lerobot」「convert to lerobot」或点名某个数据集
就会触发；也可以直接 `/raw2lerobot`。

> 如果你的 `CLAUDE_CONFIG_DIR` 不是 `~/.claude`，解压到那个目录下的 `skills/`。
> 某些网络盘/对象存储挂载点不支持软链，这种情况下**复制进去**，不要 `ln -s`。

## 依赖

纯 CPU，不需要 GPU，不需要 torch，也**不需要 ffmpeg CLI**
（探测/编码/remux 全走 PyAV）：

```bash
pip install numpy pandas pyarrow av
# 按源格式再加：h5py（HDF5 源）/ opencv-python-headless（JPEG-in-HDF5）
# 可选：lerobot —— 装了的话 validate.py 会额外跑官方 loader 校验
```

## 先自检

拷完模板后跑一次，几秒钟，能确认本机 PyAV/pyarrow 齐不齐、脚本对不对：

```bash
cp -r ~/.claude/skills/raw2lerobot/templates ./work && cd work
python3 selftest_schema.py
```

它会造一个 layout 已知的合成数据集，验证 schema 推断能还原出正确布局、
校验器能抓住 13 种写错法。

## 从哪读起

| 文件 | 内容 |
|---|---|
| `SKILL.md` | 七阶段流水线、文件契约、11 条不可协商的规则 |
| `references/lerobot-v21-format.md` | 输出格式规范 + 校验失败对照表 |
| `references/schema-json.md` | `meta/schema.json` 规范 + 旋转表示判别表 |
| `references/pitfalls.md` | 并行/长跑的 18 条踩坑 |
| `references/worked-examples.md` | 五个已完成转换的决策与坑，用来挑对标 |
| `references/source-survey.md` | 阶段 0 源普查要测什么 |
| `references/annotation-format.md` | `raw_annotations.jsonl` 统一格式 |

`templates/` 里 `lerobot_io.py` / `finalize.py` / `validate.py` / `run_local.py` /
`schema_probe.py` / `validate_schema.py` / `selftest_schema.py` 是**数据集无关**的，
直接复制不用改；每个数据集只需要自己写 `scan_source.py` / `build_manifest.py` /
`convert_shard.py` 三个脚本，按 SKILL.md 里的文件契约产出即可。
