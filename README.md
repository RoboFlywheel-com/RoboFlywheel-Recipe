# RoboFlywheel Recipe

RoboFlywheel Recipe is an open-source framework for curating training data for embodied AI. It helps researchers turn robot demonstrations and agent interactions into reproducible datasets for pre-training, post-training, and **Recursive Self-Improvement (RSI)**.

A **data recipe** describes how to assess each source, which trajectories to include, how often to sample from each source, and how to prepare the selected data for training.

[Paper](https://arxiv.org/abs/2612.44705) · [Architecture](docs/architecture/overview.md) · [Run the example](#quick-start) · [Documentation](docs/README.md) · [Citation](#citation) · [Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

![Two sources feed independent governance pipelines. Three mixtures reuse their Catalogs. Training delivers samples to an external learning loop that generates new experience for the next round.](image/recipe-overview-light-en.svg)

## Why data recipes?

A robot can grasp objects on an empty table but struggles when other objects surround the target. Should the next training run include more demonstrations, a higher proportion of recovery attempts, or stricter video quality checks? Changing all three at once makes it hard to tell what helped.

Answering that question across datasets is expensive. Robots differ in camera placement, action spaces, and collection protocols. Scoring video and motion can take much longer than choosing a quality threshold. If each experiment starts with a fresh copy of the data and a different filtering script, it can be hard to reconstruct the training set.

**Govern once, mix many.** Recipe separates what we know about each demonstration from how we choose to use it. Compute scores and annotations once for a given source and pipeline. Reuse those observations to explore broad coverage for pre-training, a task-specific subset for post-training, or different sampling weights for the same trajectories.

## How Recipe works

An **Episode** is one demonstration or interaction trajectory. Its identity stays stable through filtering, checkpoint recovery, and selection. A declarative Recipe records the data decisions. A separate Deployment describes storage and compute, so the same workflow can run locally or on a Ray cluster.

1. **Govern each source independently.** Readers load data on demand. Built-in or custom operators score video, analyze motion, and annotate events. Governance records preserve filtering decisions alongside the original data. A **Catalog** exposes the fields available for selection.
2. **Mix from existing Catalogs.** Select active Episodes by quality, task, or other published attributes. Change a threshold or a sampling weight without decoding the source videos again. Each Mix produces a **Manifest** listing its members and a **Receipt** recording its inputs and weights.
3. **Deliver samples for training.** The Training module prepares images, states, action windows, and per-source statistics for a chosen Mix. The training program uses these artifacts to sample, normalize, and train the model.

## How Recipe supports RSI

Each generation of an agent produces experience that can inform the next. Recipe makes it possible to test a specific question across generations. For the grasping policy, **does sampling more recovery attempts improve performance in clutter without sacrificing performance on an empty table?**

| Step | Example from a robot learning to grasp |
| --- | --- |
| Establish a baseline | Record the demonstration set, selection rules, and sampling weights used for the first policy. |
| Collect new experience | An external evaluator identifies failures on cluttered tables. The next collection includes failed grasps and successful recoveries. |
| Test a hypothesis | Govern recovery trajectories as a separate source. Build two Mixes with identical Episodes and different sampling weights for that source. |
| Evaluate and repeat | Train both policies under the same conditions. Compare grasp success on held-out scenes and check for regressions on empty tables. Use the results to guide the next collection. |

Recipe records the data available to each experiment. The trainer controls sampling, and external evaluation guides which policy to deploy. Pairing each evaluation with its Manifest and Receipt preserves evidence of both improvements and regressions for the next round.

## Quick start

[Run Basic 208](examples/config/README.md#basic-208-end-to-end) on a local CPU with two included synthetic LeRobot datasets. The example processes **208 Episodes** and delivers **2,288 training samples** without credentials, a GPU, or model downloads.

Then [compare the three mixtures shown above](examples/config/README.md#compare-three-mixtures). Selecting one source reduces the set to 206 Episodes. Changing the weights from 70/30 to 50/50 keeps all 208. Both experiments reuse the same governance results.

## Explore the project

| Goal | Start here |
| --- | --- |
| Understand the design | [Architecture and RSI](docs/architecture/overview.md) · [Execution and recovery](docs/guides/operation.md) |
| Bring your own data | [Datasets](docs/guides/datasets.md) · [Operators](docs/reference/operators.md) · [Extensions](docs/extensions/operators.md) |
| Design an experiment | [Recipe fields](docs/reference/recipe.md) · [Mix comparisons](docs/guides/mix.md) · [Training data](docs/guides/training.md) |
| Run at scale | [Deployment](docs/reference/deployment.md) · [Storage](docs/guides/storage.md) · [Resources](docs/guides/resource-sizing.md) · [ECS](docs/guides/ecs.md) |
| Work with Recipe | [CLI and Python](tools/README.md) · [Examples](examples/README.md) · [Agent skills](skills/README.md) |

## Development setup

**Pre-Alpha** · `roboflywheel-recipe` 0.1.0.dev1 · Python 3.10–3.13 · Python package `recipe`

Public interfaces may change. Install `uv` outside the project environment. From the repository root, run `uv sync --locked --extra dev` with Python 3.11 or 3.12. Basic 208 also requires FFmpeg. See [Contributing](CONTRIBUTING.md#development-and-testing) for dependency notes and test commands.

The [local acceptance test](tests/integration/test_public_basic_208.py) checks the example and reads back its artifacts. Verify Docker, object storage, GPU workloads, and multi-node deployments in their target environments.

## Citation

If you use RoboFlywheel Recipe in your research, please cite our paper, [RoboFlywheel: Towards a Data-Centric Foundation for Embodied AI](https://arxiv.org/abs/2612.44705).

```bibtex
@misc{zhao2026roboflywheeldatacentricfoundationembodied,
  title={RoboFlywheel: Towards a Data-Centric Foundation for Embodied AI},
  author={Bo Zhao and Chaojian Li and Cong Yan and Ding Pan and Feiran Wu and Gen Li and Hao Zhao and Haoxiao Wang and Hu Wei and Jiancheng Zhu and Jiarui Guo and Jiawei Weng and Jingrun Du and Junhao Chen and Lan Yang and Minghu Wu and Qianhang Luo and Qianli Zhang and Saining Zhang and Tao Lin and Tong Zhu and Weiyi Lin and Wentao Lu and Wentian Shen and Yanpeng Liu and Yifan Jin and Yuanbo Lyu and Yuqian Fu and Yuxin Du and Zenan Meng and Zewei Ye and Zihao Nan and Zile Zhong and Zimeng Zeng},
  year={2026},
  eprint={2612.44705},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.44705},
}
```

## License

Copyright 2026 RoboFlywheel. Recipe is licensed under [Apache-2.0](LICENSE). See the [project notice](NOTICE) and [third-party notices](recipe/THIRD_PARTY_NOTICES.txt).

Some optional models have research or non-commercial restrictions. Check the [model terms](docs/third-party-licenses.md) and [asset guide](docs/guides/model-assets.md#hugging-face-downloads) before running them or redistributing cached weights.
