# RoboFlyWheel-Recipe: A Reproducible Data Recipe Pipeline for Embodied Modeling

<p align="center">
  <b>Episode-Granular Governance | Declarative Recipe | One-Click Reproducibility | Govern Once, Mix Many</b>
</p>

**Govern once, mix many.**

From multi-source data governance to training data delivery, every round of data exploration is distilled into a reproducible recipe for training.

---

## Overview

RoboFlyWheel Recipe is a data governance and training data recipe framework for Embodied AI. It treats the Episode as the smallest unit of governance, allowing each data source to be independently quality-checked, annotated, and filtered, and composes the governance results into multiple data recipes for pre-training and post-training. The entire workflow is declared in a single Recipe, which can run the full pipeline or selected modules, satisfying both reproducibility and iteration needs.

The core idea is simple: **expensive governance runs only once; high-frequency filtering and mixing move no data and re-run no governance.** Every mix produces a Training Manifest with a unique identity — govern once, mix many.

![RoboFlyWheel Recipe Overview](image/recipe-overview-light-en.svg)

---

## 🗺️ Roadmap

The planned first release focuses on the core recipe engineering framework, foundational operators, and examples that run the full pipeline end to end.

- [ ] Release the core framework and foundational operators, targeted for completion by the end of October
- [ ] Continuously improve the operator set and framework stability as a long-term effort

Future development will focus on improving the execution efficiency and stability of the governance operator suite.

---

## 🚀 Quick Start

A single call executes a complete Recipe. Existing module results that have passed validation are reused automatically, so one scheduled run yields both the data and the mixture needed for training. The deployment.yaml file configures the recipe's execution environment, covering non-business settings such as log storage and artifact storage.

```python
result = run(
    recipe="recipe.yaml",
    deployment="deployment.yaml",
    execution_id="pretrain-v3-001",
)
```

The `modules` argument lets you run only the specified stages or modules — for example, Govern or Mix — with full flexibility:

```python
# Govern a single source only
run(recipe, deployment, execution_id="pretrain-v3-001", modules=["govern.droid"])

# Build a specific recipe from an existing Catalog
run(recipe, deployment, execution_id="pretrain-v3-001", modules=["mix.pretrain_base"])

# Materialize a dataset from an existing Training Manifest
run(recipe, deployment, execution_id="pretrain-v3-001", modules=["export"])
```

---

## ✨ Why Data Recipes

Embodied training rarely relies on a single dataset. The real cost usually lies not in data volume itself, but in four recurring problems:

* **Diverse sources**: robot platforms, collection pipelines, field semantics, and quality standards all differ, so quality metrics and filtering thresholds cannot be applied one-size-fits-all; no single governance pipeline can be forced onto every source, and each source must be governed independently;
* **Different stages**: pre-training pursues coverage and diversity, while post-training pursues alignment with specific tasks; the same data must be recombined repeatedly under different filtering criteria and mixture ratios, rather than being locked into a single use after one governance pass;
* **Frequent experimentation**: filtering thresholds and sampling ratios are the most frequently adjusted variables in experiments; if every change meant copying data or re-running governance, storage and compute costs would multiply, and experiments would become hard to compare consistently;
* **A remaining gap before training**: between governance completion and training, governance results, filtering criteria, sampling weights, and normalization statistics are usually scattered across scripts and informal conventions, making it hard to reconstruct after the fact "what data this model was actually trained on."

We believe that, for a pre-training platform, a roadmap that honestly records what works and what does not is far more valuable than a carefully curated set of highlights. It should be noted that pre-training does not guarantee model improvement; with poorly aligned data, a mixed-training scheme can even hurt downstream task performance. We do not claim that "pre-training on this platform makes models stronger"; instead, we **provide an end-to-end solution that makes data easy to onboard and process, generates data recipes, and lets their applicable boundaries be proven in training.** Only by knowing which pre-training recipes work on which benchmarks — and which are ineffective or even harmful — can the community be spared wasted compute.

---

## 🧩 Our Solution

What a Recipe reproduces is not a static copy of data, but the **complete decision process from source data to the training entry point**: which data underwent what governance, which episodes were retained, how different sources were sampled, which normalization parameters were used, and how the data was ultimately delivered to training.

### One Recipe, Four Stages

| Stage | What it does | What you get |
| --- | --- | --- |
| **Govern** | Each source independently undergoes quality inspection, annotation, filtering, and training data optimization | Recoverable, auditable governance results |
| **Catalog** | Organizes governance results into a unified columnar query surface | Governance fields that can be filtered quickly across sources |
| **Mix** | Declares filtering criteria, sampling weights, and normalization strategy | A Training Manifest with a unique identity |
| **Deliver** | Delivers a logical manifest directly, or materializes a standard dataset on demand | Input that connects directly to training |

A Recipe fixes this pipeline into four stages with clear responsibilities: governance results are decoupled from training recipes; one set of governance results can be composed into multiple Mix cards, and the same Mix card can be delivered either as a zero-copy Manifest or as a materialized dataset. Given the same source data version, governance declarations, and Mix card, the same training data recipe can be reproduced, with the origin and decisions of every Episode traceable.

### Efficient Engineering Architecture

| Feature | How | What you get |
| --- | --- | --- |
| **High-performance execution** | Lazy per-Episode reads with one download and one decode on demand; distributed computing with checkpoint-based resumption | Less I/O, fast large-scale governance, and low-cost recovery from interruptions |
| **Open operator system** | Official and custom operators share the same interface and are freely composed in a Recipe by registered name | Your scorers and taggers mix on equal footing with official operators |
| **One-click recipe reproducibility** | All decisions across governance, filtering, mixing, normalization, and delivery are captured in one declarative Recipe | A single execution entry point plus auditable evidence: the same Recipe and source data reproduce the same training data |

A distributed architecture keeps large-scale governance fast and stable; operators support custom registration so the ecosystem can grow; and the Recipe covers the full pipeline from data to training data, so every recipe is reproducible.

### Recipe Example

A Recipe organizes multi-source governance, mixing, and delivery in a single declaration; the stages can run together or be reused independently:

```yaml
# Only the main structure is shown; some fields are omitted
recipe:
  name: pretrain_v3
  schema_version: "0.1"

# Govern is the heavy lifting: each source is governed, resumed, and reused independently
govern:
  droid:
    reader: {paths: [oss://datasets/droid]}
    pipeline: [motion_smoothness_scorer, episode_success_tagger]
    # outputs, writer, and Catalog configuration omitted

  ego4d:
    reader: {paths: [oss://datasets/ego4d]}
    pipeline: [blur_scorer, hand_detector]
    # outputs, writer, and Catalog configuration omitted

# Mix is lightweight: reuse governance results, adjust filtering criteria and sampling weights
mixes:
  pretrain_base:
    sources:
      - use: droid
        where: [motion_smoothness > 0.5, success = true]
        weight: 0.7
      - use: ego4d
        where: [blur_score < 0.3, hand_visible = true]
        weight: 0.3
    normalization: {strategy: per_source, mode: mean_std}

  posttrain_tabletop:
    sources:
      - use: droid
        where: [motion_smoothness > 0.8, success = true]
        weight: 1.0

# Export runs on demand
export:
  from: pretrain_base
  format: lerobot_v21
  # materialization parameters such as dataset_name and media omitted
```

---

## 🎯 Model Training Integration

Our key designs for training integration are as follows:

### Unified Embodied Data Schema for Model Training

#### Unified Data Format

A unified dataset format is the starting point for sound data processing. We standardize the dataset format on LeRobot and provide a skill that converts datasets from different formats (mcap, hdfs, etc.), serving as the entry point to the data processing pipeline of a data recipe.

#### Unified Action Dimension Semantics

A major challenge in model training today is that action dimensions differ across robot embodiments, so adapting to each embodied form takes considerable effort. Moreover, **there is no established consensus on the best input representation design**. We therefore leave representation design to the user, while unifying the semantics of action dimensions across embodiments. The design is as follows:

```json
{
  "ee_pose": [{
      "side": left or right,
      "action": [data index],
      "observation": [data index]
    }, {...}],
  "gripper": [{...}, {...}],
  "hands": [{...}, {...}],
  "arm_joint": [{...}],
  "head": {...},
  "waist": {...},
  "mobile_base": {...},
  "mano": [{...}],
  "others": [{...}],
  "main_camera_extrinsics": {...},
  "main_video_view":  [
    {
      "key_name": string,
      "side": left | right | front | top | back | bottom | top_front | top_left | top_right | unknown,
      "type": image | depth | tactile,
      "distort": fisheye | pinhole | common,
      "camera_intrinsics": {...}
    }, ...],
  "wrist_video_view": [{...}],
  "other_video_view": [{...}]
}
```

The core is to decompose the action dimensions of different embodiments into parts such as end-effectors, grippers, joints, and the mobile base, and to extract the practical semantics of camera views, such as the main view and fisheye lenses. Each action dimension also records the index of its corresponding data. Through this unified action-semantics → data-space mapping, our SDK makes it easy to assemble a user-designed action representation, reducing the cost of analyzing embodiment-specific data mappings one by one.

#### Unified Subtask Annotation Format

Annotation formats vary widely across existing datasets, and so do their storage locations — one reason why slicing subtasks for model training is so time-consuming and labor-intensive. We provide a unified annotation file format that supports multiple different annotations for the same episode.

### Configurable Training Parameters

The core of this design is to **move all preprocessing ahead of training into the recipe**: which datasets to use, in what proportions to mix them, how to normalize, and which modules to freeze or train — all declared in a single YAML file. The recipe exposes three categories of tunable parameters: **sampling ratios**, **normalization strategy**, and **freeze/train strategy**, demoting tuning **from "changing code" to "changing configuration"**: twenty mixture ratios are simply twenty YAML files sharing the same governance results — **no data movement, no governance re-runs; adjusting a mixture takes a one-line change** — so filtering and mixing can iterate at high frequency without affecting each other.

### Training Execution

Once an experiment is written into a recipe, launching it takes a single standard command: a plain `accelerate launch` connects directly to training.

```shell
accelerate launch --num_processes 8 --deepspeed_config_file ds_config.json scripts/run_recipe_train.py --recipe dataset/recipes/experiment.yaml --cache_root  --save_dir  --lr 1e-5 --batch_size 16
```

---

## 📌 Project Status

RoboFlyWheel Recipe is under active development; interfaces and configurations may change between versions. The release plan and open-source license will be announced with the first official release. Feedback and use cases are welcome via Issues.
