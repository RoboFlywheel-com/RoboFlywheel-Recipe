# Model assets

Review the [third-party model terms](../third-party-licenses.md) before
downloading weights, using model outputs for training, or sharing a cache
or container image. A successful hash check verifies file identity only.

The built-in `hand_bbox` operator declares a generic `StageRuntimeSpec`. Fixed SHA-256 hashes identify model files. Workers prepare them in their local caches before use. Model download directories stay out of the Recipe.

## How caching works and what it saves

### Lookup and publication

The complete model asset declaration defines a stable identity. With `contract_version=2`, the framework tries these options in order.

1. **Binding.** Use an explicitly bound read-only directory that passes verification.
2. **Seed root.** Use preloaded read-only assets for offline or image-based setups.
3. **Local cache.** Read `cache_root/assets/v2/<asset_id>`. A healthy hit needs no downloads, conversions, or write access for preparation.
4. **Prepare a new asset.** If the asset is missing or needs repair, lock by asset ID, download or convert it in a temporary directory, verify files and SHA-256 hashes, then publish atomically. Other processes check the cache again after acquiring the lock to avoid duplicate preparation on the same filesystem.

Incomplete directories fail cache validation. In online mode, the framework can repair them after acquiring the lock. With `offline=true`, a missing or corrupt cache fails immediately without downloading. The POSIX lock coordinates local processes only.

### Benefits

| Benefit | How it works |
| --- | --- |
| Fewer downloads and model conversions | Later tasks and Executions on the same Worker can reuse verified directories, reducing network use, preparation time, and conversion dependencies |
| Avoid duplicate preparation | Each asset has its own lock, and processes check the cache again after acquiring it |
| Avoid mixed versions and incomplete assets | A fixed asset identity, manifest and SHA-256 checks, and atomic publication constrain what Workers read |
| Repeatable offline runs | Prepare assets through bindings, preloaded seeds, or existing caches without online downloads |

Reuse requires a retained cache. `cache_root` is Worker-local by default, with no automatic node synchronization. New nodes need a local cache or externally provisioned seeds or bindings. This cache holds **model assets**. Inference outputs, Dataset caches, media scratch, and checkpoints use separate storage.

Use `source=binding|seed|cache|prepared` and `preparation_seconds` in logs to compare cache hits and preparation costs. Artifact `reused` status alone gives no evidence of a model cache hit or faster inference.

## Deployment configuration

```yaml
runtime:
  model_assets:
    contract_version: 2
    cache_root: /local/recipe-model-cache
    offline: false
    bindings: []
    seed_roots: []
```

| Field | Default or constraint | Purpose |
| --- | --- | --- |
| `contract_version` | Required when configured, either `1` or `2` | `seed_roots` requires `2` |
| `cache_root` | `paths.worker_root/model-cache` when no policy is configured | Writable local cache with atomic publication |
| `offline` | `false` | Disables network fetches. Required assets must already have a binding or usable cache entry |
| `bindings[]` | `[]` | Each entry has `stage`, `model`, and `root`, and binds a prepared directory directly |
| `prepare_python` | Current Python | Interpreter for conversion. Downloads use the calling process |
| `seed_roots[]` | `[]` | Read-only seed cache roots. They must not overlap with or contain `cache_root`, or vice versa |

`cache_root` is writable and `seed_roots` are preloaded inputs. Use separate directory trees. Workers each use local paths. Set up mounts and permissions before running.

## Asset declarations

Extension authors declare `StageRuntimeSpec`, `ModelAssetSpec`, and `ModelFileSpec` in the same Stage file. Remote files must use fixed HTTPS file URLs or `hf://owner/repo/file` with a full 40-character commit. Each file needs a 64-character lowercase SHA-256 hash. Converted assets need `prepare` and `prepare_version`. Pin Python dependencies to exact versions. Keep credentials out of model URLs.

## Hugging Face downloads

The `models` extra provides the HTTP client. To fetch `hf://` files, install
the Hub client separately in each Python environment that prepares assets.
After syncing the project environment, run the following command.

```bash
uv pip install --python .venv/bin/python 'huggingface-hub>=0.26,<2'
```

A subsequent exact `uv sync` can remove externally installed packages.
For a Docker build, put a pinned requirement such as `huggingface-hub==1.33.0`
in `model-requirements.txt` beside the build YAML and include it under
`python.requirements`. Declaring an `hf://` source alone does not install it.

```yaml
python:
  requirements: [model-requirements.txt]
```

A verified Recipe cache hit or a bound prepared directory skips the download.
Reading the Hub cache via `hf://` in offline mode still needs the client.
Track4World also uses it to locate a local snapshot. Review the client and
its dependencies separately when distributing a runtime image.

## Usage and acceptance

1. Install the extras the operator needs, such as `models` or `media`, and prepare system dependencies.
2. Run on a small input first. Check that the model cache files or binding target are readable.
3. Enable `offline` and run again. Confirm there are no hidden downloads and read back operator output.
4. For GPU operators, also check drivers, CUDA, frameworks, and `execution.stage_overrides`. The `gpu` extra installs only the NVML detection library.

`track4world_trace` uses the separate Deployment `track4world` runtime binding. Dyn-HaMR, MANO, and ViPE also have their own external repository or environment requirements. Verify those in addition to the generic model cache.

## Configuration limits

- `offline=true` limits generic model asset fetching. An operator can still use an explicitly configured model HTTP service, and third-party runtimes can have their own download behavior. Offline acceptance must cover every runtime path the operator uses.
- Reusing artifacts in the same Execution may skip model preparation and inference entirely. To verify offline operation or a new model environment, use a separate small task that exercises the model and inspect its output. A `reused` result only demonstrates artifact reuse.
- File hashes, dependencies, conversion versions, and binding directories are separate requirements. Check the model identity and dependency compatibility as well as directory existence. Model caches and bindings have retention rules separate from Dataset caches.
- Install model frameworks separately from the `gpu` extra. `gpus` and `gpu_memory_gb` provide resource requests and binding information. CUDA, operator, or model incompatibilities require their own fixes. See the [resource guide](resource-sizing.md#stage-concurrency-and-cpugpu) for concurrency and GPU memory limits.
