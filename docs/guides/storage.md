# Built-in storage and credentials

## Provider

| Provider | Purpose | Required configuration |
| --- | --- | --- |
| `posix` | Local disk or mounted shared disk | `root_uri`, `scope=node_local\|cluster_shared` |
| `aliyun_oss` | Dataset input, artifact publication, and Training target | `root_uri: oss://bucket/prefix`, credentials or explicit read-only `anonymous` |
| `modelscope` | Dataset source | `root_uri=modelscope://datasets/<namespace>/<repo>`, `options.endpoint=<HTTPS origin>`. Set the token or revision as the source requires |

Install the OSS dependency.

```bash
python -m pip install '.[oss]'
```

## Minimal Aliyun OSS configuration

Replace the paths, bucket, endpoint, and profile name with actual values.

```yaml
schema_version: '3'
paths:
  local_root: /local/recipe-driver
  worker_root: /local/recipe-worker
storage:
  sources:
    - provider: aliyun_oss
      root_uri: oss://example-bucket/input
      credential_profile: oss_dev
      options:
        endpoint: https://oss.example.com
  publication:
    provider: aliyun_oss
    root_uri: oss://example-bucket/output
    credential_profile: oss_dev
    options:
      endpoint: https://oss.example.com
    mode: unified
execution: {}
runtime: {}
```

Use a full `oss://bucket/input/dataset` URI in the Recipe Reader's `paths`. A public read-only source can use `auth_strategy: anonymous`. Use credentials for authorized writes.

## Credential file

Create a TOML file outside the repository.

```toml
[profiles.oss_dev]
provider = "aliyun_oss"
access_key_id = "REPLACE_ME"
access_key_secret = "REPLACE_ME"
# security_token = "REPLACE_ME"  # STS only
```

Then set permissions and bind the file.

```bash
chmod 600 /absolute/path/credentials.toml
export ROBOFLYWHEEL_CREDENTIALS_FILE=/absolute/path/credentials.toml
```

The file must be a regular file owned by the current user, with permissions no broader than `0600`. Symlinks are rejected. Set `endpoint` in Deployment and keep it out of the credential profile. Keep real TOML contents, environment variable values, and tokens out of Recipes, images, logs, and frozen Deployment snapshots.

You can also use Worker-local environment variables. For the `oss_dev` profile, use the following names.

```text
ROBOFLYWHEEL_CREDENTIAL_OSS_DEV_ACCESS_KEY_ID
ROBOFLYWHEEL_CREDENTIAL_OSS_DEV_ACCESS_KEY_SECRET
ROBOFLYWHEEL_CREDENTIAL_OSS_DEV_SECURITY_TOKEN
```

For generic fields, use `ROBOFLYWHEEL_CREDENTIAL_<PROFILE>_FIELD_<FIELD>`. Aliyun OSS also supports `ALIBABA_CLOUD_ACCESS_KEY_ID`, `ALIBABA_CLOUD_ACCESS_KEY_SECRET`, and `ALIBABA_CLOUD_SECURITY_TOKEN`. Node environment variables take precedence over credential files. Every Worker in the cluster must be able to resolve the same profile.

## Acceptance

After parsing the configuration, verify real OSS in an approved, isolated test prefix. Run a minimal Govern → Mix pipeline, read back the remote Manifest and Receipt, and run again to check reuse. Adding another object store requires an extension. See the [storage extension guide](../extensions/storage.md).

## Paths, mounts, and caches

| Path or setting | What belongs there | Requirements |
| --- | --- | --- |
| `paths.local_root` | Driver-local plans, checkpoints, Catalogs, and temporary state | Requires usable local disk. Retain this directory for recovery. Putting logs or the workspace on NAS leaves local recovery state on the local disk |
| `paths.worker_root` | Worker scratch, media work directories, and the default model cache root | Use writable local disk on each node. Resolve container mount issues without switching scratch to NAS |
| `paths.shared_root` | Shared workspace or Dataset cache, selected by `workspace` or `dataset_cache` | Before marking a path shared, verify that all relevant nodes see the same filesystem. Identical path strings alone do not establish this |
| `storage.sources[]` | Provider, version, and credential binding for input URIs | Cover the Reader's actual inputs. With `cluster_shared`, you still need to arrange access to local inputs on Workers |
| `storage.publication` / `storage.training` | Official governance, selection, and training artifacts | Keep these separate from temporary caches. A new artifact location leaves old Receipt references intact |

`scope=node_local|cluster_shared` declares storage visibility. Mounting and file synchronization are separate. In Docker, check each configured path from inside the container. The framework checks the Driver state and Worker scratch filesystems directly. A Docker Desktop or Colima shared directory requires its own check even if it is backed by a local host disk.

Dataset input cache mode `storage.cache.mode` defaults to `run_scoped`. Framework-managed input copies enter the cleanup flow after consumption and publication. `reusable` keeps reusable copies. Network requests can still occur, and capacity and backups must be managed separately. The mode applies only to managed cache copies and preserves source Datasets and official artifacts. Model caches, Work media scratch, and checkpoints have separate retention. The framework rejects the old `cache.max_bytes`, watermark, and lease capacity settings. `delete_concurrency` controls concurrent deletions only.

Changing `run_scoped` to `reusable` requires a new Execution. An empty cleanup queue alone cannot confirm that scratch is clear on every node. Check the node, path, and active work instance. Clean up only rebuildable caches that are confirmed unused, and preserve official artifacts and recovery state.

`storage.transfer.max_concurrent_requests` and the upload limit apply per process. Cluster-wide request rates can grow as you add Workers. Model APIs have their own rate limits and client settings, separate from OSS transfer concurrency.

## Governance publication and data materialization

The default `storage.publication.mode=unified` writes governance and other artifacts to an explicit publication root, which supports read-only inputs. `sidecar` associates governance artifacts with source locations and requires write access there. A read-only ModelScope source requires unified mode. Treat read-only inputs and sidecar write access as distinct settings.

`materialization.source_passthrough` belongs in Govern.

- `none` (default) preserves the target format's structural fields and declared Stage outputs when materializing a Dataset. It does not guarantee a copy of every original action, state, or video.
- `all` preserves unmodified source fields and media during materialization. Use it for a complete, self-contained derived Dataset, with higher read, copy, and write costs.

For a standalone target Dataset, set the retention policy explicitly and check the metadata fields, payload, and actual media. Governance scores and tags record governance facts. Dataset outputs need separate declarations. A Mix Manifest records members and read descriptors. A full copy of source data requires separate materialization. For `partial/failed` and recovery limits, see the [operation guide](operation.md#processing-governance-publication-and-dataset-completeness).
