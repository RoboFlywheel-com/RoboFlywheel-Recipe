# Storage backend extensions

Add a Dataset source or artifact store without changing business operators. Readers and Writers keep using the framework interfaces. Put provider configuration in Deployment and keep the vendor SDK and credential handling inside the extension package. See the [operation guide](../guides/operation.md) for environment configuration.

## 1. Choose an interface

| Backend type | Recommended implementation |
| --- | --- |
| Object storage | Implement `ObjectTransport` and reuse the URI handling, commits, verification, and write policies in `PolicyObjectArtifactStore` |
| Other storage | Implement [ArtifactStore](../../recipe/common/storage/base.py) or [DatasetSource](../../recipe/common/storage/sources.py) directly, depending on the role |
| Supports both input and output | Provide separate `build_source` and `build_store` functions. Use read-only configuration for the source |

A typical object storage call chain looks like this.

```text
Reader / Writer → ArtifactStore / DatasetSource
                → PolicyObjectArtifactStore
                → Your ObjectTransport
                → Backend client or SDK
```

The extension package should include the transport, provider registration, validation, and tests. Install the same version on the Driver and relevant Workers. Import heavy or vendor dependencies at construction time so users of other providers can skip them.

## 2. Implement ObjectTransport

See [ObjectTransport](../../recipe/common/storage/object.py) for the full signatures. It is a structural protocol, so inheriting from a base class is optional.

| Interface | Required behavior |
| --- | --- |
| `capabilities` | Declare only verified backend capabilities for multipart upload, conditional writes, copying, and content versions |
| `head_object` | Return the size, version or ETag, and metadata. Map missing objects and insufficient permissions to their respective storage exceptions |
| `list_common_prefixes` | Follow pagination through every page |
| `open_object` | Return a closable binary stream and enforce the `[start,end)` range and `expected_version` |
| `upload_file` | Upload a local file by streaming or multipart upload. The final commit must enforce `forbid_overwrite` atomically |
| `put_bytes` | Support no-overwrite writes and conditional updates with `expected_etag`. A check followed by a write cannot guarantee atomicity |
| `copy_object` | Enforce the destination's no-overwrite constraint and preserve the supplied metadata. Reject large objects explicitly if they cannot be split |
| `delete_object` | Delete only the specified object. The higher-level policy determines whether deletion is allowed |
| `probe_multipart` | Exercise the declared multipart capability and clean up incomplete uploads on failure |

The adapter must also meet these requirements.

- **Consistent identity.** Normalize ETag and version formats. Use the ETag as a conditional token and SHA-256 for content identity. Preserve the content metadata passed by the framework so the generic Store can verify content.
- **Clear errors.** Use public types such as `StorageNotFoundError`, `StoragePermissionError`, `StoragePreconditionFailedError`, and `RetryableStorageError`. Propagate failures as errors. See [storage exceptions](../../recipe/common/storage/errors.py).
- **Bounded resource use.** Use the supplied `TransferBudget` to limit concurrent requests and parts. Closing a stream releases its permit. `close(wait=True)` closes the clients and threads the adapter created and leaves the shared framework budget open.
- **Reliable conditional reads.** Enforce version conditions on reads. Stream the response without buffering the whole object in memory.

## 3. Build and register the provider

This is a starter structure. Implement `CustomObjectTransport` in your extension package as described above. The code shows how to connect the provider. It does not connect to a real backend on its own.

```python
from recipe.common.storage import (
    ArtifactStoreDatasetSource,
    PolicyObjectArtifactStore,
    StorageBackend,
    StorageConfigurationError,
    StoragePolicy,
    StorageProviderRegistration,
    create_default_storage_registry,
    probe_object_store,
)
from my_storage import CustomObjectTransport


def validate_profile(profile):
    # Validate your options, URI, and write policy. Reject unknown fields.
    if set(profile.options) - {"write_prefixes", "write_prefix_mode"}:
        raise StorageConfigurationError("unknown custom provider option")


def validate_credentials(profile, credentials):
    # Check required fields for the declared auth method without logging credentials.
    if not credentials:
        raise StorageConfigurationError("custom provider credentials are required")


def make_store(profile, credentials, budget, *, read_only=False):
    policy = StoragePolicy(
        write_prefixes=() if read_only else profile.options.get("write_prefixes"),
        write_prefix_mode=profile.options.get("write_prefix_mode", "store_relative"),
    )
    transport = CustomObjectTransport(
        profile=profile, credentials=credentials, transfer_budget=budget
    )
    return PolicyObjectArtifactStore(
        profile.root_uri, scheme="custom", transport=transport, policy=policy
    )


def build_source(profile, credentials, budget):
    store = make_store(profile, credentials, budget, read_only=True)
    return ArtifactStoreDatasetSource(store, owned=True)


registry = create_default_storage_registry().with_registration(
    StorageProviderRegistration(
        name="custom",
        uri_schemes=frozenset({"custom"}),
        backend=StorageBackend.OBJECT,
        contract_id="custom-object-v1",
        implementation_version="1",
        build=make_store,
        build_source=build_source,
        validate_profile=validate_profile,
        validate_credential_strategy=validate_credentials,
        default_auth_strategy="access_key",
        qualify=probe_object_store,
    )
)
```

Registration names and URI schemes must be stable, lowercase, and distinct from existing providers. `contract_id` identifies the public contract, and `implementation_version` identifies the implementation. Use a new implementation identity when the behavior changes.

The source uses an empty write allowlist. With `owned=True`, the source adapter closes the Store. The artifact store must handle framework-generated `write_prefixes` and `write_prefix_mode`. [StoragePolicy](../../recipe/common/storage/policy.py) still enforces default blocked paths and deletion rules.

## 4. Configure and run

Deployment declares only the provider, URI, credential profile, and options accepted by the validator.

```yaml
storage:
  sources:
    - provider: custom
      root_uri: custom://input-location/datasets
      credential_profile: custom_dev
  publication:
    provider: custom
    root_uri: custom://output-location/results
    credential_profile: custom_dev
    mode: unified
```

An external resolver injects credentials. Keep them out of Recipes, images, and logs. Changing the provider leaves data and old Receipt locations in place. For a new destination, use a new Execution and verify its official references again.

Pass the custom registry to `recipe.execution.run_recipe(..., storage_registry=registry)`. To run a qualification check, call the registered qualifier from Python. `recipe.run()`, `recipe-run`, `--stage-file`, and `recipe-verify storage` cannot load this custom registry. See the [registration interface](../../recipe/common/storage/registry.py) for the full contract.

## 5. Verify the extension

1. **Transport contract.** Cover full and ranged reads, pagination, missing objects, permissions, version mismatches, conditional conflicts, closing, and resource release.
2. **Safe commits.** Repeating a commit with the same key and content succeeds. Different content at the same key conflicts. Concurrent first writes cannot overwrite one another, and conditional updates with a stale version must fail.
3. **Capability probe.** Create a Store in an approved, isolated test prefix and call `probe_object_store(store)`. The probe writes and retains objects under `.curator-probes/`. Use a dedicated probe Store so the official artifact store policy stays enforced.
4. **End-to-end acceptance.** Run Govern → Mix → Training on two small Datasets. Read back governance artifacts, the Manifest, and actual samples, and check their contents, URIs, and behavior on repeated runs.

Configuration parsing, fake transport tests, and capability probes each cover part of the integration. Claim support for a path only after running it against the real backend and reading back its artifacts.
