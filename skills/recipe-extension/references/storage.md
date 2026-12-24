# Storage backend extension workflow

Read this when adding storage such as S3. Start with the [storage extension guide](../../../docs/extensions/storage.md) for interface inputs and returns, SDK mappings, construction and registration code, and Deployment examples. S3 requires an adapter. There is currently no built-in S3 implementation.

## 1. Set the scope and choose the interface

Decide whether to replace artifact storage, add an input source, or do both. Identify the URI, capabilities, SDK and service versions, authentication method, and approved test write location. Changing the provider leaves source data and old Receipt references in place.

| Need | Interface and reuse |
| --- | --- |
| Replace OSS with S3 or another object store | Implement `ObjectTransport` and reuse artifact location, commit, verification, and policy logic from `PolicyObjectArtifactStore` |
| Provide a read-only Dataset source | Provide `DatasetSource`. The registry now also requires `PrefixDiscoveryStore` prefix discovery alongside stream reads |
| Expose a source from an existing Store | Wrap it in `ArtifactStoreDatasetSource` with a read-only policy. Define ownership and who closes it |
| Support a backend outside the generic object model | Implement `ArtifactStore` or `DatasetSource` as needed. Check the full contract and declare only supported capabilities |

See [ObjectTransport](../../../recipe/common/storage/object.py), [ArtifactStore](../../../recipe/common/storage/base.py), [DatasetSource](../../../recipe/common/storage/sources.py), and [optional protocols](../../../recipe/common/storage/protocols.py).

## 2. Implement the SDK adapter

Implement the transport in the user's extension package. Map each framework method to its SDK operation, result type, and errors. Reuse the storage guide's S3 mappings and verify them against the actual SDK and endpoint.

- Match the contract for metadata, prefix pagination, ranged and versioned reads, file upload, byte writes, copying, exact deletion, and multipart probes. Keep reads streaming and close resources explicitly.
- Enforce concurrency constraints for conditional creation, replacement, and copying with atomic backend operations. A check followed by an unconditional write is insufficient. Keep ETag and version tokens separate from content SHA-256, and preserve the framework's content identity metadata.
- Map missing objects, permission errors, failed preconditions, and retryable failures to framework exceptions. Bound retries and keep conditional conflicts as failures.
- Use the supplied `TransferBudget` for requests, multipart concurrency, and metrics. Close owned clients, threads, and streams, and leave the shared framework budget open.
- Declare only implemented and verified capabilities in `capabilities`. Reject unsupported operations explicitly. Verify conditional writes and recovery separately from SDK connectivity and uploads.

Declare the vendor SDK as an extension dependency and make it available on the Driver and Workers. Other providers should remain usable without it. Inject credentials through a resolver and keep them out of recipes, frozen identities, code, and images.

## 3. Build, register, and bind the provider

Use the storage guide's integration example to deliver the provider module and runner, and check the following.

1. Provide `build_source` for sources and `build` for artifacts. Pass the profile, resolved credentials, and transfer budget to constructors. Sources are read-only. Artifact stores enforce the write allowlist, deletion restrictions, and other policies. Both validators and constructors support compiler-generated policy fields.
2. Register a stable, unique provider name, URI scheme, backend, contract_id, and implementation_version. Validate the profile, credentials, and capabilities. To pin a source alias to an immutable version, implement `freeze_source` and use `restore_source` as needed. A mutable default version is insufficient.
3. Build the frozen registry explicitly and keep any required built-in providers. Inject it with `recipe.execution.run_recipe(..., storage_registry=registry)`. The root API `recipe.run()`, the CLI, and `--stage-file` cannot load custom providers.
4. Bind `provider`, `root_uri`, `credential_profile`, and `options` for sources and publication in Deployment. Make sure the input URI matches an actual object. Use the illustrative S3 integration to guide implementation. It does not provide a ready-made S3 or arbitrary POSIX provider.

See the [registration interface](../../../recipe/common/storage/registry.py) for source construction, freezing, restoration, and qualification hooks. Reject unknown or invalid arguments before accessing storage. Define supported authentication methods and fields in the implementation. Renaming the provider does not carry over OSS-specific settings.

## 4. Verify each layer and read back artifacts

| Layer | Required evidence |
| --- | --- |
| Interface and semantics | Full, ranged, and versioned reads of a small object, pagination, empty and missing cases, and permissions. Check same-key, same-content idempotence, different-content conflicts, concurrent creates, and failed stale-version updates. Explicitly reject unsupported operations |
| Resources and policy | Source writes and out-of-scope artifact writes are rejected. Failures leave no streams or threads open. Retries and concurrency honor the budget. Probing leaves the official write policy intact |
| Object storage qualification | Call `probe_object_store` or the provider qualifier in an approved, dedicated test prefix. Check multipart operations, copies, conditional writes, and content readback. Save probe paths and results |
| Framework integration | Use the custom registry and official entry point to read a small Dataset and publish and read back governance, selection, and training artifacts. Confirm the new provider is actually used. If implementing only one side, verify that path |
| Reuse and recovery | Repeat with the same configuration and test promised interruption recovery. Check source and implementation versions, frozen targets, artifact identities, and continued validity of old references |

Qualification probes write and retain objects. The official publication allowlist may block probe paths, so use a dedicated probe Store and preserve production artifact policies. The `recipe-verify storage` CLI currently cannot load a custom registry. Call the qualification hook from Python.

Local or simulated transport tests establish results only at those layers. Verify real backend qualification and business artifact readback in the target environment. If unavailable, record `Not run` and the remaining entry point. Check supported behavior again after changing the SDK or endpoint.

Deliver the transport, provider and runner, dependency notes, Deployment, capabilities and limitations, and readback evidence. Confirm actual storage behavior after registration and configuration parsing.
