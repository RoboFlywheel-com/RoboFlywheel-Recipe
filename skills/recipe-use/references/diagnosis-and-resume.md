# Diagnosis and resume

Read this when configuration fails, a job fails or stalls, or the user asks to resume. See the [tool reference](../../../tools/README.md) for commands and arguments and the [architecture](../../../docs/architecture/overview.md) for identity rules.

## Find where the failure occurred

Record the exact command, version, Execution ID, module, error, and existing artifacts. Get the Govern Run ID from the output or saved results. It may differ from the Execution ID. If configuration failed before a Run existed, fix that error first and query status only when you have a real Run ID.

| Observation | Next step |
| --- | --- |
| Configuration or freeze check failed | Check the fields, module names, and bindings at the reported location. Decide whether to resume or create a variant, then correct and recheck the configuration |
| Missing dependencies, models, or input | Check actual format, version, installed extras, model assets, and path visibility. State which user data or permissions are missing |
| Missing upstream Receipt or Manifest | Verify the Execution, module name, and official references. A missing result alone does not authorize rerunning expensive governance work |
| Run failed or made no progress for a long time | Read status, errors, and bounded logs and check the Task and Stage. Treat a stall as a clue and confirm its cause from evidence |
| Publication or readback failed | Check the exact destination URI, permissions, content identity, and committed Receipt. Confirm whether the write already happened before retrying |

```bash
recipe-status --run-id actual-run --run-root /path/to/work --json
recipe-logs --run-id actual-run --run-root /path/to/work --tail 50
recipe-diagnose locate --run-id actual-run --run-root /path/to/work --json
```

Replace the example IDs and paths with actual values. Exit code 0 from `recipe-status` means the read succeeded. Check the outcome, health, errors, and official artifacts. Logs and diagnostic slices have read limits. Missing evidence leaves errors unconfirmed.

## Choose resume, a new variant, or a new Execution

| Change | Action |
| --- | --- |
| Inputs, logic, and frozen bindings are unchanged, and you need to resume or reuse an existing result | Rerun `recipe-run` with the original work root and execution ID. The framework recovers from committed facts |
| Mix conditions, sampling, or weights changed | Keep the old module and add a new Mix name. Use a new downstream Training name and update its `use`. Reuse the original Govern |
| Training format, fields, window, or upstream changed | Add a new Training name and bind the correct Mix |
| Govern input, processing logic, external operator code, or Recipe identity changed | Use a new execution ID. Use the original frozen version to resume the old Execution |
| Deployment resources or cache settings changed | Check compatibility rules and errors for the installed version. Change only fields allowed on resume. A storage target or work root change requires separate handling |

The framework validates Deployment changes and records compatible resumes. See the [operation guide](../../../docs/guides/operation.md#deployment-fields-you-can-change-when-resuming) for the user-authored field allowlist and the cache exception. Changing `max_episodes_per_task` or `multipass_state` requires a new Execution. LMDB and Catalog capacity can increase within the allowlist. Preserve checkpoints, Receipts, frozen snapshots, and existing named results when resolving conflicts. If a source version or published content no longer matches, identify what changed before writing again.

Fix the identified issue and stay within the authorized data, cost, and retry scope. If the same failure recurs without new evidence, stop retrying and report the last error, artifacts already produced, and remaining requirements.

Check cache rebuilds, same-root checkpoint recovery, finalized artifact reuse, and cross-machine recovery after Head loss separately. See [what resume depends on](../../../docs/guides/operation.md#what-resume-depends-on) for their prerequisites. Interpret service failure rates per Task × Stage. For materialization failures, also check Dataset complete, partial, or failed status. Module exit status alone cannot establish these outcomes.

## Hand off evidence or replay a failure

Choose the diagnostic commands you need.

- `recipe-diagnose inspect` checks whether evidence exists. `locate` outputs a diagnostic slice. If saving the JSON output, write it to the user's requested file.
- `snapshot` freezes persisted evidence, and `collect` writes an archive. Specify the destination and preserve any missing entries. Previously lost runtime evidence cannot be recovered by these commands.
- `slice --run-id … --incident-id … --recipe govern.yaml` generates a reproduction manifest. Check `replayable` and any missing entries before running it.
- `recipe-repro --manifest … --run-id <new-run-id>` actually replays a limited set of Episodes and produces new artifacts, including with `--json`. Use a new Run ID and supply Deployment and the original Execution's `--extension-root` if needed. The timeout exit code is 124.
- `recipe-diagnose record` only appends diagnostic suggestions. Governance facts and the evidence required to confirm a root cause remain separate.

After a fix, follow [execution and verification](execution-and-verification.md) to read back relevant artifacts and compare the original references and new results. Report configuration fixes, resumed execution, and artifact verification separately. Mark unrun recovery or real-environment checks `Not run` and include the reason and remaining command.
