"""Subprocess probe: exceptions and early breaks must release native workers."""

from __future__ import annotations

import gc
import multiprocessing
import sys
import threading

import torch

from recipe.training.torch_loader import TrainingDataset, build_dataloader, collate_records


def tensor_collate(rows):
    return {"rows": rows, "tensors": [torch.tensor(row["state"]) for row in rows]}


def check(delivery, mode, persistent, custom=False):
    errors = []
    sys.unraisablehook = lambda event: errors.append(str(event.exc_value))
    threading.excepthook = lambda event: errors.append(str(event.exc_value))
    dataset = TrainingDataset(delivery)
    try:
        records = [dataset[i] for i in range(len(dataset))]
        for factory, source in ((build_dataloader, dataset),):
            before = {p.pid for p in multiprocessing.active_children()}
            sampler = [0, len(records)] if mode == "error" else [0, 4, 1] * 20
            loader = factory(
                source,
                sampler=sampler,
                batch_size=1,
                num_workers=2,
                multiprocessing_context="spawn",
                persistent_workers=persistent,
                collate_fn=tensor_collate if custom else collate_records,
            )
            iterator = iter(loader)
            workers = [p for p in multiprocessing.active_children() if p.pid not in before]
            retained_error = None
            try:
                assert len(workers) == 2
                first = next(iterator)
                assert (first["rows"] if custom else first) == [records[0]]
                retained_tensors = [tensor.clone() for tensor in first["tensors"]] if custom else []
                if mode == "error":
                    try:
                        next(iterator)
                    except IndexError as error:
                        retained_error = error
                    else:
                        raise AssertionError("worker index error was swallowed")
                    assert all(p.exitcode == 0 for p in workers)
                    try:
                        next(iterator)
                    except RuntimeError as error:
                        assert "closed after an earlier error" in str(error)
                    else:
                        raise AssertionError("failed iterator continued")
                    sampler[:] = [0, 4, 1]
                    new_iterator = iter(loader)
                    workers += [
                        p
                        for p in multiprocessing.active_children()
                        if p.pid not in before and p not in workers
                    ]
                    restarted = [batch["rows"] if custom else batch for batch in new_iterator]
                    assert restarted == [[records[i]] for i in sampler]
                    del new_iterator
            finally:
                del iterator, loader
                gc.collect()
                for worker in workers:
                    worker.join(10)
                alive = [p.pid for p in workers if p.is_alive()]
                # Cleanup failed probes only; forced termination never counts as passing.
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join(5)
                assert not alive, f"workers survived release: {alive}"
                assert all(p.exitcode == 0 for p in workers), [p.exitcode for p in workers]
                assert not errors, errors
                assert (first["rows"] if custom else first) == [records[0]]
                if custom:
                    assert all(
                        torch.equal(before, after)
                        for before, after in zip(retained_tensors, first["tensors"], strict=True)
                    )
                if mode == "error":
                    assert retained_error is not None and retained_error.__traceback__ is not None
            assert dataset[0] == records[0]
    finally:
        dataset.close()
    print("lifecycle passed", mode, persistent)


if __name__ == "__main__":
    check(
        sys.argv[1], sys.argv[2], sys.argv[3] == "true", len(sys.argv) > 4 and sys.argv[4] == "true"
    )
