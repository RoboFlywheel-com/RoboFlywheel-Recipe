"""Bounded index checks preserve byte coverage across file and batch boundaries."""

import numpy as np
import pytest

from recipe.training.sample_encoding import INDEX_FIELDS
from recipe.training.sample_library import _index_file_extents


def _index_file_extent(index, cursor, file_id):
    # Retain the original per-file assertions against the streaming implementation.
    if cursor == len(index) or index[cursor]["file_id"] != file_id:
        return cursor, 0
    _, stop, offset = next(_index_file_extents(index[cursor:]))
    return cursor + stop, offset


@pytest.mark.parametrize("count", [0, 1, 4095, 4096, 4097, 12289])
def test_index_extent_with_large_sizes_and_adjacent_files(tmp_path, count):
    path = tmp_path / "index.npy"
    index = np.lib.format.open_memmap(path, mode="w+", dtype=INDEX_FIELDS, shape=(count + 2,))
    try:
        index[0] = (0, 0, 17)
        sizes = np.random.default_rng(0).integers(1, 2**32, size=count, dtype=np.uint32)
        index[1 : count + 1]["file_id"] = 1
        index[1 : count + 1]["size"] = sizes
        index[1 : count + 1]["offset"] = np.cumsum(sizes, dtype=np.uint64) - sizes
        index[-1] = (2, 0, 23)
        assert _index_file_extent(index, 0, 0) == (1, 17)
        assert _index_file_extent(index, 1, 1) == (count + 1, sum(map(int, sizes)))
        assert _index_file_extent(index, count + 1, 2) == (count + 2, 23)
        assert _index_file_extent(index, count + 2, 3) == (count + 2, 0)
    finally:
        index._mmap.close()


@pytest.mark.parametrize("position", [0, 4095, 4096, 8192])
@pytest.mark.parametrize("field,value", [("size", 0), ("offset", 1), ("offset", 2**64 - 1)])
def test_index_extent_rejects_damage_at_batch_boundaries(position, field, value):
    index = np.zeros(8193, dtype=INDEX_FIELDS)
    index["size"] = 100
    index["offset"] = np.arange(len(index), dtype=np.uint64) * 100
    index[position][field] = value
    with pytest.raises(ValueError, match="offset/size mismatch"):
        _index_file_extent(index, 0, 0)


def test_index_extent_stops_at_first_file_change_without_assuming_sorted_ids():
    index = np.array([(0, 0, 3), (1, 0, 4), (0, 3, 5)], dtype=INDEX_FIELDS)
    assert _index_file_extent(index, 0, 0) == (1, 3)
    assert _index_file_extent(index, 1, 1) == (2, 4)
    assert _index_file_extent(index, 2, 2) == (2, 0)


def _scalar_extents(index):
    result = []
    cursor = 0
    while cursor < len(index):
        file_id = int(index[cursor]["file_id"])
        offset = 0
        while cursor < len(index) and int(index[cursor]["file_id"]) == file_id:
            record = index[cursor]
            if int(record["size"]) == 0 or int(record["offset"]) != offset:
                raise ValueError("offset/size mismatch")
            offset += int(record["size"])
            cursor += 1
        result.append((file_id, cursor, offset))
    return result


@pytest.mark.parametrize("lengths", [[1] * 9000, [4095, 1, 1, 8193, 7], [1, 12289, 1], []])
def test_cross_file_batches_match_independent_scalar_oracle(lengths):
    rng = np.random.default_rng(17)
    records = []
    for file_id, count in enumerate(lengths):
        offset = 0
        for size in rng.integers(1, 2**32, size=count):
            records.append((file_id * 2, offset, int(size)))
            offset += int(size)
    index = np.array(records, dtype=INDEX_FIELDS)

    class BoundedIndex:
        def __len__(self):
            return len(index)

        def __getitem__(self, key):
            assert isinstance(key, slice)
            assert key.stop - key.start <= 4096
            return index[key]

    assert list(_index_file_extents(BoundedIndex())) == _scalar_extents(index)


@pytest.mark.parametrize("position", [0, 1, 4095, 4096, 4097, 8192])
@pytest.mark.parametrize("field,value", [("size", 0), ("offset", 1), ("offset", 2**64 - 1)])
def test_cross_file_batches_reject_each_corrupt_record(position, field, value):
    index = np.array([(i, 0, 1) for i in range(8193)], dtype=INDEX_FIELDS)
    index[position][field] = value
    with pytest.raises(ValueError, match="offset/size mismatch"):
        _scalar_extents(index)
    with pytest.raises(ValueError, match="offset/size mismatch"):
        list(_index_file_extents(index))


def test_later_extent_error_does_not_hide_valid_preceding_extent():
    index = np.array([(0, 0, 3), (1, 0, 4), (2, 9, 5)], dtype=INDEX_FIELDS)
    extents = _index_file_extents(index)
    assert next(extents) == (0, 1, 3)
    assert next(extents) == (1, 2, 4)
    with pytest.raises(ValueError, match="offset/size mismatch"):
        next(extents)
