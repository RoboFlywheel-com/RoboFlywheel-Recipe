from __future__ import annotations

import sys
from types import ModuleType

import numpy as np
import pytest

pytest.importorskip("scipy")

from scipy.cluster import hierarchy
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from recipe.govern.stages.aggregates import trajectory_clustering as core
from recipe.govern.stages.aggregates.trajectory_clustering import (
    auto_select_k,
    build_cluster_report,
    flatten_tree,
    hierarchical_clustering,
    kmedoids_clustering,
    recursive_clustering,
    tree_to_labels,
)

MATRIX = np.array([[0, 0.1, 5, 5.1], [0.1, 0, 5.1, 5], [5, 5.1, 0, 0.1], [5.1, 5, 0.1, 0]])
EPISODES = [40, 10, 70, 20]


def test_auto_k_reports_merge_height_relative_gaps() -> None:
    z = np.array([[0, 1, 1, 2], [2, 3, 2, 2], [4, 5, 4, 4], [6, 7, 20, 5]])
    k, info = auto_select_k(z)
    assert k == 2
    assert info == {
        "merge_heights": {2: 20.0, 3: 4.0, 4: 2.0},
        "abs_gaps": {2: 16.0, 3: 2.0},
        "rel_gaps": {2: 4.0, 3: 1.0},
        "ranked_k": [2, 3],
        "best_rel_gap": 4.0,
        "second_rel_gap": 1.0,
        "confidence_ratio": 4.0,
        "confident": True,
    }
    assert auto_select_k(z, max_k=2) == (2, {"note": "cannot compute gaps"})
    assert auto_select_k(z[:1]) == (2, {"note": "too few samples for auto-k"})
    zero = linkage(squareform(np.zeros((4, 4))))
    assert auto_select_k(zero)[1]["best_rel_gap"] == float("inf")


def test_auto_k_minimum_one_skips_nonexistent_final_merge() -> None:
    z = np.array([[0, 1, 1, 2], [2, 3, 2, 2], [4, 5, 4, 4], [6, 7, 20, 5]])
    k, info = auto_select_k(z, min_k=1)
    assert k == 2
    assert info["merge_heights"] == {2: 20.0, 3: 4.0, 4: 2.0}
    assert info["rel_gaps"] == {2: 4.0, 3: 1.0}
    assert info["ranked_k"] == [2, 3]
    assert auto_select_k(z[:1], min_k=1) == (1, {"note": "cannot compute gaps"})


@pytest.mark.parametrize(
    ("method", "height"), [("average", 5.05), ("complete", 5.1), ("single", 5)]
)
def test_hierarchical_linkage_uses_precomputed_distances(method: str, height: float) -> None:
    result = hierarchical_clustering(MATRIX, n_clusters=2, method=method)
    assert result.labels.tolist() == [1, 1, 2, 2]
    assert result.linkage_matrix[:, 2].tolist() == pytest.approx([0.1, 0.1, height])
    assert result.n_clusters == 2
    assert result.auto_info == {}
    assert hierarchical_clustering(MATRIX, method=method).n_clusters == 2


@pytest.mark.filterwarnings("ignore:The default value of `init` will change:FutureWarning")
@pytest.mark.filterwarnings("ignore:The `dissimilarity` parameter is deprecated:FutureWarning")
def test_ward_uses_seed_42_mds_embedding() -> None:
    MDS = pytest.importorskip("sklearn.manifold").MDS

    embedded = MDS(
        n_components=3, dissimilarity="precomputed", random_state=42, normalized_stress="auto"
    ).fit_transform(MATRIX)
    actual = hierarchical_clustering(MATRIX, n_clusters=2, method="ward")
    np.testing.assert_allclose(actual.linkage_matrix, linkage(embedded, method="ward"))


def test_simple_kmedoids_selects_cluster_medoids_deterministically() -> None:
    first = kmedoids_clustering(MATRIX, n_clusters=2, random_state=42, force_fallback=True)
    second = kmedoids_clustering(MATRIX, n_clusters=2, random_state=42, force_fallback=True)
    assert first.labels.tolist() == [0, 0, 1, 1]
    assert first.medoid_indices.tolist() == [0, 2]
    np.testing.assert_array_equal(first.labels, second.labels)
    np.testing.assert_array_equal(first.medoid_indices, second.medoid_indices)


def test_kmedoids_large_integer_distances_do_not_overflow_medoid_costs() -> None:
    matrix = np.array(
        [
            [0, 6_000_000_000_000_000_000, 6_000_000_000_000_000_000],
            [6_000_000_000_000_000_000, 0, 1_000_000_000_000_000_000],
            [6_000_000_000_000_000_000, 1_000_000_000_000_000_000, 0],
        ],
        dtype=np.int64,
    )
    result = kmedoids_clustering(matrix, n_clusters=1, force_fallback=True)
    # Row costs are 12e18, 7e18, 7e18; the first minimum is source index 1.
    assert result.medoid_indices.tolist() == [1]
    assert result.labels.tolist() == [0, 0, 0]


@pytest.mark.parametrize("failure", ["import", "init", "fit"])
def test_optional_kmedoids_failure_falls_back(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    module = ModuleType("sklearn_extra.cluster")

    class BrokenKMedoids:
        def __init__(self, **kwargs: object) -> None:
            if failure == "init":
                raise ValueError("binary incompatibility")

        def fit(self, matrix: np.ndarray) -> None:
            raise RuntimeError("backend unavailable")

    module.KMedoids = BrokenKMedoids
    monkeypatch.setitem(
        sys.modules, "sklearn_extra.cluster", None if failure == "import" else module
    )
    result = kmedoids_clustering(MATRIX, n_clusters=2)
    assert result.labels.tolist() == [0, 0, 1, 1]
    assert result.medoid_indices.tolist() == [0, 2]


def test_optional_kmedoids_prefers_pam(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("sklearn_extra.cluster")

    class KMedoids:
        def __init__(self, *, n_clusters: int, metric: str, random_state: int, method: str) -> None:
            assert (n_clusters, metric, random_state, method) == (2, "precomputed", 42, "pam")

        def fit(self, matrix: np.ndarray) -> None:
            np.testing.assert_array_equal(matrix, MATRIX)
            self.labels_ = np.array([1, 1, 0, 0])
            self.medoid_indices_ = np.array([3, 1])

    module.KMedoids = KMedoids
    monkeypatch.setitem(sys.modules, "sklearn_extra.cluster", module)
    result = kmedoids_clustering(MATRIX, n_clusters=2)
    assert result.labels.tolist() == [1, 1, 0, 0]
    assert result.medoid_indices.tolist() == [3, 1]


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"min_cluster_size": 5}, "too_few (4 < 5)"),
        ({"min_cluster_size": 2, "max_depth": 0}, "max_depth (0)"),
        ({"min_cluster_size": 2, "max_leaf_clusters": 1}, "leaf_budget exhausted (1 < 2)"),
    ],
)
def test_recursive_early_stops_preserve_result_keys(kwargs: dict, reason: str) -> None:
    assert recursive_clustering(MATRIX, EPISODES, **kwargs) == {
        "count": 4,
        "episodes": EPISODES,
        "leaf": True,
        "stop_reason": reason,
    }


def test_recursive_relative_gap_applies_only_below_root() -> None:
    tree = recursive_clustering(MATRIX, EPISODES, min_cluster_size=2, min_rel_gap=1000)
    assert tree["leaf"] is False
    assert tree["k"] == 2
    assert set(tree) == {"count", "episodes", "leaf", "k", "auto_k_info", "sub_clusters"}
    for node in tree["sub_clusters"].values():
        assert node["leaf"] is True
        assert node["stop_reason"] == "rel_gap too small (0.000 < 1000)"
        assert node["auto_k_info"] == {"note": "too few samples for auto-k"}
    assert flatten_tree(tree) == {"1": [40, 10], "2": [70, 20]}


def test_tree_paths_and_labels_are_sorted_and_follow_episode_order() -> None:
    tree = {
        "leaf": False,
        "sub_clusters": {
            "2": {"leaf": True, "episodes": [70, 20]},
            "1": {"leaf": False, "sub_clusters": {"1": {"leaf": True, "episodes": [40, 10]}}},
        },
    }
    assert flatten_tree(tree) == {"1.1": [40, 10], "2": [70, 20]}
    labels, paths = tree_to_labels(tree, [20, 10, 40, 70])
    assert paths == {"1.1": 0, "2": 1}
    assert labels.tolist() == [1, 0, 0, 1]
    assert flatten_tree({"episodes": [40]}) == {"0": [40]}


def test_recursive_report_ignores_flat_branches_and_selects_seed_42_representatives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("recursive mode invoked a flat clustering branch")

    monkeypatch.setattr(core, "hierarchical_clustering", forbidden)
    monkeypatch.setattr(core, "kmedoids_clustering", forbidden)
    result = build_cluster_report(
        MATRIX,
        EPISODES,
        dataset_root="/data",
        recursive=True,
        cluster_method="ignored",
        min_cluster_size=3,
    )
    report = result.report
    assert report["mode"] == "recursive"
    assert report["n_leaf_clusters"] == 2
    assert report["leaf_clusters"] == {
        "1": {"count": 2, "episodes": [40, 10]},
        "2": {"count": 2, "episodes": [70, 20]},
    }
    assert report["cluster_representation"] == {"1": "/data/40", "2": "/data/20"}
    assert report["episode_to_cluster"] == {"40": "1", "10": "1", "70": "2", "20": "2"}
    assert "hierarchical" not in report and "kmedoids" not in report
    assert result.primary_labels.tolist() == [0, 0, 1, 1]
    assert result.linkage_matrix is None


@pytest.mark.parametrize("method", ["hierarchical", "kmedoids", "both"])
def test_flat_report_preserves_clusters_statistics_and_primary_labels(method: str) -> None:
    result = build_cluster_report(
        MATRIX,
        EPISODES,
        dataset_root="/data",
        n_clusters=2,
        cluster_method=method,
        force_fallback=True,
    )
    report = result.report
    assert report["mode"] == "flat"
    assert report["n_clusters"] == 2
    assert report["num_trajectories"] == 4
    assert report["distance_stats"] == pytest.approx(
        {"min": 0.1, "max": 5.1, "mean": 3.4, "std": (32.68 / 6) ** 0.5}
    )
    if method in {"hierarchical", "both"}:
        assert report["hierarchical"]["clusters"]["1"] == {"count": 2, "episodes": [40, 10]}
        assert report["cluster_representation"] == {"1": "/data/40", "2": "/data/20"}
        assert result.linkage_matrix is not None
    if method in {"kmedoids", "both"}:
        assert report["kmedoids"]["clusters"]["0"] == {
            "count": 2,
            "episodes": [40, 10],
            "medoid_episode": 40,
        }
        assert result.primary_labels.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize("method", ["hierarchical", "kmedoids", "both"])
def test_automatic_flat_report_uses_valid_selected_k(method: str) -> None:
    report = build_cluster_report(MATRIX, EPISODES, cluster_method=method).report
    assert report["n_clusters"] == 2
    assert report["auto_k_info"]["best_rel_gap"] == 49.5


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((2, 3)),
        np.zeros((0, 0)),
        np.array([0, 1]),
        np.array([[0, 1], [2, 0]]),
        np.array([[0, np.nan], [np.nan, 0]]),
        np.array([[0, np.inf], [np.inf, 0]]),
        np.array([[0, -1], [-1, 0]]),
        np.array([[1e-15, 1], [1, 0]]),
        np.array([[0, 1], [1 + 1e-12, 0]]),
    ],
)
def test_invalid_matrices_fail_before_scipy(
    matrix: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("invalid matrix reached scipy")

    monkeypatch.setattr(hierarchy, "linkage", forbidden)
    for call in [
        lambda: hierarchical_clustering(matrix, n_clusters=1),
        lambda: kmedoids_clustering(matrix, n_clusters=1),
        lambda: recursive_clustering(matrix, list(range(len(matrix)))),
        lambda: build_cluster_report(matrix, list(range(len(matrix)))),
    ]:
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("episode_ids", [[1, 2], [1, 1, 2, 3], [True, 2, 3, 4], [1.0, 2, 3, 4]])
def test_invalid_episode_ids_fail_before_clustering(episode_ids: list) -> None:
    with pytest.raises(ValueError, match="episode"):
        recursive_clustering(MATRIX, episode_ids)
    with pytest.raises(ValueError, match="episode"):
        build_cluster_report(MATRIX, episode_ids)


@pytest.mark.parametrize("k", [0, -1, 5, True, 1.5])
def test_explicit_k_is_a_strict_count(k: object) -> None:
    with pytest.raises(ValueError, match="n_clusters"):
        hierarchical_clustering(MATRIX, n_clusters=k)
    with pytest.raises(ValueError, match="n_clusters"):
        kmedoids_clustering(MATRIX, n_clusters=k)
    with pytest.raises(ValueError, match="n_clusters"):
        build_cluster_report(MATRIX, EPISODES, n_clusters=k)


def test_singleton_and_full_k_are_valid() -> None:
    assert hierarchical_clustering(np.zeros((1, 1)), n_clusters=1).labels.tolist() == [1]
    assert kmedoids_clustering(np.zeros((1, 1)), n_clusters=1).medoid_indices.tolist() == [0]
    assert len(set(hierarchical_clustering(MATRIX, n_clusters=4).labels)) == 4


def test_tree_labels_reject_duplicate_or_missing_episode_membership() -> None:
    with pytest.raises(ValueError, match="episode"):
        tree_to_labels({"episodes": [40, 40]}, [40, 10])
    with pytest.raises(ValueError, match="episode"):
        tree_to_labels({"episodes": [40, 20]}, [40, 10])


def test_recursive_minimum_size_one_accepts_singleton_leaf() -> None:
    tree = recursive_clustering(np.zeros((1, 1)), [40], min_cluster_size=1)
    assert tree == {"count": 1, "episodes": [40], "leaf": True, "stop_reason": "singleton"}


def test_recursive_leaf_counter_keeps_finevla_depth_first_budget_behavior() -> None:
    matrix = np.full((8, 8), 5.0)
    matrix[:4, :4] = matrix[4:, 4:] = 0.5
    for start in range(0, 8, 2):
        matrix[start : start + 2, start : start + 2] = 0.1
    np.fill_diagonal(matrix, 0)
    tree = recursive_clustering(matrix, list(range(8)), min_cluster_size=3, max_leaf_clusters=2)
    assert tree["sub_clusters"]["2"]["stop_reason"] == "max_leaf_clusters (2)"
    assert flatten_tree(tree) == {"1.1": [0, 1], "1.2": [2, 3], "2": [4, 5, 6, 7]}


def test_missing_ward_dependency_does_not_affect_default_linkage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.common.core.errors import ConfigurationError

    monkeypatch.setitem(sys.modules, "sklearn.manifold", None)
    assert hierarchical_clustering(MATRIX, n_clusters=2).labels.tolist() == [1, 1, 2, 2]
    with pytest.raises(ConfigurationError, match="diversity extra"):
        hierarchical_clustering(MATRIX, n_clusters=2, method="ward")
