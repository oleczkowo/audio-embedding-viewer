import pytest
import numpy as np
from algorithms_cpp import BallTree

DIM = 512
NUM_POINTS = 100


@pytest.fixture
def tree_data():
    """
    Prepares the tree and data fixture.
    Uses a fixed random seed to ensure test reproducibility.
    """
    np.random.seed(42)

    embeddings = np.random.rand(NUM_POINTS, DIM).astype(np.float64)
    ids = list(range(NUM_POINTS))

    tree = BallTree()
    tree.fit(embeddings.tolist(), ids)

    return tree, embeddings


def test_fit_builds_tree(tree_data):
    """Verifies that the tree is successfully built and instantiated."""
    tree, _ = tree_data
    assert tree is not None


def test_search_exact_match(tree_data):
    """
    Verifies that search() correctly identifies an existing vector.
    BallTree search checks existence within an epsilon margin.
    """
    tree, embeddings = tree_data

    query = embeddings[42]
    found = tree.search(query.tolist())
    assert found is True


def test_search_no_match(tree_data):
    """Verifies that search() correctly ignores a new, random vector."""
    tree, _ = tree_data

    query = np.random.rand(DIM).astype(np.float64)
    found = tree.search(query.tolist())
    assert found is False


def test_get_1nn_structure(tree_data):
    """Verifies the return types and structure of the 1-NN method."""
    tree, _ = tree_data
    query = np.random.rand(DIM).astype(np.float64)

    result = tree.get_1nn(query.tolist())

    assert isinstance(result, tuple)
    assert len(result) == 2
    idx, dist = result
    assert isinstance(idx, int)
    assert isinstance(dist, float)


def test_get_1nn_self_identification(tree_data):
    """
    Crucial test: If we query a point that exists in the DB,
    the distance must be ~0 and the ID must match the original ID.
    """
    tree, embeddings = tree_data
    target_idx = 10
    query = embeddings[target_idx]

    idx, dist = tree.get_1nn(query.tolist())

    assert idx == target_idx
    assert dist < 1e-9


def test_get_knn_structure(tree_data):
    """Verifies the structure and sorting of the k-NN method results."""
    tree, _ = tree_data
    query = np.random.rand(DIM).astype(np.float64)
    k = 5

    results = tree.get_knn(query.tolist(), k)

    assert isinstance(results, list)
    assert len(results) == k

    distances = [r[1] for r in results]
    assert distances == sorted(distances)


def test_consistency_1nn_vs_knn(tree_data):
    """
    Verifies that get_1nn returns the same result as the first element of get_knn(k=1).
    Ensures internal consistency between optimization strategies.
    """
    tree, _ = tree_data
    query = np.random.rand(DIM).astype(np.float64)

    idx_1, dist_1 = tree.get_1nn(query.tolist())

    results_k = tree.get_knn(query.tolist(), 1)
    idx_k, dist_k = results_k[0]

    assert idx_1 == idx_k
    assert dist_1 == pytest.approx(dist_k, rel=1e-9)


def test_get_knn_more_than_data(tree_data):
    """
    Verifies behavior when requesting more neighbors than available points.
    Should return all available points (NUM_POINTS).
    """
    tree, _ = tree_data
    query = np.random.rand(DIM).astype(np.float64)
    k_too_big = NUM_POINTS + 50

    results = tree.get_knn(query.tolist(), k_too_big)

    assert len(results) == NUM_POINTS


def test_get_knn_zero(tree_data):
    """Verifies behavior when requesting 0 neighbors."""
    tree, _ = tree_data
    query = np.random.rand(DIM).astype(np.float64)

    results = tree.get_knn(query.tolist(), 0)

    assert isinstance(results, list)
    assert len(results) == 0


def test_knn_accuracy_vs_bruteforce(tree_data):
    """Compares C++ BallTree results against a Python Brute Force calculation."""
    tree, embeddings = tree_data
    query = np.random.rand(DIM).astype(np.float64)
    k = 5

    cpp_results = tree.get_knn(query.tolist(), k)

    diff = embeddings - query
    dists_sq = np.sum(diff**2, axis=1)
    dists = np.sqrt(dists_sq)

    sorted_indices = np.argsort(dists)
    top_k_indices = sorted_indices[:k]

    cpp_indices = [r[0] for r in cpp_results]

    assert cpp_indices == top_k_indices.tolist()

    cpp_dists = [r[1] for r in cpp_results]
    python_dists = dists[top_k_indices]

    np.testing.assert_allclose(cpp_dists, python_dists, rtol=1e-5)
