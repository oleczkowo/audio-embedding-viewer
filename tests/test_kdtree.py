import pytest
import numpy as np
from algorithms_cpp import KDTree


@pytest.fixture
def tree_example_1():
    embeddings = np.random.rand(100, 512).astype(np.float64)
    tree = KDTree()
    for i, emb in enumerate(embeddings):
        tree.insert(emb.tolist(), i)
    return tree, embeddings


def test_insert(tree_example_1):
    tree, embeddings = tree_example_1
    assert tree is not None


def test_insert_new(tree_example_1):
    tree, embeddings = tree_example_1
    tree.insert(np.random.rand(512).astype(np.float64), 101)


def test_search_exact_match(tree_example_1):
    tree, embeddings = tree_example_1
    query = embeddings[42]
    found = tree.search(query.tolist())
    assert found is True


def test_get_1nn_returns_pair(tree_example_1):
    tree, embeddings = tree_example_1
    query = np.random.rand(512).astype(np.float64)
    result = tree.get_1nn(query.tolist())

    assert isinstance(result, tuple)
    assert len(result) == 2
    idx, dist = result
    assert isinstance(idx, int)
    assert isinstance(dist, float)


def test_get_1nn_valid_index(tree_example_1):
    tree, embeddings = tree_example_1
    query = np.random.rand(512).astype(np.float64)
    idx, dist = tree.get_1nn(query.tolist())

    assert 0 <= idx < len(embeddings)
    assert dist >= 0


def test_get_1nn_self_distance_zero(tree_example_1):
    tree, embeddings = tree_example_1
    query = embeddings[0]
    idx, dist = tree.get_1nn(query.tolist())

    assert idx == 0
    assert dist < 1e-10


def test_get_1nn_multiple_queries(tree_example_1):
    tree, embeddings = tree_example_1
    for _ in range(10):
        query = np.random.rand(512).astype(np.float64)
        idx, dist = tree.get_1nn(query.tolist())
        assert 0 <= idx < len(embeddings)
        assert dist >= 0


def test_get_knn_1(tree_example_1):
    tree, embeddings = tree_example_1
    query = np.random.rand(512).astype(np.float64)
    results = tree.get_knn(query.tolist(), 5)

    assert isinstance(results, list)
    assert len(results) <= 5

    for idx, dist in results:
        assert isinstance(idx, int)
        assert isinstance(dist, float)
