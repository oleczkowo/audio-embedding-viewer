import sys

sys.path.insert(0, "build")
import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from algorithms_cpp import BallTree, KDTree


class EmbedManager:
    """
    Manages audio embeddings storage, metadata, and C++ search indices (KDTree & BallTree).
    """

    def __init__(self, data_dir: str = "data", default_algo: str = "balltree"):
        """
        Initialize the EmbedManager.

        Args:
            data_dir (str): Path to the directory where data will be stored.
            default_algo (str): Default algorithm for searching ('balltree' or 'kdtree').
        """

        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        self.embeddings_file = self.data_dir / "embeddings.npz"
        self.metadata_file = self.data_dir / "metadata.json"

        self.embeddings = None
        self.metadata = {}
        self.kdtree = KDTree()
        self.balltree = BallTree()

        self.default_algo = default_algo

        self.load()

    def load(self) -> None:
        """
        Loads embeddings and metadata from disk and rebuilds C++ indices.
        """

        if self.embeddings_file.exists():
            data = np.load(self.embeddings_file)
            self.embeddings = data["embeddings"].astype(np.float64)
            self._rebuild_all_trees()
        else:
            self.embeddings = np.zeros((0, 512), dtype=np.float64)
            self.kdtree = KDTree()
            self.balltree = BallTree()

        if self.metadata_file.exists():
            with open(self.metadata_file, "r") as f:
                self.metadata = json.load(f)

    def save(self) -> None:
        """
        Persists current embeddings and metadata to disk.
        """

        np.savez(self.embeddings_file, embeddings=self.embeddings)
        with open(self.metadata_file, "w") as f:
            json.dump(self.metadata, f, indent=2)

    def _rebuild_all_trees(self) -> None:
        """
        Internal helper to fully rebuild both KDTree and BallTree
        from the current numpy embeddings.
        """

        if len(self.embeddings) == 0:
            return

        self.kdtree = KDTree()
        for i, emb in enumerate(self.embeddings):
            self.kdtree.insert(emb.tolist(), i)

        self.balltree = BallTree()
        ids = list(range(len(self.embeddings)))
        self.balltree.fit(self.embeddings.tolist(), ids)

    def _rebuild_kdtree(self) -> None:
        """
        Internal helper to rebuild KDTree from the current numpy embeddings.
        """

        self.kdtree = KDTree()
        for i, embedding in enumerate(self.embeddings):
            self.kdtree.insert(embedding.tolist(), i)

    def add_embedding(self, embedding: np.ndarray, custom_name: str) -> Optional[int]:
        """
        Adds a new embedding to the database and updates indices.

        Args:
            embedding (np.ndarray): The 512-dim vector to add.
            custom_name (str): Human-readable label for the embedding.

        Returns:
            int: The ID of the added embedding, or None if it was a duplicate.
        """

        if embedding.shape != (512,):
            raise ValueError(f"Expected shape (512,), got {embedding.shape}")

        embedding = embedding.astype(np.float64)

        if len(self.embeddings) > 0 and self.balltree.search(embedding.tolist()):
            print(f"Warning: Embedding '{custom_name}' already exists. Skipping.")
            return None

        if len(self.embeddings) == 0:
            self.embeddings = embedding.reshape(1, -1)
            idx = 0
        else:
            self.embeddings = np.vstack([self.embeddings, embedding])
            idx = len(self.embeddings) - 1

        self.kdtree.insert(embedding.tolist(), idx)

        ids = list(range(len(self.embeddings)))
        self.balltree.fit(self.embeddings.tolist(), ids)

        self.metadata[str(idx)] = {
            "id": idx,
            "custom_name": custom_name,
            "timestamp": str(np.datetime64("now")),
        }

        return idx

    def get_embedding(self, idx: int) -> np.ndarray:
        """Retrieves a raw embedding vector by ID."""

        if idx < 0 or idx >= len(self.embeddings):
            raise IndexError(f"Index {idx} out of range")
        return self.embeddings[idx]

    def get_metadata(self, idx: int) -> dict:
        """Retrieves metadata dict by ID."""

        return self.metadata.get(str(idx), {})

    def search_knn(
        self, query: np.ndarray, k: int = 10, algo: str = None
    ) -> List[Tuple[int, float]]:
        """
        Searches for k-nearest neighbors using the specified C++ backend.

        Args:
            query (np.ndarray): The query vector (512,).
            k (int): Number of neighbors to retrieve.
            algo (str, optional): 'balltree' or 'kdtree'. Defaults to self.default_algo.

        Returns:
            List[Tuple[int, float]]: List of (index, distance) pairs.
        """

        if query.shape != (512,):
            raise ValueError(f"Expected shape (512,), got {query.shape}")

        if len(self.embeddings) == 0:
            return []

        target_algo = algo if algo else self.default_algo
        query = query.astype(np.float64).tolist()

        if target_algo == "kdtree":
            return self.kdtree.get_knn(query, k)
        elif target_algo == "balltree":
            return self.balltree.get_knn(query, k)
        else:
            raise ValueError(f"Unknown algorithm: {target_algo}")

    def get_neighbors_info(
        self, query: np.ndarray, k: int = 10, algo: str = None
    ) -> List[dict[str, any]]:
        """
        Performs search and enriches results with metadata and performance metrics.

        Returns:
            List[dict]: List of dictionaries containing index, name, distance, and search time.
        """

        start_time = time.perf_counter()
        results = self.search_knn(query, k, algo)
        end_time = time.perf_counter()

        search_duration = end_time - start_time

        neighbors = []
        for idx, distance in results:
            metadata = self.get_metadata(idx)
            neighbors.append(
                {
                    "index": idx,
                    "distance": float(distance),
                    "custom_name": metadata.get("custom_name", f"Embedding {idx}"),
                    "algorithm_used": algo if algo else self.default_algo,
                    "search_time": search_duration,
                }
            )

        return neighbors

    def __len__(self):
        return len(self.embeddings)

    def __repr__(self):
        return f"EmbedManager({len(self.embeddings)} embeddings)"
