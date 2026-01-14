import sys

sys.path.insert(0, "build")
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
from algorithms_cpp import KDTree


class EmbedManager:

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        self.embeddings_file = self.data_dir / "embeddings.npz"
        self.metadata_file = self.data_dir / "metadata.json"

        self.embeddings = None
        self.metadata = {}
        self.kdtree = KDTree()

        self.load()

    def load(self):
        if self.embeddings_file.exists():
            data = np.load(self.embeddings_file)
            self.embeddings = data["embeddings"]
            self._rebuild_kdtree()
        else:
            self.embeddings = np.zeros((0, 512), dtype=np.float64)
            self.kdtree = KDTree()

        if self.metadata_file.exists():
            with open(self.metadata_file, "r") as f:
                self.metadata = json.load(f)

    def save(self):
        np.savez(self.embeddings_file, embeddings=self.embeddings)
        with open(self.metadata_file, "w") as f:
            json.dump(self.metadata, f, indent=2)

    def _rebuild_kdtree(self):
        self.kdtree = KDTree()
        for i, embedding in enumerate(self.embeddings):
            self.kdtree.insert(embedding.tolist(), i)

    def add_embedding(self, embedding: np.ndarray, custom_name: str) -> int:
        if embedding.shape != (512,):
            raise ValueError(f"Expected shape (512,), got {embedding.shape}")

        embedding = embedding.astype(np.float64)

        if len(self.embeddings) == 0:
            self.embeddings = embedding.reshape(1, -1)
            idx = 0
        else:
            self.embeddings = np.vstack([self.embeddings, embedding])
            idx = len(self.embeddings) - 1

        self.kdtree.insert(embedding.tolist(), idx)

        self.metadata[str(idx)] = {
            "id": idx,
            "custom_name": custom_name,
            "timestamp": str(np.datetime64("now")),
        }

        return idx

    def get_embedding(self, idx: int) -> np.ndarray:
        if idx < 0 or idx >= len(self.embeddings):
            raise IndexError(f"Index {idx} out of range")
        return self.embeddings[idx]

    def get_metadata(self, idx: int) -> dict:
        return self.metadata.get(str(idx), {})

    def search_knn(self, query: np.ndarray, k: int = 10) -> List[Tuple[int, float]]:
        if query.shape != (512,):
            raise ValueError(f"Expected shape (512,), got {query.shape}")

        query = query.astype(np.float64)
        results = self.kdtree.get_knn(query.tolist(), k)
        return results

    def get_neighbors_info(self, query: np.ndarray, k: int = 10) -> List[dict]:
        results = self.search_knn(query, k)

        neighbors = []
        for idx, distance in results:
            metadata = self.get_metadata(idx)
            neighbors.append(
                {
                    "index": idx,
                    "distance": float(distance),
                    "custom_name": metadata.get("custom_name", f"Embedding {idx}"),
                }
            )

        return neighbors

    def __len__(self):
        return len(self.embeddings)

    def __repr__(self):
        return f"EmbedManager({len(self.embeddings)} embeddings)"
