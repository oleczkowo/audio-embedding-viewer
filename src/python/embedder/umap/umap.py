import numpy as np
from umap import UMAP


class ClapModelUMAP:
    def __init__(
            self, n_components: int = 3,
            n_neighbors: int = 2,
            min_dist: float = 0.1):
        self.umap = UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=42
        )
        self.is_fitted = False

    def fit_transform(self, embeddings: np.ndarray) -> np.ndarray:
        self.embedding_2d = self.umap.fit_transform(embeddings)
        self.is_fitted = True
        return self.embedding_2d

    def __repr__(self):
        return f"""ClapModelUMAP(n_components={self.umap.n_components},
          fitted={self.is_fitted})"""
