from sklearn.manifold import TSNE
import numpy as np


class ClapModelTSNE:
    def __init__(self,
                 n_components: int = 3,
                 perplexity: float = 30.0,
                 learning_rate: float = 200.0,
                 max_iter: int = 1000,
                 random_state: int = 42):

        self.tsne = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            learning_rate=learning_rate,
            max_iter=max_iter,
            random_state=random_state
        )
        self.is_fitted = False
        self.embedding_2d = None

    def fit_transform(self, embeddings: np.ndarray) -> np.ndarray:
        if embeddings.shape[0] < 2:
            raise ValueError("Need at least 2 samples to fit TSNE")

        self.embedding_2d = self.tsne.fit_transform(embeddings)
        self.is_fitted = True
        return self.embedding_2d

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(
                "Model not fitted yet, call fit_transform first")

        return self.tsne.fit_transform(embeddings)

    def __repr__(self):
        return (f"""ClapModelTSNE(n_components={
            self.tsne.n_components}, fitted={self.is_fitted})""")
