from sklearn.manifold import TSNE
# import numpy as np
# from typing import List, Optional, Tuple
# import torch


class ClapModelTSNE:
    def __init__(self,
                 n_components: int = 3,
                 perplexity: float = 30.0,
                 learning_rate: float = 200.0,
                 max_iter: int = 1000,
                 random_state: int = 42):
        """
        Docstring for __init__
        :param self
        :param n_components: dimension of the embedded space
        :type n_components: int

        :param perplexity: the number of nearest neighbors that is used in
        other manifold learning algorithms.
        Larger datasets usually require a
        larger perplexity. Consider selecting a value between 5 and 50.
        Different values can result in significantly different results.
        The perplexity must be less than the number of samples.

        :type perplexity: float
        :param learning_rate: learning rate value, between 10 and 1000
        :type learning_rate: float
        :param max_iter: maximum amount of TSNE iterations
        :type max_iter: int
        :param random_state: determines random number generator
        :type random_state: int
        """

        self.tsne = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            learning_rate=learning_rate,
            max_iter=max_iter,
            random_state=random_state
        )
