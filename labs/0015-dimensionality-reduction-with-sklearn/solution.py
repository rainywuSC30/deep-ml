# --- cell 1 ---
from sklearn.decomposition import PCA


class MyReducer:
    """Reduce input data to 10 dimensions using PCA."""

    def __init__(self):
        self.n_components = 10
        self.decompose = None
        self.shape = None

    def fit(self, X):
        self.decompose = PCA(
            n_components=self.n_components,
            svd_solver="full",
        ).fit(X)

        self.shape = (X.shape[0], self.n_components)
        self.explained_variance_ratio_ = self.decompose.explained_variance_ratio_
        return self

    def transform(self, X):
        return self.decompose.transform(X)

    def fit_transform(self, X):
        return self.fit(X).transform(X)