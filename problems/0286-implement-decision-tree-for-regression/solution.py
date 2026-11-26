import numpy as np


def calc_mse(y):
    return np.mean((y - np.mean(y)) ** 2)


def decision_tree_regressor(
    X_train, y_train, X_test, max_depth=2, min_samples_split=2
):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    trees = {}

    def dfs(node, X, y, dep):
        n_samples, n_features = X.shape
        trees[node] = {"value": float(y.mean())}

        if dep >= max_depth or n_samples < min_samples_split or np.all(y == y[0]):
            return

        best_mse = np.inf
        split_mask = None

        for i in range(n_features):
            column = X[:, i]
            values = np.unique(column)

            for j in range(1, len(values)):
                threshold = (values[j - 1] + values[j]) / 2
                mask = column <= threshold
                n_left = np.count_nonzero(mask)
                n_right = n_samples - n_left

                if n_left == 0 or n_right == 0:
                    continue

                weighted_mse = (
                    n_left * calc_mse(y[mask])
                    + n_right * calc_mse(y[~mask])
                ) / n_samples

                if weighted_mse < best_mse:
                    best_mse = weighted_mse
                    best_feature = i
                    best_threshold = threshold
                    split_mask = mask

        if split_mask is None:
            return

        left, right = 2 * node, 2 * node + 1
        trees[node].update(
            split_feature=best_feature,
            split_threshold=best_threshold,
            left=left,
            right=right,
        )
        dfs(left, X[split_mask], y[split_mask], dep + 1)
        dfs(right, X[~split_mask], y[~split_mask], dep + 1)

    def predict(x):
        node = trees[1]
        while "split_feature" in node:
            go_left = x[node["split_feature"]] <= node["split_threshold"]
            node = trees[node["left"] if go_left else node["right"]]
        return round(node["value"], 4)

    dfs(1, X_train, y_train, 0)
    return [predict(x) for x in X_test]