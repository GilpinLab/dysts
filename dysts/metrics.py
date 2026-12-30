"""
Metrics for comparing two time series. These metrics are included to faciliate
benchmarking of the algorithms in this package while reducing dependencies.

For more exhaustive sets of metrics, use the external `tslearn`, `darts`, or `sktime`
libraries.
"""

import numpy as np
from scipy.optimize import fsolve
from scipy.signal import welch
from scipy.spatial.distance import cdist
from scipy.stats import (
    kendalltau,
    multivariate_normal,
    pearsonr,
    spearmanr,
)

from .utils import has_module

if has_module("sklearn"):
    from sklearn.feature_selection import mutual_info_regression
    from sklearn.neighbors import NearestNeighbors


def relu(x):
    """
    Rectified Linear Unit

    Args:
        x (np.ndarray): The input array

    Returns:
        np.ndarray: The output array
    """
    return np.maximum(0, x)


def simplex_neighbors(X, metric="euclidean", k=20, tol=1e-6):
    """
    Compute the distance between points in a dataset using the simplex distance metric.

    Args:
        X (np.ndarray): dataset of shape (n, d)
        Y (np.ndarray): dataset of shape (m, d)
        metric (str): distance metric to use
        k (int): number of nearest neighbors to use in the distance calculation
        tol (float): tolerance for the distance calculation

    Returns:
        wgts (np.ndarray): weights matrix of shape (n,)
        idx (np.ndarray): index matrix of shape (n, k)
        sigmas (np.ndarray): sigmas matrix of shape (n,)

    Examples:
        >>> wgts, idx, sigmas = simplex_neighbors(X)
        >>> wgts, idx, sigmas = simplex_neighbors(X, metric="cosine")
        >>> wgts, idx, sigmas = simplex_neighbors(X, k=10)
        >>> wgts, idx, sigmas = simplex_neighbors(X, tol=1e-4)
    """
    if not has_module("sklearn"):
        raise ImportError("Sklearn is required for simplex neighbors")
    tree = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", metric=metric)
    tree.fit(X)
    dists, idx = tree.kneighbors(X)
    dists, idx = dists[:, 1:].T, idx[:, 1:].T
    rhos = dists[0]
    sigmas = np.array([find_sigma(drow, tol=tol)[0] for drow in dists.T])
    sigmas += tol  # Add a small tolerance to avoid division by zero
    wgts = np.exp(-relu(dists - rhos[None, :]) / sigmas[None, :])
    return wgts, idx, sigmas


def find_sigma(dists, tol=1e-6):
    """
    Given a list of distances to k nearest neighbors, find the sigma for each point

    Args:
        dists (np.ndarray): A matrix of shape (k,)
        tol (float): The tolerance for the sigma

    Returns:
        float: The sigma
        np.ndarray: The transformed distances

    Examples:
        >>> sigma, dists_transformed = find_sigma(dists)
        >>> sigma, dists_transformed = find_sigma(dists, tol=1e-4)

    Raises:
        ValueError: If the distance matrix is not a 2D array
    """
    k = dists.shape[0]
    rho = np.min(dists)

    def func_log(log_sig: float) -> float:
        sig = np.exp(log_sig)
        error = sum(np.exp(-relu(dists - rho) / (sig + tol))) - np.log2(k)
        return 0.5 * error**2

    def jac_log(log_sig: float) -> float:
        sig = np.exp(log_sig)
        relu_dist = relu(dists - rho)
        model = sum(np.exp(-relu_dist / (sig + tol)))
        error = model - np.log2(k)
        deriv = sum(np.exp(-relu_dist / (sig + tol)) * relu_dist) / (sig + tol) ** 2
        return error * deriv * sig

    log_sigma = fsolve(func_log, rho, fprime=jac_log, xtol=tol)[0]
    sigma = np.exp(log_sigma)
    dists_transformed = np.exp(-relu(dists - rho) / (sigma + tol))
    return sigma, dists_transformed


def are_broadcastable(shape1: tuple[int, ...], shape2: tuple[int, ...]) -> bool:
    """
    Check if two numpy arrays are broadcastable.

    Args:
        shape1 (tuple[int, ...]): The shape of the first array
        shape2 (tuple[int, ...]): The shape of the second array

    Returns:
        bool: True if the arrays are broadcastable, False otherwise

    Examples:
        >>> are_broadcastable((1, 2, 3), (4, 5, 6))
        False
        >>> are_broadcastable((1, 2, 3), (3,))
        True
    """
    # reverse the shapes to align dimensions from the end
    shape1, shape2 = shape1[::-1], shape2[::-1]
    # iterate over the dimensions
    for dim1, dim2 in zip(shape1, shape2):
        if dim1 != dim2 and dim1 != 1 and dim2 != 1:
            return False
    return True


def calculate_season_error(y_past, m, time_dim=-1):
    """
    Calculate the mean absolute error between the forward and backward slices of the
    past data.

    Args:
        y_past (np.ndarray): The past data
        m (int): The season length
        time_dim (int): The dimension of the time series

    Returns:
        float: The mean absolute error

    Examples:
        >>> calculate_season_error(y_past, m)
    """
    assert 0 < m < y_past.shape[time_dim], (
        "Season length must be less than the length of the training data"
    )
    yt_forward = np.take(y_past, range(m, y_past.shape[time_dim]), axis=time_dim)
    yt_backward = np.take(y_past, range(y_past.shape[time_dim] - m), axis=time_dim)
    return np.mean(np.abs(yt_forward - yt_backward))


def dtw(y_true, y_pred):
    """
    Compute the Dynamic Time Warping (DTW) distance between two time series.

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The DTW distance
    """

    y_true, y_pred = np.array(y_true), np.array(y_pred)

    # check inputs
    if np.ndim(y_true) > 2:
        raise ValueError("y_true must be at most 2 dimensional.")
    if np.ndim(y_pred) > 2:
        raise ValueError("y_pred must be at most dimensional.")

    if np.ndim(y_true) == 1:
        y_true = y_true[:, None]
    if np.ndim(y_pred) == 1:
        y_pred = y_pred[:, None]

    # get lengths of each series
    n, m = len(y_true), len(y_pred)

    # allocate cost matrix
    D = np.zeros((n + 1, m + 1))
    D[0, 1:] = np.inf
    D[1:, 0] = np.inf

    # compute cost matrix
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = cdist([y_true[i - 1]], [y_pred[j - 1]], metric="euclidean")
            D[i, j] += min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

    # compute DTW
    cost = D[-1, -1] / sum(D.shape)
    #  compute aligned series
    i, j = np.array(D.shape) - 1
    p, q = [i], [j]
    while (i > 0) and (j > 0):
        tb = np.argmin((D[i, j - 1], D[i - 1, j], D[i - 1, j - 1]))
        if tb == 0:
            i = i
            j = j - 1
        elif tb == 1:
            i = i - 1
            j = j
        else:
            i = i - 1
            j = j - 1
        p.insert(0, i)
        q.insert(0, j)

    return cost, D, p, q


def wape(y_true, y_pred, eps=1e-10):
    """
    Weighted Absolute Percentage Error

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The WAPE
    """
    return 100 * np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + eps)


def wql(
    y_true: np.ndarray, y_pred: np.ndarray, quantile: float = 0.5, eps: float = 1e-10
) -> float:
    """
    Weighted quantile loss (pinball loss)

    The loss is asymmetric - it penalizes over/under-prediction differently based on the quantile level.

    Args:
        y_true (np.ndarray): Actual observed values (ground truth), shape (N,) or (N, D)
        y_pred (np.ndarray): Predicted quantile values for the specified quantile level, shape (N,) or (N, D)
        quantile (float): Quantile level being predicted (0 < quantile < 1).
                         0.5 = median, 0.9 = 90th percentile, 0.1 = 10th percentile
        eps (float): Small value to avoid division by zero

    Returns:
        float: The quantile loss, normalized by sum of absolute true values

    Examples:
        >>> y_true = np.array([100, 120, 110])  # Actual sales
        >>> y_pred = np.array([95, 125, 105])   # Predicted 50th percentile sales
        >>> loss = wql(y_true, y_pred, quantile=0.5)  # Evaluate median predictions
    """
    if not (0 < quantile < 1):
        raise ValueError("quantile must be between 0 and 1")

    error = y_true - y_pred
    quantile_loss = np.maximum(quantile * error, (quantile - 1) * error)
    total_loss = np.sum(quantile_loss)
    normalization = np.sum(np.abs(y_true)) + eps

    return total_loss / normalization


def mse(y_true, y_pred):
    """
    Mean Squared Error

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The MSE
    """
    return np.mean(np.square(y_true - y_pred))


def rmse(x, y):
    """
    Root Mean Squared Error

    Args:
        x (np.ndarray): The true values
        y (np.ndarray): The predicted values

    Returns:
        float: The RMSE
    """
    return np.sqrt(mse(x, y))


def mae(y_true, y_pred):
    """
    Mean Absolute Error

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The MAE
    """
    return np.mean(np.abs(y_true - y_pred))


def coefficient_of_variation(y_true, y_pred, eps=1e-10):
    """
    Coefficient of Variation of the root mean squared error relative to the mean
    of the true values

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The Coefficient of Variation
    """
    return 100 * np.std(y_true - y_pred) / (np.mean(y_true) + eps)


def marre(y_true, y_pred, eps=1e-10):
    """
    Mean Absolute Ranged Relative Error

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The MARRE
    """
    return 100 * np.mean(
        np.abs(y_true - y_pred) / (np.max(y_true) - np.min(y_true) + eps)
    )


def ope(y_true, y_pred):
    """
    Optimality Percentage Error

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The OPE
    """
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true - np.mean(y_true)))


def rmsle(y_true, y_pred, eps=1e-10):
    """
    Root Mean Squared Log Error. In case of negative values, the series is shifted
    to the positive domain.

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The RMSLE
    """
    y_true = y_true - np.min(y_true, axis=0, keepdims=True) + eps
    y_pred = y_pred - np.min(y_pred, axis=0, keepdims=True) + eps
    return np.sqrt(np.mean(np.square(np.log(y_pred + 1) - np.log(y_true + 1))))


def r2_score(y_true, y_pred):
    """
    The R2 Score

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The R2 Score
    """
    return 1 - np.sum(np.square(y_true - y_pred)) / np.sum(
        np.square(y_true - np.mean(y_true))
    )


def mape(y_true, y_pred, eps=1e-10):
    """
    The Mean Absolute Percentage Error

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The MAPE
    """
    return 100 * np.mean(np.abs((y_true - y_pred) / (y_true + eps)))


def smape(x, y, eps=1e-10, scaled=True):
    """Symmetric mean absolute percentage error"""
    scale = 0.5 if scaled else 1.0
    return scale * 200 * np.mean(np.abs(x - y) / (np.abs(x) + np.abs(y) + eps))


def mase(y, yhat, y_train=None, m=1, time_dim=-1, eps=1e-10):
    """
    The mean absolute scaled error.

    Args:
        y (ndarray): The true values.
        yhat (ndarray): The predicted values.
        y_train (ndarray): The training values.
        m (int): The season length, which is the number of time steps that are
            skipped when computing the denominator. Default is 1.
        time_dim (int): The dimension of the time series. Default is -1.

    Returns:
        mase_val (float): The MASE error
    """
    if y_train is None:
        y_train = y.copy()

    assert are_broadcastable(yhat.shape, y_train.shape)
    assert are_broadcastable(y.shape, y_train.shape)

    season_error = calculate_season_error(y_train, m, time_dim)
    return np.mean(np.abs(y - yhat)) / (season_error + eps)


def msis(y, yhat_lower, yhat_upper, y_obs, m, time_dim=-1, a=0.05, eps=1e-10):
    """The mean scaled interval score.

    Args:
      y (np.ndarray): An array containing the true values.
      yhat_lower: An array containing the a% quantile of the predicted
        distribution.
      yhat_upper: An array containing the (1-a)% quantile of the
        predicted distribution.
      y_obs: An array containing the training values.
      m: The season length.
      a: A scalar in [0, 1] specifying the quantile window to evaluate.

    Returns:
      The scalar MSIS.
    """
    assert are_broadcastable(yhat_lower.shape, y.shape)
    assert are_broadcastable(yhat_upper.shape, y.shape)

    numer = np.mean(
        (yhat_upper - yhat_lower)
        + (2 / a) * (yhat_lower - y) * (y < yhat_lower)
        + (2 / a) * (y - yhat_upper) * (yhat_upper < y)
    )
    season_error = calculate_season_error(y_obs, m, time_dim)
    return numer / (season_error + eps)


def spearman(y_true, y_pred):
    """
    Spearman Correlation. Returns dimensionwise mean for multivariate time series of
    shape (T, D)

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The Spearman Correlation
    """
    y_true, y_pred = np.array(y_true).squeeze(), np.array(y_pred).squeeze()
    if y_true.ndim != y_pred.ndim:
        raise ValueError("y_true and y_pred must have the same number of dimensions")

    var_true = np.var(y_true, axis=0) if y_true.ndim > 1 else np.var(y_true)
    var_pred = np.var(y_pred, axis=0) if y_pred.ndim > 1 else np.var(y_pred)

    if y_true.ndim == 1:
        if np.isclose(var_true, 0) or np.isclose(var_pred, 0):
            return 0.0
        return spearmanr(y_true, y_pred)[0]

    else:
        all_vals = []
        for i in range(y_true.shape[1]):
            if np.isclose(var_true[i], 0) or np.isclose(var_pred[i], 0):
                all_vals.append(0.0)
            else:
                all_vals.append(spearmanr(y_true[:, i], y_pred[:, i])[0])
        return np.mean(all_vals)


def pearson(y_true, y_pred):
    """
    Pearson Correlation. Returns dimensionwise mean for multivariate time series of
    shape (T, D)

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The Pearson Correlation
    """
    y_true, y_pred = np.array(y_true).squeeze(), np.array(y_pred).squeeze()
    if y_true.ndim != y_pred.ndim:
        raise ValueError("y_true and y_pred must have the same number of dimensions")

    var_true = np.var(y_true, axis=0) if y_true.ndim > 1 else np.var(y_true)
    var_pred = np.var(y_pred, axis=0) if y_pred.ndim > 1 else np.var(y_pred)

    if y_true.ndim == 1:
        if np.isclose(var_true, 0) or np.isclose(var_pred, 0):
            return 0.0
        return pearsonr(y_true, y_pred)[0]

    else:
        all_vals = []
        for i in range(y_true.shape[1]):
            if np.isclose(var_true[i], 0) or np.isclose(var_pred[i], 0):
                all_vals.append(0.0)
            else:
                all_vals.append(pearsonr(y_true[:, i], y_pred[:, i])[0])
        return np.mean(all_vals)


def kendall(y_true, y_pred):
    """
    Kendall-Tau Correlation. Returns dimensionwise mean for multivariate time series of
    shape (T, D)

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The Kendall-Tau Correlation
    """
    y_true, y_pred = np.array(y_true).squeeze(), np.array(y_pred).squeeze()
    if y_true.ndim != y_pred.ndim:
        raise ValueError("y_true and y_pred must have the same number of dimensions")

    var_true = np.var(y_true, axis=0) if y_true.ndim > 1 else np.var(y_true)
    var_pred = np.var(y_pred, axis=0) if y_pred.ndim > 1 else np.var(y_pred)

    if y_true.ndim == 1:
        if np.isclose(var_true, 0) or np.isclose(var_pred, 0):
            return 0.0
        return kendalltau(y_true, y_pred)[0]

    else:
        all_vals = []
        for i in range(y_true.shape[1]):
            if np.isclose(var_true[i], 0) or np.isclose(var_pred[i], 0):
                all_vals.append(0.0)
            else:
                all_vals.append(kendalltau(y_true[:, i], y_pred[:, i])[0])
        return np.mean(all_vals)


def mutual_information(y_true, y_pred):
    """
    Mutual Information. Returns dimensionwise mean for multivariate time series of
    shape (T, D). Computes the mutual information separately for each dimension and
    returns the mean.

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values

    Returns:
        float: The Mutual Information
    """
    if not has_module("sklearn"):
        raise ImportError("Sklearn is required for mutual information")
    mi = np.zeros(y_true.shape[1])
    for i in range(y_true.shape[1]):
        mi[i] = mutual_info_regression(
            y_true[:, i].reshape(-1, 1), y_pred[:, i].ravel()
        )
    return np.mean(mi)


def nrmse(y_true, y_pred, eps=1e-10, scale=None):
    """
    Normalized Root Mean Squared Error

    Args:
        y_true (np.ndarray): True values of shape (T, D)
        y_pred (np.ndarray): Predicted values of shape (T, D)
        eps (float): Small value to avoid division by zero
        scale (np.ndarray): Standard deviation of the true values of shape (D,). If None,
            the standard deviation is computed from the true values.

    Returns:
        float: NRMSE
    """
    if scale is None:
        sigma = np.std(y_true, axis=0)  # D
    else:
        sigma = scale
    vals = (y_true - y_pred) ** 2 / (sigma**2 + eps)  # T x D
    return np.sqrt(np.mean(vals))  # Flatten along both dimensions


def horizoned_metric(y_true, y_pred, metric, *args, horizon=None, **kwargs):
    """
    Compute a metric over a range of horizons

    Args:
        y_true (np.ndarray): The true values
        y_pred (np.ndarray): The predicted values
        metric (callable): The metric function
        *args: Additional arguments to pass to the metric function
        horizon (int): The maximum horizon to compute the metric over. If None, the
            horizon is set to the length of the time series
        **kwargs: Additional keyword arguments to pass to the metric function

    Returns:
        np.ndarray: The metric values at each horizon
    """
    if horizon is None:
        horizon = len(y_true)
    return [
        metric(y_true[: i + 1], y_pred[: i + 1], *args, **kwargs)
        for i in range(horizon)
    ]


class GaussianMixture:
    """
    A Gaussian Mixture Model class.

    Args:
        means (list): A list of means for each component of the GMM.
        covariances (list): A list of covariance matrices for each component of the GMM.
        weights (list): A list of weights for each component of the GMM.

    Attributes:
        means (np.ndarray): An array of means for each component of the GMM.
        covariances (np.ndarray): An array of covariance matrices for each component of the GMM.
        weights (np.ndarray): An array of weights for each component of the GMM.
        n_components (int): The number of components in the GMM.
        gaussians (list): A list of multivariate_normal objects, one for each component
    """

    def __init__(self, means, covariances, weights=None):
        self.means = np.array(means)
        self.covariances = np.array(covariances)
        self.n_components, self.ndim = self.means.shape

        if self.covariances.ndim == 0:  # isotropic covariance
            self.covariances = (
                np.ones(self.n_components)[:, None, None] * np.eye(self.ndim)[None, ...]
            ) * covariances
        elif self.covariances.ndim == 1:  # diagonal covariance
            self.covariances = covariances[:, None, None] * np.eye(self.ndim)[None, ...]
        else:  # full covariance
            self.covariances = np.array(covariances)

        # If no weights are provided, assume uniform weights
        if weights is None:
            self.weights = np.ones(self.n_components) / self.n_components
        else:
            self.weights = np.array(weights)

        self.gaussians = [
            multivariate_normal(mean=mean, cov=cov)
            for mean, cov in zip(self.means, self.covariances)
        ]

    def __call__(self, x):
        # Vectorized computation of the Gaussian mixture probability density
        x = np.array(x)
        probs = np.array([gaussian.pdf(x) for gaussian in self.gaussians])
        return np.dot(self.weights, probs)

    def sample(self, n_samples=1):
        """
        Draw samples from the Gaussian Mixture Model.

        Args:
            n_samples (int): The number of samples to draw.

        Returns:
            samples (np.ndarray): An array of shape (n_samples, ndim) containing the drawn samples.
        """
        component_indices = np.random.choice(
            self.n_components, size=n_samples, p=self.weights
        )
        samples = np.array([self.gaussians[i].rvs() for i in component_indices])
        return samples


def estimate_kl_divergence(
    true_orbit,
    generated_orbit,
    n_samples=1000,
    sigma_scale: float | None = 1.0,
    eps: float = 1e-10,
) -> float:
    """
    Estimate KL divergence between observed and generated orbits using Gaussian Mixture
    Models (GMMs).

    Args:
        observed_orbit (np.ndarray): Observed orbit points, with shape (T, N) where T is
            the number of time steps and N is the dimensionality.
        generated_orbit (np.ndarray): Generated orbit points, with shape (T, N) where T is
            the number of time steps and N is the dimensionality.
        n_samples (int): Number of Monte Carlo samples.
        sigma_scale (float): Variance parameter for the GMMs. If None, the variance is
            estimated locally for each point.
        eps (float): Small value to prevent division by zero. Default is 1e-10.

    Returns:
        float: Estimated KL divergence

    References:
        Hess, Florian, et al. "Generalized teacher forcing for learning chaotic
        dynamics." Proceedings of the 40th International Conference on Machine Learning.
        2023.

    Development:
        Rank-order (copula) transform each orbit coordinate, in order to reduce
        sensitivity to spacing among time series.
    """
    # if the orbits are 1D, add a dimension to make them 2D
    if true_orbit.ndim == 1:
        true_orbit = true_orbit.reshape(-1, 1)
    if generated_orbit.ndim == 1:
        generated_orbit = generated_orbit.reshape(-1, 1)

    if sigma_scale is None:
        _, _, sig_true = simplex_neighbors(
            true_orbit, metric="euclidean", k=10, tol=1e-6
        )
        _, _, sig_gen = simplex_neighbors(
            generated_orbit, metric="euclidean", k=10, tol=1e-6
        )
        p_hat = GaussianMixture(true_orbit, sig_true)
        q_hat = GaussianMixture(generated_orbit, sig_gen)
    else:
        p_hat = GaussianMixture(true_orbit, sigma_scale)
        q_hat = GaussianMixture(generated_orbit, sigma_scale)

    samples = p_hat.sample(n_samples=n_samples)
    p_vals = p_hat(samples)
    q_vals = q_hat(samples)
    q_vals = np.maximum(q_vals, eps)

    log_ratios = np.log(p_vals / q_vals)
    kl_estimate = np.mean(log_ratios)

    return kl_estimate


def _calc_histogram(
    x: np.ndarray, n_bins: int, min_: np.ndarray, max_: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """
    Compute histogram of data points in a hypercube.

    Args:
        x: Data points of shape (num_timepoints, num_channels)
        n_bins: Number of bins per dimension
        min_: Minimum values per dimension, shape (num_channels,)
        max_: Maximum values per dimension, shape (num_channels,)
        eps: Small value to prevent division by zero when max_ == min_. Default is 1e-12.

    Returns:
        Histogram array of shape (n_bins, n_bins, ...) with num_channels dimensions
    """
    dim_x = x.shape[1]
    coordinates = (n_bins * (x - min_) / (max_ - min_ + eps)).astype(int)

    coord_bigger_zero = np.all(coordinates >= 0, axis=1)
    coord_smaller_nbins = np.all(coordinates < n_bins, axis=1)
    inlier = coord_bigger_zero & coord_smaller_nbins
    coordinates = coordinates[inlier]

    if len(coordinates) == 0:
        size_ = tuple(n_bins for _ in range(dim_x))
        return np.zeros(size_)

    size_ = tuple(n_bins for _ in range(dim_x))
    histogram = np.zeros(size_)
    indices = tuple(coordinates[:, i] for i in range(dim_x))
    np.add.at(histogram, indices, 1)

    return histogram


def _normalize_to_pdf_with_laplace_smoothing(
    histogram: np.ndarray, n_bins: int, smoothing_alpha: float = 1e-6
) -> np.ndarray:
    """
    Normalize histogram to probability density function with Laplace smoothing.

    Args:
        histogram: Histogram array
        n_bins: Number of bins per dimension
        smoothing_alpha: Smoothing parameter for Laplace smoothing

    Returns:
        Normalized PDF array
    """
    dim_x = len(histogram.shape)
    pdf = (histogram + smoothing_alpha) / (
        histogram.sum() + smoothing_alpha * n_bins**dim_x
    )
    return pdf


def _kullback_leibler_divergence(p1: np.ndarray, p2: np.ndarray) -> float:
    """
    Compute Kullback-Leibler divergence between two probability distributions.

    Args:
        p1: First probability distribution
        p2: Second probability distribution

    Returns:
        KL divergence value
    """
    p1_safe = np.maximum(p1, 1e-10)
    p2_safe = np.maximum(p2, 1e-10)
    kl = (p1_safe * np.log(p1_safe / p2_safe)).sum()
    return float(kl)


def geometrical_misalignment(
    y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 30
) -> float:
    """
    Compute the geometrical misalignment between generated and true trajectories using
    Kullback-Leibler divergence on spatial distributions.

    This metric assesses the (mis)match between the ground truth spatial distribution
    of data points, p_true(x), and the distribution p_gen(x|z) of trajectory points
    freely generated by a model.

    Computes KL divergence separately for each channel and returns the mean, avoiding
    memory issues with high-dimensional multi-dimensional histograms.

    Args:
        y_true: True trajectory points, shape (num_timepoints, num_channels)
        y_pred: Generated trajectory points, shape (num_timepoints, num_channels)
        n_bins: Number of bins per dimension for histogram computation. Default is 30.

    Returns:
        Mean KL divergence across channels between the spatial distributions of true
        and generated trajectories.

    References:
        DurstewitzLab/DynaMix-python: https://github.com/DurstewitzLab/DynaMix-python/blob/main/src/dynamix/metrics/metrics.py

    Examples:
        >>> y_true = np.random.randn(1000, 3)
        >>> y_pred = np.random.randn(1000, 3)
        >>> kl = geometrical_misalignment(y_true, y_pred)
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)

    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)

    num_channels = y_true.shape[1]
    kl_vals = []

    for i in range(num_channels):
        min_ = y_true[:, i : i + 1].min(axis=0)
        max_ = y_true[:, i : i + 1].max(axis=0)
        clip_min = min_ + 0.5
        clip_max = max_ - 0.5
        y_pred_bounded = np.clip(y_pred[:, i : i + 1], clip_min, clip_max)
        y_true_bounded = np.clip(y_true[:, i : i + 1], clip_min, clip_max)

        hist_gen = _calc_histogram(y_pred_bounded, n_bins=n_bins, min_=min_, max_=max_)
        hist_true = _calc_histogram(y_true_bounded, n_bins=n_bins, min_=min_, max_=max_)

        p_gen = _normalize_to_pdf_with_laplace_smoothing(
            histogram=hist_gen, n_bins=n_bins
        )
        p_true = _normalize_to_pdf_with_laplace_smoothing(
            histogram=hist_true, n_bins=n_bins
        )

        kl_vals.append(_kullback_leibler_divergence(p_true, p_gen))

    return float(np.mean(kl_vals))


def hellinger_distance(p, q, axis=0):
    """
    Compute the Hellinger distance between two distributions.

    Args:
        p (np.ndarray): The first distribution
        q (np.ndarray): The second distribution
        axis (int): The axis to sum over

    Returns:
        float: The Hellinger distance
    """
    assert np.allclose(1.0, [p.sum(), q.sum()]), "p and q must be normalized"
    # equal to sqrt(1 - sum(sqrt(p * q))), but cannot become negative due to rounding
    return np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2, axis=axis))


def average_hellinger_distance(
    ts_true: np.ndarray,
    ts_gen: np.ndarray,
    eps: float = 1e-10,
    **welch_kwargs,
) -> float:
    """
    Compute the average Hellinger distance between power spectra of two multivariate
    time series.

    Args:
        ts_true: True time series, shape (num_timepoints, num_channels)
        ts_gen: Generated time series, shape (num_timepoints, num_channels)
        eps: Small value to prevent division by zero. Default is 1e-10.
        **welch_kwargs: Additional keyword arguments passed to scipy.signal.welch for
            PSD estimation (e.g., nperseg, noverlap, nfft, window, etc.).

    Returns:
        Average Hellinger distance across all channels.

    References:
        Mikhaeil et al. Advances in Neural Information Processing Systems, 35:
            11297–11312, December 2022.
    """
    assert ts_true.shape == ts_gen.shape
    ts_true = np.asarray(ts_true)
    ts_gen = np.asarray(ts_gen)
    d = ts_true.shape[1]

    hellinger_vals = []
    for i in range(d):
        _, f_true = welch(ts_true[:, i], **welch_kwargs)
        _, f_gen = welch(ts_gen[:, i], **welch_kwargs)

        min_len = min(len(f_true), len(f_gen))
        f_true = f_true[:min_len]
        f_gen = f_gen[:min_len]

        f_true_sum = np.sum(f_true)
        f_gen_sum = np.sum(f_gen)

        if f_true_sum > eps:
            f_true = f_true / f_true_sum
        else:
            f_true = np.ones_like(f_true) / len(f_true)

        if f_gen_sum > eps:
            f_gen = f_gen / f_gen_sum
        else:
            f_gen = np.ones_like(f_gen) / len(f_gen)

        hellinger_vals.append(hellinger_distance(f_true, f_gen))

    return float(np.mean(hellinger_vals))


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    verbose: bool = False,
    include: list[str] | None = None,
    batch_axis: int | None = None,
) -> dict[str, float]:
    """
    Compute multiple time series metrics

    Args:
        y_true (np.ndarray): The true values of shape (..., T, ...)
        y_pred (np.ndarray): The predicted values of shape (..., T, ...)
        verbose (bool): Whether to print the computed metrics. Default is False.
        include (optional, list): The metrics to include. Default is None, which
            computes all metrics. Otherwise, specify a list of metrics to compute.
        batch_axis (optional, int): The axis to treat as the batch dimension. Default is
            None, which adds a singleton batchdimension at axis 0

    Returns:
        dict: A dictionary containing the computed metrics

    Raises:
        ValueError: If the batch dimension is not the same for y_true and y_pred
        ValueError: If the shapes of y_true and y_pred are not broadcastable

    Examples:
        >>> compute_metrics(y_true, y_pred)
        >>> compute_metrics(y_true, y_pred, batch_axis=1)
        >>> compute_metrics(y_true, y_pred, include=["mse", "mae"])
        >>> compute_metrics(y_true, y_pred, include=["mse", "mae"], batch_axis=1)
    """
    # create a single batch dimension as dimension 0
    if batch_axis is None:
        batch_axis = 0
        y_true = y_true[None, ...]
        y_pred = y_pred[None, ...]

    assert y_pred.shape[batch_axis] == y_true.shape[batch_axis], (
        f"specified batch_dim {batch_axis} must be the same for y_true and y_pred"
    )
    assert are_broadcastable(y_true.shape, y_pred.shape), (
        "y_true and y_pred must have broadcastable shapes"
    )

    metric_functions = {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "nrmse": nrmse,
        "marre": marre,
        "r2_score": r2_score,
        "rmsle": rmsle,
        "smape": smape,
        "mape": mape,
        "wape": wape,
        "spearman": spearman,
        "pearson": pearson,
        "kendall": kendall,
        "coefficient_of_variation": coefficient_of_variation,
        "mutual_information": mutual_information,
        "kl_divergence": estimate_kl_divergence,
        "hellinger_distance": average_hellinger_distance,
        "geometrical_misalignment": geometrical_misalignment,
    }

    if include is None:
        include = list(metric_functions.keys())

    assert all(metric in metric_functions for metric in include), (
        f"Invalid metrics specified. Must be one of {list(metric_functions.keys())}"
    )

    metrics = {
        metric: np.mean(
            [
                metric_functions[metric](
                    np.take(y_true, i, axis=batch_axis),
                    np.take(y_pred, i, axis=batch_axis),
                )
                for i in range(y_true.shape[batch_axis])
            ]
        ).astype(float)
        for metric in include
    }

    if verbose:
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")

    return metrics
