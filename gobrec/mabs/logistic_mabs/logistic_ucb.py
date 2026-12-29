"""LogisticUCB: Logistic Upper Confidence Bound algorithm."""

import numpy as np
import torch
import torch.nn as nn

from gobrec.mabs.logistic_mabs import Logistic




class LogisticUCB(Logistic):
    r"""LogisticUCB: Logistic Upper Confidence Bound algorithm.

    This class extends Logistic by calculating a confidence interval for
    each arm using the inverse Hessian of its logistic regression model.

    The UCB score is calculated as:

    .. math::

        UCB_a(x) =
        \sigma\left(
            x^T\hat{\theta}_a +
            z_\gamma
            \sqrt{x^T\Sigma_a x}
        \right)

    where:

    - :math:`\hat{\theta}_a` represents the logistic regression coefficients.
    - :math:`\Sigma_a` is the inverse regularized Hessian.
    - :math:`z_\gamma` is the normal quantile corresponding to percentile.
    - :math:`\sigma` is the sigmoid function.

    Attributes
    ----------
    percentile : float
        Confidence percentile controlling the exploration bonus.
    Sigma : torch.Tensor
        Inverse Hessian matrices, one for each arm.
    """

    def __init__(self, seed: int = None, percentile: float = 80, l2_lambda: float = 1.0, fit_intercept: bool = True, use_gpu: bool = False, items_per_batch: int = 10_000, max_iter: int = 15_000):
        """Initialize LogisticUCB.

        Parameters
        ----------
        seed : int, optional
            Random seed for reproducibility.
        percentile : float, optional
            Confidence percentile between 0 and 100.
            Default is 80.
        l2_lambda : float, optional
            L2 regularization parameter. Default is 1.0.
        fit_intercept : bool, optional
            Whether to fit an intercept. Default is True.
        use_gpu : bool, optional
            Whether to use GPU for computations. Default is False.
        items_per_batch : int, optional
            Number of arms processed in each prediction batch.
        max_iter : int, optional
            Maximum number of LBFGS iterations.
        """

        super().__init__(
            seed=seed,
            l2_lambda=l2_lambda,
            fit_intercept=fit_intercept,
            use_gpu=use_gpu,
            items_per_batch=items_per_batch,
            max_iter=max_iter,
        )

        if not 0 < percentile < 100:
            raise ValueError("percentile must be between 0 and 100.")

        self.percentile = percentile
        self.Sigma = None

    def _calculate_covariance(self):
        """Calculate the inverse Hessian matrix for all arms."""

        X = torch.tensor(self._contexts, dtype=torch.double, device=self.device)
        decisions = torch.tensor(self.label_encoder.transform(self._decisions), dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.linear(X)
            if self.fit_intercept:
                X_aug = torch.cat([
                    X, torch.ones(X.shape[0], 1, dtype=X.dtype, device=self.device)], dim=1
                )
            else:
                X_aug = X

            dim = X_aug.shape[1]

            probabilities = torch.sigmoid(logits)
            weights = probabilities * (1.0 - probabilities)

            mask = torch.nn.functional.one_hot(decisions, num_classes=self.num_arms,).to(dtype=X.dtype)

            weights = mask.T * weights.T

            H = torch.einsum("nd,an,ne->ade", X_aug, weights, X_aug)

            reg = torch.eye(dim, dtype=X.dtype, device=self.device) * self.l2_lambda

            H += reg.unsqueeze(0)

            L = torch.linalg.cholesky(H)

            I = torch.eye(dim, dtype=X.dtype, device=self.device).expand(self.num_arms, -1, -1)

            self.Sigma = torch.cholesky_solve(I, L)
    
    def fit(self, contexts: np.ndarray, decisions: np.ndarray, rewards: np.ndarray):
        """Fit the logistic regression models and estimate covariance."""

        super().fit(contexts, decisions, rewards)

        self._calculate_covariance()

    def predict(self, contexts: np.ndarray):
        """Predict LogisticUCB scores for each arm.

        Parameters
        ----------
        contexts : np.ndarray
            Context matrix of shape (n_samples, n_features).

        Returns
        -------
        torch.Tensor
            UCB scores of shape (n_samples, n_arms).
        """
        X = torch.tensor(contexts, dtype=torch.double, device=self.device)

        if self.fit_intercept:
            X_aug = torch.cat([
                X, torch.ones(X.shape[0], 1, dtype=X.dtype, device=self.device)], dim=1
            )
        else:
            X_aug = X

        z = torch.special.ndtri(
            torch.tensor(self.percentile / 100.0, dtype=X.dtype, device=self.device)
        )

        self.linear.eval()

        #scores = torch.empty((X.shape[0], self.num_arms), dtype=torch.double, device=self.device)

        with torch.no_grad():

            logits = self.linear(X)

            se_squared = torch.einsum("bi,aij,bj->ba", X_aug, self.Sigma, X_aug)
            se = torch.sqrt(torch.clamp(se_squared, min=0.0))

            scores = torch.sigmoid(logits + z * se)

        return scores