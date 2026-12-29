"""Logistic regression-based Multi-Armed Bandit algorithms."""




import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gobrec.mabs.mab_algo import MABAlgo





class Logistic(MABAlgo):
    """Logistic regression for Contextual Multi-Armed Bandits.

    This class implements one independent logistic regression model per arm.
    The models are represented by a single multi-output linear layer, allowing
    their parameters to be trained together using PyTorch.

    The expected reward is estimated using the sigmoid of the corresponding
    arm's output.

    Attributes
    ----------
    l2_lambda : float
        L2 regularization parameter.
    fit_intercept : bool
        Whether to include an intercept (bias) in the logistic regression models.
    device : str
        Device used for computations ('cpu' or 'cuda').
    items_per_batch : int
        Number of arms processed per prediction batch.
    max_iter : int
        Maximum number of LBFGS iterations.
    """

    def __init__(self, seed: int = None, l2_lambda: float = 1.0, fit_intercept: bool = True, use_gpu: bool = False,items_per_batch: int = 10_000, max_iter: int = 15_000):
        """Initialize the Logistic algorithm.

        Parameters
        ----------
        seed : int, optional
            Random seed for reproducibility. Default is None.
        l2_lambda : float, optional
            L2 regularization parameter. Default is 1.0.
        fit_intercept : bool, optional
            Whether to fit an intercept (bias). Default is True.
        use_gpu : bool, optional
            Whether to use GPU for computations. Default is False.
        items_per_batch : int, optional
            Number of items to process in each batch when updating the model.
            More items per batch means more memory usage but faster computation. 
            Default is 10,000.
        max_iter : int, optional
            Maximum number of LBFGS iterations.
        """
        super().__init__(seed)

        self.l2_lambda = l2_lambda
        self.fit_intercept = fit_intercept
        self.device = "cuda" if use_gpu else "cpu"
        self.items_per_batch = items_per_batch
        self.max_iter = max_iter

        self.linear = None

        self._contexts = None
        self._decisions = None
        self._rewards = None

    def _train(self, X, decisions, rewards):
        """Train all arm classifiers using LBFGS."""

        optimizer = torch.optim.LBFGS(
            self.linear.parameters(),
            lr=1.0,
            max_iter=self.max_iter,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            
            all_logits = self.linear(X_device)
            logits = all_logits[torch.arange(X_device.shape[0], device=self.device), decisions_device]

            loss = F.binary_cross_entropy_with_logits(logits, y_device, reduction="sum")
            loss += 0.5 * self.l2_lambda * self.linear.weight.square().sum()
            loss.backward()

            return loss

        self.linear.train()
        optimizer.step(closure)
        self.linear.eval()

    def fit(self, contexts: np.ndarray, decisions: np.ndarray, rewards: np.ndarray):
        """Fit the logistic regression models.

        Observations are accumulated across calls to fit. The models are
        retrained using the complete accumulated dataset.

        Parameters
        ----------
        contexts : np.ndarray
            Context feature matrix of shape (n_samples, n_features).
        decisions : np.ndarray
            Selected arm IDs of shape (n_samples,).
        rewards : np.ndarray
            Binary rewards of shape (n_samples,).
        """

        self._update_label_encoder(decisions, contexts.shape[1])

        if self._contexts is None:
            self._contexts = contexts.copy()
            self._decisions = decisions.copy()
            self._rewards = rewards.copy()
        else:
            self._contexts = np.concatenate([self._contexts, contexts], axis=0)
            self._decisions = np.concatenate([self._decisions, decisions], axis=0)
            self._rewards = np.concatenate([self._rewards, rewards], axis=0)

        encoded_decisions = self.label_encoder.transform(self._decisions)
        X_device = torch.tensor(self._contexts, dtype=torch.double, device=self.device)
        decisions_device = torch.tensor(encoded_decisions, dtype=torch.long, device=self.device)
        y_device = torch.tensor(self._rewards, dtype=torch.double, device=self.device)

        self.linear = nn.Linear(
            self.num_features,
            self.num_arms,
            bias=self.fit_intercept,
            dtype=torch.double,
            device=self.device,
        )

        optimizer = torch.optim.LBFGS(
            self.linear.parameters(),
            lr=1.0,
            max_iter=self.max_iter,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            
            all_logits = self.linear(X_device)
            logits = all_logits[torch.arange(X_device.shape[0], device=self.device), decisions_device]

            loss = F.binary_cross_entropy_with_logits(logits, y_device, reduction="sum")
            loss += 0.5 * self.l2_lambda * self.linear.weight.square().sum()
            loss.backward()

            return loss

        self.linear.train()
        optimizer.step(closure)

    def predict(self, contexts: np.ndarray):
        """Predict expected rewards for each arm.

        Parameters
        ----------
        contexts : np.ndarray
            Context matrix of shape (n_samples, n_features).

        Returns
        -------
        torch.Tensor
            Predicted reward probabilities of shape (n_samples, n_arms).
        """

        contexts_device = torch.tensor(contexts, dtype=torch.double, device=self.device)
        #scores = torch.empty((contexts_device.shape[0], self.num_arms), dtype=torch.double, device=self.device)

        self.linear.eval()

        with torch.no_grad():

            logits = self.linear(contexts_device)
            scores = torch.sigmoid(logits)

        return scores

    def reset(self):
        """Reset the algorithm."""
        super().reset()

        self.linear = None

        self._contexts = None
        self._decisions = None
        self._rewards = None