import numpy as np

class GaussianMixtureModel:
    def __init__(self, n_components, max_iter, tol=1e-6, random_state=None):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.pi = None
        self.mu = None
        self.sigma = None

    # initialize means, weights and covariance matrices
    def initialize_parameters(self, X):
        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(n_samples, self.n_components, replace=False)
        self.mu = X[indices].copy()
        self.pi = np.ones(self.n_components) / self.n_components
        self.sigma = np.array([
            np.cov(X, rowvar=False) + 1e-4 * np.eye(n_features)
            for _ in range(self.n_components)
        ])

    def ensure_2d(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    # compute log probability under Gaussian distribution
    def log_gaussian_pdf(self, X, mu, sigma):
        """Log multivariate Gaussian pdf. sigma already regularised — do NOT add again."""
        n_features = X.shape[1]
        sign, log_det = np.linalg.slogdet(sigma)
        if sign <= 0:
            sigma = sigma + 1e-4 * np.eye(n_features)
            sign, log_det = np.linalg.slogdet(sigma)
        inv = np.linalg.inv(sigma)
        diff = X - mu
        mahal = np.sum(diff @ inv * diff, axis=1)
        log_p = -0.5 * (n_features * np.log(2 * np.pi) + log_det + mahal)
        return log_p

    # E-step: compute responsibilities (soft cluster assignments)
    def e_step(self, X):
        X = self.ensure_2d(X)
        n = X.shape[0]
        K = self.n_components
        log_gamma = np.zeros((n, K))
        for k in range(K):
            log_gamma[:, k] = np.log(self.pi[k] + 1e-12) + self.log_gaussian_pdf(X, self.mu[k], self.sigma[k])
        
        # normalize using log-sum-exp for stability
        log_gamma_max = log_gamma.max(axis=1, keepdims=True)
        shifted = np.exp(log_gamma - log_gamma_max)
        gamma = shifted / (shifted.sum(axis=1, keepdims=True) + 1e-12)
        return gamma

    # M-step: update parameters using responsibilities
    def m_step(self, X, responsibilities):
        n_samples, n_features = X.shape
        Nk = responsibilities.sum(axis=0) + 1e-12
        self.pi = Nk / n_samples
        self.mu = (responsibilities.T @ X) / Nk[:, None]
        self.sigma = np.zeros((self.n_components, n_features, n_features))
        for k in range(self.n_components):
            diff = X - self.mu[k]
            weighted_diff = responsibilities[:, k][:, None] * diff
            self.sigma[k] = (weighted_diff.T @ diff) / Nk[k]
            self.sigma[k] += 1e-4 * np.eye(n_features)

    # compute total log-likelihood of data
    def compute_log_likelihood(self, X):
        X = self.ensure_2d(X)
        K = self.n_components
        log_probs = np.zeros((X.shape[0], K))
        for k in range(K):
            log_probs[:, k] = np.log(self.pi[k] + 1e-12) + self.log_gaussian_pdf(X, self.mu[k], self.sigma[k])
        log_max = log_probs.max(axis=1, keepdims=True)
        log_likelihood = np.sum(log_max.squeeze() + np.log(np.exp(log_probs - log_max).sum(axis=1) + 1e-12))
        return log_likelihood

    # EM training loop
    def fit(self, X):
        X = self.ensure_2d(X)
        self.initialize_parameters(X)
        prev_ll = None
        for m in range(self.max_iter):
            responsibilities = self.e_step(X)
            self.m_step(X, responsibilities)
            ll = self.compute_log_likelihood(X)
            if prev_ll is not None and abs(prev_ll - ll) < self.tol:
                break
            prev_ll = ll
        return self

    # score = average log-likelihood
    def score(self, X):
        X = self.ensure_2d(X)
        return self.compute_log_likelihood(X) / X.shape[0]

