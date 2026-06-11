import numpy as np

class HiddenMarkovModel:
    def __init__(self, n_states, n_features):
        self.n_states = n_states
        self.n_features = n_features

# initialize transition matrix and Gaussian parameters
    def initialize_params(self, X):
        K = self.n_states
        N, D = X.shape
        self.pi = np.zeros(K)
        self.pi[0] = 1.0
        self.A = np.zeros((K, K))
        for i in range(K):
            if i < K - 1:
                self.A[i, i] = 0.6
                self.A[i, i + 1] = 0.4
            else:
                self.A[i, i] = 1.0
        indices = np.random.choice(N, K, replace=(N < K))
        self.mu = X[indices].copy()
        cov = np.cov(X, rowvar=False)
        self.sigma = np.array([cov + 1e-4 * np.eye(D) for _ in range(K)])

# compute log emission probabilities for each state
    def log_emission(self, X):
        T = X.shape[0]
        K = self.n_states
        log_B = np.zeros((T, K))
        for k in range(K):
            sigma = self.sigma[k]
            sign, log_det = np.linalg.slogdet(sigma)
            if sign <= 0:
                sigma = sigma + 1e-4 * np.eye(self.n_features)
                sign, log_det = np.linalg.slogdet(sigma)
            inv = np.linalg.inv(sigma)
            diff = X - self.mu[k]
            mahal = np.sum(diff @ inv * diff, axis=1)
            log_B[:, k] = -0.5 * (self.n_features * np.log(2 * np.pi) + log_det + mahal)
        return log_B

    def gaussian_all_states(self, X):
        log_B = self.log_emission(X)
        log_B -= log_B.max(axis=1, keepdims=True)
        B = np.exp(log_B)
        B = np.maximum(B, 1e-300)
        return B

# forward pass with scaling (prevents underflow)
    def forward_filtering(self, X, B):
        T, K = B.shape
        alpha = np.zeros((T, K))
        c = np.zeros(T)
        alpha[0] = self.pi * B[0]
        c[0] = alpha[0].sum() + 1e-300
        alpha[0] /= c[0]
        for t in range(1, T):
            alpha[t] = (alpha[t-1] @ self.A) * B[t]
            c[t] = alpha[t].sum() + 1e-300
            alpha[t] /= c[t]
        return alpha, c

# backward pass for computing state probabilities
    def backward_filtering(self, B, c):
        T, K = B.shape
        beta = np.zeros((T, K))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = self.A @ (B[t+1] * beta[t+1])
            beta[t] /= c[t+1]
        return beta

# compute log-likelihood using forward algorithm
    def score(self, X):
        log_B = self.log_emission(X)          
        log_A = np.log(self.A + 1e-300)        
        log_pi = np.log(self.pi + 1e-300)      
        T, K = log_B.shape
        log_alpha = np.full((T, K), -np.inf)
        log_alpha[0] = log_pi + log_B[0]

        for t in range(1, T):
            for k in range(K):
                vals = log_alpha[t-1] + log_A[:, k]
                max_v = vals.max()
                log_alpha[t, k] = log_B[t, k] + max_v + np.log(np.sum(np.exp(vals - max_v)) + 1e-300)
        max_v = log_alpha[-1].max()
        return max_v + np.log(np.sum(np.exp(log_alpha[-1] - max_v)) + 1e-300)

# EM training using forward-backward (Baum-Welch)
    def fit(self, X_list, max_iter=30):
        X_all = np.vstack(X_list)
        self.initialize_params(X_all)
        K = self.n_states
        D = self.n_features

        for iteration in range(max_iter):
            num_A = np.zeros((K, K))
            den_A = np.zeros(K)
            num_mu = np.zeros((K, D))
            den_mu = np.zeros(K)
            num_sigma = np.zeros((K, D, D))
            pi_new = np.zeros(K)

            for X in X_list:
                T = len(X)
                B = self.gaussian_all_states(X)
                alpha, c = self.forward_filtering(X, B)
                beta = self.backward_filtering(B, c)

                gamma = alpha * beta
                gamma /= (gamma.sum(axis=1, keepdims=True) + 1e-300)

                pi_new += gamma[0]

                for t in range(T - 1):
                    xi = np.outer(alpha[t], B[t+1] * beta[t+1]) * self.A
                    xi /= (xi.sum() + 1e-300)
                    num_A += xi
                    den_A += gamma[t]

                for i in range(K):
                    w = gamma[:, i]
                    den_mu[i] += w.sum()
                    num_mu[i] += (w[:, None] * X).sum(axis=0)
                    diff = X - self.mu[i]
                    num_sigma[i] += (w[:, None] * diff).T @ diff

            self.pi = pi_new / (pi_new.sum() + 1e-300)
            for i in range(K):
                self.A[i] = num_A[i] / (den_A[i] + 1e-300)
                self.A[i] /= self.A[i].sum() + 1e-300
                self.mu[i] = num_mu[i] / (den_mu[i] + 1e-300)
                self.sigma[i] = num_sigma[i] / (den_mu[i] + 1e-300)
                self.sigma[i] += 1e-4 * np.eye(D)

            print(f'Be patient for few secs, Iteration {iteration+1} done')