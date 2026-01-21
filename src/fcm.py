import numpy as np

def fuzzy_c_means(X, c, m=2, max_iter=100, error=1e-5):
    n_samples = X.shape[0]

    # Inisialisasi matriks keanggotaan U
    U = np.random.rand(n_samples, c)
    U = U / np.sum(U, axis=1, keepdims=True)

    for _ in range(max_iter):
        U_old = U.copy()

        # Hitung pusat cluster
        um = U ** m
        centers = (um.T @ X) / np.sum(um.T, axis=1, keepdims=True)

        # Update U
        dist = np.zeros((n_samples, c))
        for i in range(c):
            dist[:, i] = np.linalg.norm(X - centers[i], axis=1)

        dist = np.fmax(dist, np.finfo(np.float64).eps)
        temp = dist[:, :, None] / dist[:, None, :]
        U = 1 / np.sum(temp ** (2 / (m - 1)), axis=2)

        # Cek konvergensi
        if np.linalg.norm(U - U_old) < error:
            break

    return centers, U
