import numpy as np
import matplotlib.pyplot as plt

def generate_random_pattern(size):
    """Случайный биполярный вектор."""
    return np.random.choice([-1, 1], size=size)

def add_noise(pattern, noise_level=0.1):
    """Инвертирует долю noise_level случайных пикселей."""
    noisy = pattern.copy()
    n_flip = int(noise_level * len(pattern))
    flip_idx = np.random.choice(len(pattern), n_flip, replace=False)
    noisy[flip_idx] *= -1
    return noisy

def plot_pattern(pattern, n, ax=None, title=''):
    """Отображает образ как квадратную матрицу n x n."""
    if ax is None:
        _, ax = plt.subplots()
    img = pattern.reshape(n, n)
    ax.imshow(img, cmap='binary', interpolation='nearest')
    ax.set_title(title)
    ax.axis('off')