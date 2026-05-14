import numpy as np
from hopfield import HopfieldNetwork
from utils import generate_random_pattern, add_noise, plot_pattern
import matplotlib.pyplot as plt

# Размер сетки 5x5
n = 5
N = n * n

# Создаём 3 случайных образа
patterns = [generate_random_pattern(N) for _ in range(3)]

# Обучаем сеть
net = HopfieldNetwork(N)
net.train(patterns)

# Берём первый образ, зашумляем
original = patterns[0]
noisy = add_noise(original, noise_level=0.2)
recovered = net.recall(noisy)

# Визуализируем
fig, axes = plt.subplots(1, 3, figsize=(10, 4))
plot_pattern(original, n, axes[0], 'Эталон')
plot_pattern(noisy, n, axes[1], 'Зашумлённый')
plot_pattern(recovered, n, axes[2], 'Восстановленный')
plt.tight_layout()
plt.savefig('demo.png')
plt.show()