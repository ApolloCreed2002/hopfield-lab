import numpy as np
from hopfield import HopfieldNetwork
from utils import generate_random_pattern, add_noise
import matplotlib.pyplot as plt

def test_capacity(n, max_m, trials=50, noise=0.1):
    N = n * n
    capacities = []
    for m in range(1, max_m + 1):
        success = 0
        for _ in range(trials):
            patterns = [generate_random_pattern(N) for _ in range(m)]
            net = HopfieldNetwork(N)
            net.train(patterns)
            # Выбираем случайный эталон и искажаем
            idx = np.random.randint(m)
            noisy = add_noise(patterns[idx], noise)
            recovered = net.recall(noisy)
            if np.array_equal(recovered, patterns[idx]):
                success += 1
        capacities.append(success / trials)
    return capacities

n = 10
max_m = 20
acc = test_capacity(n, max_m, trials=30)
plt.plot(range(1, max_m+1), acc, 'o-')
plt.axvline(0.138 * n * n, color='r', linestyle='--', label='Теор. предел')
plt.xlabel('Число образов M')
plt.ylabel('Точность восстановления')
plt.legend()
plt.savefig('capacity.png')
plt.show()