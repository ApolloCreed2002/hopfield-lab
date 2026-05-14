import numpy as np

class HopfieldNetwork:
    def __init__(self, size):
        self.size = size          # число нейронов
        self.weights = np.zeros((size, size))

    def train(self, patterns):
        """Обучение сети на наборе биполярных образов."""
        self.weights.fill(0)
        for p in patterns:
            self.weights += np.outer(p, p)
        self.weights /= self.size
        np.fill_diagonal(self.weights, 0)

    def recall(self, pattern, max_iter=100):
        """Восстановление зашумлённого образа."""
        state = np.copy(pattern)
        for _ in range(max_iter):
            prev = state.copy()
            for i in np.random.permutation(self.size):
                net = np.dot(self.weights[i], state)
                state[i] = 1 if net >= 0 else -1
            if np.array_equal(state, prev):
                break
        return state