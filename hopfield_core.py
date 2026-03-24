from __future__ import annotations
import numpy as np

class HopfieldNetwork:
    def __init__(self, n_neurons: int) -> None:
        if n_neurons <= 0:
            raise ValueError("Кількість нейронів має бути додатною.")
        self.n_neurons = n_neurons
        self.weights = np.zeros((n_neurons, n_neurons), dtype=float)

    def set_weights(self, weights: np.ndarray) -> None:
        weights = np.asarray(weights, dtype=float)

        if weights.shape != (self.n_neurons, self.n_neurons):
            raise ValueError(
                f"Очікувана форма матриці ваг: "
                f"({self.n_neurons}, {self.n_neurons}), отримано {weights.shape}."
            )

        self.weights = weights.copy()

    def train_hebb(self, patterns: np.ndarray) -> None:
        patterns = np.asarray(patterns, dtype=int)

        if patterns.ndim != 2:
            raise ValueError("patterns має бути двовимірним масивом.")

        _, n_neurons = patterns.shape
        if n_neurons != self.n_neurons:
            raise ValueError(
                f"Розмірність образів ({n_neurons}) не збігається "
                f"з кількістю нейронів ({self.n_neurons})."
            )

        if not np.all(np.isin(patterns, [-1, 1])):
            raise ValueError("Усі значення patterns повинні бути -1 або +1.")

        weights = np.zeros((self.n_neurons, self.n_neurons), dtype=float)

        for pattern in patterns:
            weights += np.outer(pattern, pattern)

        weights /= self.n_neurons
        np.fill_diagonal(weights, 0.0)

        self.weights = weights

    def train_projection(self, patterns: np.ndarray) -> None:
        patterns = np.asarray(patterns, dtype=float)

        if patterns.ndim != 2:
            raise ValueError("patterns має бути двовимірним масивом.")

        _, n_neurons = patterns.shape
        if n_neurons != self.n_neurons:
            raise ValueError(
                f"Розмірність образів ({n_neurons}) не збігається "
                f"з кількістю нейронів ({self.n_neurons})."
            )

        if not np.all(np.isin(patterns, [-1, 1])):
            raise ValueError("Усі значення patterns повинні бути -1 або +1.")

        x = patterns
        gram = x @ x.T
        gram_inv = np.linalg.pinv(gram)

        weights = x.T @ gram_inv @ x
        np.fill_diagonal(weights, 0.0)

        self.weights = weights

    def update_async(self, state: np.ndarray) -> np.ndarray:
        state = self._validate_state(state).copy()

        for i in range(self.n_neurons):
            net = np.dot(self.weights[i], state)
            state[i] = 1 if net >= 0 else -1

        return state

    def predict(
        self,
        input_pattern: np.ndarray,
        max_iters: int = 100,
        return_history: bool = False,
    ):
        state = self._validate_state(input_pattern).copy()
        history = [state.copy()]

        for _ in range(max_iters):
            new_state = self.update_async(state)
            history.append(new_state.copy())

            if np.array_equal(new_state, state):
                if return_history:
                    return new_state, history
                return new_state

            state = new_state

        if return_history:
            return state, history
        return state

    def _validate_state(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=int)

        if state.ndim != 1:
            raise ValueError("Стан мережі має бути одновимірним вектором.")

        if state.shape[0] != self.n_neurons:
            raise ValueError(
                f"Довжина вектора стану має бути {self.n_neurons}, "
                f"отримано {state.shape[0]}."
            )

        if not np.all(np.isin(state, [-1, 1])):
            raise ValueError("Усі елементи стану повинні бути -1 або +1.")

        return state