from __future__ import annotations
import numpy as np
from hopfield_core import HopfieldNetwork
from train_hebb import (
    distort_pattern,
    load_etalon_patterns,
    print_pattern_info,
)


def train_projection_network(
    csv_path: str,
    alpha: float = 1.0,
) -> tuple[HopfieldNetwork, np.ndarray, list[str]]:
    patterns, class_names = load_etalon_patterns(csv_path)

    n_patterns, n_neurons = patterns.shape
    if n_patterns == 0:
        raise ValueError("Немає еталонних образів для навчання.")

    network = HopfieldNetwork(n_neurons=n_neurons)
    network.train_projection(patterns)

    if alpha != 1.0:
        scaled_weights = network.weights * alpha
        np.fill_diagonal(scaled_weights, 0.0)
        network.set_weights(scaled_weights)

    return network, patterns, class_names


def run_projection_demo(
    csv_path: str,
    test_index: int = 0,
    flip_indexes: list[int] | None = None,
    alpha: float = 1.0,
) -> dict:
    if flip_indexes is None:
        flip_indexes = [3, 8, 10, 29]

    network, patterns, class_names = train_projection_network(
        csv_path,
        alpha=alpha,
    )

    if test_index < 0 or test_index >= len(patterns):
        raise IndexError("Некоректний індекс тестового образу.")

    original = patterns[test_index]
    restored = network.predict(original)

    distorted = distort_pattern(original, flip_indexes)
    restored_distorted, history = network.predict(
        distorted,
        return_history=True,
    )

    success = np.array_equal(restored_distorted, original)

    return {
        "method": "projection",
        "class_name": class_names[test_index],
        "original": original,
        "restored": restored,
        "distorted": distorted,
        "restored_distorted": restored_distorted,
        "iterations": len(history) - 1,
        "success": success,
        "network": network,
        "patterns": patterns,
        "class_names": class_names,
        "alpha": alpha,
    }


def main() -> None:
    dataset_path = "dataset/dataset.csv"

    result = run_projection_demo(
        csv_path=dataset_path,
        test_index=0,
        flip_indexes=[3, 8, 10, 29],
        alpha=1.0,
    )

    print(f"Завантажено еталонних образів: {len(result['patterns'])}")
    print(f"Кількість нейронів: {result['patterns'].shape[1]}")
    print()
    print("Матрицю ваг за методом проекцій сформовано.")
    print()
    print(f"Клас для перевірки: {result['class_name']}")

    print_pattern_info("Еталонний образ:", result["original"])
    print_pattern_info("Відновлений образ:", result["restored"])
    print_pattern_info("Спотворений образ:", result["distorted"])
    print_pattern_info(
        "Відновлений зі спотвореного образу:",
        result["restored_distorted"],
    )

    print("Кількість ітерацій до збіжності:", result["iterations"])
    print()

    if result["success"]:
        print("Мережа успішно відновила початковий еталонний образ.")
    else:
        print("Мережа зійшлася до іншого стану, який не збігається з еталоном.")


if __name__ == "__main__":
    main()