from __future__ import annotations
import csv
from pathlib import Path
from typing import List, Tuple
import numpy as np
from hopfield_core import HopfieldNetwork

def load_etalon_patterns(csv_path: str) -> tuple[np.ndarray, list[str]]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не знайдено: {csv_path}")

    patterns: list[list[int]] = []
    class_names: list[str] = []

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row["sample_kind"] != "etalon":
                continue

            class_names.append(row["class_name"])
            features = [int(row[f"f{i}"]) for i in range(1, 37)]
            patterns.append(features)

    if not patterns:
        raise ValueError("У файлі не знайдено жодного еталонного образу.")

    return np.array(patterns, dtype=int), class_names


def distort_pattern(pattern: np.ndarray, flip_indexes: list[int]) -> np.ndarray:
    distorted = pattern.copy()
    for idx in flip_indexes:
        if idx < 0 or idx >= len(distorted):
            raise IndexError(f"Індекс {idx} виходить за межі образу.")
        distorted[idx] *= -1
    return distorted


def train_hebb_network(
    csv_path: str,
    alpha: float = 1.0,
) -> tuple[HopfieldNetwork, np.ndarray, list[str]]:
    patterns, class_names = load_etalon_patterns(csv_path)

    n_patterns, n_neurons = patterns.shape
    if n_patterns == 0:
        raise ValueError("Немає еталонних образів для навчання.")

    network = HopfieldNetwork(n_neurons=n_neurons)
    network.train_hebb(patterns)

    if alpha != 1.0:
        scaled_weights = network.weights * alpha
        np.fill_diagonal(scaled_weights, 0.0)
        network.set_weights(scaled_weights)

    return network, patterns, class_names


def run_hebb_demo(
    csv_path: str,
    test_index: int = 0,
    flip_indexes: list[int] | None = None,
    alpha: float = 1.0,
) -> dict:
    if flip_indexes is None:
        flip_indexes = [3, 8, 10, 29]

    network, patterns, class_names = train_hebb_network(csv_path, alpha=alpha)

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
        "method": "hebb",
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


def print_pattern_info(title: str, pattern: np.ndarray) -> None:
    print(title)
    print(pattern.tolist())
    print()


def main() -> None:
    dataset_path = "dataset/dataset.csv"

    result = run_hebb_demo(
        csv_path=dataset_path,
        test_index=0,
        flip_indexes=[3, 8, 10, 29],
        alpha=1.0,
    )

    print(f"Завантажено еталонних образів: {len(result['patterns'])}")
    print(f"Кількість нейронів: {result['patterns'].shape[1]}")
    print()
    print("Матрицю ваг за правилом Хебба сформовано.")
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