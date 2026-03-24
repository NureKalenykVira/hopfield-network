from __future__ import annotations
import random
from typing import Dict, List
import numpy as np
from train_hebb import (
    distort_pattern,
    load_etalon_patterns,
    run_hebb_demo,
    train_hebb_network,
)
from train_projection import (
    run_projection_demo,
    train_projection_network,
)

def classify_pattern(
    restored_pattern: np.ndarray,
    etalon_patterns: np.ndarray,
    class_names: list[str],
) -> str:
    for i, etalon in enumerate(etalon_patterns):
        if np.array_equal(restored_pattern, etalon):
            return class_names[i]
    return "Невідомий стан"


def random_distortion(
    pattern: np.ndarray,
    flips_count: int,
    rng: random.Random,
) -> tuple[np.ndarray, list[int]]:
    indices = rng.sample(range(len(pattern)), flips_count)
    distorted = distort_pattern(pattern, indices)
    return distorted, indices


def evaluate_method(
    method: str,
    csv_path: str,
    flips_count: int,
    trials_per_class: int = 20,
    alpha: float = 1.0,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)

    etalon_patterns, class_names = load_etalon_patterns(csv_path)

    if method == "hebb":
        network, _, _ = train_hebb_network(csv_path, alpha=alpha)
    elif method == "projection":
        network, _, _ = train_projection_network(csv_path, alpha=alpha)
    else:
        raise ValueError("Метод повинен бути 'hebb' або 'projection'.")

    total = 0
    correct = 0

    for class_index, pattern in enumerate(etalon_patterns):
        expected_class = class_names[class_index]

        for _ in range(trials_per_class):
            distorted, _ = random_distortion(pattern, flips_count, rng)
            restored = network.predict(distorted)
            predicted_class = classify_pattern(restored, etalon_patterns, class_names)

            total += 1
            if predicted_class == expected_class:
                correct += 1

    accuracy = correct / total if total else 0.0
    error_rate = 1.0 - accuracy

    return {
        "method": method,
        "alpha": alpha,
        "flips_count": flips_count,
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "error_rate": error_rate,
    }

def demo(csv_path: str) -> None:
    print("ДЕМОНСТРАЦІЯ РОБОТИ МЕРЕЖІ ХОПФІЛДА")
    print()

    hebb_result = run_hebb_demo(
        csv_path=csv_path,
        test_index=0,
        flip_indexes=[3, 8, 10, 29],
        alpha=1.0,
    )

    projection_result = run_projection_demo(
        csv_path=csv_path,
        test_index=0,
        flip_indexes=[3, 8, 10, 29],
        alpha=1.0,
    )

    print("Метод навчання: правило Хебба")
    print(f"Клас: {hebb_result['class_name']}")
    print("Спотворений образ:")
    print(hebb_result["distorted"].tolist())
    print("Відновлений образ:")
    print(hebb_result["restored_distorted"].tolist())
    print(f"Кількість ітерацій: {hebb_result['iterations']}")
    print(
        "Результат:",
        "образ успішно відновлено"
        if hebb_result["success"]
        else "образ відновлено неправильно",
    )
    print()

    print("Метод навчання: метод проекцій")
    print(f"Клас: {projection_result['class_name']}")
    print("Спотворений образ:")
    print(projection_result["distorted"].tolist())
    print("Відновлений образ:")
    print(projection_result["restored_distorted"].tolist())
    print(f"Кількість ітерацій: {projection_result['iterations']}")
    print(
        "Результат:",
        "образ успішно відновлено"
        if projection_result["success"]
        else "образ відновлено неправильно",
    )
    print()


def experiment_alpha(csv_path: str) -> None:
    print("ДОСЛІДЖЕННЯ ВПЛИВУ КОЕФІЦІЄНТА ALPHA")
    print()

    alphas = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]

    print("Правило Хебба:")
    for alpha in alphas:
        result = evaluate_method(
            method="hebb",
            csv_path=csv_path,
            flips_count=4,
            trials_per_class=20,
            alpha=alpha,
            seed=42,
        )
        print(
            f"alpha = {alpha:.2f} | "
            f"точність = {result['accuracy']:.4f} | "
            f"похибка = {result['error_rate']:.4f}"
        )
    print()

    print("Метод проекцій:")
    for alpha in alphas:
        result = evaluate_method(
            method="projection",
            csv_path=csv_path,
            flips_count=4,
            trials_per_class=20,
            alpha=alpha,
            seed=42,
        )
        print(
            f"alpha = {alpha:.2f} | "
            f"точність = {result['accuracy']:.4f} | "
            f"похибка = {result['error_rate']:.4f}"
        )
    print()


def experiment_algorithms(csv_path: str) -> None:
    print("ПОРІВНЯННЯ ПОХИБКИ ДЛЯ РІЗНИХ АЛГОРИТМІВ НАВЧАННЯ")
    print()

    hebb_result = evaluate_method(
        method="hebb",
        csv_path=csv_path,
        flips_count=4,
        trials_per_class=30,
        alpha=1.0,
        seed=42,
    )

    projection_result = evaluate_method(
        method="projection",
        csv_path=csv_path,
        flips_count=4,
        trials_per_class=30,
        alpha=1.0,
        seed=42,
    )

    print(
        f"Правило Хебба: точність = {hebb_result['accuracy']:.4f}, "
        f"похибка = {hebb_result['error_rate']:.4f}"
    )
    print(
        f"Метод проекцій: точність = {projection_result['accuracy']:.4f}, "
        f"похибка = {projection_result['error_rate']:.4f}"
    )
    print()


def experiment_distortion(csv_path: str) -> None:
    print("ЗАЛЕЖНІСТЬ ПОХИБКИ ВІД РІВНЯ СПОТВОРЕННЯ")
    print()

    distortion_levels = [1, 2, 3, 4, 5, 6, 7, 8]

    print("Правило Хебба:")
    for flips in distortion_levels:
        result = evaluate_method(
            method="hebb",
            csv_path=csv_path,
            flips_count=flips,
            trials_per_class=30,
            alpha=1.0,
            seed=42,
        )
        print(
            f"Кількість спотворених ознак = {flips} | "
            f"точність = {result['accuracy']:.4f} | "
            f"похибка = {result['error_rate']:.4f}"
        )
    print()

    print("Метод проекцій:")
    for flips in distortion_levels:
        result = evaluate_method(
            method="projection",
            csv_path=csv_path,
            flips_count=flips,
            trials_per_class=30,
            alpha=1.0,
            seed=42,
        )
        print(
            f"Кількість спотворених ознак = {flips} | "
            f"точність = {result['accuracy']:.4f} | "
            f"похибка = {result['error_rate']:.4f}"
        )
    print()


def main() -> None:
    csv_path = "dataset/dataset.csv"

    demo(csv_path)
    experiment_alpha(csv_path)
    experiment_algorithms(csv_path)
    experiment_distortion(csv_path)


if __name__ == "__main__":
    main()