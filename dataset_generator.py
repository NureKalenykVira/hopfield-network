from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


FEATURE_NAMES: List[str] = [
    "Наявність учнівських парт або столів",
    "Наявність стільців або посадкових місць",
    "Наявність столу викладача",
    "Наявність шаф для зберігання матеріалів",
    "Наявність полиць або стелажів",
    "Наявність трибуни або місця для виступу",
    "Наявність класичної дошки",
    "Наявність мультимедійного екрана або проєктора",
    "Наявність настінного інформаційного стенда",
    "Наявність демонстраційних матеріалів",
    "Наявність маркерної або інтерактивної дошки",
    "Наявність звукового обладнання для подачі матеріалу",
    "Наявність комп’ютерів",
    "Наявність ноутбуків або робочих станцій",
    "Наявність локальної мережі",
    "Наявність доступу до Інтернету",
    "Наявність принтера або периферійного обладнання",
    "Наявність електронного навчального обладнання",
    "Наявність лабораторного обладнання",
    "Наявність вимірювальних приладів",
    "Наявність спеціальних навчальних макетів",
    "Наявність реактивів або витратних матеріалів",
    "Наявність обладнання, що потребує інструктажу",
    "Наявність спортивного інвентарю",
    "Наявність великого вільного простору для руху",
    "Наявність зон для індивідуальної тихої роботи",
    "Наявність зон для групової роботи",
    "Можливість легко змінювати розташування меблів",
    "Розрахованість на велику кількість людей одночасно",
    "Наявність спеціально виділеного місця для зберігання обладнання",
    "Призначення для проведення лекцій",
    "Призначення для проведення практичних занять",
    "Призначення для самостійної роботи",
    "Призначення для експериментальної діяльності",
    "Необхідність дотримання спеціальних правил безпеки",
    "Необхідність підтримання тиші під час роботи",
]


@dataclass(frozen=True)
class ClassPattern:
    class_id: int
    class_name: str
    pattern: List[int]
    mutable_indexes: List[int]

CLASS_PATTERNS: Dict[str, ClassPattern] = {
    "lecture_room": ClassPattern(
        class_id=0,
        class_name="Лекційна аудиторія",
        pattern=[
            +1, +1, +1, -1, -1, +1, +1, +1, +1, +1, +1, +1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, +1, -1, +1, -1, +1, -1, -1, -1, -1, -1,
        ],
        mutable_indexes=[3, 4, 7, 8, 9, 10, 11, 26, 28, 29],
    ),
    "computer_room": ClassPattern(
        class_id=1,
        class_name="Комп’ютерний клас",
        pattern=[
            +1, +1, +1, +1, -1, -1, +1, +1, +1, +1, +1, -1,
            +1, +1, +1, +1, +1, +1, -1, -1, -1, -1, -1, -1,
            -1, +1, +1, -1, +1, +1, -1, +1, +1, -1, -1, -1,
        ],
        mutable_indexes=[3, 7, 8, 9, 10, 17, 25, 26, 28, 29, 32],
    ),
    "laboratory": ClassPattern(
        class_id=2,
        class_name="Лабораторія",
        pattern=[
            +1, +1, +1, +1, +1, -1, +1, -1, +1, +1, -1, -1,
            -1, -1, -1, -1, -1, +1, +1, +1, +1, +1, +1, -1,
            -1, +1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1,
        ],
        mutable_indexes=[3, 4, 8, 9, 17, 18, 19, 20, 21, 22, 25, 26, 29],
    ),
    "library": ClassPattern(
        class_id=3,
        class_name="Бібліотека",
        pattern=[
            +1, +1, -1, +1, +1, -1, -1, -1, +1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, +1, -1, -1, -1, +1, -1, +1, +1, -1, -1, +1,
        ],
        mutable_indexes=[3, 4, 8, 25, 29, 31, 32, 35],
    ),
    "gym": ClassPattern(
        class_id=4,
        class_name="Спортивна зала",
        pattern=[
            -1, -1, -1, +1, -1, -1, -1, -1, +1, +1, -1, +1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, +1, +1,
            +1, -1, +1, +1, +1, +1, -1, +1, -1, -1, +1, -1,
        ],
        mutable_indexes=[3, 8, 9, 11, 22, 23, 24, 26, 27, 28, 29],
    ),
}

def validate_patterns() -> None:
    if len(FEATURE_NAMES) != 36:
        raise ValueError(f"Очікувалося 36 ознак, отримано {len(FEATURE_NAMES)}.")

    for key, cls in CLASS_PATTERNS.items():
        if len(cls.pattern) != 36:
            raise ValueError(
                f"Клас '{key}' має {len(cls.pattern)} ознак замість 36."
            )
        invalid = [x for x in cls.pattern if x not in (-1, 1)]
        if invalid:
            raise ValueError(
                f"Клас '{key}' містить недопустимі значення: {invalid}."
            )

def flip_selected_bits(pattern: List[int], indexes_to_flip: List[int]) -> List[int]:
    result = pattern.copy()
    for idx in indexes_to_flip:
        result[idx] *= -1
    return result


def create_variant(
    base_pattern: List[int],
    mutable_indexes: List[int],
    flips_count: int,
    rng: random.Random,
) -> List[int]:
    if flips_count < 0:
        raise ValueError("Кількість спотворених ознак не може бути від’ємною.")

    if flips_count == 0:
        return base_pattern.copy()

    if flips_count > len(mutable_indexes):
        raise ValueError(
            f"Неможливо інвертувати {flips_count} ознак: "
            f"доступно лише {len(mutable_indexes)} дозволених позицій."
        )

    indexes = rng.sample(mutable_indexes, flips_count)
    return flip_selected_bits(base_pattern, indexes)


def generate_dataset(
    seed: int,
    flips_for_variants: List[int],
) -> List[dict]:
    rng = random.Random(seed)
    dataset_rows: List[dict] = []

    for cls in CLASS_PATTERNS.values():
        dataset_rows.append(
            make_row(
                class_id=cls.class_id,
                class_name=cls.class_name,
                sample_kind="etalon",
                features=cls.pattern,
            )
        )

        for variant_number, flips_count in enumerate(flips_for_variants, start=1):
            variant = create_variant(
                base_pattern=cls.pattern,
                mutable_indexes=cls.mutable_indexes,
                flips_count=flips_count,
                rng=rng,
            )
            dataset_rows.append(
                make_row(
                    class_id=cls.class_id,
                    class_name=cls.class_name,
                    sample_kind=f"variant_{variant_number}_flip{flips_count}",
                    features=variant,
                )
            )

    return dataset_rows


def make_row(
    class_id: int,
    class_name: str,
    sample_kind: str,
    features: List[int],
) -> dict:
    row = {
        "class_id": class_id,
        "class_name": class_name,
        "sample_kind": sample_kind,
    }
    for i, value in enumerate(features, start=1):
        row[f"f{i}"] = value
    return row


def save_dataset_csv(rows: List[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["class_id", "class_name", "sample_kind"] + [
        f"f{i}" for i in range(1, 37)
    ]

    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_feature_names_txt(output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        for idx, name in enumerate(FEATURE_NAMES, start=1):
            f.write(f"{idx}. {name}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Генератор біполярної навчальної вибірки для мережі Хопфілда."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Зерно генератора випадкових чисел (за замовчуванням: 42).",
    )
    parser.add_argument(
        "--flip-1",
        type=int,
        default=2,
        help="Кількість інвертованих ознак у першій варіації класу.",
    )
    parser.add_argument(
        "--flip-2",
        type=int,
        default=4,
        help="Кількість інвертованих ознак у другій варіації класу.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="hopfield_dataset_36f_15samples_seed42.csv",
        help="Шлях до CSV-файлу, у який буде збережено датасет.",
    )
    parser.add_argument(
        "--save-feature-names",
        action="store_true",
        help="Додатково зберегти текстовий файл із переліком ознак.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_patterns()

    flips = [args.flip_1, args.flip_2]
    output_path = Path(args.output)

    rows = generate_dataset(seed=args.seed, flips_for_variants=flips)
    save_dataset_csv(rows, output_path)

    print(f"Датасет успішно збережено у файл: {output_path}")
    print(f"Кількість прикладів: {len(rows)}")
    print(f"Кількість ознак: {len(FEATURE_NAMES)}")
    print("Структура: class_id, class_name, sample_kind, f1..f36")

    if args.save_feature_names:
        feature_path = output_path.with_name(output_path.stem + "_features.txt")
        save_feature_names_txt(feature_path)
        print(f"Перелік ознак збережено у файл: {feature_path}")


if __name__ == "__main__":
    main()

# python dataset_generator.py --output "F:\Навчання_2\МН\LB4\dataset\dataset.csv"