"""Стратифицированное разбиение исходных снимков листьев в пропорции 70/15/15."""

import argparse
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image


EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def pixel_hash(path):
    """Сравниваем размеры и RGB-пиксели, независимо от имени и метаданных."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
        digest.update(rgb.tobytes())
        return digest.digest()


def collect_originals(root):
    by_class = defaultdict(list)
    seen = {}
    duplicates = 0

    # Ожидаем структуру: растение / класс / файл изображения.
    for path in sorted(root.glob("*/*/*"), key=lambda p: p.as_posix()):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        relative = path.relative_to(root)
        plant, label, _ = relative.parts
        try:
            key = pixel_hash(path)
        except (OSError, ValueError) as error:
            raise ValueError(f"Не удалось прочитать {relative}: {error}") from error
        if key in seen:
            if seen[key].parent != relative.parent:
                raise ValueError(f"Одинаковое фото в разных классах: {seen[key]} и {relative}")
            duplicates += 1
            continue
        seen[key] = relative
        by_class[plant, label].append(relative.as_posix())

    if not by_class:
        raise ValueError("Не найдены фото. Укажите каталог images с папками растений.")
    return by_class, duplicates


def make_split(by_class, seed):
    rng = random.Random(seed)
    rows = []
    for (plant, label), original_paths in sorted(by_class.items()):
        paths = original_paths.copy()
        rng.shuffle(paths)
        n = len(paths)
        if n < 3:
            raise ValueError(f"В классе {label} меньше трёх уникальных фото.")
        n_val = max(1, round(n * 0.15))
        n_test = n_val
        n_train = n - n_val - n_test
        groups = {
            "train": paths[:n_train],
            "validation": paths[n_train:n_train + n_val],
            "test": paths[n_train + n_val:],
        }
        for split_name, subset in groups.items():
            for path in subset:
                rows.append((path, plant, label, split_name))
        print(f"{label:<22} {n_train:>6} {n_val:>10} {n_test:>6} {n:>7}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Корень датасета, например leaves/images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        by_class, duplicates = collect_originals(args.images)
        print(f"{'Класс':<22} {'train':>6} {'validation':>10} {'test':>6} {'Всего':>7}")
        rows = make_split(by_class, args.seed)
    except ValueError as error:
        parser.error(str(error))

    output = Path.cwd() / "split.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "plant", "label", "split"])
        writer.writerows(rows)
    print(f"Точные копии, исключённые из таблицы: {duplicates}")
    print(f"Уникальные изображения: {len(rows)}")
    print(f"Разбиение сохранено: {output}")


if __name__ == "__main__":
    main()
