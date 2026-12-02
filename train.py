"""Обучение SVM и случайного леса на признаках листьев. Запуск: python train.py leaves/images"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from Transformation import extract_features


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def collect_inputs(root, split_path, aug_dir):
    originals = read_rows(split_path)
    train_sources = {r["path"]: r["label"] for r in originals if r["split"] == "train"}
    rows = [(root / r["path"], "original", r["path"], r["split"], r["label"])
            for r in originals if r["split"] in {"train", "validation"}]
    augmented = read_rows(aug_dir / "augmented.csv")
    for row in augmented:
        if row["split"] != "train" or train_sources.get(row["source_path"]) != row["label"]:
            raise ValueError(f"Проверьте происхождение копии {row['path']}.")
        rows.append((aug_dir / row["path"], "augmented", row["path"], "train", row["label"]))
    return rows, augmented


def measure_one(item):
    path, source, relative, split, label = item
    row = dict(source=source, image_id=relative, split=split, label=label)
    try:
        row.update(extract_features(path))
    except ValueError as error:
        row["error"] = str(error)
    return row


def save_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def calculate(inputs, workers):
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(measure_one, inputs, chunksize=16), 1):
            results.append(row)
            if i % 500 == 0 or i == len(inputs):
                print(f"Обработка: {i}/{len(inputs)}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--split", type=Path, default=Path("split.csv"))
    parser.add_argument("--aug-dir", type=Path, default=Path("augmented_train"))
    parser.add_argument("--output", type=Path, default=Path("training_results"))
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers должен быть положительным")
    if not args.images.is_dir():
        parser.error(f"Папка не найдена: {args.images}")
    if not args.split.exists():
        from split import collect_originals, make_split
        by_class, _ = collect_originals(args.images)
        save_csv(args.split, (dict(zip(("path","plant","label","split"), row))
                 for row in make_split(by_class, 42)), ["path","plant","label","split"])
    if not (args.aug_dir / "augmented.csv").exists():
        from Augmentation import balance
        balance(args.images, args.split, args.aug_dir, 42)
    args.output.mkdir(parents=True, exist_ok=True)
    inputs, augmented = collect_inputs(args.images, args.split, args.aug_dir)
    rows = calculate(inputs, args.workers)
    meta = ["source", "image_id", "split", "label"]
    first = next((row for row in rows if "error" not in row), None)
    if first is None:
        parser.error("Ни один снимок не удалось обработать.")
    fields = [key for key in first if key not in meta]
    save_csv(args.output / "features.csv", rows, meta + fields + ["error"])
    from leaf_models import compare_and_save, pack_archive
    compare_and_save(rows, args.output)
    pack_archive(args.output, args.split, args.aug_dir, augmented)


if __name__ == "__main__":
    main()
