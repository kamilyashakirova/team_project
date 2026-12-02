"""Итоговая проверка сохранённой модели на оригиналах с пометкой test."""
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from Transformation import extract_features
from leaf_models import NO_MASK, write_table


def save_matrix(path, counts, classes, columns):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 8), layout="constrained")
    ax = fig.subplots()
    totals = counts.sum(axis=1, keepdims=True)
    shares = counts / np.maximum(totals, 1)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(columns)), columns, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="Предсказанный класс", ylabel="Класс из датасета",
           title="Тестовая выборка: количество снимков в каждой ячейке")
    for i, j in np.ndindex(counts.shape):
        ax.text(j, i, str(counts[i, j]), ha="center", va="center",
                color="white" if shares[i, j] > 0.55 else "black")
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Папка с оригиналами, например leaves/images")
    parser.add_argument("--split", type=Path, default=Path("split.csv"))
    parser.add_argument("--model", type=Path, default=Path("training_results/model.joblib"))
    parser.add_argument("--output", type=Path, default=Path("test_results"))
    args = parser.parse_args()

    saved = joblib.load(args.model)
    classes = list(saved["classes"])
    with args.split.open(encoding="utf-8-sig", newline="") as file:
        tests = [r for r in csv.DictReader(file) if r["split"] == "test"]
    if not tests:
        parser.error("В таблице нет строк test.")
    if any(r["label"] not in classes for r in tests):
        parser.error("Набор классов теста отличается от классов модели.")

    predictions = []
    for i, row in enumerate(tests, 1):
        path = args.images / row["path"]
        try:
            features = extract_features(path)
        except OSError as error:
            parser.error(f"Не удалось прочитать {path}: {error}")
        except ValueError as error:
            predictions.append((row["path"], row["label"], NO_MASK, str(error)))
        else:
            values = [[features[name] for name in saved["features"]]]
            predicted = saved["model"].predict(values)[0]
            predictions.append((row["path"], row["label"], predicted, ""))
        if i % 200 == 0:
            print(f"Проверено: {i}/{len(tests)}", flush=True)

    actual = [row[1] for row in predictions]
    answers = [row[2] for row in predictions]
    acc = accuracy_score(actual, answers)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, answers, labels=classes, zero_division=0)
    columns = classes + ([NO_MASK] if NO_MASK in answers else [])
    counts = confusion_matrix(actual, answers, labels=columns)[:len(classes)]
    correct = sum(a == b for a, b in zip(actual, answers))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "test_predictions.csv", ["image_id","label","prediction","error"], predictions)
    write_table(output / "test_by_class.csv", ["class","precision","recall","f1","support"],
                zip(classes, precision, recall, f1, support))
    write_table(output / "test_confusion.csv", ["actual/predicted"] + columns,
                ([name] + row.tolist() for name, row in zip(classes, counts)))
    write_table(output / "test_summary.csv",
                ["n","correct","incorrect","no_mask","accuracy","macro_f1"],
                [[len(actual), correct, len(actual)-correct, answers.count(NO_MASK), acc, f1.mean()]])
    save_matrix(output / "test_matrix.png", counts, classes, columns)
    print(f"Всего: {len(actual)}. Верно: {correct}. Ошибок: {len(actual) - correct}.")
    print(f"Accuracy: {acc:.2%}. Macro-F1: {f1.mean():.4f}.")
    print("\nМетрики по классам (тестовая выборка)")
    print(f"{'Класс':<20} {'Precision':>10} {'Recall':>10} {'F1-score':>10} {'Снимков':>9}")
    for name, prec, rec, score, n in zip(classes, precision, recall, f1, support):
        print(f"{name:<20} {prec:>10.2%} {rec:>10.2%} {score:>10.2%} {n:>9d}")
    print(f"{'Среднее (macro)':<20} {precision.mean():>10.2%} {recall.mean():>10.2%} "
          f"{f1.mean():>10.2%} {support.sum():>9d}")
    print(f"Результаты: {output.resolve()}")


if __name__ == "__main__":
    main()



