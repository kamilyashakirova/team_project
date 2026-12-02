"""Сравнение моделей по validation, сохранение классификатора и материалов."""
import csv
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


COLOR = ["mean_r", "std_r", "mean_g", "std_g", "mean_b", "std_b"]
SHAPE = ["leaf_fraction", "aspect_ratio", "circularity"]
SPOTS = ["damage_ratio", "spots_n", "largest_spot_ratio"]
TEXTURE = ["glcm_contrast", "glcm_homogeneity"]
GROUPS = {
    "color": COLOR,
    "color_shape": COLOR + SHAPE,
    "color_shape_spots": COLOR + SHAPE + SPOTS,
    "all": COLOR + SHAPE + SPOTS + TEXTURE,
}
NO_MASK = "NO_MASK"


def matrix(rows, names):
    return np.asarray([[r[name] for name in names] for r in rows], dtype=float)


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def compare_and_save(rows, output):
    train = [r for r in rows if r["split"] == "train" and not r.get("error")]
    valid = [r for r in rows if r["split"] == "validation"]
    usable = [r for r in valid if not r.get("error")]
    if not train or not usable:
        raise ValueError("Требуются успешно обработанные снимки в train и validation.")
    y_train = [r["label"] for r in train]
    y_valid = [r["label"] for r in valid]
    labels = sorted(set(y_train) | set(y_valid))
    comparisons = []
    best_score = (-1, -1)
    for group, names in GROUPS.items():
        x_train, x_valid = matrix(train, names), matrix(usable, names)
        candidates = {
            "SVM": make_pipeline(StandardScaler(), SVC(C=10, kernel="rbf")),
            "RandomForest": RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1),
        }
        for name, model in candidates.items():
            model.fit(x_train, y_train)
            answers = iter(model.predict(x_valid))
            predicted = [NO_MASK if r.get("error") else next(answers) for r in valid]
            acc = accuracy_score(y_valid, predicted)
            f1 = f1_score(y_valid, predicted, labels=labels, average="macro", zero_division=0)
            comparisons.append([group, len(names), name, acc, f1])
            print(f"{group:18} {name:14} accuracy={acc:.4f} macro-F1={f1:.4f}", flush=True)
            if (f1, acc) > best_score:
                best_score = f1, acc
                winner = dict(model=model, name=name, group=group, features=names,
                              classes=labels, sklearn_version=sklearn.__version__)
                winner_predictions = predicted

    joblib.dump(winner, output / "model.joblib", compress=3)
    write_table(output / "comparison.csv", ["group","n_features","model","accuracy","macro_f1"], comparisons)
    write_table(output / "validation_predictions.csv", ["image_id","label","prediction"],
                ((r["image_id"], r["label"], p) for r, p in zip(valid, winner_predictions)))
    columns = labels + ([NO_MASK] if NO_MASK in winner_predictions else [])
    cm = confusion_matrix(y_valid, winner_predictions, labels=columns)
    write_table(output / "confusion_matrix.csv", ["actual/predicted"] + columns,
                ([label] + row.tolist() for label, row in zip(labels, cm)))
    print(f"Выбрана {winner['name']}, признаки {winner['group']}. "
          f"Обучающих строк: {len(train)}. Проверено: {len(valid)}.")



def pack_archive(output, split_path, aug_dir, augmented):
    here = Path(__file__).resolve().parent
    archive = output / "model.zip"
    temporary = archive.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as bundle:
        for name in ["train.py","leaf_models.py","predict.py","Transformation.py","Augmentation.py","split.py"]:
            bundle.write(here / name, name)
        for name in ["model.joblib","features.csv","comparison.csv","confusion_matrix.csv","validation_predictions.csv"]:
            bundle.write(output / name, name)
        bundle.write(split_path, "split.csv")
        bundle.write(aug_dir / "augmented.csv", "augmented_train/augmented.csv")
        for r in augmented:
            bundle.write(aug_dir / r["path"], "augmented_train/" + r["path"], compress_type=ZIP_STORED)
        bundle.writestr("sklearn_version.txt", sklearn.__version__ + "\n")
    temporary.replace(archive)
    print(f"Готово: {archive.resolve()}")
