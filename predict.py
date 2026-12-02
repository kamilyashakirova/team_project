"""Предсказать класс одного листа по сохранённой модели."""
import argparse
from pathlib import Path

import joblib
import sklearn

from Transformation import extract_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("training_results/model.joblib"))
    args = parser.parse_args()
    try:
        saved = joblib.load(args.model)
        if saved["sklearn_version"] != sklearn.__version__:
            print(f"Модель обучена в scikit-learn {saved['sklearn_version']}; "
                  f"текущая версия {sklearn.__version__}.")
        features = extract_features(args.image)
        values = [[features[name] for name in saved["features"]]]
        print(f"Предсказанный класс: {saved['model'].predict(values)[0]}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Не удалось получить предсказание: {error}\n")


if __name__ == "__main__":
    main()
