"""Предсказать класс одного листа по сохранённой модели и показать фото."""
import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from PIL import Image
import sklearn

from Transformation import extract_features


def show_prediction(image_path: Path, pred_label: str, save_path: Path | None = None, show: bool = True):
    with Image.open(image_path) as img:
        img_rgb = img.convert("RGB")

    fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
    ax.imshow(img_rgb)
    ax.set_title(f"Предсказание: {pred_label}", fontsize=13, fontweight="bold")
    ax.set_xlabel(image_path.name, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160)
        print(f"Результат сохранён: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("training_results/model.joblib"))
    parser.add_argument("--save", type=Path, default=None, help="Сохранить картинку с результатом")
    parser.add_argument("--no-show", action="store_true", help="Не открывать окно графика")
    args = parser.parse_args()
    try:
        saved = joblib.load(args.model)
        if saved["sklearn_version"] != sklearn.__version__:
            print(
                f"Модель обучена в scikit-learn {saved['sklearn_version']}; "
                f"текущая версия {sklearn.__version__}."
            )
        features = extract_features(args.image)
        values = [[features[name] for name in saved["features"]]]
        pred_label = saved["model"].predict(values)[0]
        print(f"Предсказанный класс: {pred_label}")
        show_prediction(args.image, str(pred_label), save_path=args.save, show=not args.no_show)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Не удалось получить предсказание: {error}\n")


if __name__ == "__main__":
    main()