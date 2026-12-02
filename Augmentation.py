import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def _read_bgr(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return img


def _write_bgr(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() if path.suffix else ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"Не удалось сохранить изображение: {path}")
    buf.tofile(str(path))


def aug_flip(img: np.ndarray) -> np.ndarray:
    return cv2.flip(img, 1)


def aug_rotate(img: np.ndarray, angle: float = 20.0) -> np.ndarray:
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def aug_skew(img: np.ndarray, factor: float = 0.15) -> np.ndarray:
    h, w = img.shape[:2]
    shift = int(w * factor)
    src = np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    dst = np.float32([[shift, 0], [w - 1 - shift, 0], [0, h - 1], [w - 1, h - 1]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def aug_shear(img: np.ndarray, shear_x: float = 0.2) -> np.ndarray:
    h, w = img.shape[:2]
    matrix = np.float32([[1.0, shear_x, 0.0], [0.0, 1.0, 0.0]])
    new_w = int(w + abs(shear_x) * h)
    sheared = cv2.warpAffine(img, matrix, (new_w, h), borderMode=cv2.BORDER_REFLECT_101)
    return cv2.resize(sheared, (w, h), interpolation=cv2.INTER_LINEAR)


def aug_crop(img: np.ndarray, scale: float = 0.8) -> np.ndarray:
    h, w = img.shape[:2]
    cw, ch = max(1, int(w * scale)), max(1, int(h * scale))
    x0 = (w - cw) // 2
    y0 = (h - ch) // 2
    cropped = img[y0 : y0 + ch, x0 : x0 + cw]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def aug_distortion(img: np.ndarray, strength: float = 6.0) -> np.ndarray:
    h, w = img.shape[:2]
    grid_y, grid_x = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    dx = strength * np.sin(2 * np.pi * grid_y / max(h, 1) * 2)
    dy = strength * np.cos(2 * np.pi * grid_x / max(w, 1) * 2)
    map_x = np.clip(grid_x + dx, 0, w - 1).astype(np.float32)
    map_y = np.clip(grid_y + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


AUGMENTATIONS = {
    "Flip": aug_flip,
    "Rotate": aug_rotate,
    "Skew": aug_skew,
    "Shear": aug_shear,
    "Crop": aug_crop,
    "Distortion": aug_distortion,
}


def balance(images_root: Path, split_path: Path, aug_dir: Path, seed: int = 42) -> list[dict]:
    """
    Балансирует обучающую выборку (split == 'train') по классам и сохраняет
    аугментированные снимки в aug_dir + таблицу augmented.csv.
    """
    rng = random.Random(seed)
    with split_path.open(encoding="utf-8-sig", newline="") as f:
        split_rows = list(csv.DictReader(f))

    train_rows = [r for r in split_rows if r["split"] == "train"]
    if not train_rows:
        raise ValueError("В split.csv нет строк со split == 'train'.")

    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in train_rows:
        by_label[r["label"]].append(r)

    target_total = max(len(items) for items in by_label.values())
    aug_dir.mkdir(parents=True, exist_ok=True)
    aug_items = list(AUGMENTATIONS.items())
    records: list[dict] = []

    for label, items in sorted(by_label.items()):
        current = len(items)
        needed = max(0, target_total - current)
        for idx in range(needed):
            src_row = rng.choice(items)
            src_rel = Path(src_row["path"])
            src_img = _read_bgr(images_root / src_rel)

            aug_name, aug_fn = aug_items[idx % len(aug_items)]
            # Если угол поворота или сдвиг — слегка варьируем для разнообразия
            if aug_name == "Rotate":
                ang = rng.choice([-25.0, -15.0, 15.0, 25.0])
                out_img = aug_rotate(src_img, angle=ang)
            elif aug_name == "Shear":
                sh = rng.choice([-0.2, -0.1, 0.1, 0.2])
                out_img = aug_shear(src_img, shear_x=sh)
            else:
                out_img = aug_fn(src_img)

            rel_out = Path(label) / f"{src_rel.stem}_aug{idx}_{aug_name}{src_rel.suffix}"
            _write_bgr(aug_dir / rel_out, out_img)
            records.append({
                "path": rel_out.as_posix(),
                "source_path": src_row["path"],
                "label": label,
                "split": "train",
                "aug_type": aug_name,
            })

    csv_path = aug_dir / "augmented.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "source_path", "label", "split", "aug_type"])
        writer.writeheader()
        writer.writerows(records)

    print(f"Создано аугментированных снимков: {len(records)} -> {csv_path}")
    return records


def process_single_image(img_path: Path, show: bool = False) -> None:
    img = _read_bgr(img_path)
    results = {"Original": img}
    for name, fn in AUGMENTATIONS.items():
        aug_img = fn(img)
        results[name] = aug_img
        out_file = img_path.parent / f"{img_path.stem}_{name}{img_path.suffix}"
        _write_bgr(out_file, aug_img)
        print(f"Saved: {out_file}")

    if show:
        tiles = []
        target_h, target_w = 220, 220
        for title, im in results.items():
            resized = cv2.resize(im, (target_w, target_h))
            cv2.putText(resized, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            tiles.append(resized)
        while len(tiles) % 4 != 0:
            tiles.append(np.zeros((target_h, target_w, 3), dtype=np.uint8))
        rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
        cv2.imshow(f"Augmentations - {img_path.name}", np.vstack(rows))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Аугментация изображений и балансировка классов.")
    parser.add_argument("image", type=Path, nargs="?", help="Путь к изображению для 6 аугментаций")
    parser.add_argument("--show", action="store_true", help="Показать окно со всеми вариантами")
    args = parser.parse_args()

    if args.image:
        process_single_image(args.image, show=args.show)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()