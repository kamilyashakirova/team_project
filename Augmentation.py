import argparse
import random
from pathlib import Path
import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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


def process_single_image(img_path: Path, show: bool = False) -> None:
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Cannot read image: {img_path}")

    stem = img_path.stem
    suffix = img_path.suffix
    parent = img_path.parent

    results = {"Original": img}
    for name, fn in AUGMENTATIONS.items():
        aug_img = fn(img)
        results[name] = aug_img
        out_file = parent / f"{stem}_{name}{suffix}"
        cv2.imwrite(str(out_file), aug_img)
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

        rows = [np.hstack(tiles[i: i + 4]) for i in range(0, len(tiles), 4)]
        grid = np.vstack(rows)
        cv2.imshow(f"Augmentations - {img_path.name}", grid)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def balance_directory(plant_dir: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    subdirs = [d for d in sorted(plant_dir.iterdir(), key=lambda p: p.name.lower()) if d.is_dir()]
    if not subdirs:
        raise ValueError(f"No class subdirectories in {plant_dir}")

    class_files: dict[Path, list[Path]] = {}
    for d in subdirs:
        files = [f for f in sorted(d.iterdir()) if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        class_files[d] = files

    target_count = max(len(files) for files in class_files.values())
    print(f"Target image count per class in '{plant_dir.name}': {target_count}")

    aug_items = list(AUGMENTATIONS.items())
    for d, files in class_files.items():
        current = len(files)
        needed = target_count - current
        if needed <= 0:
            print(f"  {d.name}: already has {current} images (skip)")
            continue
        if not files:
            print(f"  {d.name}: 0 source images (cannot augment)")
            continue

        print(f"  {d.name}: {current} -> generating {needed} augmented images...")
        for idx in range(needed):
            src_path = rng.choice(files)
            src_img = cv2.imread(str(src_path))
            if src_img is None:
                continue
            aug_name, aug_fn = aug_items[idx % len(aug_items)]
            out_img = aug_fn(src_img)
            out_name = f"{src_path.stem}_bal{idx}_{aug_name}{src_path.suffix}"
            cv2.imwrite(str(d / out_name), out_img)


def main() -> None:
    parser = argparse.ArgumentParser(description="Image augmentation and dataset balancing.")
    parser.add_argument("image", type=Path, nargs="?", help="Path to a single image")
    parser.add_argument("--balance", type=Path, help="Balance all class folders inside plant directory")
    parser.add_argument("--show", action="store_true", help="Display preview window for single image")
    args = parser.parse_args()

    if args.balance:
        balance_directory(args.balance)
    elif args.image:
        if not args.image.exists():
            raise FileNotFoundError(f"Image not found: {args.image}")
        process_single_image(args.image, show=args.show)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()