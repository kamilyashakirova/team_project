import argparse
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

FEATURE_NAMES = [
    "mean_r", "std_r", "mean_g", "std_g", "mean_b", "std_b",
    "leaf_fraction", "aspect_ratio", "circularity",
    "damage_ratio", "spots_n", "largest_spot_ratio",
    "glcm_contrast", "glcm_homogeneity",
]


def _read_rgb(path: Path) -> np.ndarray:
    if not path.exists() or not path.is_file():
        raise OSError(f"Файл не найден: {path}")
    # Поддержка путей с кириллицей и пробелами в Windows
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Не удалось декодировать изображение: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _segment_leaf(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (leaf_mask, main_contour) или поднимает ValueError, если лист не найден."""
    blurred = cv2.GaussianBlur(rgb, (7, 7), sigmaX=1.5)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)

    # Сегментация листа (зелёные и желтовато-бурые оттенки растительности)
    mask = cv2.inRange(hsv, np.array([12, 20, 20]), np.array([100, 255, 255]))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Не удалось выделить маску листа (контуры не найдены).")

    main_cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(main_cnt)
    min_area = 0.02 * (rgb.shape[0] * rgb.shape[1])
    if area < min_area:
        raise ValueError("Найденный объект слишком мал для маски листа.")

    clean_mask = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(clean_mask, [main_cnt], -1, 255, thickness=-1)
    return clean_mask, main_cnt


def _glcm_stats(gray: np.ndarray, mask: np.ndarray, levels: int = 32) -> tuple[float, float]:
    """Вычисляет контраст и однородность (homogeneity) по упрощённой GLCM (горизонтальный сдвиг)."""
    ys, xs = np.where(mask > 0)
    if len(ys) < 10:
        return 0.0, 1.0

    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    sub_gray = gray[y0:y1, x0:x1]
    sub_mask = mask[y0:y1, x0:x1] > 0

    quant = np.clip((sub_gray.astype(np.float32) / 256.0) * levels, 0, levels - 1).astype(np.int32)
    valid_pairs = sub_mask[:, :-1] & sub_mask[:, 1:]
    if not np.any(valid_pairs):
        return 0.0, 1.0

    i_idx = quant[:, :-1][valid_pairs]
    j_idx = quant[:, 1:][valid_pairs]

    glcm = np.zeros((levels, levels), dtype=np.float64)
    np.add.at(glcm, (i_idx, j_idx), 1.0)
    glcm += glcm.T
    total = glcm.sum()
    if total <= 0:
        return 0.0, 1.0
    p = glcm / total

    ii, jj = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    diff = ii - jj
    contrast = float(np.sum((diff ** 2) * p))
    homogeneity = float(np.sum(p / (1.0 + np.abs(diff))))
    return contrast, homogeneity


def extract_features(image_path: Path | str) -> dict[str, float]:
    """Извлекает 14 признаков листа для обучения, предсказания и оценки модели."""
    path = Path(image_path)
    rgb = _read_rgb(path)
    resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    mask, main_cnt = _segment_leaf(resized)

    leaf_pixels = mask > 0
    leaf_area = float(np.count_nonzero(leaf_pixels))
    total_area = float(resized.shape[0] * resized.shape[1])

    # 1. Цветовые признаки по маске листа
    feats: dict[str, float] = {}
    for idx, ch in enumerate(("r", "g", "b")):
        vals = resized[:, :, idx][leaf_pixels].astype(np.float64)
        feats[f"mean_{ch}"] = float(np.mean(vals))
        feats[f"std_{ch}"] = float(np.std(vals))

    # 2. Геометрические признаки формы листа
    x, y, w, h = cv2.boundingRect(main_cnt)
    perimeter = float(cv2.arcLength(main_cnt, closed=True))
    feats["leaf_fraction"] = leaf_area / total_area
    feats["aspect_ratio"] = float(w) / float(max(h, 1))
    feats["circularity"] = (4.0 * math.pi * leaf_area) / max(perimeter ** 2, 1e-6)

    # 3. Признаки пятен / поражений внутри маски листа
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    # Пятна: тусклые/тёмные/бурые/жёлтые участки внутри листа (низкая насыщенность или смещённый тон)
    spot_mask = (
        leaf_pixels
        & (
            (hsv[:, :, 1] < 65)
            | (hsv[:, :, 2] < 85)
            | ((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 22) & (hsv[:, :, 1] > 60))
        )
    ).astype(np.uint8) * 255

    spot_contours, _ = cv2.findContours(spot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    spot_areas = [cv2.contourArea(c) for c in spot_contours if cv2.contourArea(c) >= 4.0]
    damage_area = float(sum(spot_areas))
    largest_spot = float(max(spot_areas, default=0.0))

    feats["damage_ratio"] = damage_area / max(leaf_area, 1.0)
    feats["spots_n"] = float(len(spot_areas))
    feats["largest_spot_ratio"] = largest_spot / max(leaf_area, 1.0)

    # 4. Текстурные признаки (GLCM)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    contrast, homogeneity = _glcm_stats(gray, mask)
    feats["glcm_contrast"] = contrast
    feats["glcm_homogeneity"] = homogeneity

    return feats


def transform_leaf(img_rgb: np.ndarray) -> dict[str, np.ndarray]:
    resized = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(resized, (9, 9), sigmaX=2.0)

    try:
        mask, main_cnt = _segment_leaf(resized)
        has_mask = True
    except ValueError:
        mask = np.zeros((256, 256), dtype=np.uint8)
        main_cnt = None
        has_mask = False

    roi_vis = resized.copy()
    cnt_vis = resized.copy()
    if has_mask and main_cnt is not None:
        x, y, w, h = cv2.boundingRect(main_cnt)
        cv2.rectangle(roi_vis, (x, y), (x + w, y + h), (0, 120, 255), 2)
        cv2.drawContours(cnt_vis, [main_cnt], -1, (255, 0, 255), 2)
        m = cv2.moments(main_cnt)
        if m["m00"] != 0:
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            cv2.circle(cnt_vis, (cx, cy), 5, (255, 255, 0), -1)

    hist_canvas = np.full((256, 256, 3), 255, dtype=np.uint8)
    colors = [(220, 30, 30), (30, 180, 60), (40, 90, 230)]
    for ch_idx, col in enumerate(colors):
        hist = cv2.calcHist([resized], [ch_idx], None, [256], [0, 256]).flatten()
        if hist.max() > 0:
            norm_hist = np.int32(np.around((hist / hist.max()) * 230))
            pts = np.column_stack([np.arange(256), 250 - norm_hist]).reshape(-1, 1, 2)
            cv2.polylines(hist_canvas, [pts], isClosed=False, color=col, thickness=1)

    return {
        "Original": resized,
        "Gaussian Blur": blurred,
        "Mask": cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB),
        "ROI": roi_vis,
        "Contours & Centroid": cnt_vis,
        "RGB Histogram": hist_canvas,
    }


def show_grid(title: str, panels: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, (name, img) in zip(axes.flat, panels.items()):
        ax.imshow(img)
        ax.set_title(name)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def batch_transform(src_dir: Path, dst_dir: Path, only_mask: bool = False) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(src_dir.iterdir()) if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
    if not files:
        raise ValueError(f"Нет изображений в каталоге: {src_dir}")

    for f in files:
        try:
            rgb = _read_rgb(f)
        except OSError:
            continue
        panels = transform_leaf(rgb)
        if only_mask:
            out_path = dst_dir / f"{f.stem}_mask.png"
            bgr = cv2.cvtColor(panels["Mask"], cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".png", bgr)
            if ok:
                buf.tofile(str(out_path))
        else:
            for k, arr in panels.items():
                slug = k.lower().replace(" ", "_").replace("&", "and")
                out_path = dst_dir / f"{f.stem}_{slug}.png"
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".png", bgr)
                if ok:
                    buf.tofile(str(out_path))
    print(f"Обработано файлов: {len(files)} -> {dst_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Обработка изображений листьев и извлечение признаков.")
    parser.add_argument("image", type=Path, nargs="?", help="Путь к изображению для визуализации")
    parser.add_argument("-src", type=Path, help="Исходная папка с изображениями")
    parser.add_argument("-dst", type=Path, help="Целевая папка для сохранения результатов")
    parser.add_argument("-mask", action="store_true", help="Сохранить только маски в пакетном режиме")
    args = parser.parse_args()

    if args.src and args.dst:
        batch_transform(args.src, args.dst, only_mask=args.mask)
    elif args.image:
        rgb = _read_rgb(args.image)
        show_grid(f"Transformations: {args.image.name}", transform_leaf(rgb))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()