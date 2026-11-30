import argparse
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def transform_leaf(img_bgr: np.ndarray) -> dict[str, np.ndarray]:
    resized = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # 1. Original
    orig_vis = rgb.copy()

    # 2. Gaussian Blur
    blurred = cv2.GaussianBlur(resized, (9, 9), sigmaX=2.0)
    blur_vis = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)

    # 3. Mask
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([15, 25, 25]), np.array([95, 255, 255]))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)

    # 4. ROI
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_vis = rgb.copy()
    if contours:
        main_cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(main_cnt)
        cv2.rectangle(roi_vis, (x, y), (x + w, y + h), (0, 120, 255), 2)

    # 5. Contours & Centroid
    cnt_vis = rgb.copy()
    cv2.drawContours(cnt_vis, contours, -1, (255, 0, 255), 2)
    if contours:
        main_cnt = max(contours, key=cv2.contourArea)
        m = cv2.moments(main_cnt)
        if m["m00"] != 0:
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            cv2.circle(cnt_vis, (cx, cy), 5, (255, 255, 0), -1)

    # 6. RGB Histogram
    hist_canvas = np.full((256, 256, 3), 255, dtype=np.uint8)
    colors = [(220, 30, 30), (30, 180, 60), (40, 90, 230)]
    for ch_idx, col in enumerate(colors):
        hist = cv2.calcHist([rgb], [ch_idx], None, [256], [0, 256]).flatten()
        if hist.max() > 0:
            norm_hist = np.int32(np.around((hist / hist.max()) * 230))
            pts = np.column_stack([np.arange(256), 250 - norm_hist]).reshape(-1, 1, 2)
            cv2.polylines(hist_canvas, [pts], isClosed=False, color=col, thickness=1)

    return {
        "Original": orig_vis,
        "Gaussian Blur": blur_vis,
        "Mask": mask_vis,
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
        raise ValueError(f"No images found in {src_dir}")

    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        panels = transform_leaf(img)
        if only_mask:
            out_path = dst_dir / f"{f.stem}_mask.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(panels["Mask"], cv2.COLOR_RGB2BGR))
        else:
            for k, arr in panels.items():
                slug = k.lower().replace(" ", "_").replace("&", "and")
                out_path = dst_dir / f"{f.stem}_{slug}.png"
                cv2.imwrite(str(out_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    print(f"Processed {len(files)} images into '{dst_dir}'")


def main() -> None:
    parser = argparse.ArgumentParser(description="Leaf image transformations and feature extraction.")
    parser.add_argument("image", type=Path, nargs="?", help="Path to single image for visualization")
    parser.add_argument("-src", type=Path, help="Source directory with images")
    parser.add_argument("-dst", type=Path, help="Destination directory for transformed images")
    parser.add_argument("-mask", action="store_true", help="Save only binary masks in batch mode")
    args = parser.parse_args()

    if args.src and args.dst:
        batch_transform(args.src, args.dst, only_mask=args.mask)
    elif args.image:
        if not args.image.exists():
            raise FileNotFoundError(f"Image not found: {args.image}")
        img = cv2.imread(str(args.image))
        if img is None:
            raise ValueError(f"Cannot read image: {args.image}")
        panels = transform_leaf(img)
        show_grid(f"Transformations: {args.image.name}", panels)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()