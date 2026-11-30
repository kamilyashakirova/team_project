import argparse
from pathlib import Path
import matplotlib.pyplot as plt

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_images_by_class(root_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for subdir in sorted(root_dir.iterdir(), key=lambda p: p.name.lower()):
        if subdir.is_dir():
            img_count = sum(
                1
                for f in subdir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS
            )
            counts[subdir.name] = img_count
    return counts


def plot_distribution(root_dir: Path, counts: dict[str, int], out_dir: Path) -> Path:
    folder_name = root_dir.name
    labels = list(counts.keys())
    values = list(counts.values())

    fig, (ax_pie, ax_bar) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{folder_name} class distribution", fontsize=16, fontweight="bold")

    ax_pie.pie(
        values,
        labels=labels if sum(values) > 0 else None,
        autopct="%1.1f%%" if sum(values) > 0 else None,
        startangle=140,
    )
    ax_pie.set_title(f"{folder_name} — Pie Chart")

    bars = ax_bar.bar(labels, values)
    ax_bar.set_title(f"{folder_name} — Bar Chart")
    ax_bar.set_xlabel("Class")
    ax_bar.set_ylabel("Number of images")
    ax_bar.tick_params(axis="x", rotation=20)

    top_pad = max(values, default=1) * 0.01
    for bar, v in zip(bars, values):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            v + top_pad,
            str(v),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{folder_name}_distribution.png"
    plt.savefig(out_path, dpi=150)
    plt.show()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze class distribution in a plant directory.")
    parser.add_argument("directory", type=Path, help="Path to plant directory (e.g., apple or grape)")
    parser.add_argument("--out", type=Path, default=Path("."), help="Output directory for chart PNG")
    args = parser.parse_args()

    if not args.directory.exists() or not args.directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {args.directory}")

    counts = count_images_by_class(args.directory)
    if not counts:
        raise ValueError(f"No subdirectories found inside: {args.directory}")

    print(f"=== {args.directory.name} class distribution ===")
    total = sum(counts.values())
    for cls, cnt in counts.items():
        pct = (cnt / total * 100) if total > 0 else 0.0
        print(f"  {cls}: {cnt} ({pct:.1f}%)")

    saved = plot_distribution(args.directory, counts, args.out)
    print(f"Saved chart to: {saved}")


if __name__ == "__main__":
    main()