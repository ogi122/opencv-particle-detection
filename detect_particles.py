"""Detection of ferromagnetic particles in microscopic images.

Usage:
    python detect_particles.py

Input:
    images/V1.jpg ... images/V6.jpg

Output:
    predictions/V1.csv ... predictions/V6.csv
    visualizations/V1.jpg ... visualizations/V6.jpg

Uses only classical OpenCV operations. Does not use machine learning models.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# Columns must have these exact names and this exact order.
CSV_COLUMNS = [
    "centroid_x",
    "centroid_y",
    "area_px",
    "major_axis_px",
    "minor_axis_px",
    "orientation_deg",
]


@dataclass(frozen=True)
class DetectionConfig:
    """Segmentation parameters for a single image.

    Idea: particles are bright, while insulation and cracks are dark.
    1. Smooth the image and separate bright particles from the background using Otsu thresholding.
    2. Black-hat finds thin dark cracks between particles that have
       "stuck" together; we erase those pixels from the mask.
    3. Opening cleans up fine noise.
    4. (Optional) Large particles are "trimmed": a kernel proportional to the
       particle's size cuts off thin tails leading toward a neighbor.
    5. Particles are slightly expanded back (grow_size), but only within
       the original mask, because erasing cracks shrank them a bit.
    """

    channel: str = "V"                # "V" (HSV), "R" (red channel), or "gray"
    blur_size: int = 7                # Gaussian blur (odd number)
    threshold_offset: int = 0         # Otsu threshold shift (+ stricter, - looser)
    crack_kernel: int = 15            # Black-hat kernel size
    crack_threshold: int = 25         # How dark a crack must be (0 = disabled)
    opening_size: int = 3             # MORPH_OPEN kernel (0 = skip)
    grow_size: int = 7                # Kernel for restoring contours (0 = skip)
    min_area: int = 150               # Discard components smaller than this
    trim_factor: float = 0.0          # Tail trimming (0 = disabled)
    trim_core_fraction: float = 0.3   # Core must retain at least this fraction of the particle


# Parameters are tuned per image because lighting and copper color vary
# from shot to shot. All use the same pipeline; only the values change.
CONFIGS: dict[str, DetectionConfig] = {
    "V1": DetectionConfig(
        channel="R", blur_size=11, threshold_offset=-1,
        crack_kernel=19, crack_threshold=20,
        opening_size=0, grow_size=5, min_area=100,
    ),
    "V2": DetectionConfig(
        channel="R", blur_size=11, threshold_offset=0,
        crack_kernel=15, crack_threshold=22,
        opening_size=0, grow_size=5, min_area=100,
        trim_factor=0.045, trim_core_fraction=0.5,
    ),
    "V3": DetectionConfig(
        channel="V", blur_size=7, threshold_offset=-1,
        crack_kernel=19, crack_threshold=28,
        opening_size=5, grow_size=9, min_area=300,
    ),
    "V4": DetectionConfig(
        channel="R", blur_size=7, threshold_offset=-5,
        crack_kernel=15, crack_threshold=25,
        opening_size=5, grow_size=7, min_area=150,
        trim_factor=0.06, trim_core_fraction=0.2,
    ),
    "V5": DetectionConfig(
        channel="R", blur_size=9, threshold_offset=-1,
        crack_kernel=17, crack_threshold=18,
        opening_size=3, grow_size=11, min_area=300,
    ),
    "V6": DetectionConfig(
        channel="R", blur_size=9, threshold_offset=1,
        crack_kernel=15, crack_threshold=26,
        opening_size=5, grow_size=5, min_area=150,
    ),
}


# If an image other than V1..V6 appears, this default set is used.
DEFAULT_CONFIG = DetectionConfig()


def make_kernel(size: int) -> np.ndarray | None:
    """Creates an elliptical kernel; size=0 means the operation is skipped."""
    if size <= 0:
        return None
    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (size, size),
    )


def brightness_channel(image: np.ndarray, config: DetectionConfig) -> np.ndarray:
    """Smooths the image and returns a single channel where particles are bright."""
    blur_size: int = config.blur_size
    if blur_size > 1:
        if blur_size % 2 == 0:
            blur_size += 1
        image = cv2.GaussianBlur(image, (blur_size, blur_size), 0)

    if config.channel == "R":
        return image[:, :, 2].copy()  # OpenCV stores colors as B, G, R
    if config.channel == "gray":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]


def trim_tails(
    labels: np.ndarray,
    stats: np.ndarray,
    number_of_labels: int,
    config: DetectionConfig,
) -> np.ndarray:
    """Trims thin tails from large particles.

    For each large particle, we perform an opening with a kernel proportional to its
    size: a thin bridge to a neighbor is narrower than the kernel and disappears, while
    the compact core remains. We then restore the core's contour (dilation within
    the original particle).
    """
    result: np.ndarray = np.zeros_like(labels)
    next_label: int = 1

    for label in range(1, number_of_labels):
        area: int = int(stats[label, cv2.CC_STAT_AREA])
        if area < config.min_area:
            continue

        x: int = int(stats[label, cv2.CC_STAT_LEFT])
        y: int = int(stats[label, cv2.CC_STAT_TOP])
        w: int = int(stats[label, cv2.CC_STAT_WIDTH])
        h: int = int(stats[label, cv2.CC_STAT_HEIGHT])
        component: np.ndarray = (labels[y:y + h, x:x + w] == label).astype(np.uint8) * 255
        target: np.ndarray = result[y:y + h, x:x + w]

        kernel_size: int = min(int(config.trim_factor * np.sqrt(area)) | 1, 41)
        if area < 1500 or kernel_size <= max(config.opening_size, 3):
            target[component > 0] = next_label
            next_label += 1
            continue

        padded: np.ndarray = cv2.copyMakeBorder(
            component, kernel_size, kernel_size, kernel_size, kernel_size,
            cv2.BORDER_CONSTANT, value=0,
        )
        opened: np.ndarray = cv2.morphologyEx(
            padded, cv2.MORPH_OPEN, make_kernel(kernel_size)
        )
        core_count: int
        cores: np.ndarray
        core_count, cores = cv2.connectedComponents(
            opened, connectivity=8, ltype=cv2.CV_32S
        )

        # Cores that are too small relative to the particle are "tails": discard them.
        core_areas: np.ndarray = np.bincount(cores.ravel(), minlength=core_count)
        too_small: np.ndarray = core_areas < max(
            config.min_area, config.trim_core_fraction * area
        )
        too_small[0] = False
        cores[too_small[cores]] = 0

        if not (cores > 0).any():
            target[component > 0] = next_label
            next_label += 1
            continue

        grown: np.ndarray = cv2.dilate(
            cores.astype(np.float32), make_kernel(kernel_size | 1)
        ).astype(np.int32)
        cores = np.where((cores == 0) & (padded > 0) & (grown > 0), grown, cores)
        cores = cores[kernel_size:kernel_size + h, kernel_size:kernel_size + w]

        for core_label in np.unique(cores):
            if core_label == 0:
                continue
            target[cores == core_label] = next_label
            next_label += 1

    return result


def segment_particles(
    image: np.ndarray,
    config: DetectionConfig,
) -> np.ndarray:
    """Returns an int32 label image: 0 is background, 1..N are individual particles."""
    channel: np.ndarray = brightness_channel(image, config)

    # 1. Otsu threshold: particles are bright, insulation is dark.
    otsu_threshold: float
    otsu_threshold, _ = cv2.threshold(
        channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold: float = otsu_threshold + config.threshold_offset
    foreground: np.ndarray = (channel > threshold).astype(np.uint8) * 255

    # 2. Black-hat highlights thin dark lines (cracks) inside bright
    #    regions. Erasing these pixels separates adjacent particles.
    mask: np.ndarray = foreground.copy()
    if config.crack_threshold > 0 and config.crack_kernel > 0:
        blackhat: np.ndarray = cv2.morphologyEx(
            channel, cv2.MORPH_BLACKHAT, make_kernel(config.crack_kernel)
        )
        mask[blackhat > config.crack_threshold] = 0

    # 3. Opening removes small dots and thin connections.
    opening_kernel: np.ndarray | None = make_kernel(config.opening_size)
    if opening_kernel is not None:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, opening_kernel)

    # 4. Each connected component is a single particle.
    number_of_labels: int
    labels: np.ndarray
    stats: np.ndarray
    number_of_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8, ltype=cv2.CV_32S
    )

    # 5. Optional tail trimming for large particles.
    if config.trim_factor > 0:
        labels = trim_tails(labels, stats, number_of_labels, config)
        number_of_labels = int(labels.max()) + 1

    # Remove small components before restoring contours.
    areas: np.ndarray = np.bincount(labels.ravel(), minlength=number_of_labels)
    too_small: np.ndarray = areas < config.min_area
    too_small[0] = False
    labels[too_small[labels]] = 0

    # 6. Erasing cracks shrank the particles slightly: restore their contours,
    #    but only on pixels that were bright before erasure.
    grow_kernel: np.ndarray | None = make_kernel(config.grow_size)
    if grow_kernel is not None:
        grown: np.ndarray = cv2.dilate(labels.astype(np.float32), grow_kernel)
        grown = grown.astype(np.int32)
        labels = np.where((labels == 0) & (foreground > 0), grown, labels)

    return labels


def rectangle_to_particle(
    contour: np.ndarray,
    area_px: int,
) -> dict[str, float] | None:
    """Converts a contour into center, dimensions, and orientation of a rotated bounding box."""
    (center_x, center_y), (width, height), angle = cv2.minAreaRect(contour)

    if width <= 0 or height <= 0:
        return None

    # OpenCV angle corresponds to the width side. The CSV requires the angle of the longer side.
    if width >= height:
        major_axis = width
        minor_axis = height
        orientation = angle
    else:
        major_axis = height
        minor_axis = width
        orientation = angle + 90.0

    orientation %= 180.0

    return {
        "centroid_x": float(center_x),
        "centroid_y": float(center_y),
        "area_px": float(area_px),
        "major_axis_px": float(major_axis),
        "minor_axis_px": float(minor_axis),
        "orientation_deg": float(orientation),
    }


def detect_particles(
    image: np.ndarray,
    config: DetectionConfig,
) -> tuple[list[dict[str, float]], np.ndarray]:
    """Detects particles and returns their oriented bounding boxes."""
    labels: np.ndarray = segment_particles(image, config)

    # Sort pixels by label so we don't scan the entire image for each particle.
    flat: np.ndarray = labels.ravel()
    order: np.ndarray = np.argsort(flat, kind="stable")
    counts: np.ndarray = np.bincount(flat)
    starts: np.ndarray = np.concatenate(([0], np.cumsum(counts)))
    width: int = labels.shape[1]

    particles: list[dict[str, float]] = []

    for label in range(1, len(counts)):
        area_px: int = int(counts[label])
        if area_px < config.min_area:
            continue

        pixels: np.ndarray = order[starts[label]:starts[label + 1]]
        ys: np.ndarray = pixels // width
        xs: np.ndarray = pixels % width
        x0: int = int(xs.min())
        y0: int = int(ys.min())
        component: np.ndarray = np.zeros(
            (int(ys.max()) - y0 + 1, int(xs.max()) - x0 + 1), dtype=np.uint8
        )
        component[ys - y0, xs - x0] = 1

        contours, _ = cv2.findContours(
            component,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            continue

        contour: np.ndarray = max(contours, key=cv2.contourArea)
        contour = contour + np.array([[[x0, y0]]], dtype=contour.dtype)
        particle = rectangle_to_particle(contour, area_px)
        if particle is not None:
            particles.append(particle)

    return particles, labels


def write_csv(
    particles: list[dict[str, float]],
    output_path: Path,
) -> None:
    """Writes one CSV row per particle in the required format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for particle in particles:
            writer.writerow(
                {
                    "centroid_x": f"{particle['centroid_x']:.2f}",
                    "centroid_y": f"{particle['centroid_y']:.2f}",
                    "area_px": f"{particle['area_px']:.0f}",
                    "major_axis_px": f"{particle['major_axis_px']:.2f}",
                    "minor_axis_px": f"{particle['minor_axis_px']:.2f}",
                    "orientation_deg": f"{particle['orientation_deg']:.2f}",
                }
            )


def save_visualization(
    image: np.ndarray,
    particles: list[dict[str, float]],
    output_path: Path,
) -> None:
    """Draws detected rotated bounding boxes for visual inspection."""
    visual = image.copy()

    for particle in particles:
        rectangle = (
            (
                particle["centroid_x"],
                particle["centroid_y"],
            ),
            (
                particle["major_axis_px"],
                particle["minor_axis_px"],
            ),
            particle["orientation_deg"],
        )
        corners = cv2.boxPoints(rectangle)
        corners = np.round(corners).astype(np.int32)
        cv2.polylines(
            visual,
            [corners],
            isClosed=True,
            color=(0, 0, 255),
            thickness=2,
        )

    cv2.putText(
        visual,
        f"Detected: {len(particles)}",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), visual):
        raise OSError(f"Cannot save visualization: {output_path}")


def process_folder(
    images_dir: Path,
    output_dir: Path,
    visualization_dir: Path | None,
) -> int:
    """Processes all images in the folder and returns the number of processed images."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {images_dir}")

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_paths:
        raise FileNotFoundError(f"No images found in folder: {images_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    processed_count = 0

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Skipping invalid image: {image_path.name}")
            continue

        config = CONFIGS.get(image_path.stem, DEFAULT_CONFIG)
        particles, _ = detect_particles(image, config)

        csv_path = output_dir / f"{image_path.stem}.csv"
        write_csv(particles, csv_path)

        if visualization_dir is not None:
            visualization_path = visualization_dir / f"{image_path.stem}.jpg"
            save_visualization(image, particles, visualization_path)

        print(
            f"{image_path.name}: {len(particles)} particles -> {csv_path}"
        )
        processed_count += 1

    return processed_count


def parse_arguments() -> argparse.Namespace:
    """Command-line arguments."""
    project_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Detection of ferromagnetic particles using OpenCV."
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=project_dir / "images",
        help="Folder with input images (default: images/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "predictions",
        help="Folder for CSV results (default: predictions/).",
    )
    parser.add_argument(
        "--visualizations",
        type=Path,
        default=project_dir / "visualizations",
        help="Folder for images with bounding boxes; use --no-visualizations to skip.",
    )
    parser.add_argument(
        "--no-visualizations",
        action="store_true",
        help="Do not save images with drawn bounding boxes.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    visualization_dir = None if args.no_visualizations else args.visualizations

    try:
        count = process_folder(
            images_dir=args.images,
            output_dir=args.output,
            visualization_dir=visualization_dir,
        )
    except (FileNotFoundError, OSError) as error:
        print(f"Error: {error}")
        return 1

    print(f"\nFinished. Processed images: {count}")
    print(f"CSV results: {args.output.resolve()}")
    if visualization_dir is not None:
        print(f"Visualizations: {visualization_dir.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())