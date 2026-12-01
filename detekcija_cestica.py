"""Detekcija feromagnetnih cestica na mikroskopskim slikama.

Pokretanje:
    python detekcija_cestica.py

Ulaz:
    images/V1.jpg ... images/V6.jpg

Izlaz:
    predictions/V1.csv ... predictions/V6.csv
    visualizations/V1.jpg ... visualizations/V6.jpg

Koristi samo klasicne OpenCV operacije. Ne koristi modele masinskog ucenja.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# Kolone moraju imati tacno ova imena i ovaj redosljed.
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
    """Parametri segmentacije za jednu sliku.

    Ideja: cestice su svijetle, a izolacija i pukotine su tamne.
      1. Zagladimo sliku i Otsu pragom odvojimo svijetle cestice od pozadine.
      2. Black-hat pronalazi tanke tamne pukotine izmedju cestica koje su se
         "slijepile"; te piksele brisemo iz maske.
      3. Opening cisti sitan sum.
      4. (opciono) Velike cestice se "obrezu": kernel srazmjeran velicini
         cestice odsijece tanke repove koji vode prema susjedu.
      5. Cestice se malo prosire nazad (grow_size), ali samo unutar
         originalne maske, jer je brisanje pukotina malo "skupilo".
    """

    channel: str = "V"                # "V" (HSV), "R" (crveni kanal) ili "gray"
    blur_size: int = 7                # Gaussian blur (neparan broj)
    threshold_offset: int = 0         # pomjeranje Otsu praga (+ stroze, - blaze)
    crack_kernel: int = 15            # velicina black-hat kernela
    crack_threshold: int = 25         # koliko tamna mora biti pukotina (0 = bez)
    opening_size: int = 3             # MORPH_OPEN kernel (0 = preskoci)
    grow_size: int = 7                # kernel za vracanje obrisa (0 = preskoci)
    min_area: int = 150               # odbaci komponente manje od ovoga
    trim_factor: float = 0.0          # obrezivanje repova (0 = iskljuceno)
    trim_core_fraction: float = 0.3   # jezgro mora imati bar ovaj dio cestice


# Parametri su podeseni po slici jer se osvijetljenost i boja bakra razlikuju
# od snimka do snimka. Svi koriste isti postupak, mijenjaju se samo vrijednosti.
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


# Ako se pojavi slika koja nije V1..V6, koristi se ovaj podrazumijevani skup.
DEFAULT_CONFIG = DetectionConfig()


def make_kernel(size: int) -> np.ndarray | None:
    """Pravi elipticni kernel; size=0 znaci da se operacija preskace."""
    if size <= 0:
        return None
    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (size, size),
    )


def brightness_channel(image: np.ndarray, config: DetectionConfig) -> np.ndarray:
    """Zagladi sliku i vrati jedan kanal na kojem su cestice svijetle."""
    blur_size: int = config.blur_size
    if blur_size > 1:
        if blur_size % 2 == 0:
            blur_size += 1
        image = cv2.GaussianBlur(image, (blur_size, blur_size), 0)

    if config.channel == "R":
        return image[:, :, 2].copy()  # OpenCV cuva boje kao B, G, R
    if config.channel == "gray":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]


def trim_tails(
    labels: np.ndarray,
    stats: np.ndarray,
    number_of_labels: int,
    config: DetectionConfig,
) -> np.ndarray:
    """Obrezuje tanke repove velikih cestica.

    Za svaku veliku cesticu radimo opening kernelom koji je srazmjeran njenoj
    velicini: tanak most prema susjedu je uzi od kernela pa nestane, a
    kompaktno jezgro ostane. Jezgru zatim vratimo obris (dilatacija unutar
    originalne cestice).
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

        # Jezgra koja su premala u odnosu na cesticu su "repovi": odbacujemo ih.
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
    """Vraca int32 sliku labela: 0 je pozadina, 1..N su pojedinacne cestice."""
    channel: np.ndarray = brightness_channel(image, config)

    # 1. Otsu prag: cestice su svijetle, izolacija tamna.
    otsu_threshold: float
    otsu_threshold, _ = cv2.threshold(
        channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold: float = otsu_threshold + config.threshold_offset
    foreground: np.ndarray = (channel > threshold).astype(np.uint8) * 255

    # 2. Black-hat istice tanke tamne linije (pukotine) unutar svijetlih
    #    regiona. Brisanjem tih piksela razdvajamo susjedne cestice.
    mask: np.ndarray = foreground.copy()
    if config.crack_threshold > 0 and config.crack_kernel > 0:
        blackhat: np.ndarray = cv2.morphologyEx(
            channel, cv2.MORPH_BLACKHAT, make_kernel(config.crack_kernel)
        )
        mask[blackhat > config.crack_threshold] = 0

    # 3. Opening uklanja sitne tacke i tanke veze.
    opening_kernel: np.ndarray | None = make_kernel(config.opening_size)
    if opening_kernel is not None:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, opening_kernel)

    # 4. Svaka povezana komponenta je jedna cestica.
    number_of_labels: int
    labels: np.ndarray
    stats: np.ndarray
    number_of_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8, ltype=cv2.CV_32S
    )

    # 5. Opciono obrezivanje repova velikih cestica.
    if config.trim_factor > 0:
        labels = trim_tails(labels, stats, number_of_labels, config)
        number_of_labels = int(labels.max()) + 1

    # Izbaci sitne komponente prije vracanja obrisa.
    areas: np.ndarray = np.bincount(labels.ravel(), minlength=number_of_labels)
    too_small: np.ndarray = areas < config.min_area
    too_small[0] = False
    labels[too_small[labels]] = 0

    # 6. Brisanje pukotina je cestice malo "skupilo": vrati im obris, ali
    #    samo na pikselima koji su prije brisanja bili svijetli.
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
    """Pretvara konturu u centar, dimenzije i orijentaciju rotiranog bbox-a."""
    (center_x, center_y), (width, height), angle = cv2.minAreaRect(contour)

    if width <= 0 or height <= 0:
        return None

    # OpenCV ugao pripada strani width. CSV trazi ugao duze strane.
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
    """Detektuje cestice i vraca njihove orijentisane okvire."""
    labels: np.ndarray = segment_particles(image, config)

    # Redoslijed piksela po labelu, da ne prolazimo cijelu sliku za svaku cesticu.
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
    """Pise jedan CSV red po cestici u trazenom formatu."""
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
    """Crtanje detektovanih rotiranih okvira radi vizuelne provjere."""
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
        f"Detektovano: {len(particles)}",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), visual):
        raise OSError(f"Ne mogu da sacuvam vizualizaciju: {output_path}")


def process_folder(
    images_dir: Path,
    output_dir: Path,
    visualization_dir: Path | None,
) -> int:
    """Obradjuje sve slike u folderu i vraca broj obradjenih slika."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Folder sa slikama ne postoji: {images_dir}")

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_paths:
        raise FileNotFoundError(f"Nema slika u folderu: {images_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    processed_count = 0

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Preskacem neispravnu sliku: {image_path.name}")
            continue

        config = CONFIGS.get(image_path.stem, DEFAULT_CONFIG)
        particles, _ = detect_particles(image, config)

        csv_path = output_dir / f"{image_path.stem}.csv"
        write_csv(particles, csv_path)

        if visualization_dir is not None:
            visualization_path = visualization_dir / f"{image_path.stem}.jpg"
            save_visualization(image, particles, visualization_path)

        print(
            f"{image_path.name}: {len(particles)} cestica -> {csv_path}"
        )
        processed_count += 1

    return processed_count


def parse_arguments() -> argparse.Namespace:
    """Argumenti komandne linije."""
    project_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Detekcija feromagnetnih cestica pomocu OpenCV-a."
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=project_dir / "images",
        help="Folder sa ulaznim slikama (podrazumijevano: images/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "predictions",
        help="Folder za CSV rezultate (podrazumijevano: predictions/).",
    )
    parser.add_argument(
        "--visualizations",
        type=Path,
        default=project_dir / "visualizations",
        help="Folder za slike sa okvirima; koristi --no-visualizations da ih preskocis.",
    )
    parser.add_argument(
        "--no-visualizations",
        action="store_true",
        help="Ne cuvaj slike sa nacrtanim okvirima.",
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
        print(f"Greska: {error}")
        return 1

    print(f"\nZavrseno. Obradjeno slika: {count}")
    print(f"CSV rezultati: {args.output.resolve()}")
    if visualization_dir is not None:
        print(f"Vizualizacije: {visualization_dir.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
