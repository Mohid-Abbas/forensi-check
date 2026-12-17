import argparse
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import requests

IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
VERDICTS = {"Authentic": "real", "AI-Generated": "ai", "Inconclusive": "inconclusive"}


@dataclass
class BenchmarkResult:
    filename: str
    label: str
    predicted: str
    authenticity_score: float
    latency_ms: float

    @property
    def is_correct(self) -> bool | None:
        return None if self.predicted == "inconclusive" else self.label == self.predicted


def iter_images(dataset_dir: Path) -> Iterable[tuple[Path, str]]:
    for label in ("real", "ai"):
        class_dir = dataset_dir / label
        if not class_dir.exists():
            continue
        for item in class_dir.iterdir():
            if item.is_file() and item.suffix.lower() in IMAGE_TYPES:
                yield item, label


def run_benchmark(api_url: str, dataset_dir: Path, timeout: int) -> List[BenchmarkResult]:
    results: List[BenchmarkResult] = []
    for image_path, label in iter_images(dataset_dir):
        with image_path.open("rb") as fh:
            started = time.perf_counter()
            response = requests.post(
                f"{api_url.rstrip('/')}/analyze",
                files={"file": (image_path.name, fh, IMAGE_TYPES[image_path.suffix.lower()])},
                timeout=timeout,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
        response.raise_for_status()
        payload = response.json()
        verdict = payload.get("verdict")
        if verdict not in VERDICTS:
            raise ValueError(f"Unexpected verdict for {image_path.name}: {verdict!r}")
        results.append(
            BenchmarkResult(
                filename=image_path.name,
                label=label,
                predicted=VERDICTS[verdict],
                authenticity_score=float(payload["authenticity_score"]),
                latency_ms=latency_ms,
            )
        )
    return results


def write_report(output_path: Path, results: List[BenchmarkResult]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            ["filename", "label", "predicted", "authenticity_score", "latency_ms", "is_correct"]
        )
        for row in results:
            writer.writerow(
                [
                    row.filename,
                    row.label,
                    row.predicted,
                    f"{row.authenticity_score:.2f}",
                    f"{row.latency_ms:.2f}",
                    "" if row.is_correct is None else int(row.is_correct),
                ]
            )


def print_summary(results: List[BenchmarkResult]) -> None:
    if not results:
        print("No images found. Place files in dataset/{real,ai}/")
        return
    decisions = [x for x in results if x.is_correct is not None]
    avg_latency = sum(x.latency_ms for x in results) / len(results)
    p95_idx = math.ceil(len(results) * 0.95) - 1
    sorted_lat = sorted(x.latency_ms for x in results)
    p95 = sorted_lat[p95_idx]
    print(f"Samples: {len(results)}")
    print(f"Inconclusive: {len(results) - len(decisions)}")
    if decisions:
        accuracy = sum(1 for x in decisions if x.is_correct) / len(decisions) * 100.0
        print(f"Accuracy on decided samples: {accuracy:.2f}%")
    else:
        print("Accuracy unavailable. Configure a forensic checkpoint first.")
    print(f"Average latency: {avg_latency:.2f} ms")
    print(f"P95 latency: {p95:.2f} ms")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark ForensiCheck API on a labeled dataset.")
    parser.add_argument("--api-url", default="http://localhost:8000", help="FastAPI server base URL")
    parser.add_argument("--dataset-dir", default="dataset", help="Directory containing real/ and ai/")
    parser.add_argument("--output", default="reports/benchmark.csv", help="CSV output path")
    parser.add_argument("--timeout", default=30, type=int, help="HTTP timeout in seconds")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.exists():
        raise SystemExit(f"Dataset directory does not exist: {dataset_dir}")
    results = run_benchmark(args.api_url, dataset_dir, args.timeout)
    write_report(Path(args.output), results)
    print_summary(results)


if __name__ == "__main__":
    main()
