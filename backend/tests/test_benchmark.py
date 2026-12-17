import sys

import pytest
from PIL import Image

from scripts import benchmark_dataset as benchmark
from scripts import calibrate_thresholds as calibration


def test_benchmark_uploads_and_inconclusive_report(monkeypatch, tmp_path, capsys):
    for label, filename in [("real", "camera.JPG"), ("ai", "generated.webp")]:
        folder = tmp_path / label
        folder.mkdir()
        Image.new("RGB", (12, 12)).save(folder / filename)

    def post(url, files, timeout):
        name, image, mime = files["file"]
        assert mime == {"camera.JPG": "image/jpeg", "generated.webp": "image/webp"}[name]
        assert image.read()
        return Response()

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"verdict": "Inconclusive", "authenticity_score": 75}

    monkeypatch.setattr(benchmark.requests, "post", post)
    results = benchmark.run_benchmark("http://test", tmp_path, 10)
    report = tmp_path / "benchmark.csv"
    benchmark.write_report(report, results)
    rows = calibration.load_rows(report)
    assert len(rows) == 2
    assert all(row["predicted"] == "inconclusive" and not row["is_correct"] for row in rows)
    benchmark.print_summary(results)
    assert "Accuracy unavailable" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["calibrate_thresholds", "--benchmark", str(report)])
    with pytest.raises(SystemExit, match="inconclusive"):
        calibration.main()


def test_summary_uses_decided_samples_and_nearest_rank(capsys):
    benchmark.print_summary([
        benchmark.BenchmarkResult("real.jpg", "real", "real", 75, 10),
        benchmark.BenchmarkResult("ai.jpg", "ai", "inconclusive", 50, 90),
    ])
    summary = capsys.readouterr().out
    assert "Inconclusive: 1" in summary
    assert "Accuracy on decided samples: 100.00%" in summary
    assert "P95 latency: 90.00 ms" in summary


def test_calibration_prefers_default_in_a_tie(tmp_path, monkeypatch, capsys):
    report = tmp_path / "report.csv"
    benchmark.write_report(report, [
        benchmark.BenchmarkResult("real.jpg", "real", "real", 75, 10),
        benchmark.BenchmarkResult("ai.jpg", "ai", "ai", 25, 20),
    ])
    monkeypatch.setattr(sys, "argv", ["calibrate_thresholds", "--benchmark", str(report)])
    calibration.main()
    assert "Best threshold: 50.0" in capsys.readouterr().out
