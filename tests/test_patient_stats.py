"""Tests for octseg.patient_stats and the octseg.evaluate_patients pipeline."""
import csv
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from scipy.ndimage import gaussian_filter

from octseg import evaluate, evaluate_hybrid, evaluate_patients
from octseg.config import CONFIG_DIR, Config, load_config
from octseg.evaluate_patients import predict_counts, set_irf_min_region_size, write_report
from octseg.hybrid_inference import HybridInference
from octseg.patient_stats import PatientConfusion, class_dice, device_of, fluid_dice, paired_bootstrap
from octseg.splits import load_splits

TEST_PATIENTS = load_splits(Config().SPLIT_DIR)[2]
INTENSITY = np.array([0, 90, 170, 255], dtype=np.uint8)


def test_hand_computed_dice():
    confusion = PatientConfusion()
    confusion.update("Cirrus_A", np.array([[0, 1, 1, 1]]), np.array([[1, 1, 1, 0]]))
    confusion.update("Cirrus_A", np.array([[2, 2, 0, 0]]), np.array([[2, 1, 3, 0]]))
    cm = confusion.counts["Cirrus_A"]
    assert cm.tolist() == [[1, 1, 0, 1], [1, 2, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
    assert class_dice(cm, 1) == pytest.approx(4 / 7)
    assert class_dice(cm, 2) == pytest.approx(2 / 3)
    assert class_dice(cm, 3) is None
    assert fluid_dice(cm) == pytest.approx(6 / 11)


def test_absent_classes():
    no_fluid = np.diag([10, 0, 0, 0])
    assert fluid_dice(no_fluid) is None
    false_positive = np.zeros((4, 4), dtype=np.int64)
    false_positive[0, 3] = 5
    assert class_dice(false_positive, 3) is None
    assert fluid_dice(false_positive) == 0.0
    missed = np.zeros((4, 4), dtype=np.int64)
    missed[2, 0] = 5
    assert class_dice(missed, 2) == 0.0


def test_csv_round_trip(tmp_path):
    confusion = PatientConfusion(3)
    confusion.counts = {"Topcon_B": np.arange(9) + 2 ** 53, "Cirrus_A": np.zeros(9, dtype=np.int64)}
    confusion.counts = {p: cm.reshape(3, 3) for p, cm in confusion.counts.items()}
    confusion.save_csv(tmp_path / "patient_counts.csv")
    loaded = PatientConfusion.load_csv(tmp_path / "patient_counts.csv")
    assert loaded.num_classes == 3
    assert list(loaded.counts) == ["Topcon_B", "Cirrus_A"]
    for patient, cm in confusion.counts.items():
        np.testing.assert_array_equal(loaded.counts[patient], cm)


def test_paired_bootstrap():
    a = {"Cirrus_A": 0.5, "Cirrus_B": 0.6, "Topcon_C": 0.7}
    b = {"Topcon_C": 0.9, "Cirrus_A": 0.4, "Cirrus_B": 0.8}
    result = paired_bootstrap(a, b)
    assert result == paired_bootstrap(a, b)
    assert result["delta"] == pytest.approx(0.1)
    assert result["n"] == 3
    assert result["ci_low"] == pytest.approx(-0.1)
    assert result["ci_high"] == pytest.approx(0.2)
    assert paired_bootstrap(a, a) == {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 3}
    with pytest.raises(ValueError, match="Topcon_C"):
        paired_bootstrap(a, {"Cirrus_A": 0.4, "Cirrus_B": 0.8})


def test_device_of():
    assert device_of("Spectralis_TRAIN034") == "Spectralis"


@pytest.fixture
def synthetic_split(tmp_path, monkeypatch):
    """Three test patients whose images are shifted copies of their masks, plus a one-slice false PED."""
    monkeypatch.setenv("OCT_DATA_DIR", str(tmp_path))
    (tmp_path / "cropped_images").mkdir()
    (tmp_path / "cropped_masks").mkdir()
    for shift, patient in enumerate(TEST_PATIENTS[:3], start=1):
        for z in range(3):
            mask = np.zeros((64, 64), dtype=np.uint8)
            mask[4:20, 4:20], mask[4:20, 30:50], mask[30:50, 10:30] = 1, 2, 3
            image = INTENSITY[np.roll(mask, shift, axis=1)]
            if z == 1:
                image[30:44, 45:59] = INTENSITY[3]
            Image.fromarray(mask).save(tmp_path / "cropped_masks" / f"{patient}_{z:03d}.png")
            Image.fromarray(image).save(tmp_path / "cropped_images" / f"{patient}_{z:03d}.png")
    return tmp_path


def stub_processor(images, return_tensors):
    pixels = torch.from_numpy(np.asarray(images)).float().permute(2, 0, 1) / 255
    return SimpleNamespace(pixel_values=pixels[None])


class StubModel(torch.nn.Module):
    """Scores each class by how close the central slice is to its intensity."""

    def forward(self, pixel_values):
        centers = torch.from_numpy(INTENSITY).float().view(1, 4, 1, 1) / 255
        return SimpleNamespace(logits=-200 * (pixel_values[:, 1:2] - centers) ** 2)


def assert_pooled_dice_matches(counts, metrics):
    pooled = sum(counts.counts.values())
    for c in (1, 2, 3):
        assert 0.5 < class_dice(pooled, c) < 1
        assert class_dice(pooled, c) == pytest.approx(metrics["class_dices"][c], abs=1e-6)


def test_pooled_counts_match_single_model_evaluator(synthetic_split, monkeypatch):
    cfg = Config(ARCH="retfound", AUG_SIZE=(64, 64), DEVICE_OVERRIDE="cpu", SAVE_FAILURES=False)
    for module in (evaluate, evaluate_patients):
        monkeypatch.setattr(module, "build_processor", lambda cfg: stub_processor)
        monkeypatch.setattr(module, "load_2d_model", lambda *args, **kwargs: StubModel())
    metrics = evaluate.evaluate_model("unused.pth", str(synthetic_split / "eval"), cfg)
    counts = predict_counts(cfg, "test", *evaluate_patients.single_model_segmenter("unused.pth", cfg))
    assert set(counts.counts) == set(TEST_PATIENTS[:3])
    assert_pooled_dice_matches(counts, metrics)


def test_pooled_counts_match_hybrid_evaluator_with_3d_filter(synthetic_split, monkeypatch):
    cfg = Config(AUG_SIZE=(64, 64), DEVICE_OVERRIDE="cpu", USE_VOLUMETRIC_FILTER=True)

    def segment(image, return_attention=False):
        mask = np.abs(image[..., 1:2].astype(int) - INTENSITY).argmin(axis=-1).astype(np.uint8)
        return (mask, None) if return_attention else mask

    engine = MagicMock(processor=stub_processor, segment=segment)
    for module in (evaluate_hybrid, evaluate_patients):
        monkeypatch.setattr(module, "HybridInference", lambda *args, **kwargs: engine)
    metrics = evaluate_hybrid.evaluate_hybrid("b.pth", "e.pth", str(synthetic_split / "eval"), cfg, Config())
    segmenter = evaluate_patients.hybrid_segmenter("b.pth", "e.pth", cfg, Config())
    filtered = predict_counts(cfg, "test", *segmenter)
    assert_pooled_dice_matches(filtered, metrics)

    cfg.USE_VOLUMETRIC_FILTER = False
    unfiltered = predict_counts(cfg, "test", *segmenter)
    for patient, cm in filtered.counts.items():
        assert unfiltered.counts[patient][0, 3] - cm[0, 3] == 14 * 14


def test_calibrated_single_model_uses_hybrid_clean_up():
    cfg = load_config(CONFIG_DIR / "calibrated_hybrid.yaml")
    engine = HybridInference.__new__(HybridInference)
    engine.cfg, engine.expert_cfg = cfg, Config(CLASS_THRESHOLDS={1: cfg.CLASS_THRESHOLDS[1]})
    engine.ensemble_mode, engine.irf_threshold = cfg.HYBRID_ENSEMBLE_MODE, cfg.HYBRID_IRF_THRESHOLD
    engine.irf_min_region_size = cfg.HYBRID_IRF_MIN_REGION_SIZE

    noise = np.random.default_rng(0).normal(size=(4, 128, 128))
    logits = torch.from_numpy(np.stack([gaussian_filter(n, 3) for n in noise]) * 60)
    probs = torch.softmax(logits, dim=0).numpy().astype(np.float32)
    hybrid = engine.postprocess(probs, probs[1])
    assert set(np.unique(hybrid)) == {0, 1, 2, 3}

    assert not np.array_equal(evaluate.postprocess_probs(probs[None].copy(), cfg)[0], hybrid)
    set_irf_min_region_size(cfg, cfg.HYBRID_IRF_MIN_REGION_SIZE)
    np.testing.assert_array_equal(evaluate.postprocess_probs(probs[None].copy(), cfg)[0], hybrid)


def split_confusion(patients, irf_hits):
    """Every patient has 10 IRF pixels, `irf_hits` of them found, and 7 false PED pixels."""
    confusion = PatientConfusion()
    for patient in patients:
        confusion.counts[patient] = np.array(
            [[100, 0, 0, 7], [10 - irf_hits, irf_hits, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    return confusion


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_report_names_split_and_marks_absent_fluids(tmp_path):
    models = {"base": split_confusion(TEST_PATIENTS, 5), "hybrid": split_confusion(TEST_PATIENTS, 10)}
    assert write_report(models, tmp_path) == "test"

    patients = read_rows(tmp_path / "patients_test.csv")
    assert len(patients) == 2 * len(TEST_PATIENTS)
    assert {(r["split"], r["PED"], r["PED px if absent"], r["IRF px if absent"]) for r in patients} == {("test", "", "7", "")}

    scanners = {(r["scanner"], r["model"], r["metric"]): r for r in read_rows(tmp_path / "scanners_test.csv")}
    assert float(scanners["Cirrus", "base", "IRF"]["mean_dice"]) == pytest.approx(10 / 15)
    assert scanners["Cirrus", "base", "IRF"]["patients"] == "3"
    assert scanners["Spectralis", "hybrid", "PED"]["mean_dice"] == "none in data"
    assert scanners["Spectralis", "hybrid", "PED"]["patients"] == "0"

    (bootstrap,) = read_rows(tmp_path / "bootstrap_test.csv")
    assert (bootstrap["reference"], bootstrap["model"], bootstrap["n"]) == ("base", "hybrid", "7")
    assert float(bootstrap["delta"]) == pytest.approx(20 / 27 - 10 / 22)

    markdown = (tmp_path / "report_test.md").read_text()
    assert "test split" in markdown and "none in data" in markdown


def test_report_rejects_incomplete_or_mixed_splits(tmp_path):
    test = split_confusion(TEST_PATIENTS, 5)
    with pytest.raises(ValueError, match="complete"):
        write_report({"a": test, "b": split_confusion(TEST_PATIENTS[1:], 5)}, tmp_path)
    val = split_confusion(load_splits(Config().SPLIT_DIR)[1], 5)
    with pytest.raises(ValueError, match="different splits"):
        write_report({"a": test, "b": val}, tmp_path)


def test_predict_and_report_commands(synthetic_split, monkeypatch, tmp_path):
    config = tmp_path / "small.yaml"
    config.write_text(yaml.safe_dump({"ARCH": "retfound", "AUG_SIZE": [64, 64], "DEVICE_OVERRIDE": "cpu"}))
    monkeypatch.setattr(evaluate_patients, "build_processor", lambda cfg: stub_processor)
    monkeypatch.setattr(evaluate_patients, "load_2d_model", lambda *args, **kwargs: StubModel())
    monkeypatch.setattr(evaluate_patients, "load_config", lambda path: Config(**yaml.safe_load(config.read_text())))
    monkeypatch.setattr(evaluate_patients, "load_splits", lambda path: ([], [], TEST_PATIENTS[:3]))

    outputs = [tmp_path / "a", tmp_path / "b"]
    for output, extra in zip(outputs, ([], ["--irf-min-region-size", "12"])):
        monkeypatch.setattr("sys.argv", ["evaluate_patients", "predict", "--config", str(config), "--weights", "w.pth",
                                         "--split", "test", "--output", str(output), *extra])
        evaluate_patients.main()
    saved = yaml.safe_load((outputs[1] / "config.yaml").read_text())
    assert saved["CLASS_MIN_REGION_SIZES"] == {1: 12, 2: 80, 3: 80}

    monkeypatch.setattr("sys.argv", ["evaluate_patients", "report", "--output", str(tmp_path / "report"), "--counts",
                                     *(f"{o.name}={o / 'patient_counts.csv'}" for o in outputs)])
    evaluate_patients.main()
    (bootstrap,) = read_rows(tmp_path / "report" / "bootstrap_test.csv")
    assert (bootstrap["reference"], bootstrap["model"], bootstrap["n"]) == ("a", "b", "3")
