import numpy as np
import pytest
import yaml
from scipy.special import expit, logit

from octseg.config import CONFIG_DIR, Config, load_config
from octseg.expert_fusion import (
    LogitHistogram, OverlapStats, PlattScaling, calibrate_experts, clean_volume, fuse, fusion_scores,
)
from octseg.splits import write_splits

IDENTITY = {c: PlattScaling(1.0, 0.0) for c in (1, 2, 3)}


def _pixels(*probabilities):
    """Expert logit maps [3, 1, N] from N (IRF, SRF, PED) probability triples."""
    return logit(np.array(probabilities, dtype=np.float64).T[:, None, :])


@pytest.fixture
def split_dir(tmp_path):
    write_splits(tmp_path, ["Cirrus_1"], ["Cirrus_2", "Topcon_3"], ["Cirrus_4"])
    return tmp_path


def _slices(patients):
    """Slices whose true fluid probability is sigmoid(0.5 * logit - 1) for every expert."""
    rng = np.random.default_rng(0)
    for patient in patients:
        logits = rng.normal(0.0, 3.0, size=(3, 256, 256))
        gt = np.zeros((256, 256), dtype=np.uint8)
        for c in (1, 2, 3):
            stripe = np.arange(256) % 3 == c - 1
            positive = rng.random((256, 256)) < expit(0.5 * logits[c - 1] - 1.0)
            gt[positive & stripe] = c
            logits[c - 1][:, ~stripe] = -40.0
        yield patient, logits, gt


def test_platt_scaling_recovers_known_scale_and_shift():
    x = np.linspace(-8.0, 4.0, 4001)
    weight = np.full(x.shape, 1_000_000)
    positive = np.round(weight * expit(0.6 * x - 1.5)).astype(np.int64)
    histogram = LogitHistogram()
    bins = ((x + histogram.LIMIT) / histogram.WIDTH).astype(np.int64)
    np.add.at(histogram.counts[1], bins, positive)
    np.add.at(histogram.counts[0], bins, weight - positive)

    scaling = histogram.platt_scaling()

    assert scaling.a == pytest.approx(0.6, abs=5e-3)
    assert scaling.b == pytest.approx(-1.5, abs=5e-3)
    assert histogram.nll(scaling) < histogram.nll(PlattScaling(1.0, 0.0))
    assert histogram.ece(scaling) < 2e-3 < histogram.ece(PlattScaling(1.0, 0.0))


def test_platt_scaling_handles_rare_fluid():
    rng = np.random.default_rng(1)
    logits = rng.normal(-6.0, 2.5, size=2_000_000)
    positive = rng.random(logits.shape) < expit(0.8 * logits - 2.0)
    histogram = LogitHistogram()
    histogram.update(logits, positive)

    scaling = histogram.platt_scaling()

    assert positive.mean() < 0.02
    assert scaling.a == pytest.approx(0.8, abs=0.05)
    assert scaling.b == pytest.approx(-2.0, abs=0.05)


def test_platt_slope_stays_positive_for_an_inverted_expert():
    rng = np.random.default_rng(2)
    logits = rng.normal(0.0, 2.0, size=50_000)
    histogram = LogitHistogram()
    histogram.update(logits, rng.random(logits.shape) < expit(-logits))
    assert histogram.platt_scaling().a > 0


def test_platt_scaling_needs_both_labels():
    histogram = LogitHistogram()
    histogram.update(np.zeros(4), np.zeros(4, dtype=bool))
    with pytest.raises(ValueError, match="both fluid and background"):
        histogram.platt_scaling()


def test_calibrate_experts_reports_every_expert(split_dir):
    report = calibrate_experts(_slices(["Cirrus_2", "Topcon_3"]), split_dir)
    assert set(report) == {1, 2, 3}
    for values in report.values():
        assert values["n_pixels"] == 2 * 256 * 256
        assert values["nll_after"] < values["nll_before"]


@pytest.mark.parametrize("patient", ["Cirrus_4", "Cirrus_1"])
def test_calibration_rejects_patients_outside_validation(split_dir, patient):
    with pytest.raises(ValueError, match="restricted to validation"):
        calibrate_experts(_slices(["Cirrus_2", "Topcon_3", patient]), split_dir)


def test_calibration_rejects_a_test_patient_listed_in_validation(tmp_path):
    write_splits(tmp_path, ["Cirrus_1"], ["Cirrus_2", "Cirrus_4"], ["Cirrus_4"])
    with pytest.raises(ValueError, match="restricted to validation"):
        calibrate_experts(_slices(["Cirrus_2", "Cirrus_4"]), tmp_path)


def test_calibration_needs_all_validation_patients(split_dir):
    with pytest.raises(ValueError, match="missing"):
        calibrate_experts(_slices(["Cirrus_2"]), split_dir)


def test_overlap_goes_to_the_highest_confidence():
    logits = _pixels((0.6, 0.9, 0.7), (0.8, 0.55, 0.6), (0.1, 0.6, 0.95))
    assert fuse(fusion_scores("calibrated", logits, IDENTITY)).tolist() == [[2, 1, 3]]


def test_raw_and_calibrated_pick_different_winners():
    logits = _pixels((0.9, 0.8, 0.1))
    scalings = {1: PlattScaling(1.0, -1.5), 2: PlattScaling(1.0, 0.5), 3: PlattScaling(1.0, 0.0)}
    assert fuse(fusion_scores("raw", logits, scalings)).item() == 1
    assert fuse(fusion_scores("calibrated", logits, scalings)).item() == 2


def test_background_only_when_every_score_is_below_half():
    scores = np.array([[[0.49, 0.5]], [[0.49, 0.1]], [[0.49, 0.1]]])
    assert fuse(scores).tolist() == [[0, 1]]


def test_ties_go_to_the_lowest_class_id():
    scores = np.array([[[0.7, 0.2, 0.7]], [[0.7, 0.8, 0.1]], [[0.7, 0.8, 0.7]]])
    assert fuse(scores).tolist() == [[1, 2, 1]]


def test_base_average_weights_base_and_calibrated_expert_equally():
    logits = _pixels((0.2, 0.7, 0.1), (0.3, 0.4, 0.1))
    base = np.array([[0.05, 0.4], [0.9, 0.5], [0.05, 0.1], [0.0, 0.0]])[:, None, :]
    scores = fusion_scores("base_average", logits, IDENTITY, base)
    assert scores[0, 0, 0] == pytest.approx(0.55)
    assert scores[1, 0, 0] == pytest.approx(0.375)
    assert fuse(scores).tolist() == [[1, 0]]


def test_overlap_stats_count_contested_pixels_and_winners():
    scores = np.array([[[0.6, 0.9, 0.1, 0.1]], [[0.8, 0.1, 0.1, 0.1]], [[0.7, 0.1, 0.6, 0.1]]])
    stats = OverlapStats()
    stats.update(scores, fuse(scores))
    assert stats.compute() == {
        "fluid_pixels": 3, "contested_pixels": 1, "contested_share": pytest.approx(1 / 3),
        "contested_wins": {1: 0, 2: 1, 3: 0},
    }


def test_clean_volume_applies_test26_sizes_and_volumetric_filter():
    cfg = load_config(CONFIG_DIR / "three_experts.yaml")
    masks = np.zeros((3, 64, 64), dtype=np.uint8)
    masks[:2, 2:6, 2:6] = 1
    masks[:2, 2:10, 20:28] = 2
    masks[:2, 20:30, 2:12] = 3
    masks[2, 40:60, 40:60] = 2

    cleaned = clean_volume(masks, cfg)

    assert (cleaned[:2, 2:6, 2:6] == 1).all()
    assert not (cleaned == 2).any()
    assert (cleaned[:2, 20:30, 2:12] == 3).all()


def test_calibration_file_round_trip(tmp_path):
    from octseg.evaluate_experts import load_calibration

    path = tmp_path / "calibration.yaml"
    path.write_text(yaml.safe_dump({"split": "val", "experts": {c: {"a": 0.5 * c, "b": -c} for c in (1, 2, 3)}}))
    assert load_calibration(path)[2] == PlattScaling(1.0, -2)


WEIGHTS = ["--irf-weights", "i.pth", "--srf-weights", "s.pth", "--ped-weights", "p.pth"]


@pytest.mark.parametrize("argv", [
    ["calibrate", *WEIGHTS, "--split", "test"],
    ["evaluate", *WEIGHTS, "--split", "test", "--calibration", "c.yaml", "--mode", "base_average"],
    ["evaluate", *WEIGHTS, "--split", "test", "--calibration", "c.yaml", "--mode", "raw", "--base-weights", "b.pth"],
])
def test_cli_rejects_invalid_combinations(argv):
    from octseg.evaluate_experts import parse_args

    with pytest.raises(SystemExit):
        parse_args(argv)


@pytest.mark.parametrize("override, message", [
    ({"USE_25D": False}, "USE_25D"),
    ({"NEIGHBOR_OFFSET": 0}, "NEIGHBOR_OFFSET"),
    ({"TARGET_CLASS": 1}, "TARGET_CLASS"),
])
def test_mismatched_expert_is_rejected(override, message):
    from octseg.evaluate_experts import check_experts

    cfgs = {c: Config(NUM_LABELS=2, TARGET_CLASS=c) for c in (1, 2, 3)}
    check_experts(Config(), cfgs)
    cfgs[2] = Config(**{"NUM_LABELS": 2, "TARGET_CLASS": 2, **override})
    with pytest.raises(ValueError, match=message):
        check_experts(Config(), cfgs)
