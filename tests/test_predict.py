import os
import sys
import warnings
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Models.version_check import SCHEMA_VERSION, check_model_compatibility, get_runtime_versions
from predict import predict_batch_matches, predict_match


def test_predict_match_output_schema_and_local_shap():
    res = predict_match(
        team1="Argentina",
        team2="France",
        world_cup_year=2026,
        stage="Final",
    )
    assert res["team1"] == "Argentina"
    assert res["team2"] == "France"
    assert res["prediction_code"] in (0, 1, 2)

    probs = res["probabilities"]
    total_prob = probs["team1_win"] + probs["draw"] + probs["team2_win"]
    assert 99.5 <= total_prob <= 100.5

    assert len(res["poisson_scorelines"]["matrix"]) == 5
    assert len(res["poisson_scorelines"]["matrix"][0]) == 5

    xai = res["explainable_ai"]
    assert "local_shap" in xai
    assert "global_feature_importances" in xai
    assert len(xai["local_shap"]) > 0
    assert xai["penalty_shootout"]["enabled"] is True


def test_predict_match_symmetry_on_neutral_venue():
    fwd = predict_match(
        team1="Spain",
        team2="Germany",
        world_cup_year=2026,
        stage="Quarter-final",
        host_country="Canada, Mexico, United States",
    )
    rev = predict_match(
        team1="Germany",
        team2="Spain",
        world_cup_year=2026,
        stage="Quarter-final",
        host_country="Canada, Mexico, United States",
    )
    assert abs(fwd["probabilities"]["team1_win"] - rev["probabilities"]["team2_win"]) <= 0.2
    assert abs(fwd["probabilities"]["draw"] - rev["probabilities"]["draw"]) <= 0.2


def test_predict_match_invalid_and_missing_inputs():
    with pytest.raises(ValueError, match="không tìm thấy|Không tìm thấy"):
        predict_match(team1="Atlantis Wakanda FC", team2="Brazil")

    with pytest.raises(ValueError, match="trống"):
        predict_match(team1="", team2="France")

    with pytest.raises(ValueError, match="khác nhau"):
        predict_match(team1="Brazil", team2="Brazil")


def test_predict_match_alias_and_fuzzy_resolution():
    # "United States" -> "USA" và viết thường "france" -> "France"
    res = predict_match(team1="United States", team2="france")
    assert res["team1"] == "USA"
    assert res["team2"] == "France"
    assert res["stage"] == "Group Stage"


def test_batch_prediction_handles_round_of_32_knockout():
    specs = [
        {"team1": "Spain", "team2": "Morocco", "stage": "Round of 32", "world_cup_year": 2026},
        {"team1": "Brazil", "team2": "Japan", "stage": "Group Stage", "world_cup_year": 2026},
    ]
    out = predict_batch_matches(specs, monte_carlo=False)
    assert len(out) == 2
    # Ở vòng Knockout (Round of 32), không bao giờ kết thúc với winner == "Draw"
    assert out[0]["winner"] in ("Spain", "Morocco")


def test_version_compatibility_checker():
    curr = get_runtime_versions()
    ok_report = check_model_compatibility({"runtime_versions": curr})
    assert ok_report["compatible"] is True
    assert ok_report["warnings"] == []

    fake_old = dict(curr)
    fake_old["scikit_learn"] = "0.99.0"
    fake_old["schema_version"] = "1.0.0"
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        mismatch_report = check_model_compatibility({"runtime_versions": fake_old})
    assert mismatch_report["compatible"] is False
    assert len(mismatch_report["warnings"]) >= 2
    assert SCHEMA_VERSION == "2.0.0"
