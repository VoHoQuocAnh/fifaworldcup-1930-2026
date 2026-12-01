import os
import sys
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Models.preprocessor import (
    FootballFeatureEngineer,
    canonicalize_team_name,
    clean_fifa_dataframe,
    compute_chronological_features,
    is_team_host,
)


def test_clean_fifa_dataframe_reconstructs_scores_and_removes_walkover():
    raw = pd.DataFrame(
        [
            {
                "match_id": 1,
                "world_cup_year": 1938,
                "team1": "Sweden",
                "team2": "Austria",
                "fulltime_score_team1": np.nan,
                "fulltime_score_team2": np.nan,
                "extra_time_score_team1": np.nan,
                "extra_time_score_team2": np.nan,
                "result_method": "Walkover",
                "winner": "Sweden",
                "total_goals_team1": 0,
                "total_goals_team2": 0,
            },
            {
                "match_id": 2,
                "world_cup_year": 1954,
                "team1": "United States",
                "team2": "Côte d'Ivoire",
                "fulltime_score_team1": 2.0,
                "fulltime_score_team2": 2.0,
                "extra_time_score_team1": 3.0,
                "extra_time_score_team2": 2.0,
                "result_method": "Extra Time",
                "winner": "United States",
                "total_goals_team1": 0,
                "total_goals_team2": 0,
            },
        ]
    )
    cleaned = clean_fifa_dataframe(raw)
    assert len(cleaned) == 1
    row = cleaned.iloc[0]
    assert row["team1"] == "USA"
    assert row["team2"] == "Ivory Coast"
    assert row["total_goals_team1"] == 3
    assert row["total_goals_team2"] == 2
    assert row["group"] == "Knockout"


def test_chronological_features_have_zero_future_or_target_leakage():
    base_matches = pd.DataFrame(
        [
            {
                "match_id": 1,
                "world_cup_year": 2018,
                "date": "2018-06-15",
                "stage": "Group Stage",
                "group": "Group A",
                "host_country": "Russia",
                "team1": "Brazil",
                "team2": "Switzerland",
                "total_goals_team1": 2,
                "total_goals_team2": 0,
            },
            {
                "match_id": 2,
                "world_cup_year": 2018,
                "date": "2018-06-22",
                "stage": "Group Stage",
                "group": "Group A",
                "host_country": "Russia",
                "team1": "Brazil",
                "team2": "Costa Rica",
                "total_goals_team1": 1,
                "total_goals_team2": 0,
            },
            {
                "match_id": 3,
                "world_cup_year": 2022,
                "date": "2022-11-24",
                "stage": "Group Stage",
                "group": "Group G",
                "host_country": "Qatar",
                "team1": "Brazil",
                "team2": "Serbia",
                "total_goals_team1": 3,
                "total_goals_team2": 0,
            },
        ]
    )
    feat_a, _ = compute_chronological_features(base_matches)

    # Đảo ngược hoàn toàn kết quả trận thứ 2 và trận thứ 3 -> đặc trưng trước trận 2 KHÔNG ĐƯỢC ĐỔI
    altered = base_matches.copy()
    altered.loc[1, "total_goals_team1"] = 0
    altered.loc[1, "total_goals_team2"] = 5
    altered.loc[2, "total_goals_team1"] = 0
    altered.loc[2, "total_goals_team2"] = 4
    feat_b, _ = compute_chronological_features(altered)

    cols_to_check = ["team1_elo", "team1_win_rate", "team1_form5", "team1_avg_gf"]
    for c in cols_to_check:
        assert feat_a.loc[0, c] == feat_b.loc[0, c]
        assert feat_a.loc[1, c] == feat_b.loc[1, c]

    # Nhưng đến trận thứ 3 (sau trận 2), Elo của Brazil phải giảm khi thua đậm trận 2
    assert feat_b.loc[2, "team1_elo"] < feat_a.loc[2, "team1_elo"]


def test_oof_feature_engineer_prevents_self_target_leakage():
    raw_x = pd.DataFrame(
        [
            {"world_cup_year": 2018, "team1": "TeamA", "team2": "TeamB", "stage": "Group Stage", "group": "Group A", "host_country": "Russia", "stadium": "S1"},
            {"world_cup_year": 2018, "team1": "TeamC", "team2": "TeamD", "stage": "Group Stage", "group": "Group B", "host_country": "Russia", "stadium": "S2"},
            {"world_cup_year": 2018, "team1": "TeamE", "team2": "TeamF", "stage": "Group Stage", "group": "Group C", "host_country": "Russia", "stadium": "S3"},
            {"world_cup_year": 2018, "team1": "TeamG", "team2": "TeamH", "stage": "Group Stage", "group": "Group D", "host_country": "Russia", "stadium": "S4"},
            {"world_cup_year": 2018, "team1": "TeamI", "team2": "TeamJ", "stage": "Group Stage", "group": "Group E", "host_country": "Russia", "stadium": "S5"},
        ]
    )
    y1 = np.array([2, 0, 1, 2, 0])
    y2 = np.array([0, 0, 1, 2, 0])  # Chỉ đổi nhãn mẫu đầu tiên (TeamA từ Thắng sang Thua)

    fe1 = FootballFeatureEngineer(n_splits=5)
    out1 = fe1.fit_transform(raw_x, y1)

    fe2 = FootballFeatureEngineer(n_splits=5)
    out2 = fe2.fit_transform(raw_x, y2)

    # Vì TeamA chỉ xuất hiện ở mẫu 0, OOF đảm bảo đặc trưng của mẫu 0 không bị rò rỉ từ chính y[0]
    assert out1.loc[0, "team1_win_rate"] == out2.loc[0, "team1_win_rate"]
    assert out1.loc[0, "team1_elo"] == out2.loc[0, "team1_elo"]


def test_host_country_aliases():
    assert canonicalize_team_name("United States") == "USA"
    assert is_team_host("USA", "Canada, Mexico, United States") == 1
    assert is_team_host("Mexico", "Canada, Mexico, United States") == 1
    assert is_team_host("Brazil", "Canada, Mexico, United States") == 0
