import os
import sys
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from UI.app import app


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_api_metadata_returns_exact_match_counts(client):
    res = client.get("/api/metadata")
    assert res.status_code == 200
    data = res.get_json()
    assert "Round of 32" in data["stages"]
    ov = data["db_overview"]
    assert ov["total_matches"] == 1068
    assert ov["historical_matches"] == 964
    assert ov["wc2026_matches"] == 104


def test_api_predict_valid_and_invalid_inputs(client):
    ok = client.post(
        "/api/predict",
        json={
            "team1": "Spain",
            "team2": "Argentina",
            "stage": "Final",
            "world_cup_year": 2026,
            "save_to_db": False,
        },
    )
    assert ok.status_code == 200
    payload = ok.get_json()
    assert payload["team1"] == "Spain"
    assert payload["team2"] == "Argentina"

    # Cùng 1 đội -> 400
    same = client.post("/api/predict", json={"team1": "Brazil", "team2": "Brazil"})
    assert same.status_code == 400

    # Đội không tồn tại -> 400
    unknown = client.post("/api/predict", json={"team1": "Mars United", "team2": "Brazil"})
    assert unknown.status_code == 400

    # Thiếu tham số -> 400
    missing = client.post("/api/predict", json={"team1": "Brazil"})
    assert missing.status_code == 400


def test_api_simulate_tournament_48_teams_104_matches(client):
    res = client.post("/api/simulate_tournament", json={"mode": "ai"})
    assert res.status_code == 200
    data = res.get_json()

    assert len(data["groups"]) == 12
    q_sum = data["qualified_summary"]
    assert q_sum["total_qualified"] == 32
    assert q_sum["group_winners"] == 12
    assert q_sum["group_runners_up"] == 12
    assert q_sum["best_third_placed"] == 8

    ko = data["knockout"]
    assert len(ko["r32"]) == 16
    assert len(ko["r16"]) == 8
    assert len(ko["qf"]) == 4
    assert len(ko["sf"]) == 2
    assert ko["third_place"]["stage"] == "Third Place Play-off"
    assert ko["final"]["stage"] == "Final"

    # Đảm bảo đủ 32 đội khác nhau ở Vòng 1/16 (Round of 32)
    r32_teams = []
    for m in ko["r32"]:
        r32_teams.extend([m["team1"], m["team2"]])
    assert len(r32_teams) == 32
    assert len(set(r32_teams)) == 32

    summary = data["summary"]
    assert summary["group_matches"] == 72
    assert summary["knockout_matches"] == 32
    assert summary["total_matches"] == 104

    comp = data["actual_2026_comparison"]
    assert comp["actual_champion"] == "Spain"
    assert comp["actual_runner_up"] == "Argentina"


def test_api_agent_chat_and_validation(client):
    res = client.post(
        "/api/agent/chat",
        json={"message": "Dự đoán Argentina vs France"},
    )
    assert res.status_code == 200
    data = res.get_json()
    assert "reply" in data
    assert "Argentina" in data["reply"]
    assert "predict_worldcup_match" in data["tools_called"]

    empty_res = client.post("/api/agent/chat", json={"message": "   "})
    assert empty_res.status_code == 400
