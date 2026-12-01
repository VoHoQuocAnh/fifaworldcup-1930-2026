import os
import sys
from collections import defaultdict
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from Models.preprocessor import canonicalize_team_name
from Models.version_check import check_model_compatibility
from predict import load_resources, predict_batch_matches, predict_match
from UI.agent_service import AGENT_TOOLS, GEMINI_MODEL, chat_with_agent
from UI.database import (
    delete_prediction,
    get_connection,
    get_db_overview,
    get_prediction_history,
    get_team_summary,
    init_db,
    save_prediction_to_db,
)

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
    static_folder=os.path.join(os.path.dirname(__file__), "static"),
)

TEAM_ISO_CODES = {
    "Algeria": "dz",
    "Angola": "ao",
    "Argentina": "ar",
    "Australia": "au",
    "Austria": "at",
    "Belgium": "be",
    "Bolivia": "bo",
    "Bosnia & Herzegovina": "ba",
    "Bosnia and Herzegovina": "ba",
    "Brazil": "br",
    "Bulgaria": "bg",
    "Cameroon": "cm",
    "Canada": "ca",
    "Cape Verde": "cv",
    "Chile": "cl",
    "China": "cn",
    "China PR": "cn",
    "Colombia": "co",
    "Costa Rica": "cr",
    "Croatia": "hr",
    "Cuba": "cu",
    "Curaçao": "cw",
    "Czech Republic": "cz",
    "Czechoslovakia": "cz",
    "Denmark": "dk",
    "DR Congo": "cd",
    "Dutch East Indies": "id",
    "Indonesia": "id",
    "East Germany": "de",
    "Ecuador": "ec",
    "Egypt": "eg",
    "El Salvador": "sv",
    "England": "gb-eng",
    "France": "fr",
    "Germany": "de",
    "West Germany": "de",
    "Ghana": "gh",
    "Greece": "gr",
    "Haiti": "ht",
    "Honduras": "hn",
    "Hungary": "hu",
    "Iceland": "is",
    "Iran": "ir",
    "Iraq": "iq",
    "Ireland": "ie",
    "Republic of Ireland": "ie",
    "Israel": "il",
    "Italy": "it",
    "Ivory Coast": "ci",
    "Jamaica": "jm",
    "Japan": "jp",
    "Jordan": "jo",
    "Kuwait": "kw",
    "Mexico": "mx",
    "Morocco": "ma",
    "Netherlands": "nl",
    "New Zealand": "nz",
    "Nigeria": "ng",
    "North Korea": "kp",
    "Northern Ireland": "gb-nir",
    "Norway": "no",
    "Panama": "pa",
    "Paraguay": "py",
    "Peru": "pe",
    "Poland": "pl",
    "Portugal": "pt",
    "Qatar": "qa",
    "Romania": "ro",
    "Russia": "ru",
    "Soviet Union": "ru",
    "Saudi Arabia": "sa",
    "Scotland": "gb-sct",
    "Senegal": "sn",
    "Serbia": "rs",
    "Serbia and Montenegro": "rs",
    "Yugoslavia": "rs",
    "Slovakia": "sk",
    "Slovenia": "si",
    "South Africa": "za",
    "South Korea": "kr",
    "Spain": "es",
    "Sweden": "se",
    "Switzerland": "ch",
    "Togo": "tg",
    "Trinidad and Tobago": "tt",
    "Tunisia": "tn",
    "Turkey": "tr",
    "UAE": "ae",
    "United Arab Emirates": "ae",
    "Ukraine": "ua",
    "United States": "us",
    "USA": "us",
    "Uruguay": "uy",
    "Uzbekistan": "uz",
    "Wales": "gb-wls",
    "Zaire": "cd",
}

# Cấu trúc 12 bảng đấu (48 đội) FIFA World Cup 2026
WC2026_GROUPS = [
    {
        "group": "A",
        "side": "left",
        "color": "#00d66c",
        "text_dark": False,
        "teams": [
            {"name": "Mexico", "display": "MEXICO"},
            {"name": "South Africa", "display": "SOUTH AFRICA"},
            {"name": "South Korea", "display": "KOREA REPUBLIC"},
            {"name": "Czech Republic", "display": "CZECHIA"},
        ],
    },
    {
        "group": "B",
        "side": "left",
        "color": "#ee1d36",
        "text_dark": False,
        "teams": [
            {"name": "Canada", "display": "CANADA"},
            {"name": "Bosnia & Herzegovina", "display": "BOSNIA AND HERZEGOVINA"},
            {"name": "Qatar", "display": "QATAR"},
            {"name": "Switzerland", "display": "SWITZERLAND"},
        ],
    },
    {
        "group": "C",
        "side": "left",
        "color": "#ff8a00",
        "text_dark": False,
        "teams": [
            {"name": "Brazil", "display": "BRAZIL"},
            {"name": "Morocco", "display": "MOROCCO"},
            {"name": "Haiti", "display": "HAITI"},
            {"name": "Scotland", "display": "SCOTLAND"},
        ],
    },
    {
        "group": "D",
        "side": "left",
        "color": "#1d5bff",
        "text_dark": False,
        "teams": [
            {"name": "USA", "display": "USA"},
            {"name": "Paraguay", "display": "PARAGUAY"},
            {"name": "Australia", "display": "AUSTRALIA"},
            {"name": "Turkey", "display": "TÜRKIYE"},
        ],
    },
    {
        "group": "E",
        "side": "left",
        "color": "#5e17eb",
        "text_dark": False,
        "teams": [
            {"name": "Germany", "display": "GERMANY"},
            {"name": "Curaçao", "display": "CURAÇAO"},
            {"name": "Ivory Coast", "display": "CÔTE D'IVOIRE"},
            {"name": "Ecuador", "display": "ECUADOR"},
        ],
    },
    {
        "group": "F",
        "side": "left",
        "color": "#b8ff01",
        "text_dark": True,
        "teams": [
            {"name": "Netherlands", "display": "NETHERLANDS"},
            {"name": "Japan", "display": "JAPAN"},
            {"name": "Sweden", "display": "SWEDEN"},
            {"name": "Tunisia", "display": "TUNISIA"},
        ],
    },
    {
        "group": "G",
        "side": "right",
        "color": "#f25c93",
        "text_dark": False,
        "teams": [
            {"name": "Belgium", "display": "BELGIUM"},
            {"name": "Egypt", "display": "EGYPT"},
            {"name": "Iran", "display": "IR IRAN"},
            {"name": "New Zealand", "display": "NEW ZEALAND"},
        ],
    },
    {
        "group": "H",
        "side": "right",
        "color": "#4ae8c2",
        "text_dark": True,
        "teams": [
            {"name": "Spain", "display": "SPAIN"},
            {"name": "Cape Verde", "display": "CABO VERDE"},
            {"name": "Saudi Arabia", "display": "SAUDI ARABIA"},
            {"name": "Uruguay", "display": "URUGUAY"},
        ],
    },
    {
        "group": "I",
        "side": "right",
        "color": "#9b30ff",
        "text_dark": False,
        "teams": [
            {"name": "France", "display": "FRANCE"},
            {"name": "Senegal", "display": "SENEGAL"},
            {"name": "Iraq", "display": "IRAQ"},
            {"name": "Norway", "display": "NORWAY"},
        ],
    },
    {
        "group": "J",
        "side": "right",
        "color": "#2f6e7e",
        "text_dark": False,
        "teams": [
            {"name": "Argentina", "display": "ARGENTINA"},
            {"name": "Algeria", "display": "ALGERIA"},
            {"name": "Austria", "display": "AUSTRIA"},
            {"name": "Jordan", "display": "JORDAN"},
        ],
    },
    {
        "group": "K",
        "side": "right",
        "color": "#ff4500",
        "text_dark": False,
        "teams": [
            {"name": "Portugal", "display": "PORTUGAL"},
            {"name": "DR Congo", "display": "CONGO DR"},
            {"name": "Uzbekistan", "display": "UZBEKISTAN"},
            {"name": "Colombia", "display": "COLOMBIA"},
        ],
    },
    {
        "group": "L",
        "side": "right",
        "color": "#38b6ff",
        "text_dark": True,
        "teams": [
            {"name": "England", "display": "ENGLAND"},
            {"name": "Croatia", "display": "CROATIA"},
            {"name": "Ghana", "display": "GHANA"},
            {"name": "Panama", "display": "PANAMA"},
        ],
    },
]


def get_flag_url(team_name: str) -> str:
    canon = canonicalize_team_name(team_name)
    code = TEAM_ISO_CODES.get(team_name) or TEAM_ISO_CODES.get(canon, "un")
    return f"https://flagcdn.com/w80/{code}.png"


def ensure_seeded_predictions():
    """Tự động khởi tạo model (nếu mới clone chưa có .pkl) và cơ sở dữ liệu SQLite."""
    best_model_path = os.path.join(BASE_DIR, "saved_models", "best_model.pkl")
    if not os.path.exists(best_model_path):
        from Main import main as train_main

        train_main()

    init_db()
    history = get_prediction_history(limit=5)
    if not history:
        showcase = [
            ("Spain", "Argentina", 2026, "Final", "MetLife Stadium"),
            ("Argentina", "France", 2022, "Final", "Lusail Stadium"),
            ("Brazil", "Morocco", 2026, "Group Stage", "MetLife Stadium"),
        ]
        for t1, t2, yr, stg, std in showcase:
            res = predict_match(
                team1=t1,
                team2=t2,
                world_cup_year=yr,
                stage=stg,
                stadium=std,
            )
            save_prediction_to_db(res)


ensure_seeded_predictions()


def _sort_group_standings_fifa(
    teams_dict: dict[str, dict], group_matches: list[dict]
) -> list[dict]:
    """
    Sắp xếp bảng xếp hạng Vòng bảng theo đúng tiêu chí tie-break của FIFA:
      1. Điểm số tổng (pts)
      2. Hiệu số bàn thắng bại tổng (gd)
      3. Tổng số bàn thắng ghi được (gf)
      4. Kết quả đối đầu trực tiếp giữa các đội bằng điểm (h2h_pts, h2h_gd, h2h_gf)
      5. Chỉ số bàn thắng kỳ vọng tích lũy (xg_total)
    """
    by_pts = defaultdict(list)
    for t_name, row in teams_dict.items():
        by_pts[row["pts"]].append(t_name)

    h2h_stats = {t: {"pts": 0, "gd": 0, "gf": 0} for t in teams_dict}
    for pts_val, tied_teams in by_pts.items():
        if len(tied_teams) <= 1:
            continue
        tied_set = set(tied_teams)
        for m in group_matches:
            a, b = m["team1"], m["team2"]
            if a in tied_set and b in tied_set:
                sa, sb = int(m["score1"]), int(m["score2"])
                h2h_stats[a]["gf"] += sa
                h2h_stats[b]["gf"] += sb
                h2h_stats[a]["gd"] += sa - sb
                h2h_stats[b]["gd"] += sb - sa
                if sa > sb:
                    h2h_stats[a]["pts"] += 3
                elif sb > sa:
                    h2h_stats[b]["pts"] += 3
                else:
                    h2h_stats[a]["pts"] += 1
                    h2h_stats[b]["pts"] += 1

    table = list(teams_dict.values())
    table.sort(
        key=lambda x: (
            x["pts"],
            x["gd"],
            x["gf"],
            h2h_stats[x["team"]]["pts"],
            h2h_stats[x["team"]]["gd"],
            h2h_stats[x["team"]]["gf"],
            x["xg_total"],
        ),
        reverse=True,
    )
    return table


def _assign_best_thirds_to_winners(
    winner_groups: list[str], best_thirds: list[dict]
) -> list[dict]:
    """
    Ghép 8 đội Hạng 3 xuất sắc nhất gặp 8 đội Nhất bảng sao cho không có đội Hạng 3 nào
    gặp lại đội Nhất của chính bảng mình ở Vòng 1/16 (Round of 32).
    """
    used = [False] * len(best_thirds)
    assigned: list[dict | None] = [None] * len(winner_groups)

    def _backtrack(idx: int) -> bool:
        if idx == len(winner_groups):
            return True
        w_grp = winner_groups[idx]
        for j, cand in enumerate(best_thirds):
            if not used[j] and cand["group"] != w_grp:
                used[j] = True
                assigned[idx] = cand
                if _backtrack(idx + 1):
                    return True
                used[j] = False
                assigned[idx] = None
        return False

    if not _backtrack(0):
        # Fallback an toàn nếu cấu hình đặc biệt
        return list(best_thirds)
    return [a for a in assigned if a is not None]


def _build_actual_2026_comparison(
    df,
    bundle: dict,
    sim_champion: str,
    sim_runner_up: str,
    sim_third: str,
    sim_r32_teams: set[str],
    sim_qf_teams: set[str],
    sim_sf_teams: set[str],
) -> dict:
    """Đối chiếu kết quả mô phỏng với kết quả thực tế 104 trận FIFA World Cup 2026."""
    df26 = df[df["world_cup_year"] == 2026].copy()
    if df26.empty:
        return {}

    final_row = df26[df26["stage"] == "Final"].iloc[-1]
    third_row = df26[df26["stage"].str.contains("Third", case=False, na=False)].iloc[-1]

    act_champ = str(final_row["winner"])
    act_runner = (
        str(final_row["team2"])
        if str(final_row["team1"]) == act_champ
        else str(final_row["team1"])
    )
    act_third = str(third_row["winner"])

    r32_df = df26[df26["stage"] == "Round of 32"]
    qf_df = df26[df26["stage"] == "Quarter-final"]
    sf_df = df26[df26["stage"] == "Semi-final"]

    act_r32 = set(r32_df["team1"]).union(set(r32_df["team2"]))
    act_qf = set(qf_df["team1"]).union(set(qf_df["team2"]))
    act_sf = set(sf_df["team1"]).union(set(sf_df["team2"]))

    backtest = bundle.get("backtest_2026", {})
    baseline_26 = bundle.get("baseline_metrics", {}).get("wc_2026", {})

    return {
        "actual_champion": act_champ,
        "actual_champion_flag": get_flag_url(act_champ),
        "actual_runner_up": act_runner,
        "actual_runner_up_flag": get_flag_url(act_runner),
        "actual_third_place": act_third,
        "actual_third_place_flag": get_flag_url(act_third),
        "final_score_actual": f"{final_row['team1']} {int(final_row['total_goals_team1'])} - {int(final_row['total_goals_team2'])} {final_row['team2']}",
        "champion_matched": sim_champion == act_champ,
        "podium_overlap_count": len(
            {sim_champion, sim_runner_up, sim_third}.intersection(
                {act_champ, act_runner, act_third}
            )
        ),
        "r32_overlap": f"{len(sim_r32_teams.intersection(act_r32))}/32",
        "qf_overlap": f"{len(sim_qf_teams.intersection(act_qf))}/8",
        "sf_overlap": f"{len(sim_sf_teams.intersection(act_sf))}/4",
        "out_of_sample_104_accuracy": backtest.get("accuracy"),
        "out_of_sample_104_macro_f1": backtest.get("macro_f1"),
        "out_of_sample_104_log_loss": backtest.get("log_loss"),
        "majority_baseline_2026_accuracy": baseline_26.get("accuracy"),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metadata", methods=["GET"])
def api_metadata():
    _, bundle, df, all_teams = load_resources()
    stages = [
        "Group Stage",
        "Round of 32",
        "Round of 16",
        "Quarter-final",
        "Semi-final",
        "Third Place Play-off",
        "Final",
    ]
    stadiums_2026 = sorted(
        df[df["world_cup_year"] == 2026]["stadium"].dropna().unique().tolist()
    )
    if not stadiums_2026:
        stadiums_2026 = [
            "MetLife Stadium",
            "Estadio Azteca",
            "SoFi Stadium",
            "AT&T Stadium",
        ]

    years = sorted(
        df["world_cup_year"].dropna().unique().astype(int).tolist(), reverse=True
    )
    db_info = get_db_overview()
    compat_info = check_model_compatibility(bundle)

    # Bổ sung thông tin chi tiết về model_metrics (Macro-F1, LogLoss, CV) cho UI
    detailed_metrics = bundle.get("model_metrics", {})
    for m_item in db_info.get("model_metrics", []):
        m_extra = detailed_metrics.get(m_item["model_name"], {})
        m_item["macro_f1"] = m_extra.get("macro_f1")
        m_item["log_loss"] = m_extra.get("log_loss")
        m_item["cv_accuracy_mean"] = m_extra.get("cv_accuracy_mean")

    teams_list = [
        {
            "name": t,
            "iso": TEAM_ISO_CODES.get(t, "un"),
            "flag_url": get_flag_url(t),
        }
        for t in all_teams
    ]

    groups_enriched = []
    for g in WC2026_GROUPS:
        g_copy = dict(g)
        g_copy["teams"] = [
            {
                "name": item["name"],
                "display": item["display"],
                "iso": TEAM_ISO_CODES.get(item["name"], "un"),
                "flag_url": get_flag_url(item["name"]),
            }
            for item in g["teams"]
        ]
        groups_enriched.append(g_copy)

    return jsonify(
        {
            "teams": teams_list,
            "iso_map": TEAM_ISO_CODES,
            "wc2026_groups": groups_enriched,
            "stages": stages,
            "stadiums": stadiums_2026,
            "years": years,
            "best_model_name": bundle.get("best_model_name", "Random Forest"),
            "best_accuracy": bundle.get("best_accuracy", 54.69),
            "baseline_metrics": bundle.get("baseline_metrics", {}),
            "backtest_2026": bundle.get("backtest_2026", {}),
            "compatibility": compat_info,
            "db_overview": db_info,
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Payload JSON không hợp lệ."}), 400

    team1 = str(data.get("team1", "")).strip()
    team2 = str(data.get("team2", "")).strip()
    if not team1 or not team2:
        return jsonify({"error": "Vui lòng truyền đầy đủ team1 và team2."}), 400

    try:
        year = int(data.get("world_cup_year", 2026))
    except (TypeError, ValueError):
        return jsonify({"error": "Tham số world_cup_year phải là số nguyên hợp lệ."}), 400

    if year < 1930 or year > 2100:
        return jsonify({"error": "Năm World Cup phải nằm trong khoảng 1930–2100."}), 400

    stage = str(data.get("stage", "Final")).strip() or "Final"
    group = str(data.get("group", "Group A")).strip() or "Group A"
    host_country = str(
        data.get("host_country", "Canada, Mexico, United States")
    ).strip()
    stadium = str(data.get("stadium", "MetLife Stadium")).strip()
    model_name = data.get("model_name") or None
    save_to_db = bool(data.get("save_to_db", True))

    if team1.lower() == team2.lower():
        return (
            jsonify({"error": "Vui lòng chọn 2 đội tuyển khác nhau để dự đoán!"}),
            400,
        )

    try:
        res = predict_match(
            team1=team1,
            team2=team2,
            world_cup_year=year,
            stage=stage,
            group=group,
            host_country=host_country,
            stadium=stadium,
            model_name=model_name,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if save_to_db:
        save_prediction_to_db(res)

    res["team1_flag_url"] = get_flag_url(res["team1"])
    res["team2_flag_url"] = get_flag_url(res["team2"])
    res["team1_stats"] = get_team_summary(res["team1"])
    res["team2_stats"] = get_team_summary(res["team2"])
    res["history"] = get_prediction_history(limit=15)
    return jsonify(res)


@app.route("/api/agent/status", methods=["GET"])
def api_agent_status():
    has_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    return jsonify(
        {
            "active_engine": GEMINI_MODEL if has_key else "local_fallback",
            "gemini_configured": has_key,
            "tools": [t["name"] for t in AGENT_TOOLS],
        }
    )


@app.route("/api/agent/chat", methods=["POST"])
def api_agent_chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Payload JSON không hợp lệ."}), 400

    message = str(data.get("message", "")).strip()
    prev_id = data.get("previous_interaction_id") or None
    if not message:
        return jsonify({"error": "Vui lòng nhập câu hỏi cho AI Agent."}), 400

    try:
        resp = chat_with_agent(message=message, previous_interaction_id=prev_id)
        return jsonify(resp)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/history", methods=["GET", "DELETE"])
def api_history():
    if request.method == "DELETE":
        delete_prediction(None)
        return jsonify({"status": "cleared", "history": []})
    return jsonify({"history": get_prediction_history(limit=20)})


@app.route("/api/history/<int:pred_id>", methods=["DELETE"])
def api_delete_history_item(pred_id: int):
    delete_prediction(pred_id)
    return jsonify({"status": "deleted", "history": get_prediction_history(limit=20)})


@app.route("/api/matches", methods=["GET"])
def api_matches():
    year = request.args.get("year", type=int)
    team = request.args.get("team", type=str)
    stage = request.args.get("stage", type=str)
    limit = request.args.get("limit", default=30, type=int)

    conn = get_connection()
    cur = conn.cursor()
    query = "SELECT * FROM matches WHERE 1=1"
    params = []
    if year:
        query += " AND world_cup_year = ?"
        params.append(year)
    if team:
        t_canon = canonicalize_team_name(team)
        query += " AND (team1 = ? OR team2 = ?)"
        params.extend([t_canon, t_canon])
    if stage:
        query += " AND stage = ?"
        params.append(stage)

    query += " ORDER BY world_cup_year DESC, match_id DESC LIMIT ?"
    params.append(max(1, min(200, limit)))
    cur.execute(query, params)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()

    for r in rows:
        r["team1_flag_url"] = get_flag_url(r["team1"])
        r["team2_flag_url"] = get_flag_url(r["team2"])
    return jsonify({"matches": rows})


@app.route("/api/simulate_tournament", methods=["POST"])
def api_simulate_tournament():
    """
    Giả lập toàn bộ FIFA World Cup 2026 theo đúng thể thức 48 đội — 104 trận đấu:
      - Vòng Bảng (12 bảng A–L × 6 trận = 72 trận)
      - Chọn 32 đội đi tiếp: 12 đội Nhất bảng + 12 đội Nhì bảng + 8 đội Hạng ba tốt nhất
      - Vòng 1/16 (Round of 32): 16 trận
      - Vòng 1/8 (Round of 16) : 8 trận
      - Tứ kết (Quarter-final) : 4 trận
      - Bán kết (Semi-final)   : 2 trận
      - Tranh Hạng 3           : 1 trận
      - Chung kết (Final)      : 1 trận
      => Tổng cộng: 72 + 32 = 104 trận đấu, kèm đối chiếu kết quả thực tế WC 2026.
    """
    data = request.get_json(silent=True) or {}
    model_name = data.get("model_name") or None
    mode = data.get("mode", "ai")
    monte_carlo = mode == "montecarlo"

    _, bundle, df, _ = load_resources()

    # 1. Tạo danh sách 72 trận vòng bảng (6 trận / bảng × 12 bảng)
    group_specs = []
    group_meta = []
    for g in WC2026_GROUPS:
        g_letter = g["group"]
        t_list = [item["name"] for item in g["teams"]]
        pairs = [
            (t_list[0], t_list[1]),
            (t_list[2], t_list[3]),
            (t_list[0], t_list[2]),
            (t_list[1], t_list[3]),
            (t_list[0], t_list[3]),
            (t_list[1], t_list[2]),
        ]
        for t1, t2 in pairs:
            group_specs.append(
                {
                    "team1": t1,
                    "team2": t2,
                    "stage": "Group Stage",
                    "group": f"Group {g_letter}",
                    "world_cup_year": 2026,
                }
            )
            group_meta.append(g_letter)

    group_preds = predict_batch_matches(
        group_specs, model_name=model_name, monte_carlo=monte_carlo
    )

    # 2. Tính BXH 12 bảng với tie-break chuẩn FIFA
    standings_by_group = {}
    matches_by_group = {g["group"]: [] for g in WC2026_GROUPS}
    raw_group_matches = {g["group"]: [] for g in WC2026_GROUPS}
    total_goals_tournament = 0
    team_goals_counter = {}

    for g in WC2026_GROUPS:
        g_letter = g["group"]
        standings_by_group[g_letter] = {}
        for item in g["teams"]:
            t_name = item["name"]
            standings_by_group[g_letter][t_name] = {
                "team": t_name,
                "display": item["display"],
                "flag_url": get_flag_url(t_name),
                "group": g_letter,
                "played": 0,
                "w": 0,
                "d": 0,
                "l": 0,
                "gf": 0,
                "ga": 0,
                "gd": 0,
                "pts": 0,
                "xg_total": 0.0,
            }

    for idx, res in enumerate(group_preds):
        g_letter = group_meta[idx]
        t1, t2 = res["team1"], res["team2"]
        s1, s2 = int(res["score1"]), int(res["score2"])
        total_goals_tournament += s1 + s2
        team_goals_counter[t1] = team_goals_counter.get(t1, 0) + s1
        team_goals_counter[t2] = team_goals_counter.get(t2, 0) + s2

        st1 = standings_by_group[g_letter][t1]
        st2 = standings_by_group[g_letter][t2]
        st1["played"] += 1
        st2["played"] += 1
        st1["gf"] += s1
        st1["ga"] += s2
        st2["gf"] += s2
        st2["ga"] += s1
        st1["gd"] = st1["gf"] - st1["ga"]
        st2["gd"] = st2["gf"] - st2["ga"]
        st1["xg_total"] = round(st1["xg_total"] + res["xg1"], 2)
        st2["xg_total"] = round(st2["xg_total"] + res["xg2"], 2)

        if s1 > s2:
            st1["w"] += 1
            st1["pts"] += 3
            st2["l"] += 1
        elif s2 > s1:
            st2["w"] += 1
            st2["pts"] += 3
            st1["l"] += 1
        else:
            st1["d"] += 1
            st2["d"] += 1
            st1["pts"] += 1
            st2["pts"] += 1

        raw_group_matches[g_letter].append({"team1": t1, "team2": t2, "score1": s1, "score2": s2})
        matches_by_group[g_letter].append(
            {
                "team1": t1,
                "team2": t2,
                "flag1": get_flag_url(t1),
                "flag2": get_flag_url(t2),
                "score": f"{s1} - {s2}",
                "winner": res["winner"],
            }
        )

    groups_output = []
    group_winners = {}
    group_runners = {}
    third_place_pool = []

    for g in WC2026_GROUPS:
        g_letter = g["group"]
        table = _sort_group_standings_fifa(
            standings_by_group[g_letter], raw_group_matches[g_letter]
        )
        for rank_idx, row in enumerate(table):
            row["rank"] = rank_idx + 1
            # Top 2 mỗi bảng vào thẳng Vòng 1/16 (Round of 32)
            row["qualified"] = rank_idx in (0, 1)
            row["qualify_slot"] = (
                "Top 1" if rank_idx == 0 else ("Top 2" if rank_idx == 1 else "")
            )

        group_winners[g_letter] = table[0]
        group_runners[g_letter] = table[1]
        third_place_pool.append(table[2])

        groups_output.append(
            {
                "group": g_letter,
                "color": g["color"],
                "standings": table,
                "matches": matches_by_group[g_letter],
            }
        )

    # Chọn 8 đội Hạng 3 tốt nhất trong 12 bảng để đủ 32 đội vào Round of 32
    third_place_pool.sort(
        key=lambda x: (x["pts"], x["gd"], x["gf"], x["xg_total"]),
        reverse=True,
    )
    best_thirds = third_place_pool[:8]
    best_third_teams = {r["team"] for r in best_thirds}
    for g_out in groups_output:
        for row in g_out["standings"]:
            if row["team"] in best_third_teams:
                row["qualified"] = True
                row["qualify_slot"] = "Best 3rd"

    # 3. Ghép 16 cặp đấu Vòng 1/16 (Round of 32 — chuẩn FIFA 48 đội, tránh đụng cùng bảng)
    winner_vs_third_groups = ["A", "B", "D", "E", "G", "I", "K", "L"]
    assigned_thirds = _assign_best_thirds_to_winners(winner_vs_third_groups, best_thirds)
    third_for_w = dict(zip(winner_vs_third_groups, assigned_thirds))

    r32_pairings = [
        # Nhánh Trái (8 trận R32 -> 4 trận R16 -> 2 trận QF -> Bán kết 1)
        (group_runners["A"]["team"], group_runners["B"]["team"]),
        (group_winners["C"]["team"], group_runners["F"]["team"]),
        (group_winners["E"]["team"], third_for_w["E"]["team"]),
        (group_winners["F"]["team"], group_runners["C"]["team"]),
        (group_runners["E"]["team"], group_runners["I"]["team"]),
        (group_winners["I"]["team"], third_for_w["I"]["team"]),
        (group_winners["A"]["team"], third_for_w["A"]["team"]),
        (group_winners["L"]["team"], third_for_w["L"]["team"]),
        # Nhánh Phải (8 trận R32 -> 4 trận R16 -> 2 trận QF -> Bán kết 2)
        (group_winners["D"]["team"], third_for_w["D"]["team"]),
        (group_winners["G"]["team"], third_for_w["G"]["team"]),
        (group_runners["K"]["team"], group_runners["L"]["team"]),
        (group_winners["H"]["team"], group_runners["J"]["team"]),
        (group_winners["B"]["team"], third_for_w["B"]["team"]),
        (group_winners["J"]["team"], group_runners["H"]["team"]),
        (group_winners["K"]["team"], third_for_w["K"]["team"]),
        (group_runners["D"]["team"], group_runners["G"]["team"]),
    ]

    def _run_ko_round(pairs, stage_name):
        nonlocal total_goals_tournament
        specs = [
            {
                "team1": p[0],
                "team2": p[1],
                "stage": stage_name,
                "group": "Knockout",
                "world_cup_year": 2026,
            }
            for p in pairs
        ]
        preds = predict_batch_matches(
            specs, model_name=model_name, monte_carlo=monte_carlo
        )
        round_matches = []
        winners = []
        losers = []
        for r in preds:
            t1, t2 = r["team1"], r["team2"]
            s1, s2 = int(r["score1"]), int(r["score2"])
            total_goals_tournament += s1 + s2
            team_goals_counter[t1] = team_goals_counter.get(t1, 0) + s1
            team_goals_counter[t2] = team_goals_counter.get(t2, 0) + s2
            w = r["winner"]
            l = t2 if w == t1 else t1
            winners.append(w)
            losers.append(l)
            round_matches.append(
                {
                    "stage": stage_name,
                    "team1": t1,
                    "team2": t2,
                    "flag1": get_flag_url(t1),
                    "flag2": get_flag_url(t2),
                    "score1": s1,
                    "score2": s2,
                    "xg1": r["xg1"],
                    "xg2": r["xg2"],
                    "prob1": r["prob1"],
                    "prob2": r["prob2"],
                    "winner": w,
                    "penalty_winner": r["penalty_winner"],
                }
            )
        return round_matches, winners, losers

    # Chuỗi 32 trận Knockout: 16 (R32) + 8 (R16) + 4 (QF) + 2 (SF) + 1 (3rd) + 1 (Final)
    r32_matches, r32_winners, _ = _run_ko_round(r32_pairings, "Round of 32")

    r16_pairings = [
        (r32_winners[i], r32_winners[i + 1]) for i in range(0, len(r32_winners), 2)
    ]
    r16_matches, r16_winners, _ = _run_ko_round(r16_pairings, "Round of 16")

    qf_pairings = [
        (r16_winners[i], r16_winners[i + 1]) for i in range(0, len(r16_winners), 2)
    ]
    qf_matches, qf_winners, _ = _run_ko_round(qf_pairings, "Quarter-final")

    sf_pairings = [
        (qf_winners[0], qf_winners[1]),
        (qf_winners[2], qf_winners[3]),
    ]
    sf_matches, sf_winners, sf_losers = _run_ko_round(sf_pairings, "Semi-final")

    third_matches, third_winners, _ = _run_ko_round(
        [(sf_losers[0], sf_losers[1])], "Third Place Play-off"
    )
    final_matches, final_winners, final_losers = _run_ko_round(
        [(sf_winners[0], sf_winners[1])], "Final"
    )

    champion = final_winners[0]
    runner_up = final_losers[0]
    third_place = third_winners[0]

    top_scorer_team = (
        max(team_goals_counter.items(), key=lambda x: x[1])
        if team_goals_counter
        else (champion, 14)
    )

    sim_r32_set = {p[0] for p in r32_pairings}.union({p[1] for p in r32_pairings})
    sim_qf_set = {p[0] for p in qf_pairings}.union({p[1] for p in qf_pairings})
    sim_sf_set = {p[0] for p in sf_pairings}.union({p[1] for p in sf_pairings})

    actual_comp = _build_actual_2026_comparison(
        df=df,
        bundle=bundle,
        sim_champion=champion,
        sim_runner_up=runner_up,
        sim_third=third_place,
        sim_r32_teams=sim_r32_set,
        sim_qf_teams=sim_qf_set,
        sim_sf_teams=sim_sf_set,
    )

    best_default_label = f"{bundle.get('best_model_name', 'Random Forest')} (Calibrated Pipeline)"

    return jsonify(
        {
            "mode": mode,
            "model_used": model_name or best_default_label,
            "qualified_summary": {
                "total_qualified": len(sim_r32_set),
                "group_winners": 12,
                "group_runners_up": 12,
                "best_third_placed": len(best_thirds),
                "best_thirds_list": [
                    {
                        "team": r["team"],
                        "group": r["group"],
                        "pts": r["pts"],
                        "gd": r["gd"],
                        "gf": r["gf"],
                    }
                    for r in best_thirds
                ],
            },
            "groups": groups_output,
            "knockout": {
                "r32": r32_matches,
                "r16": r16_matches,
                "qf": qf_matches,
                "sf": sf_matches,
                "third_place": third_matches[0],
                "final": final_matches[0],
            },
            "summary": {
                "champion": champion,
                "champion_flag": get_flag_url(champion),
                "runner_up": runner_up,
                "runner_up_flag": get_flag_url(runner_up),
                "third_place": third_place,
                "third_place_flag": get_flag_url(third_place),
                "top_scoring_team": top_scorer_team[0],
                "top_scoring_flag": get_flag_url(top_scorer_team[0]),
                "top_scoring_goals": top_scorer_team[1],
                "total_goals": total_goals_tournament,
                "group_matches": 72,
                "knockout_matches": 32,
                "total_matches": 72 + 32,
            },
            "actual_2026_comparison": actual_comp,
        }
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    print("=" * 64)
    print("⚽ FIFA WORLD CUP 1930–2026 ML & AGENT WEB APPLICATION")
    print("📂 Database SQLite : UI/worldcup.db")
    print(f"🌐 Truy cập giao diện tại: http://0.0.0.0:{port}")
    print("=" * 64)
    app.run(host="0.0.0.0", port=port, debug=False)
