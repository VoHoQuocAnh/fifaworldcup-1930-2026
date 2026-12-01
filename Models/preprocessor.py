import math
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Chuẩn hóa tên đội bị trùng cách viết trong dữ liệu lịch sử
TEAM_SPELLING_ALIASES = {
    "United States": "USA",
    "Côte d'Ivoire": "Ivory Coast",
    "Bosnia-Herzegovina": "Bosnia & Herzegovina",
    "Bosnia and Herzegovina": "Bosnia & Herzegovina",
    "China PR": "China",
    "Republic of Ireland": "Ireland",
    "UAE": "United Arab Emirates",
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "Cabo Verde": "Cape Verde",
    "Congo DR": "DR Congo",
    "Czechia": "Czech Republic",
    "Türkiye": "Turkey",
}

# Kế thừa lịch sử Elo theo chuẩn FIFA (quốc gia kế thừa hợp pháp)
ELO_LINEAGE_MAP = {
    "West Germany": "Germany",
    "Czechoslovakia": "Czech Republic",
    "Soviet Union": "Russia",
    "Yugoslavia": "Serbia",
    "Serbia and Montenegro": "Serbia",
    "Zaire": "DR Congo",
    "Dutch East Indies": "Indonesia",
}

# Elo khởi tạo dựa trên thực lực châu lục / hạt giống FIFA cho đội lần đầu dự VCK
CONFEDERATION_BASE_ELO = {
    # Nhóm hạt giống hàng đầu châu Âu / Nam Mỹ
    "Brazil": 1720.0,
    "Argentina": 1710.0,
    "Germany": 1710.0,
    "France": 1705.0,
    "Spain": 1705.0,
    "England": 1690.0,
    "Italy": 1685.0,
    "Netherlands": 1680.0,
    "Portugal": 1675.0,
    "Uruguay": 1660.0,
    "Belgium": 1650.0,
    "Croatia": 1650.0,
    "Colombia": 1640.0,
    # Nhóm khá châu Âu / Nam Mỹ / Bắc Mỹ / Á / Phi
    "Denmark": 1605.0,
    "Switzerland": 1605.0,
    "Sweden": 1595.0,
    "Mexico": 1595.0,
    "USA": 1585.0,
    "Japan": 1585.0,
    "Morocco": 1590.0,
    "Senegal": 1585.0,
    "South Korea": 1570.0,
    "Ecuador": 1580.0,
    "Austria": 1585.0,
    "Norway": 1580.0,
    "Turkey": 1580.0,
    "Serbia": 1575.0,
    "Poland": 1570.0,
    "Chile": 1580.0,
    "Paraguay": 1565.0,
    "Peru": 1560.0,
    "Czech Republic": 1575.0,
    "Russia": 1575.0,
    "Ukraine": 1570.0,
    "Scotland": 1555.0,
    "Wales": 1550.0,
    "Hungary": 1580.0,
    "Romania": 1550.0,
    "Nigeria": 1555.0,
    "Cameroon": 1545.0,
    "Ivory Coast": 1555.0,
    "Algeria": 1550.0,
    "Egypt": 1545.0,
    "Tunisia": 1535.0,
    "Ghana": 1540.0,
    "Australia": 1550.0,
    "Iran": 1555.0,
    "Canada": 1545.0,
    "Costa Rica": 1535.0,
}

STAGE_IMPORTANCE_MAP = {
    "group stage": 1.0,
    "first round": 1.0,
    "second round": 2.0,
    "round of 32": 2.0,
    "round of 16": 3.0,
    "third place play-off": 3.5,
    "third-place match": 3.5,
    "quarter-final": 4.0,
    "quarter-finals": 4.0,
    "semi-final": 5.0,
    "semi-finals": 5.0,
    "final": 6.0,
    "final round": 5.5,
}

HOST_COUNTRY_ALIASES = {
    "usa": {"usa", "united states"},
    "south korea": {"south korea", "korea republic", "korea/japan"},
    "japan": {"japan", "korea/japan"},
    "germany": {"germany", "west germany"},
    "west germany": {"west germany", "germany"},
    "mexico": {"mexico"},
    "canada": {"canada"},
    "england": {"england"},
    "france": {"france"},
    "italy": {"italy"},
    "spain": {"spain"},
    "argentina": {"argentina"},
    "brazil": {"brazil"},
    "uruguay": {"uruguay"},
    "chile": {"chile"},
    "sweden": {"sweden"},
    "switzerland": {"switzerland"},
    "south africa": {"south africa"},
    "russia": {"russia"},
    "qatar": {"qatar"},
}

RAW_INPUT_FEATURES = [
    "world_cup_year",
    "team1",
    "team2",
    "stage",
    "group",
    "host_country",
    "stadium",
]

CHRONO_PREMATCH_COLS = [
    "team1_elo",
    "team2_elo",
    "elo_diff",
    "elo_expected_t1",
    "team1_win_rate",
    "team2_win_rate",
    "team1_loss_rate",
    "team2_loss_rate",
    "win_rate_diff",
    "loss_rate_diff",
    "team1_avg_gf",
    "team2_avg_gf",
    "team1_avg_ga",
    "team2_avg_ga",
    "gd_per_match_diff",
    "team1_form5",
    "team2_form5",
    "form5_diff",
    "exp_diff",
    "stage_importance",
    "is_team1_host",
    "is_team2_host",
    "host_diff",
]

NUMERIC_PIPELINE_COLS = [
    "world_cup_year",
    "team1_elo",
    "team2_elo",
    "elo_diff",
    "elo_expected_t1",
    "team1_win_rate",
    "team2_win_rate",
    "team1_loss_rate",
    "team2_loss_rate",
    "win_rate_diff",
    "loss_rate_diff",
    "team1_avg_gf",
    "team2_avg_gf",
    "team1_avg_ga",
    "team2_avg_ga",
    "gd_per_match_diff",
    "team1_form5",
    "team2_form5",
    "form5_diff",
    "exp_diff",
    "stage_importance",
    "is_team1_host",
    "is_team2_host",
    "host_diff",
]

CATEGORICAL_PIPELINE_COLS = ["stage", "group"]

HUMAN_FEATURE_LABELS = {
    "elo_diff": "Chênh lệch sức mạnh Elo (Elo Diff)",
    "elo_expected_t1": "Xác suất kỳ vọng Elo (Elo Win Prior)",
    "team1_elo": "Điểm Elo Đội 1",
    "team2_elo": "Điểm Elo Đội 2",
    "form5_diff": "Phong độ 5 trận WC gần nhất (Form Diff)",
    "team1_form5": "Phong độ 5 trận Đội 1",
    "team2_form5": "Phong độ 5 trận Đội 2",
    "gd_per_match_diff": "Chênh lệch hiệu số bàn thắng/trận",
    "team1_avg_gf": "Hiệu suất ghi bàn Đội 1",
    "team2_avg_gf": "Hiệu suất ghi bàn Đội 2",
    "team1_avg_ga": "Bàn thua trung bình Đội 1",
    "team2_avg_ga": "Bàn thua trung bình Đội 2",
    "win_rate_diff": "Chênh lệch tỉ lệ thắng lịch sử WC",
    "loss_rate_diff": "Chênh lệch tỉ lệ thua lịch sử WC",
    "team1_win_rate": "Tỉ lệ thắng WC Đội 1",
    "team2_win_rate": "Tỉ lệ thắng WC Đội 2",
    "team1_loss_rate": "Tỉ lệ thua WC Đội 1",
    "team2_loss_rate": "Tỉ lệ thua WC Đội 2",
    "exp_diff": "Kinh nghiệm chinh chiến World Cup",
    "host_diff": "Lợi thế Quốc gia Chủ nhà (Host Boost)",
    "is_team1_host": "Đội 1 là Chủ nhà",
    "is_team2_host": "Đội 2 là Chủ nhà",
    "stage_importance": "Tính chất căng thẳng vòng đấu",
    "world_cup_year": "Chu kỳ chiến thuật theo năm WC",
    "stage": "Vòng đấu (Stage)",
    "group": "Nhánh / Bảng đấu",
}


def canonicalize_team_name(name: str) -> str:
    if pd.isna(name):
        return "Unknown"
    clean = str(name).strip()
    return TEAM_SPELLING_ALIASES.get(clean, clean)


def get_elo_key(team_name: str) -> str:
    canon = canonicalize_team_name(team_name)
    return ELO_LINEAGE_MAP.get(canon, canon)


def get_initial_elo(team_name: str) -> float:
    canon = canonicalize_team_name(team_name)
    elo_key = get_elo_key(canon)
    return CONFEDERATION_BASE_ELO.get(
        canon, CONFEDERATION_BASE_ELO.get(elo_key, 1475.0)
    )


def get_stage_importance(stage_val: str) -> float:
    s = str(stage_val or "Group Stage").strip().lower()
    return STAGE_IMPORTANCE_MAP.get(s, 2.0 if "group" not in s else 1.0)


def is_team_host(team_name: str, host_country: str) -> int:
    if not team_name or not host_country or pd.isna(host_country):
        return 0
    canon = canonicalize_team_name(team_name).lower()
    host_tokens = {
        tok.strip().lower()
        for tok in str(host_country).replace("/", ",").split(",")
        if tok.strip()
    }
    aliases = HOST_COUNTRY_ALIASES.get(canon, {canon})
    return 1 if bool(aliases.intersection(host_tokens)) else 0


def clean_fifa_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Làm sạch dữ liệu FIFA World Cup (1930 - 2026):
    1. Loại bỏ các trận Walkover không thi đấu thực tế (VD: Sweden vs Austria 1938).
    2. Khôi phục chính xác tỉ số kết thúc trận (extra_time_score ưu tiên hơn fulltime_score)
       để sửa toàn bộ 533+ dòng bị lệch cột total_goals trong CSV gốc.
    3. Đồng bộ tên các đội tuyển trùng lặp cách viết (USA / United States, Ivory Coast / Côte d'Ivoire...).
    4. Điền giá trị mặc định 'Knockout' cho cột 'group' ở các vòng loại trực tiếp.
    """
    df = df.copy()

    # Loại trận Walkover không diễn ra
    if "result_method" in df.columns:
        df = df[df["result_method"].astype(str).str.lower() != "walkover"].copy()

    if "fulltime_score_team1" in df.columns and "fulltime_score_team2" in df.columns:
        df = df.dropna(subset=["fulltime_score_team1", "fulltime_score_team2"]).copy()
        if "extra_time_score_team1" in df.columns and "extra_time_score_team2" in df.columns:
            df["total_goals_team1"] = (
                df["extra_time_score_team1"]
                .fillna(df["fulltime_score_team1"])
                .round()
                .astype(int)
            )
            df["total_goals_team2"] = (
                df["extra_time_score_team2"]
                .fillna(df["fulltime_score_team2"])
                .round()
                .astype(int)
            )
        else:
            df["total_goals_team1"] = df["fulltime_score_team1"].round().astype(int)
            df["total_goals_team2"] = df["fulltime_score_team2"].round().astype(int)
    else:
        df = df.dropna(subset=["total_goals_team1", "total_goals_team2"]).copy()
        df["total_goals_team1"] = df["total_goals_team1"].round().astype(int)
        df["total_goals_team2"] = df["total_goals_team2"].round().astype(int)

    if "team1" in df.columns:
        df["team1"] = df["team1"].map(canonicalize_team_name)
    if "team2" in df.columns:
        df["team2"] = df["team2"].map(canonicalize_team_name)
    if "winner" in df.columns:
        df["winner"] = df["winner"].map(
            lambda w: "Draw"
            if pd.isna(w) or str(w).strip().lower() in {"", "draw"}
            else canonicalize_team_name(w)
        )

    if "group" in df.columns:
        df["group"] = df["group"].fillna("Knockout").astype(str)
    else:
        df["group"] = "Knockout"

    return df.reset_index(drop=True)


def _elo_expected(elo_a: float, elo_b: float, host_diff: int = 0) -> float:
    rating_gap = (elo_a - elo_b) + 55.0 * float(host_diff)
    return 1.0 / (1.0 + (10.0 ** (-rating_gap / 400.0)))


def compute_chronological_features(
    df: pd.DataFrame,
    initial_state: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Tính toán đặc trưng lịch sử & Elo THEO ĐÚNG TRÌNH TỰ THỜI GIAN (Strictly Pre-Match):
    - Trước trận thứ i, chỉ sử dụng kết quả của các trận j < i.
    - Sau khi ghi nhận đặc trưng đầu vào cho trận i, mới cập nhật Elo và thống kê từ tỉ số trận i.
    -> Đảm bảo 0% Target Leakage và 0% Temporal Leakage.
    """
    df_sorted = df.copy()
    sort_cols = [c for c in ["world_cup_year", "date", "match_id"] if c in df_sorted.columns]
    if sort_cols:
        df_sorted = df_sorted.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    if initial_state is not None:
        elo_map = dict(initial_state.get("elo", {}))
        wins_map = defaultdict(int, initial_state.get("wins", {}))
        losses_map = defaultdict(int, initial_state.get("losses", {}))
        matches_map = defaultdict(int, initial_state.get("matches", {}))
        gf_map = defaultdict(int, initial_state.get("gf", {}))
        ga_map = defaultdict(int, initial_state.get("ga", {}))
        recent_pts = defaultdict(
            lambda: deque(maxlen=5),
            {k: deque(v, maxlen=5) for k, v in initial_state.get("recent_pts", {}).items()},
        )
        last_year = initial_state.get("last_year")
    else:
        elo_map = {}
        wins_map = defaultdict(int)
        losses_map = defaultdict(int)
        matches_map = defaultdict(int)
        gf_map = defaultdict(int)
        ga_map = defaultdict(int)
        recent_pts = defaultdict(lambda: deque(maxlen=5))
        last_year = None

    records = []

    for _, row in df_sorted.iterrows():
        yr = int(row.get("world_cup_year", 2026))
        # Hồi quy nhẹ về trung bình giữa các kỳ World Cup (tránh đội mạnh từ thập niên 1950 giữ mãi Elo ảo)
        if last_year is not None and yr > last_year:
            for k in list(elo_map.keys()):
                base_k = get_initial_elo(k)
                elo_map[k] = 0.90 * elo_map[k] + 0.10 * base_k
        last_year = yr

        t1 = canonicalize_team_name(row["team1"])
        t2 = canonicalize_team_name(row["team2"])
        k1 = get_elo_key(t1)
        k2 = get_elo_key(t2)

        if k1 not in elo_map:
            elo_map[k1] = get_initial_elo(t1)
        if k2 not in elo_map:
            elo_map[k2] = get_initial_elo(t2)

        elo1 = float(elo_map[k1])
        elo2 = float(elo_map[k2])

        host_str = str(row.get("host_country", ""))
        h1 = is_team_host(t1, host_str)
        h2 = is_team_host(t2, host_str)
        h_diff = h1 - h2

        exp_t1 = _elo_expected(elo1, elo2, host_diff=h_diff)

        m1 = matches_map[k1]
        m2 = matches_map[k2]

        # Bayesian/Laplace smoothing cho thống kê trước trận
        w1 = (wins_map[k1] + 2.0) / (m1 + 6.0)
        w2 = (wins_map[k2] + 2.0) / (m2 + 6.0)
        l1 = (losses_map[k1] + 2.0) / (m1 + 6.0)
        l2 = (losses_map[k2] + 2.0) / (m2 + 6.0)

        avg_gf1 = (gf_map[k1] + 4.0) / (m1 + 3.0)
        avg_gf2 = (gf_map[k2] + 4.0) / (m2 + 3.0)
        avg_ga1 = (ga_map[k1] + 4.0) / (m1 + 3.0)
        avg_ga2 = (ga_map[k2] + 4.0) / (m2 + 3.0)
        gd_diff = (avg_gf1 - avg_ga1) - (avg_gf2 - avg_ga2)

        pts_hist1 = list(recent_pts[k1])
        pts_hist2 = list(recent_pts[k2])
        form1 = (sum(pts_hist1) + 2.7) / (len(pts_hist1) + 2.0)
        form2 = (sum(pts_hist2) + 2.7) / (len(pts_hist2) + 2.0)

        stg = str(row.get("stage", "Group Stage"))
        stg_imp = get_stage_importance(stg)

        records.append(
            {
                "team1_elo": round(elo1, 2),
                "team2_elo": round(elo2, 2),
                "elo_diff": round(elo1 - elo2, 2),
                "elo_expected_t1": round(exp_t1, 4),
                "team1_win_rate": round(w1, 4),
                "team2_win_rate": round(w2, 4),
                "team1_loss_rate": round(l1, 4),
                "team2_loss_rate": round(l2, 4),
                "win_rate_diff": round(w1 - w2, 4),
                "loss_rate_diff": round(l1 - l2, 4),
                "team1_avg_gf": round(avg_gf1, 4),
                "team2_avg_gf": round(avg_gf2, 4),
                "team1_avg_ga": round(avg_ga1, 4),
                "team2_avg_ga": round(avg_ga2, 4),
                "gd_per_match_diff": round(gd_diff, 4),
                "team1_form5": round(form1, 4),
                "team2_form5": round(form2, 4),
                "form5_diff": round(form1 - form2, 4),
                "exp_diff": round(math.log1p(m1) - math.log1p(m2), 4),
                "stage_importance": stg_imp,
                "is_team1_host": h1,
                "is_team2_host": h2,
                "host_diff": h_diff,
            }
        )

        # Chỉ cập nhật Elo & thống kê SAU KHI trận đấu có tỉ số hợp lệ
        if "total_goals_team1" in row and "total_goals_team2" in row:
            if pd.notna(row["total_goals_team1"]) and pd.notna(row["total_goals_team2"]):
                g1 = int(row["total_goals_team1"])
                g2 = int(row["total_goals_team2"])

                matches_map[k1] += 1
                matches_map[k2] += 1
                gf_map[k1] += g1
                ga_map[k1] += g2
                gf_map[k2] += g2
                ga_map[k2] += g1

                if g1 > g2:
                    actual_s1 = 1.0
                    wins_map[k1] += 1
                    losses_map[k2] += 1
                    recent_pts[k1].append(3.0)
                    recent_pts[k2].append(0.0)
                elif g1 < g2:
                    actual_s1 = 0.0
                    losses_map[k1] += 1
                    wins_map[k2] += 1
                    recent_pts[k1].append(0.0)
                    recent_pts[k2].append(3.0)
                else:
                    actual_s1 = 0.5
                    recent_pts[k1].append(1.0)
                    recent_pts[k2].append(1.0)

                goal_margin = abs(g1 - g2)
                margin_mult = 1.0 + 0.5 * math.log1p(goal_margin)
                k_factor = (56.0 if stg_imp >= 2.0 else 44.0) * margin_mult

                delta = k_factor * (actual_s1 - exp_t1)
                elo_map[k1] = elo1 + delta
                elo_map[k2] = elo2 - delta

    feat_df = pd.DataFrame(records, index=df_sorted.index)
    for col in feat_df.columns:
        df_sorted[col] = feat_df[col]

    final_state = {
        "elo": dict(elo_map),
        "wins": dict(wins_map),
        "losses": dict(losses_map),
        "matches": dict(matches_map),
        "gf": dict(gf_map),
        "ga": dict(ga_map),
        "recent_pts": {k: list(v) for k, v in recent_pts.items()},
        "last_year": last_year,
    }
    return df_sorted, final_state


def build_features_from_snapshot(X: pd.DataFrame, state: dict) -> pd.DataFrame:
    """
    Sinh toàn bộ 23 cột đặc trưng số từ trạng thái Elo/thống kê lịch sử đã đóng băng (snapshot)
    dành cho suy luận cặp đấu mới (predict_match / giả lập giải đấu) mà không rò rỉ dữ liệu.
    """
    X_out = X.copy()
    elo_map = state.get("elo", {})
    wins_map = state.get("wins", {})
    losses_map = state.get("losses", {})
    matches_map = state.get("matches", {})
    gf_map = state.get("gf", {})
    ga_map = state.get("ga", {})
    recent_pts = state.get("recent_pts", {})

    rows = []
    for _, row in X_out.iterrows():
        t1 = canonicalize_team_name(row.get("team1", "Unknown"))
        t2 = canonicalize_team_name(row.get("team2", "Unknown"))
        k1 = get_elo_key(t1)
        k2 = get_elo_key(t2)

        elo1 = float(elo_map.get(k1, get_initial_elo(t1)))
        elo2 = float(elo_map.get(k2, get_initial_elo(t2)))

        host_str = str(row.get("host_country", ""))
        h1 = is_team_host(t1, host_str)
        h2 = is_team_host(t2, host_str)
        h_diff = h1 - h2
        exp_t1 = _elo_expected(elo1, elo2, host_diff=h_diff)

        m1 = int(matches_map.get(k1, 0))
        m2 = int(matches_map.get(k2, 0))
        w1 = (wins_map.get(k1, 0) + 2.0) / (m1 + 6.0)
        w2 = (wins_map.get(k2, 0) + 2.0) / (m2 + 6.0)
        l1 = (losses_map.get(k1, 0) + 2.0) / (m1 + 6.0)
        l2 = (losses_map.get(k2, 0) + 2.0) / (m2 + 6.0)

        avg_gf1 = (gf_map.get(k1, 0) + 4.0) / (m1 + 3.0)
        avg_gf2 = (gf_map.get(k2, 0) + 4.0) / (m2 + 3.0)
        avg_ga1 = (ga_map.get(k1, 0) + 4.0) / (m1 + 3.0)
        avg_ga2 = (ga_map.get(k2, 0) + 4.0) / (m2 + 3.0)
        gd_diff = (avg_gf1 - avg_ga1) - (avg_gf2 - avg_ga2)

        pts1 = recent_pts.get(k1, [])
        pts2 = recent_pts.get(k2, [])
        form1 = (sum(pts1) + 2.7) / (len(pts1) + 2.0)
        form2 = (sum(pts2) + 2.7) / (len(pts2) + 2.0)

        stg_imp = get_stage_importance(str(row.get("stage", "Group Stage")))

        rows.append(
            {
                "team1_elo": round(elo1, 2),
                "team2_elo": round(elo2, 2),
                "elo_diff": round(elo1 - elo2, 2),
                "elo_expected_t1": round(exp_t1, 4),
                "team1_win_rate": round(w1, 4),
                "team2_win_rate": round(w2, 4),
                "team1_loss_rate": round(l1, 4),
                "team2_loss_rate": round(l2, 4),
                "win_rate_diff": round(w1 - w2, 4),
                "loss_rate_diff": round(l1 - l2, 4),
                "team1_avg_gf": round(avg_gf1, 4),
                "team2_avg_gf": round(avg_gf2, 4),
                "team1_avg_ga": round(avg_ga1, 4),
                "team2_avg_ga": round(avg_ga2, 4),
                "gd_per_match_diff": round(gd_diff, 4),
                "team1_form5": round(form1, 4),
                "team2_form5": round(form2, 4),
                "form5_diff": round(form1 - form2, 4),
                "exp_diff": round(math.log1p(m1) - math.log1p(m2), 4),
                "stage_importance": stg_imp,
                "is_team1_host": h1,
                "is_team2_host": h2,
                "host_diff": h_diff,
            }
        )

    feat_df = pd.DataFrame(rows, index=X_out.index)
    for col in feat_df.columns:
        X_out[col] = feat_df[col]
    if "group" in X_out.columns:
        X_out["group"] = X_out["group"].fillna("Knockout").astype(str)
    else:
        X_out["group"] = "Knockout"
    if "stage" in X_out.columns:
        X_out["stage"] = X_out["stage"].fillna("Group Stage").astype(str)
    else:
        X_out["stage"] = "Group Stage"
    return X_out


class FootballFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Transformer chống Data Leakage 2 lớp:
    1. Nếu tập dữ liệu đã có các cột pre-match tính theo thời gian (`CHRONO_PREMATCH_COLS`),
       giữ nguyên các giá trị pre-match (0% rò rỉ tương lai).
    2. Nếu được gọi `fit_transform(X, y)` trên dữ liệu thô chưa có cột pre-match,
       tự động áp dụng Out-of-Fold (K-Fold OOF) để mẫu i KHÔNG BAO GIỜ nhìn thấy nhãn y_i của chính nó.
    3. Lưu lại `snapshot_state_` của toàn bộ tập Train để suy luận mượt mà cho các trận đấu mới.
    """

    def __init__(self, snapshot_state: dict | None = None, n_splits: int = 5):
        self.snapshot_state = snapshot_state
        self.n_splits = n_splits

    @staticmethod
    def _estimate_state_from_xy(X_df: pd.DataFrame, y_arr: np.ndarray | None) -> dict:
        elo_map = {}
        wins_map = defaultdict(int)
        losses_map = defaultdict(int)
        matches_map = defaultdict(int)
        gf_map = defaultdict(int)
        ga_map = defaultdict(int)
        recent_pts = defaultdict(lambda: deque(maxlen=5))

        if y_arr is None:
            return {
                "elo": {},
                "wins": {},
                "losses": {},
                "matches": {},
                "gf": {},
                "ga": {},
                "recent_pts": {},
                "last_year": None,
            }

        is_clf = set(np.unique(y_arr)).issubset({0, 1, 2})
        for idx, (_, row) in enumerate(X_df.iterrows()):
            t1 = canonicalize_team_name(row.get("team1", "Unknown"))
            t2 = canonicalize_team_name(row.get("team2", "Unknown"))
            k1, k2 = get_elo_key(t1), get_elo_key(t2)
            if k1 not in elo_map:
                elo_map[k1] = get_initial_elo(t1)
            if k2 not in elo_map:
                elo_map[k2] = get_initial_elo(t2)

            elo1, elo2 = elo_map[k1], elo_map[k2]
            h_diff = is_team_host(t1, row.get("host_country", "")) - is_team_host(
                t2, row.get("host_country", "")
            )
            exp_t1 = _elo_expected(elo1, elo2, host_diff=h_diff)

            matches_map[k1] += 1
            matches_map[k2] += 1
            yv = float(y_arr[idx])

            if is_clf:
                if yv == 2:
                    s1 = 1.0
                    wins_map[k1] += 1
                    losses_map[k2] += 1
                    recent_pts[k1].append(3.0)
                    recent_pts[k2].append(0.0)
                    gf_map[k1] += 2
                    ga_map[k1] += 1
                    gf_map[k2] += 1
                    ga_map[k2] += 2
                elif yv == 0:
                    s1 = 0.0
                    losses_map[k1] += 1
                    wins_map[k2] += 1
                    recent_pts[k1].append(0.0)
                    recent_pts[k2].append(3.0)
                    gf_map[k1] += 1
                    ga_map[k1] += 2
                    gf_map[k2] += 2
                    ga_map[k2] += 1
                else:
                    s1 = 0.5
                    recent_pts[k1].append(1.0)
                    recent_pts[k2].append(1.0)
                    gf_map[k1] += 1
                    ga_map[k1] += 1
                    gf_map[k2] += 1
                    ga_map[k2] += 1
                delta = 44.0 * (s1 - exp_t1)
                elo_map[k1] = elo1 + delta
                elo_map[k2] = elo2 - delta
            else:
                # Nhánh Regression (yv là bàn thắng của team1): cập nhật đối xứng không rò rỉ
                gf_map[k1] += int(round(max(0.0, yv)))
                ga_map[k2] += int(round(max(0.0, yv)))
                gf_map[k2] += 1
                ga_map[k1] += 1

        return {
            "elo": dict(elo_map),
            "wins": dict(wins_map),
            "losses": dict(losses_map),
            "matches": dict(matches_map),
            "gf": dict(gf_map),
            "ga": dict(ga_map),
            "recent_pts": {k: list(v) for k, v in recent_pts.items()},
            "last_year": None,
        }

    def fit(self, X, y=None):
        self.has_raw_cols_ = isinstance(X, pd.DataFrame) and {
            "team1",
            "team2",
        }.issubset(X.columns)

        if self.snapshot_state is not None:
            self.fitted_state_ = self.snapshot_state
        elif self.has_raw_cols_:
            y_arr = np.asarray(y) if y is not None else None
            self.fitted_state_ = self._estimate_state_from_xy(X, y_arr)
        else:
            self.fitted_state_ = {}
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        if not isinstance(X, pd.DataFrame) or not getattr(self, "has_raw_cols_", False):
            return X

        # Nếu đã có đầy đủ cột pre-match theo thời gian -> trả về trực tiếp (0% leakage)
        if set(CHRONO_PREMATCH_COLS).issubset(X.columns):
            X_out = X.copy()
            X_out["group"] = X_out.get("group", pd.Series("Knockout", index=X.index)).fillna("Knockout").astype(str)
            X_out["stage"] = X_out.get("stage", pd.Series("Group Stage", index=X.index)).fillna("Group Stage").astype(str)
            return X_out

        # Nếu dữ liệu thô chưa có cột pre-match -> dùng Out-of-Fold (K-Fold OOF) để chặn Target Leakage
        if y is not None and len(X) >= max(4, self.n_splits):
            y_arr = np.asarray(y)
            n_splits = min(self.n_splits, len(X))
            kf = KFold(n_splits=n_splits, shuffle=False)
            oof_parts = []
            for train_idx, val_idx in kf.split(X):
                fold_state = self._estimate_state_from_xy(
                    X.iloc[train_idx], y_arr[train_idx]
                )
                oof_parts.append(build_features_from_snapshot(X.iloc[val_idx], fold_state))
            return pd.concat(oof_parts).loc[X.index]

        return build_features_from_snapshot(X, self.fitted_state_)

    def transform(self, X):
        if not isinstance(X, pd.DataFrame) or not getattr(self, "has_raw_cols_", False):
            return X

        if set(CHRONO_PREMATCH_COLS).issubset(X.columns):
            X_out = X.copy()
            X_out["group"] = X_out.get("group", pd.Series("Knockout", index=X.index)).fillna("Knockout").astype(str)
            X_out["stage"] = X_out.get("stage", pd.Series("Group Stage", index=X.index)).fillna("Group Stage").astype(str)
            return X_out

        return build_features_from_snapshot(X, getattr(self, "fitted_state_", {}))


def build_pipeline(
    estimator,
    x_sample: pd.DataFrame,
    snapshot_state: dict | None = None,
) -> Pipeline:
    """
    Đóng gói Pipeline hoàn chỉnh gồm:
      1. FootballFeatureEngineer (Chronological Elo / Out-of-Fold Feature Engineering)
      2. ColumnTransformer (StandardScaler cho 24 cột số + OneHotEncoder cho stage, group)
      3. Estimator (Mô hình học máy hoặc CalibratedClassifierCV)
    Lưu ý: Loại bỏ OneHot trực tiếp trên stadium/team raw có cardinality quá cao dễ gây overfitting
    trên các sân vận động mới của kỳ World Cup tương lai, thay bằng hệ thống Elo + Form + Lịch sử.
    """
    has_raw = isinstance(x_sample, pd.DataFrame) and {"team1", "team2"}.issubset(
        x_sample.columns
    )

    if has_raw:
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    NUMERIC_PIPELINE_COLS,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="constant", fill_value="Unknown"
                                ),
                            ),
                            (
                                "ohe",
                                OneHotEncoder(
                                    handle_unknown="ignore", sparse_output=False
                                ),
                            ),
                        ]
                    ),
                    CATEGORICAL_PIPELINE_COLS,
                ),
            ],
            remainder="drop",
        )
        return Pipeline(
            [
                (
                    "feature_engineer",
                    FootballFeatureEngineer(snapshot_state=snapshot_state),
                ),
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
    else:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", estimator),
            ]
        )
