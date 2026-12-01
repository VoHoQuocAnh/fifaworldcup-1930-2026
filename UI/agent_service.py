import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from predict import get_head_to_head, load_resources, match_team_name, predict_match
from UI.database import get_db_overview, get_team_summary

GEMINI_MODEL = "gemini-4-hydrogen"

AGENT_TOOLS = [
    {
        "type": "function",
        "name": "predict_worldcup_match",
        "description": "Dự đoán kết quả, xác suất thắng/hòa/thua, xG và SHAP cho một cặp đấu World Cup giữa 2 đội tuyển.",
        "parameters": {
            "type": "object",
            "properties": {
                "team1": {"type": "string", "description": "Tên đội tuyển 1 (tiếng Anh, VD: Argentina)"},
                "team2": {"type": "string", "description": "Tên đội tuyển 2 (tiếng Anh, VD: France)"},
                "stage": {
                    "type": "string",
                    "description": "Vòng đấu (Group Stage, Round of 32, Round of 16, Quarter-final, Semi-final, Final)",
                },
                "year": {"type": "integer", "description": "Năm World Cup (VD: 2026)"},
            },
            "required": ["team1", "team2"],
        },
    },
    {
        "type": "function",
        "name": "get_team_profile",
        "description": "Tra cứu thống kê lịch sử World Cup của một đội tuyển từ SQLite worldcup.db.",
        "parameters": {
            "type": "object",
            "properties": {
                "team_name": {"type": "string", "description": "Tên đội tuyển (VD: Brazil, Spain)"},
            },
            "required": ["team_name"],
        },
    },
    {
        "type": "function",
        "name": "get_head_to_head_history",
        "description": "Tra cứu lịch sử đối đầu trực tiếp (Head-to-Head) giữa 2 đội tuyển tại các kỳ World Cup.",
        "parameters": {
            "type": "object",
            "properties": {
                "team1": {"type": "string", "description": "Tên đội tuyển 1"},
                "team2": {"type": "string", "description": "Tên đội tuyển 2"},
            },
            "required": ["team1", "team2"],
        },
    },
    {
        "type": "function",
        "name": "get_model_benchmark",
        "description": "Lấy bảng xếp hạng độ chính xác và chỉ số đánh giá các mô hình ML trong hệ thống.",
        "parameters": {"type": "object", "properties": {}},
    },
]


def _execute_tool(name: str, arguments: dict) -> dict:
    """Thực thi tool cục bộ gọi vào predict.py và UI/worldcup.db."""
    _, _, df, all_teams = load_resources()

    if name == "predict_worldcup_match":
        t1 = arguments.get("team1", "")
        t2 = arguments.get("team2", "")
        stage = arguments.get("stage") or "Final"
        year = int(arguments.get("year") or 2026)
        res = predict_match(team1=t1, team2=t2, world_cup_year=year, stage=stage)
        return {
            "team1": res["team1"],
            "team2": res["team2"],
            "stage": res["stage"],
            "year": res["world_cup_year"],
            "model_used": res["model_used"],
            "predicted_winner": res["predicted_winner"],
            "suggested_score": res["expected_goals"]["suggested_score"],
            "probabilities": res["probabilities"],
            "expected_goals": res["expected_goals"],
            "elo_snapshot": res["explainable_ai"].get("elo_snapshot"),
            "top_shap": res["explainable_ai"].get("local_shap", [])[:3],
        }

    if name == "get_team_profile":
        t_clean = match_team_name(arguments.get("team_name", ""), all_teams)
        return get_team_summary(t_clean)

    if name == "get_head_to_head_history":
        t1 = match_team_name(arguments.get("team1", ""), all_teams)
        t2 = match_team_name(arguments.get("team2", ""), all_teams)
        return get_head_to_head(df, t1, t2)

    if name == "get_model_benchmark":
        return get_db_overview()

    return {"error": f"Unknown tool: {name}"}


def _extract_mentioned_teams(message: str, all_teams: list[str]) -> list[str]:
    """Tìm các đội tuyển được nhắc tới trong câu hỏi tiếng Việt/Anh."""
    msg_lower = message.lower()
    vn_aliases = {
        "việt nam": "Vietnam",
        "anh": "England",
        "pháp": "France",
        "đức": "Germany",
        "tây ban nha": "Spain",
        "bồ đào nha": "Portugal",
        "hà lan": "Netherlands",
        "ý": "Italy",
        "bỉ": "Belgium",
        "thụy sĩ": "Switzerland",
        "mỹ": "USA",
        "hoa kỳ": "USA",
        "nhật bản": "Japan",
        "hàn quốc": "South Korea",
        "ả rập xê út": "Saudi Arabia",
        "ma rốc": "Morocco",
        "ba lan": "Poland",
        "thụy điển": "Sweden",
        "đan mạch": "Denmark",
        "bờ biển ngà": "Ivory Coast",
    }
    found = []
    for vn, en in vn_aliases.items():
        if re.search(rf"(?<!\w){re.escape(vn)}(?!\w)", msg_lower) and en in all_teams:
            if en not in found:
                found.append(en)

    for t in sorted(all_teams, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(t.lower())}(?!\w)", msg_lower):
            if t not in found:
                found.append(t)
    return found


def _local_fallback_agent(message: str) -> dict:
    """
    Agent dự phòng chạy hoàn toàn cục bộ khi không có GEMINI_API_KEY:
    Tự động nhận diện ý định và gọi tool vào predict.py / worldcup.db.
    """
    _, _, _, all_teams = load_resources()
    msg_lower = message.lower()
    teams = _extract_mentioned_teams(message, all_teams)
    tools_called = []

    if len(teams) >= 2:
        t1, t2 = teams[0], teams[1]
        if any(k in msg_lower for k in ["đối đầu", "h2h", "lịch sử gặp", "head"]):
            h2h = _execute_tool("get_head_to_head_history", {"team1": t1, "team2": t2})
            tools_called.append("get_head_to_head_history")
            reply = (
                f"⚔️ **Lịch sử đối đầu World Cup ({t1} vs {t2}):**\n"
                f"- Tổng số lần gặp: **{h2h['total']} trận**\n"
                f"- {t1} thắng: **{h2h['team1_wins']}** | Hòa: **{h2h['draws']}** | {t2} thắng: **{h2h['team2_wins']}**"
            )
            return {"reply": reply, "mode": "local_fallback", "tools_called": tools_called}

        stage = "Group Stage" if any(k in msg_lower for k in ["bảng", "group"]) else "Final"
        pred = _execute_tool(
            "predict_worldcup_match",
            {"team1": t1, "team2": t2, "stage": stage, "year": 2026},
        )
        tools_called.append("predict_worldcup_match")
        p = pred["probabilities"]
        elo = pred.get("elo_snapshot") or {}
        reply = (
            f"⚽ **Dự đoán {t1} vs {t2} ({stage} 2026) — {pred['model_used']}**\n"
            f"- Kết quả dự báo: **{pred['predicted_winner']}** (Tỉ số kỳ vọng: **{pred['suggested_score']}**)\n"
            f"- Xác suất: {t1} **{p['team1_win']}%** | Hòa **{p['draw']}%** | {t2} **{p['team2_win']}%**\n"
            f"- xG: **{pred['expected_goals']['team1_xg']} - {pred['expected_goals']['team2_xg']}** | "
            f"Elo: **{elo.get('team1_elo', '--')} vs {elo.get('team2_elo', '--')}**"
        )
        return {"reply": reply, "mode": "local_fallback", "tools_called": tools_called}

    if len(teams) == 1:
        t1 = teams[0]
        prof = _execute_tool("get_team_profile", {"team_name": t1})
        tools_called.append("get_team_profile")
        reply = (
            f"📊 **Hồ sơ World Cup của {prof['team']} (từ SQLite `worldcup.db`):**\n"
            f"- Số trận đã đấu: **{prof['played']}** ({prof['wins']}T - {prof['draws']}H - {prof['losses']}B)\n"
            f"- Tỉ lệ thắng: **{prof['win_rate']}%** | TB ghi bàn: **{prof['avg_goals_for']}** bàn/trận\n"
            f"- Số kỳ WC tham dự: **{prof['tournaments']}** | Số trận Chung kết: **{prof['finals_reached']}**"
        )
        return {"reply": reply, "mode": "local_fallback", "tools_called": tools_called}

    if any(k in msg_lower for k in ["model", "mô hình", "accuracy", "chính xác", "benchmark"]):
        ov = _execute_tool("get_model_benchmark", {})
        tools_called.append("get_model_benchmark")
        lines = [
            f"🤖 **Benchmark mô hình trong SQLite (`{ov['total_matches']}` trận, `{ov['historical_matches']}` lịch sử 1930–2022 + `{ov['wc2026_matches']}` WC 2026):**"
        ]
        for m in ov.get("model_metrics", []):
            tag = " 🏆" if m.get("is_best") else ""
            lines.append(f"- **{m['model_name']}**{tag}: Accuracy **{m['accuracy']}%** | F1 **{m['f1_score']}%**")
        return {"reply": "\n".join(lines), "mode": "local_fallback", "tools_called": tools_called}

    return {
        "reply": (
            "👋 Xin chào! Bạn có thể hỏi mình bằng tiếng Việt hoặc tiếng Anh, ví dụ:\n"
            "- *\"Dự đoán Argentina vs France\"*\n"
            "- *\"Thống kê đội Brazil tại World Cup\"*\n"
            "- *\"Lịch sử đối đầu Germany và Spain\"*\n"
            "- *\"Mô hình ML nào đang chính xác nhất?\"*"
        ),
        "mode": "local_fallback",
        "tools_called": tools_called,
    }


def chat_with_agent(message: str, previous_interaction_id: str | None = None) -> dict:
    """
    Giao diện chat AI Agent:
    - Nếu có GEMINI_API_KEY / GOOGLE_API_KEY: dùng Gemini Interactions API (`gemini-4-hydrogen`)
      với Function Calling trực tiếp vào `predict.py` và `worldcup.db`.
    - Nếu chưa cấu hình API key: tự động chuyển sang Local Tool-Router Agent.
    """
    if not message or not str(message).strip():
        raise ValueError("Nội dung câu hỏi không được để trống.")

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return _local_fallback_agent(message)

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        sys_prompt = (
            "Bạn là chuyên gia phân tích bóng đá FIFA World Cup. "
            "Hãy luôn gọi các công cụ (tools) được cung cấp để lấy số liệu dự đoán ML, Elo, xG và SQLite "
            "trước khi trả lời người dùng bằng tiếng Việt súc tích, chính xác."
        )
        kwargs = {
            "model": GEMINI_MODEL,
            "tools": AGENT_TOOLS,
            "system_instruction": sys_prompt,
            "input": message,
        }
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id

        interaction = client.interactions.create(**kwargs)
        tools_called = []

        # Vòng lặp Function Calling tối đa 4 bước
        for _ in range(4):
            calls = [s for s in (interaction.steps or []) if getattr(s, "type", None) == "function_call"]
            if not calls:
                break
            tool_results = []
            for call in calls:
                tools_called.append(call.name)
                result_data = _execute_tool(call.name, dict(call.arguments or {}))
                tool_results.append(
                    {
                        "type": "function_result",
                        "call_id": call.id,
                        "name": call.name,
                        "result": {"output": result_data},
                    }
                )
            interaction = client.interactions.create(
                model=GEMINI_MODEL,
                previous_interaction_id=interaction.id,
                tools=AGENT_TOOLS,
                system_instruction=sys_prompt,
                input=tool_results,
            )

        return {
            "reply": interaction.output_text or "Không nhận được phản hồi từ Gemini.",
            "interaction_id": getattr(interaction, "id", None),
            "mode": GEMINI_MODEL,
            "tools_called": tools_called,
        }
    except Exception as exc:
        fallback = _local_fallback_agent(message)
        fallback["warning"] = f"Gemini API fallback: {exc}"
        return fallback
