<div align="center">

# ⚽ FiFaWorldCup 1930–2026

**Dự đoán kết quả trận đấu, giải thích mô hình bằng SHAP, mô phỏng World Cup 2026 (48 đội — 104 trận) và trợ lý AI Agent.**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-TreeSHAP-green)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

[Tính năng](#-tính-năng) · [Cài đặt](#-cài-đặt--chạy-nhanh) · [Kết quả mô hình](#-kết-quả-mô-hình) · [Cấu trúc](#-cấu-trúc-dự-án)

</div>

---

## ✨ Tính năng

- **Pipeline chống rò rỉ dữ liệu** — Tính Elo động, phong độ 5 trận (`form5`) và hiệu số bàn thắng theo đúng thứ tự thời gian trước mỗi trận.
- **Mô phỏng World Cup 2026 (104 trận)** — Đầy đủ 12 bảng (`A–L`), chọn 8 đội hạng ba xuất sắc nhất vào vòng `R32` đến Chung kết và đối chiếu kết quả thực tế.
- **Explainable AI (SHAP)** — Giải thích trọng số toàn cục và đóng góp đặc trưng cục bộ cho từng cặp đấu.
- **AI Agent hỏi đáp** — Kết hợp Gemini API (Function Calling) và bộ định tuyến cục bộ (chạy được cả khi chưa có `GEMINI_API_KEY`).
- **Giao diện Web 3D Deck** — 5 màn hình trực quan (Match Arena, AI Council, Radar & Poisson Matrix, Simulator, Groups A–L) + chat AI.

---

## ⚙️ Cài đặt & Chạy nhanh

### Chạy bằng Python

```bash
git clone https://github.com/VoHoQuocAnh/FiFaWorldCup-1930-2026-.git
cd FiFaWorldCup-1930-2026-

python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows (Linux/macOS: source .venv/bin/activate)

pip install -r requirements.txt
python scripts/setup_artifacts.py   # Tự động tạo model .pkl và SQLite .db
python UI/app.py                    # Mở http://127.0.0.1:5000
```

<details>
<summary>Các lệnh khác (CLI, Train lại, Pytest, Gemini API Key)</summary>

```bash
# Bật Gemini AI Agent (tùy chọn)
$env:GEMINI_API_KEY="your_api_key_here"

# Dự đoán nhanh trên Terminal
python predict.py --team1 "Spain" --team2 "Argentina" --stage "Final" --year 2026

# Huấn luyện lại mô hình & xuất biểu đồ
python Main.py

# Chạy kiểm thử tự động
pytest -v
```

</details>

### Chạy bằng Docker

```bash
docker-compose up --build -d        # Mở http://localhost:2912
```

---

## 📊 Kết quả mô hình

Dữ liệu gồm **1.068 trận thực đấu** (`1930–2026`), chia theo mốc thời gian: Train `1930–2014` (`836`), Val `2018` (`64`), Test `2022` (`64`) và Backtest `2026` (`104`).

![So sánh mô hình với Baseline](model_comparison.png)

| Mô hình | CV 5-fold | Val 2018 | Test 2022 | Log Loss (2022) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Majority)** | — | 40.62% | 45.31% | — |
| **XGBoost** | **53.20%** | 51.56% | **56.25%** | **0.9992** |
| **Logistic Regression** | 48.27% | 48.44% | **56.25%** | 1.0883 |
| **Random Forest (Calibrated)** | 48.40% | 48.44% | 54.69% | 1.0107 |
| **KNN (`k=15`)** | 49.47% | **54.69%** | 51.56% | 1.2127 |
| **Decision Tree** | 44.67% | 48.44% | 54.69% | 1.1924 |

> Kiểm chứng Out-of-Sample trên **104 trận World Cup 2026**: đạt **60.58% Accuracy** (`+12.50%` so với Majority Baseline `48.08%`) và **0.8992 Log Loss**.

---

## 📁 Cấu trúc dự án

```text
├── Data/               # Dữ liệu gốc fifa.csv
├── Models/             # Tiền xử lý Elo/OOF & các pipeline ML
├── UI/                 # Flask API, SQLite, AI Agent & giao diện Web
├── scripts/            # Khởi tạo model .pkl & database .db
├── tests/              # Kiểm thử Pytest
├── Main.py             # Huấn luyện & đánh giá mô hình
├── predict.py          # Dự đoán qua CLI
└── docker-compose.yml  # Triển khai Docker + Gunicorn
```

---

## 👤 Tác giả

**Võ Hồ Quốc Anh** — [GitHub](https://github.com/VoHoQuocAnh) · vohoquocanh2024@gmail.com
