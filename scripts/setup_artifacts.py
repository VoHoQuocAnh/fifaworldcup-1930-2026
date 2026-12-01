import os
import sys
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

BEST_MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "best_model.pkl")
BUNDLE_PATH = os.path.join(BASE_DIR, "saved_models", "model_bundle.pkl")
DB_PATH = os.path.join(BASE_DIR, "UI", "worldcup.db")


def setup_artifacts(force_retrain: bool = False) -> None:
    """
    Khởi tạo tự động các tạo phẩm nhị phân (.pkl, .db) để giữ Git repository gọn nhẹ:
    1. Nếu biến môi trường MODEL_BUNDLE_URL / BEST_MODEL_URL được cấu hình (GitHub Releases),
       tự động tải file model về `saved_models/`.
    2. Nếu chưa có sẵn model cục bộ, tự động huấn luyện từ `Data/fifa.csv` qua `Main.py`.
    3. Đồng bộ cơ sở dữ liệu SQLite `UI/worldcup.db` (1.068 trận thực đấu + bảng metrics).
    """
    os.makedirs(os.path.dirname(BEST_MODEL_PATH), exist_ok=True)

    best_url = os.getenv("BEST_MODEL_URL", "").strip()
    bundle_url = os.getenv("MODEL_BUNDLE_URL", "").strip()

    if not force_retrain and best_url and not os.path.exists(BEST_MODEL_PATH):
        print(f"⬇️ Đang tải best_model.pkl từ {best_url}...")
        urllib.request.urlretrieve(best_url, BEST_MODEL_PATH)

    if not force_retrain and bundle_url and not os.path.exists(BUNDLE_PATH):
        print(f"⬇️ Đang tải model_bundle.pkl từ {bundle_url}...")
        urllib.request.urlretrieve(bundle_url, BUNDLE_PATH)

    if force_retrain or not (os.path.exists(BEST_MODEL_PATH) and os.path.exists(BUNDLE_PATH)):
        print("⚙️ Đang huấn luyện Chronological ML Pipeline từ Data/fifa.csv...")
        from Main import main as train_main

        train_main()
    else:
        print("✅ Đã tìm thấy mô hình trong saved_models/.")

    print("🗄️ Đang khởi tạo / đồng bộ cơ sở dữ liệu SQLite UI/worldcup.db...")
    from UI.database import init_db

    init_db()
    print(f"✅ Hoàn tất! Sẵn sàng khởi chạy tại {DB_PATH}.")


if __name__ == "__main__":
    force = "--retrain" in sys.argv
    setup_artifacts(force_retrain=force)
