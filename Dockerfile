# 1. Base image Python 3.11 tối giản
FROM python:3.11-slim

# 2. Cài đặt thư viện hệ thống cần thiết cho XGBoost / OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 3. Thiết lập thư mục làm việc
WORKDIR /app

# 4. Cài đặt dependencies Python (tận dụng Docker layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy mã nguồn dự án
COPY . .

# 6. Tự động khởi tạo model & SQLite nếu repo mới clone không đính kèm file .pkl/.db
RUN python scripts/setup_artifacts.py

# 7. Mở cổng dịch vụ Web
EXPOSE 5000

# 8. Khởi chạy bằng Production WSGI Server (Gunicorn) thay cho Flask dev server
CMD ["gunicorn", "-w", "2", "--threads", "4", "-b", "0.0.0.0:5000", "--timeout", "120", "UI.app:app"]
