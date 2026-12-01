import platform
import warnings
import numpy as np
import pandas as pd
import sklearn
import xgboost

SCHEMA_VERSION = "2.0.0"


def get_runtime_versions() -> dict[str, str]:
    """Thu thập phiên bản Python và các thư viện ML cốt lõi khi đóng gói/nạp mô hình."""
    return {
        "schema_version": SCHEMA_VERSION,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def _major_minor(ver_str: str) -> tuple[int, int] | None:
    try:
        parts = str(ver_str).split(".")
        return (int(parts[0]), int(parts[1]))
    except Exception:
        return None


def check_model_compatibility(bundle: dict | None) -> dict:
    """
    Kiểm tra tương thích phiên bản giữa môi trường hiện tại và file model đã lưu.
    Trả về báo cáo chi tiết (compatible, warnings, saved_versions, current_versions).
    """
    current = get_runtime_versions()
    if not bundle or not isinstance(bundle, dict):
        return {
            "compatible": True,
            "warnings": ["Bundle trống hoặc chưa có metadata phiên bản."],
            "saved_versions": {},
            "current_versions": current,
        }

    saved = bundle.get("runtime_versions", {})
    if not saved:
        return {
            "compatible": True,
            "warnings": ["Mô hình được lưu từ phiên bản cũ chưa đính kèm runtime_versions."],
            "saved_versions": {},
            "current_versions": current,
        }

    warn_list = []
    if saved.get("schema_version") != current["schema_version"]:
        warn_list.append(
            f"Schema lệch phiên bản: saved={saved.get('schema_version')} vs current={current['schema_version']}."
        )

    for lib in ("scikit_learn", "xgboost", "numpy", "pandas"):
        s_ver = saved.get(lib)
        c_ver = current.get(lib)
        if s_ver and c_ver and _major_minor(s_ver) != _major_minor(c_ver):
            msg = (
                f"Thư viện '{lib}' khác phiên bản major.minor (saved={s_ver}, current={c_ver}). "
                "Khuyến nghị chạy lại `python Main.py` để đồng bộ pickle."
            )
            warn_list.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

    return {
        "compatible": len(warn_list) == 0,
        "warnings": warn_list,
        "saved_versions": saved,
        "current_versions": current,
    }
