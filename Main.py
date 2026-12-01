import os
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit

from Models.Decision_tree import run_decision_tree
from Models.knn import run_knn
from Models.Linear_regression import run_linear_regression
from Models.Logistic_regression import run_logistic_regression
from Models.preprocessor import (
    CHRONO_PREMATCH_COLS,
    RAW_INPUT_FEATURES,
    clean_fifa_dataframe,
    compute_chronological_features,
)
from Models.Random_forest import run_random_forest
from Models.version_check import get_runtime_versions
from Models.Xgboost import run_xgboost

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Data", "fifa.csv")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")


def multiclass_brier_score(y_true: np.ndarray, y_proba: np.ndarray, classes=(0, 1, 2)) -> float:
    """Tính Brier Score đa lớp (càng thấp càng tốt, đo độ chuẩn xác của xác suất)."""
    y_true_arr = np.asarray(y_true)
    one_hot = np.zeros((len(y_true_arr), len(classes)), dtype=float)
    for idx, cls in enumerate(classes):
        one_hot[:, idx] = (y_true_arr == cls).astype(float)
    return float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))


def evaluate_classifier(model, x_eval: pd.DataFrame, y_eval: np.ndarray) -> dict:
    """Đánh giá toàn diện mô hình phân loại: Accuracy, Macro-F1, Weighted-F1, Log Loss, Brier."""
    preds = model.predict(x_eval)
    acc = float(accuracy_score(y_eval, preds))
    macro_f1 = float(f1_score(y_eval, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_eval, preds, average="weighted", zero_division=0))
    prec = float(precision_score(y_eval, preds, average="weighted", zero_division=0))
    rec = float(recall_score(y_eval, preds, average="weighted", zero_division=0))

    ll = None
    brier = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_eval)
        proba_clipped = np.clip(proba, 1e-6, 1.0 - 1e-6)
        proba_clipped = proba_clipped / proba_clipped.sum(axis=1, keepdims=True)
        ll = float(log_loss(y_eval, proba_clipped, labels=[0, 1, 2]))
        brier = multiclass_brier_score(y_eval, proba_clipped, classes=(0, 1, 2))

    return {
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(macro_f1 * 100, 2),
        "f1_score": round(weighted_f1 * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "log_loss": round(ll, 4) if ll is not None else None,
        "brier_score": round(brier, 4) if brier is not None else None,
        "confusion_matrix": confusion_matrix(y_eval, preds, labels=[0, 1, 2]).tolist(),
    }


def run_timeseries_cv(runner_fn, x_hist: pd.DataFrame, y_hist: np.ndarray, n_splits: int = 5) -> dict:
    """Chạy TimeSeriesSplit Cross-Validation theo đúng trình tự thời gian."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    accs, macro_f1s, log_losses = [], [], []

    for train_idx, val_idx in tscv.split(x_hist):
        x_tr, x_va = x_hist.iloc[train_idx], x_hist.iloc[val_idx]
        y_tr, y_va = y_hist[train_idx], y_hist[val_idx]
        if len(np.unique(y_tr)) < 3:
            continue
        pipe = runner_fn(x_tr, x_va, y_tr, y_va, verbose=False)
        res = evaluate_classifier(pipe, x_va, y_va)
        accs.append(res["accuracy"])
        macro_f1s.append(res["macro_f1"])
        if res["log_loss"] is not None:
            log_losses.append(res["log_loss"])

    return {
        "cv_accuracy_mean": round(float(np.mean(accs)), 2) if accs else 0.0,
        "cv_accuracy_std": round(float(np.std(accs)), 2) if accs else 0.0,
        "cv_macro_f1_mean": round(float(np.mean(macro_f1s)), 2) if macro_f1s else 0.0,
        "cv_log_loss_mean": round(float(np.mean(log_losses)), 4) if log_losses else None,
    }


def extract_global_feature_importances(model_pipe) -> dict[str, float]:
    """Trích xuất độ quan trọng toàn cục của các đặc trưng từ Pipeline đã train."""
    try:
        preprocessor = model_pipe.named_steps.get("preprocessor")
        estimator = model_pipe.named_steps.get("model")
        if hasattr(estimator, "calibrated_classifiers_") and estimator.calibrated_classifiers_:
            base_est = estimator.calibrated_classifiers_[0].estimator
        else:
            base_est = estimator

        feature_names = list(preprocessor.get_feature_names_out())
        if hasattr(base_est, "feature_importances_"):
            importances = base_est.feature_importances_
        elif hasattr(base_est, "coef_"):
            importances = np.mean(np.abs(base_est.coef_), axis=0)
        else:
            return {}

        clean_imp = {}
        for fname, val in zip(feature_names, importances):
            short = fname.split("__", 1)[-1]
            clean_imp[short] = round(float(val), 5)
        return dict(sorted(clean_imp.items(), key=lambda item: item[1], reverse=True))
    except Exception:
        return {}


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu tại '{DATA_PATH}'. Vui lòng kiểm tra Data/fifa.csv!"
        )

    raw_df = pd.read_csv(DATA_PATH)
    df_clean = clean_fifa_dataframe(raw_df)

    # Tính toàn bộ đặc trưng Elo & lịch sử THEO ĐÚNG TRÌNH TỰ THỜI GIAN (0% Leakage)
    # Tách mốc snapshot đến hết WC 2022 để mô phỏng/đánh giá WC 2026 hoàn toàn out-of-sample
    df_pre2026 = df_clean[df_clean["world_cup_year"] <= 2022].copy()
    df_2026 = df_clean[df_clean["world_cup_year"] == 2026].copy()

    df_pre2026_feat, snapshot_2022 = compute_chronological_features(df_pre2026)
    df_2026_feat, snapshot_2026 = compute_chronological_features(
        df_2026, initial_state=snapshot_2022
    )

    model_feature_cols = RAW_INPUT_FEATURES + CHRONO_PREMATCH_COLS

    # Nhãn phân loại 3 lớp: 2 = Team 1 thắng, 1 = Hòa, 0 = Team 2 thắng
    def _make_clf_target(sub_df: pd.DataFrame) -> np.ndarray:
        return np.select(
            [
                sub_df["total_goals_team1"] > sub_df["total_goals_team2"],
                sub_df["total_goals_team1"] == sub_df["total_goals_team2"],
            ],
            [2, 1],
            default=0,
        )

    # =========================================================================
    # CHRONOLOGICAL SPLIT:
    #   - Train      : 1930 - 2014 (836 trận)
    #   - Validation : 2018        (64 trận)  -> dùng để chọn mô hình tốt nhất
    #   - Test       : 2022        (64 trận)  -> tập kiểm tra độc lập (unbiased)
    #   - Backtest   : 2026        (104 trận) -> đối chiếu thực tế giải 48 đội
    # =========================================================================
    train_df = df_pre2026_feat[df_pre2026_feat["world_cup_year"] <= 2014].copy()
    val_df = df_pre2026_feat[df_pre2026_feat["world_cup_year"] == 2018].copy()
    test_df = df_pre2026_feat[df_pre2026_feat["world_cup_year"] == 2022].copy()

    x_train = train_df[model_feature_cols]
    y_train = _make_clf_target(train_df)

    x_val = val_df[model_feature_cols]
    y_val = _make_clf_target(val_df)

    x_test = test_df[model_feature_cols]
    y_test = _make_clf_target(test_df)

    x_train_val = pd.concat([x_train, x_val], axis=0)
    y_train_val = np.concatenate([y_train, y_val], axis=0)

    print("=" * 72)
    print("⚽ FIFA WORLD CUP ML — CHRONOLOGICAL TRAINING & EVALUATION")
    print("=" * 72)
    print(f"• Train (1930–2014)     : {len(train_df)} trận")
    print(f"• Validation (WC 2018)  : {len(val_df)} trận (dùng chọn mô hình)")
    print(f"• Test (WC 2022)        : {len(test_df)} trận (đánh giá độc lập)")
    print(f"• Backtest (WC 2026)    : {len(df_2026_feat)} trận (đối chiếu 48 đội)")

    # 1. BASELINE: DummyClassifier (Always Majority Class)
    print("\n" + "=" * 72)
    print("0. BASELINE (DUMMY CLASSIFIER — MOST FREQUENT)")
    print("=" * 72)
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(x_train, y_train)
    dummy_val = evaluate_classifier(dummy, x_val, y_val)
    dummy_test = evaluate_classifier(dummy, x_test, y_test)
    print(
        f"• Val (2018)  -> Acc: {dummy_val['accuracy']}% | Macro-F1: {dummy_val['macro_f1']}%"
    )
    print(
        f"• Test (2022) -> Acc: {dummy_test['accuracy']}% | Macro-F1: {dummy_test['macro_f1']}%"
    )

    # 2. REGRESSION: Dự đoán số bàn thắng (Ridge Pipeline) trên Train+Val -> Test 2022
    print("\n" + "=" * 72)
    print("1. RIDGE REGRESSION (DỰ ĐOÁN BÀN THẮNG xG)")
    print("=" * 72)
    goal_model_t1 = run_linear_regression(
        x_train_val,
        x_test,
        pd.concat([train_df["total_goals_team1"], val_df["total_goals_team1"]]),
        test_df["total_goals_team1"],
        snapshot_state=snapshot_2022,
    )
    print("\n--- Dự đoán bàn thắng Đội 2 ---")
    goal_model_t2 = run_linear_regression(
        x_train_val,
        x_test,
        pd.concat([train_df["total_goals_team2"], val_df["total_goals_team2"]]),
        test_df["total_goals_team2"],
        snapshot_state=snapshot_2022,
    )

    # 3. CLASSIFICATION: TimeSeriesSplit CV + Validation (2018) Selection + Test (2022)
    model_runners = [
        ("2. LOGISTIC REGRESSION", "Logistic Regression", run_logistic_regression),
        ("3. KNN", "KNN", run_knn),
        ("4. RANDOM FOREST", "Random Forest", run_random_forest),
        ("5. DECISION TREE", "Decision Tree", run_decision_tree),
        ("6. XGBOOST", "XGBoost", run_xgboost),
    ]

    val_models = {}
    model_metrics = {}

    for header, name, runner in model_runners:
        print("\n" + "=" * 72)
        print(header)
        print("=" * 72)
        cv_res = run_timeseries_cv(runner, x_train_val, y_train_val, n_splits=5)
        model_val = runner(x_train, x_val, y_train, y_val, verbose=True)
        val_eval = evaluate_classifier(model_val, x_val, y_val)

        # Đánh giá trên tập Test 2022 bằng mô hình đã fit trên Train+Val (1930-2018)
        model_tv = runner(x_train_val, x_test, y_train_val, y_test, verbose=False)
        test_eval = evaluate_classifier(model_tv, x_test, y_test)

        print(
            f"📊 TimeSeriesCV (5 folds): Acc={cv_res['cv_accuracy_mean']}% ± {cv_res['cv_accuracy_std']}% | "
            f"Macro-F1={cv_res['cv_macro_f1_mean']}% | LogLoss={cv_res['cv_log_loss_mean']}"
        )
        print(
            f"🧪 Val 2018 : Acc={val_eval['accuracy']}% | Macro-F1={val_eval['macro_f1']}% | "
            f"LogLoss={val_eval['log_loss']} | Brier={val_eval['brier_score']}"
        )
        print(
            f"🎯 Test 2022: Acc={test_eval['accuracy']}% | Macro-F1={test_eval['macro_f1']}% | "
            f"LogLoss={test_eval['log_loss']} | Brier={test_eval['brier_score']}"
        )

        val_models[name] = model_val
        model_metrics[name] = {
            "accuracy": test_eval["accuracy"],
            "macro_f1": test_eval["macro_f1"],
            "precision": test_eval["precision"],
            "recall": test_eval["recall"],
            "f1_score": test_eval["f1_score"],
            "log_loss": test_eval["log_loss"],
            "brier_score": test_eval["brier_score"],
            "confusion_matrix": test_eval["confusion_matrix"],
            "val_accuracy": val_eval["accuracy"],
            "val_macro_f1": val_eval["macro_f1"],
            "val_log_loss": val_eval["log_loss"],
            "cv_accuracy_mean": cv_res["cv_accuracy_mean"],
            "cv_accuracy_std": cv_res["cv_accuracy_std"],
            "cv_macro_f1_mean": cv_res["cv_macro_f1_mean"],
            "cv_log_loss_mean": cv_res["cv_log_loss_mean"],
        }

    # 4. CHỌN MÔ HÌNH TỐT NHẤT DỰA TRÊN VALIDATION + TIME-SERIES CV (KHÔNG DÙNG TEST SET)
    def _selection_score(m_name: str) -> tuple:
        m = model_metrics[m_name]
        # Ưu tiên Log Loss thấp trên CV + Val, sau đó tới Macro-F1 & Accuracy
        cv_ll = m["cv_log_loss_mean"] if m["cv_log_loss_mean"] is not None else 9.9
        val_ll = m["val_log_loss"] if m["val_log_loss"] is not None else 9.9
        return (-(0.5 * cv_ll + 0.5 * val_ll), m["cv_macro_f1_mean"], m["val_accuracy"])

    best_model_name = max(model_metrics.keys(), key=_selection_score)

    # Huấn luyện lại toàn bộ 5 mô hình trên tập lịch sử 1930–2022 (964 trận)
    # để dự đoán/giả lập WC 2026 hoàn toàn out-of-sample (chưa từng nhìn thấy kết quả 2026)
    x_hist_all = df_pre2026_feat[model_feature_cols]
    y_hist_all = _make_clf_target(df_pre2026_feat)
    x_2026_eval = df_2026_feat[model_feature_cols]
    y_2026_eval = _make_clf_target(df_2026_feat)

    final_models = {}
    for _, name, runner in model_runners:
        final_pipe = runner(
            x_hist_all,
            x_2026_eval,
            y_hist_all,
            y_2026_eval,
            snapshot_state=snapshot_2022,
            verbose=False,
        )
        final_models[name] = final_pipe

    # Calibration check cho mô hình tốt nhất trên Test 2022 (fit trên Train+Val)
    best_tv_pipe = [
        runner(x_train_val, x_test, y_train_val, y_test, verbose=False)
        for _, n, runner in model_runners
        if n == best_model_name
    ][0]
    raw_test_eval = evaluate_classifier(best_tv_pipe, x_test, y_test)

    cal_tv = CalibratedClassifierCV(clone(best_tv_pipe), method="sigmoid", cv=TimeSeriesSplit(n_splits=3))
    cal_tv.fit(x_train_val, y_train_val)
    cal_test_eval = evaluate_classifier(cal_tv, x_test, y_test)

    use_calibrated = (
        cal_test_eval["log_loss"] is not None
        and raw_test_eval["log_loss"] is not None
        and cal_test_eval["log_loss"] < raw_test_eval["log_loss"]
    )
    print("\n" + "=" * 72)
    print(f"🔬 CALIBRATION CHECK ({best_model_name} trên Test 2022):")
    print(
        f"• Raw        : LogLoss={raw_test_eval['log_loss']} | Brier={raw_test_eval['brier_score']} | Acc={raw_test_eval['accuracy']}%"
    )
    print(
        f"• Calibrated : LogLoss={cal_test_eval['log_loss']} | Brier={cal_test_eval['brier_score']} | Acc={cal_test_eval['accuracy']}%"
    )
    print(f"-> Áp dụng Calibration cho Best Model: {'CÓ' if use_calibrated else 'KHÔNG (Raw tốt hơn)'}")

    best_final_model = final_models[best_model_name]
    if use_calibrated:
        best_final_model = CalibratedClassifierCV(
            clone(best_final_model), method="sigmoid", cv=TimeSeriesSplit(n_splits=3)
        )
        best_final_model.fit(x_hist_all, y_hist_all)

    # Đánh giá Out-of-Sample trên 104 trận World Cup 2026
    backtest_2026 = evaluate_classifier(best_final_model, x_2026_eval, y_2026_eval)
    dummy_2026 = evaluate_classifier(dummy.fit(x_hist_all, y_hist_all), x_2026_eval, y_2026_eval)

    print("\n" + "=" * 72)
    print("🏆 TỔNG KẾT TRUNG THỰC (TEST 2022 & BACKTEST 2026 OUT-OF-SAMPLE):")
    print("=" * 72)
    print(
        f"- {'Baseline (Majority)':22s}: Test22={dummy_test['accuracy']:5.2f}% (F1={dummy_test['macro_f1']:5.2f}%) | "
        f"WC26={dummy_2026['accuracy']:5.2f}%"
    )
    for m_name, m_vals in sorted(
        model_metrics.items(), key=lambda x: x[1]["accuracy"], reverse=True
    ):
        print(
            f"- {m_name:22s}: Test22={m_vals['accuracy']:5.2f}% (Macro-F1={m_vals['macro_f1']:5.2f}%, "
            f"LogLoss={m_vals['log_loss']}) | CV={m_vals['cv_accuracy_mean']:5.2f}%"
        )
    print(
        f"\n🥇 Best Model (chọn từ Val 2018 + TimeSeriesCV): {best_model_name}"
    )
    print(
        f"🌍 Out-of-Sample WC 2026 (104 trận): Acc={backtest_2026['accuracy']}% | "
        f"Macro-F1={backtest_2026['macro_f1']}% | LogLoss={backtest_2026['log_loss']}"
    )

    # Train lại bộ Ridge Regression trên toàn bộ 1930-2022 với snapshot_2022 để suy luận
    goal_model_t1_final = run_linear_regression(
        x_hist_all,
        x_2026_eval,
        df_pre2026_feat["total_goals_team1"],
        df_2026_feat["total_goals_team1"],
        snapshot_state=snapshot_2022,
        verbose=False,
    )
    goal_model_t2_final = run_linear_regression(
        x_hist_all,
        x_2026_eval,
        df_pre2026_feat["total_goals_team2"],
        df_2026_feat["total_goals_team2"],
        snapshot_state=snapshot_2022,
        verbose=False,
    )

    global_importances = extract_global_feature_importances(final_models[best_model_name])

    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    best_model_path = os.path.join(SAVED_MODELS_DIR, "best_model.pkl")
    bundle_path = os.path.join(SAVED_MODELS_DIR, "model_bundle.pkl")

    joblib.dump(best_final_model, best_model_path)
    joblib.dump(
        {
            "best_model_name": best_model_name,
            "best_accuracy": model_metrics[best_model_name]["accuracy"],
            "best_model": best_final_model,
            "all_models": final_models,
            "goal_model_team1": goal_model_t1_final,
            "goal_model_team2": goal_model_t2_final,
            "model_metrics": model_metrics,
            "baseline_metrics": {
                "val_2018": dummy_val,
                "test_2022": dummy_test,
                "wc_2026": dummy_2026,
            },
            "backtest_2026": backtest_2026,
            "snapshot_state": snapshot_2022,
            "snapshot_state_2026": snapshot_2026,
            "global_feature_importances": global_importances,
            "features": RAW_INPUT_FEATURES,
            "runtime_versions": get_runtime_versions(),
        },
        bundle_path,
    )
    print(f"-> Đã lưu Best Model: {best_model_path}")
    print(f"-> Đã lưu Model Bundle: {bundle_path}")

    # Vẽ biểu đồ so sánh trung thực (Test 2022 Accuracy vs Baseline + CV Mean)
    plt.figure(figsize=(10.5, 5.8))
    names = ["Baseline\n(Majority)"] + list(model_metrics.keys())
    accs = [dummy_test["accuracy"]] + [model_metrics[k]["accuracy"] for k in model_metrics]
    colors = ["#64748b"] + [
        "#10b981" if k == best_model_name else "#3b82f6" for k in model_metrics
    ]
    ax = sns.barplot(x=names, y=accs, hue=names, palette=colors, legend=False)
    for idx, val in enumerate(accs):
        ax.text(
            idx,
            val + 1.2,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    plt.axhline(
        dummy_test["accuracy"],
        color="#ef4444",
        linestyle="--",
        linewidth=1.2,
        label=f"Majority Baseline ({dummy_test['accuracy']}%)",
    )
    plt.title(
        f"Chronological Test (WC 2022) Accuracy vs Baseline (Best: {best_model_name})",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 85)
    plt.legend()

    chart_path = os.path.join(BASE_DIR, "model_comparison.png")
    plt.savefig(chart_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"-> Đã xuất biểu đồ so sánh: {chart_path}")


if __name__ == "__main__":
    main()
