"""Bước 2: Huấn luyện, cross-validation, đánh giá và so sánh 3 mô hình.

Chạy cả 3: python model.py
Chạy riêng: python decision_tree.py (tương tự hai file còn lại)
"""
from pathlib import Path
import json
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from process import ROOT, load_prepared, FIGURES

OUT = ROOT / "outputs"
MODELS = OUT / "models"
PREDICTIONS = OUT / "predictions"
METRICS = OUT / "metrics"


def train_evaluate_save(display_name, slug, estimator, param_grid):
    """GridSearchCV chỉ chạy trên train; test chỉ dùng đánh giá cuối cùng."""
    X_train, X_test, y_train, y_test = load_prepared()
    for directory in (MODELS, FIGURES, PREDICTIONS, METRICS):
        directory.mkdir(parents=True, exist_ok=True)

    print(f"\n===== {display_name.upper()} =====")
    started = time.perf_counter()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=estimator, param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv, n_jobs=1, refit=True, error_score="raise"
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)

    result = {
        "model": display_name,
        "MAE": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
        "R2": round(float(r2_score(y_test, y_pred)), 4),
        "CV_RMSE": round(float(-search.best_score_), 4),
        "time_seconds": round(time.perf_counter() - started, 2),
        "best_params": search.best_params_,
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
    }
    print(f"Siêu tham số tối ưu: {search.best_params_}")
    print(f"MAE={result['MAE']:.4f}  RMSE={result['RMSE']:.4f}  "
          f"R²={result['R2']:.4f}  CV_RMSE={result['CV_RMSE']:.4f}")

    # Lưu model đã huấn luyện để dự đoán lại không cần train.
    joblib.dump(best_model, MODELS / f"{slug}.joblib")
    (METRICS / f"{slug}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame({"Actual": y_test.to_numpy(), "Predicted": y_pred}).to_csv(
        PREDICTIONS / f"{slug}.csv", index=False
    )

    # Biểu đồ Actual vs Predicted.
    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, y_pred, alpha=0.72, s=34)
    low = float(min(np.min(y_test), np.min(y_pred)))
    high = float(max(np.max(y_test), np.max(y_pred)))
    plt.plot([low, high], [low, high], linestyle="--", linewidth=1.2)
    plt.xlabel("Thực tế (Actual)")
    plt.ylabel("Dự đoán (Predicted)")
    plt.title(f"{display_name}: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(FIGURES / f"{slug}_actual_vs_pred.png", dpi=150)
    plt.close()

    # Các mô hình cây đều cung cấp feature_importances_.
    if hasattr(best_model, "feature_importances_"):
        importance = pd.Series(best_model.feature_importances_, index=X_train.columns)
        importance = importance.sort_values(ascending=True)
        plt.figure(figsize=(7, 4.5))
        plt.barh(importance.index, importance.values)
        plt.title(f"{display_name}: Độ quan trọng thuộc tính")
        plt.xlabel("Feature importance (theo mô hình)")
        plt.tight_layout()
        plt.savefig(FIGURES / f"{slug}_feature_importance.png", dpi=150)
        plt.close()
    return result


def compare_models(results):
    """Lưu bảng CSV/Markdown và đồ thị so sánh khách quan cùng test set."""
    table = pd.DataFrame(results)
    numeric_cols = ["model", "MAE", "RMSE", "R2", "CV_RMSE", "time_seconds"]
    view = table[numeric_cols].sort_values("RMSE").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    view.to_csv(OUT / "comparison.csv", index=False)
    lines = [
        "# Bảng so sánh kết quả thực nghiệm", "",
        "Chạy cả 3 mô hình trên cùng tập test (20%, random_state=42).", "",
        "| Mô hình | MAE | RMSE | R² | CV RMSE | Thời gian (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in view.itertuples(index=False):
        lines.append(f"| {row.model} | {row.MAE:.4f} | {row.RMSE:.4f} | "
                     f"{row.R2:.4f} | {row.CV_RMSE:.4f} | {row.time_seconds:.2f} |")
    winner = view.iloc[0]
    lines += ["", f"**RMSE thấp nhất trên test:** {winner['model']} "
              f"(RMSE = {winner['RMSE']:.4f}).", "",
              "Lưu ý: kết quả là trên 1 phép chia train/test, không khẳng định một "
              "thuật toán luôn tốt hơn. Thời gian phụ thuộc máy và phiên bản thư viện."]
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.bar(view["model"], view["RMSE"])
    ax.set_ylabel("RMSE (càng thấp càng tốt)")
    ax.set_title("So sánh Decision Tree, Random Forest, XGBoost")
    for i, v in enumerate(view["RMSE"]):
        ax.text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "comparison_rmse.png", dpi=150)
    plt.close(fig)
    print("\n===== SO SÁNH 3 MÔ HÌNH (sắp xếp theo RMSE) =====")
    print(view.to_string(index=False))
    print(f"\nĐã lưu: {OUT / 'comparison.csv'} và {OUT / 'comparison.md'}")


def main():
    from decision_tree import get_config as dt_config
    from random_forest import get_config as rf_config
    from xgboost_regression import get_config as xgb_config

    configs = [
        ("Decision Tree", "decision_tree", dt_config),
        ("Random Forest", "random_forest", rf_config),
        ("XGBoost", "xgboost", xgb_config),
    ]
    results = []
    for name, slug, fn in configs:
        estimator, params = fn()
        results.append(train_evaluate_save(name, slug, estimator, params))
    compare_models(results)


if __name__ == "__main__":
    main()
