"""Bước 1: Đọc dữ liệu, làm sạch, chia train/test, xử lý giá trị thiếu.

Chạy: python process.py
Dữ liệu có sẵn: data/diabetes.csv (442 hàng, 10 đầu vào + target)
"""
from pathlib import Path
import json
import joblib
import matplotlib
matplotlib.use("Agg")  # Lưu đồ thị ra PNG, không cần bật cửa sổ đồ họa.
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "diabetes.csv"
PROCESSED = ROOT / "outputs" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TARGET = "target"
SEED = 42


def prepare_data(csv_path=SOURCE):
    """Chỉ fit bộ điền thiếu trên train để tránh data leakage."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {csv_path}")

    df = pd.read_csv(csv_path)
    if TARGET not in df.columns:
        raise ValueError(f"File CSV phải có cột '{TARGET}'.")
    if len(df.columns) < 2:
        raise ValueError("Dataset phải chứa ít nhất một thuộc tính và cột target.")

    before = len(df)
    df = df.drop_duplicates().copy()
    # Với dataset thực nghiệm này, tất cả thuộc tính phải là số.
    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=[TARGET])
    # Loại bỏ các thuộc tính rỗng hoàn toàn (không thể điền trung vị).
    empty_columns = [c for c in df.columns if c != TARGET and df[c].isna().all()]
    df = df.drop(columns=empty_columns)
    if df.shape[1] < 2 or len(df) < 15:
        raise ValueError("Dataset sau làm sạch không đủ hàng/cột để huấn luyện.")

    X, y = df.drop(columns=TARGET), df[TARGET]
    # Giữ nguyên một tập test cố định cho cả ba mô hình.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED
    )
    imputer = SimpleImputer(strategy="median", keep_empty_features=False)
    # QUAN TRỌNG: fit trên train, transform trên cả train và test.
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X.columns)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(PROCESSED / "train.csv", index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(PROCESSED / "test.csv", index=False)
    joblib.dump(imputer, PROCESSED / "imputer.joblib")
    info = {
        "source": str(csv_path.name),
        "rows_before": before, "rows_cleaned": len(df),
        "n_features": len(X.columns), "features": X.columns.tolist(),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "test_size": 0.2, "random_state": SEED,
        "removed_empty_columns": empty_columns,
        "missing_after_imputation": int(X_train.isna().sum().sum() + X_test.isna().sum().sum()),
        "target_mean": float(y.mean()), "target_min": float(y.min()),
        "target_max": float(y.max()),
    }
    (PROCESSED / "data_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plt.figure(figsize=(7, 4))
    plt.hist(y, bins=22, edgecolor="white")
    plt.xlabel("Giá trị mục tiêu (target)")
    plt.ylabel("Số lượng mẫu")
    plt.title("Phân phối biến mục tiêu — Diabetes")
    plt.tight_layout()
    plt.savefig(FIGURES / "target_distribution.png", dpi=150)
    plt.close()

    print("=== TIỀN XỬ LÝ THÀNH CÔNG ===")
    print(f"Dữ liệu: {len(df)} mẫu, {X.shape[1]} thuộc tính")
    print(f"Train: {len(X_train)} mẫu | Test: {len(X_test)} mẫu")
    print(f"File train/test: {PROCESSED}")
    return X_train, X_test, y_train, y_test


def load_prepared():
    """Nạp đúng cùng tập train/test ở các file thuật toán."""
    train_path, test_path = PROCESSED / "train.csv", PROCESSED / "test.csv"
    if not (train_path.exists() and test_path.exists()):
        print("Chưa có dữ liệu xử lý; đang chạy process.py tự động...")
        prepare_data()
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return (train.drop(columns=TARGET), test.drop(columns=TARGET),
            train[TARGET], test[TARGET])


if __name__ == "__main__":
    prepare_data()
