"""Bước 3 (tùy chọn): tải model đã lưu và dự đoán thử từ một dòng của tập test.
Chạy: python predict.py --model xgboost --row 0
"""
import argparse
import joblib
import pandas as pd
from process import PROCESSED, ROOT, TARGET


def main():
    parser = argparse.ArgumentParser(description="Dự đoán bằng mô hình đã huấn luyện")
    parser.add_argument("--model", choices=["decision_tree", "random_forest", "xgboost"],
                        default="xgboost")
    parser.add_argument("--row", type=int, default=0,
                        help="Chỉ số dòng trong outputs/processed/test.csv")
    args = parser.parse_args()
    model_file = ROOT / "outputs" / "models" / f"{args.model}.joblib"
    if not model_file.exists():
        raise SystemExit("Chưa có model. Hãy chạy python model.py trước.")
    test = pd.read_csv(PROCESSED / "test.csv")
    if not 0 <= args.row < len(test):
        raise SystemExit(f"--row phải nằm trong 0 đến {len(test)-1}")
    model = joblib.load(model_file)  # Chỉ mở file model bạn tự tạo/đáng tin cậy.
    row = test.iloc[[args.row]].drop(columns=TARGET)
    prediction = float(model.predict(row)[0])
    print(f"Model: {args.model}")
    print(f"Dự đoán: {prediction:.2f}")
    print(f"Giá trị thực tế: {float(test.iloc[args.row][TARGET]):.2f}")


if __name__ == "__main__":
    main()
