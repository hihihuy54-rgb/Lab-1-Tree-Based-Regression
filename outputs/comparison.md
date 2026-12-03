# Bảng so sánh kết quả thực nghiệm

Chạy cả 3 mô hình trên cùng tập test (20%, random_state=42).

| Mô hình | MAE | RMSE | R² | CV RMSE | Thời gian (s) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 42.3758 | 53.1000 | 0.4678 | 57.4305 | 3.45 |
| Random Forest | 43.8420 | 53.9043 | 0.4516 | 58.3017 | 10.79 |
| Decision Tree | 49.3653 | 61.1187 | 0.2949 | 63.3916 | 1.30 |

**RMSE thấp nhất trên test:** XGBoost (RMSE = 53.1000).

Lưu ý: kết quả là trên 1 phép chia train/test, không khẳng định một thuật toán luôn tốt hơn. Thời gian phụ thuộc máy và phiên bản thư viện.
