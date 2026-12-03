# Tree-Based Regression | Machine Learning (Part 1)

**Chủ đề:** Decision Tree Regression, Random Forest Regression, XGBoost Regression.

Bộ bài tập Python hoàn chỉnh: dữ liệu CSV, tiền xử lý, 3 mô hình chạy độc lập, chọn siêu tham số bằng K-Fold Cross Validation, đánh giá MAE/RMSE/R², lưu model và đồ thị, báo cáo Markdown.

## 1. Cấu trúc thư mục

```text
Tree_Based_Regression_ML/
├── README.md                  # Hướng dẫn cài đặt và chạy
├── BAO_CAO.md                 # Báo cáo lý thuyết + quy trình thực nghiệm
├── requirements.txt           # Danh sách thư viện
├── process.py                 # Làm sạch, chia train/test, điền giá trị thiếu
├── decision_tree.py           # Mô hình Decision Tree
├── random_forest.py           # Mô hình Random Forest
├── xgboost_regression.py      # Mô hình XGBoost
├── model.py                   # Huấn luyện, tối ưu, đánh giá, so sánh
├── predict.py                 # Dùng model đã huấn luyện để dự đoán thử
├── run_all.bat                # Chạy toàn bộ trên Windows
├── data/
│   └── diabetes.csv           # Dataset có sẵn (442 hàng x 11 cột)
└── outputs/                   # Tự tạo khi chạy
    ├── comparison.md          # Bảng kết quả Markdown
    ├── comparison.csv         # Bảng kết quả CSV
    ├── processed/             # train.csv, test.csv, imputer.joblib
    ├── models/                # 3 file mô hình .joblib
    ├── metrics/               # JSON chỉ số từng mô hình
    ├── predictions/           # Giá trị thực tế/dự đoán từng mô hình
    └── figures/               # Biểu đồ phân phối, dự đoán, so sánh, đặc trưng
```

```

Nếu PowerShell báo không cho kích hoạt môi trường ảo, mở **Command Prompt** (Terminal > Select Default Profile > Command Prompt) rồi chạy `.venv\Scripts\activate.bat` thay cho lệnh activate phía trên.

**Nếu riêng `xgboost` lỗi:**

```powershell
python -m pip install --upgrade pip
python -m pip install --upgrade xgboost
```

Kiểm tra đúng Python đang sử dụng:

```powershell
python --version
python -c "import xgboost; print(xgboost.__version__)"
```

## 3. Cách chạy

**Chạy toàn bộ (khuyên dùng):**

```powershell
python process.py
python model.py
```

Hoặc dùng file `run_all.bat` (sau khi cài thư viện và kích hoạt môi trường ảo).

**Chạy từng thuật toán:**

```powershell
python process.py
python decision_tree.py
python random_forest.py
python xgboost_regression.py
```

Cả 3 file đều dùng đúng cùng `outputs/processed/train.csv` và `test.csv`. Muốn tạo bảng so sánh, chạy `python model.py` (lệnh này train cả 3 mô hình lần nữa).

**Dự đoán thử với model đã lưu:**

```powershell
python predict.py --model xgboost --row 0
```

## 4. Dataset và tiền xử lý

Bộ dữ liệu **Diabetes Regression** tích hợp trong scikit-learn, gồm 442 quan sát, 10 thuộc tính dạng số và nhãn `target` (chỉ số tiến triển bệnh được đo trong nghiên cứu). Dataset ở `data/diabetes.csv` dùng phiên bản các thuộc tính đã chuẩn hóa từ `load_diabetes()`; không dùng để đưa ra quyết định y khoa.

- Bỏ hàng trùng lặp; chuyển cột sang kiểu số, xử lý dữ liệu không hợp lệ.
- Loại hàng thiếu target và cột đặc trưng rỗng hoàn toàn.
- Chia 80% train (~353 mẫu), 20% test (~89 mẫu) với `random_state=42`.
- `SimpleImputer(strategy='median')` **chỉ fit trên train**, sau đó transform trên train/test để tránh rò rỉ dữ liệu.
- Không thực hiện StandardScaler bổ sung: mô hình cây không yêu cầu chuẩn hóa thang đo đặc trưng (dataset gốc đã được chuẩn hóa).

## 5. Đánh giá và lựa chọn

Mỗi thuật toán được tối ưu bằng `GridSearchCV` với **KFold 5 phần, shuffle=True, random_state=42**, dùng RMSE của cross-validation trên train để chọn siêu tham số. Sau đó mới đo MAE, RMSE, R² trên **test** chưa từng dùng lúc tinh chỉnh.

| Chỉ số | Ý nghĩa | Mục tiêu |
|---|---|---|
| MAE | Sai lệch tuyệt đối trung bình | Càng thấp càng tốt |
| RMSE | Căn bậc hai sai số bình phương trung bình | Càng thấp càng tốt |
| R² | Phần biến thiên của target được mô hình giải thích so với dự đoán trung bình | Càng cao càng tốt (tối đa 1) |

Mở `outputs/comparison.md` và `outputs/figures/comparison_rmse.png` để xem kết quả đo sau khi chạy. Kết quả có thể khác chút ít tùy phiên bản phần mềm.

## 6. Thuyết trình và nộp bài

Đọc `BAO_CAO.md` để trình bày: khái niệm → công thức → điểm mạnh/yếu → quy trình tiền xử lý → thực nghiệm/tuning → so sánh → kết luận. Có thể nộp toàn bộ thư mục code, báo cáo Markdown và thư mục `outputs`.

## 7. Tài liệu tham khảo

- [scikit-learn – Diabetes Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)
- [scikit-learn – DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)
- [scikit-learn – RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
- [scikit-learn – GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- [XGBoost – Scikit-Learn API](https://xgboost.readthedocs.io/en/stable/python/python_api.html)
