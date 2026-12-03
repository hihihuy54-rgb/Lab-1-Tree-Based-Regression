# BÁO CÁO MÔN MÁY HỌC

## PART 1 – REGRESSION ALGORITHMS
### TREE-BASED: DECISION TREE, RANDOM FOREST, XGBOOST REGRESSION

## 1. Giới thiệu

**Bài toán hồi quy** trong Machine Learning dự đoán biến mục tiêu liên tục (ví dụ giá nhà, nhu cầu bán hàng, chỉ số sức khỏe) từ các thuộc tính đầu vào. Trong nhóm thuật toán dựa trên cây (tree-based), không gian đặc trưng được chia thành nhiều vùng theo quy tắc điều kiện; mỗi vùng cung cấp một giá trị dự đoán.

**Mục tiêu bài thực hành:** cài đặt và thực nghiệm 3 thuật toán trên cùng dataset; tiền xử lý đúng quy trình; điều chỉnh siêu tham số; đánh giá công bằng bằng MAE/RMSE/R²; chỉ ra ưu điểm, hạn chế và trường hợp ứng dụng.

## 2. Cơ sở lý thuyết

### 2.1. Decision Tree Regression

**Khái niệm:** Cây quyết định hồi quy chia tập dữ liệu theo các điều kiện như `bmi <= 0.01`, `bp > 0.03` để các mẫu nằm trong cùng nút lá có giá trị mục tiêu gần nhau. Dự đoán của một lá thường là **trung bình target** của các mẫu huấn luyện tại lá đó.

Một tiêu chí chia nút phổ biến là giảm tổng bình phương sai số (squared error):

\[
SSE(t) = \sum_{i \in t} (y_i - \bar{y}_t)^2
\]

Chọn phép chia có tổng SSE của các nút con nhỏ nhất (tương đương tối ưu độ giảm impurity).

**Quy trình:** bắt đầu tại gốc → xét các cách tách theo thuộc tính/ngưỡng → chọn tách tốt nhất → tiếp tục đến điều kiện dừng → dự đoán theo trung bình của lá.

**Tham số thực nghiệm:** `max_depth`, `min_samples_leaf`, `min_samples_split`.

**Ưu:** dễ diễn giải, mô hình quan hệ phi tuyến, ít cần chuẩn hóa. **Nhược:** dễ overfit nếu cây sâu, dự đoán có thể biến động lớn khi thay đổi dữ liệu.

### 2.2. Random Forest Regression

**Khái niệm:** Random Forest là phương pháp **Bagging/Ensemble** gồm nhiều cây quyết định. Mỗi cây được huấn luyện bằng mẫu lấy lại (bootstrap) và sử dụng tập con đặc trưng ở các nút tách; kết quả dự đoán cuối là **trung bình** kết quả từ toàn bộ cây.

\[
\hat{y}_{RF}(x) = \frac{1}{B}\sum_{b=1}^{B} T_b(x)
\]

Trong đó `B` là số cây, `T_b(x)` là dự đoán của cây thứ `b`.

**Quy trình:** lấy mẫu bootstrap → xây dựng nhiều cây có ngẫu nhiên hóa → cho mỗi cây dự đoán → lấy trung bình để tạo kết quả cuối.

**Tham số:** `n_estimators`, `max_depth`, `min_samples_leaf`.

**Ưu:** thường giảm phương sai so với cây đơn, xử lý phi tuyến, tương đối ổn định. **Nhược:** khó giải thích hơn, lớn và chậm hơn cây đơn.

### 2.3. XGBoost Regression

**Khái niệm:** XGBoost (Extreme Gradient Boosting) là phương pháp tăng cường theo **Boosting**: xây dựng các cây tuần tự, mỗi cây mới giảm sai số của các cây trước bằng cách tối ưu hàm mất mát và thành phần regularization.

Công thức tổng quát của dự đoán:

\[
\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(x_i)
\]

Trong đó `f_t` là cây thứ `t`, `η` là `learning_rate`; với hồi quy dùng `objective='reg:squarederror'`.

Hàm mục tiêu tổng quát:

\[
\mathcal{L} = \sum_i l(y_i, \hat{y}_i) + \sum_t \Omega(f_t)
\]

`l` đo sai số dự đoán; `Ω` giúp hạn chế độ phức tạp cây. XGBoost sử dụng thông tin đạo hàm bậc nhất/bậc hai để tối ưu phép tách.

**Tham số:** `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`.

**Ưu:** thường cho độ chính xác cao trên dữ liệu dạng bảng, regularization, hỗ trợ nhiều cơ chế tối ưu. **Nhược:** nhiều siêu tham số, cần tuning; có thể overfit và huấn luyện tốn tài nguyên.

### 2.4. So sánh ba thuật toán

| Tiêu chí | Decision Tree | Random Forest | XGBoost |
|---|---|---|---|
| Cách kết hợp | Một cây | Nhiều cây học song song/tương đối độc lập | Nhiều cây học tuần tự |
| Phương pháp | Tree | Bagging | Gradient Boosting |
| Khả năng diễn giải | Cao | Trung bình/thấp | Thấp |
| Rủi ro overfit | Cao nếu không cắt tỉa | Thường giảm so với cây đơn | Cần kiểm soát learning rate/độ sâu |
| Tốc độ với cấu hình nhỏ | Thường nhanh nhất | Trung bình | Phụ thuộc tham số |
| Dữ liệu phù hợp | Bảng, phi tuyến | Bảng, phi tuyến | Bảng, quan hệ phức tạp |

## 3. Dataset và phương pháp thực nghiệm

### 3.1. Dataset

Sử dụng **Diabetes Regression** từ scikit-learn, gồm **442 mẫu**, **10 thuộc tính đầu vào** (`age`, `sex`, `bmi`, `bp`, `s1`, `s2`, `s3`, `s4`, `s5`, `s6`) và **1 target liên tục** (đại lượng tiến triển được ghi nhận trong bộ dữ liệu). Đây là bộ dữ liệu học thuật, **không phải mô hình chẩn đoán**. CSV nằm tại `data/diabetes.csv`.

### 3.2. Pipeline tiền xử lý

1. Đọc CSV qua `pandas` và kiểm tra cột target.
2. Xóa bản ghi trùng; chuyển các cột sang số; loại bản ghi thiếu nhãn và cột rỗng hoàn toàn.
3. Chia dữ liệu thành train 80%, test 20%, dùng seed 42. **Không dùng test để chọn siêu tham số.**
4. Điền giá trị thiếu bằng `SimpleImputer(strategy='median')`. Chỉ `fit` trên train rồi `transform` trên cả train và test.
5. Lưu dữ liệu đã xử lý thành `outputs/processed/train.csv` và `test.csv` để tất cả mô hình nhận cùng dữ liệu.

**Lưu ý:** Dataset gốc đã chuẩn hóa thuộc tính; tree-based models thường không đòi hỏi chuẩn hóa thêm. Đối với dataset không chuẩn hóa, các mô hình này vẫn có thể học hiệu quả.

### 3.3. Huấn luyện và tối ưu siêu tham số

Dùng `GridSearchCV` với `KFold(n_splits=5, shuffle=True, random_state=42)` **chỉ trên tập train**. Tiêu chí chọn là `neg_root_mean_squared_error`. Huấn luyện lại mô hình tốt nhất trên toàn train và chỉ sau đó đánh giá test.

Các cấu hình được tìm kiếm trong project:

| Thuật toán | Tham số thử |
|---|---|
| Decision Tree | `max_depth` = [2,4,6,None]; `min_samples_leaf` = [1,3,8]; `min_samples_split` = [2,5] |
| Random Forest | `n_estimators` = [80,150]; `max_depth` = [5,None]; `min_samples_leaf` = [1,3] |
| XGBoost | `n_estimators` = [100,200]; `max_depth` = [2,3]; `learning_rate` = [0.05,0.10]; `subsample` = [0.9] |

### 3.4. Các thước đo

Với `n` mẫu test, giá trị thực tế `yᵢ` và dự đoán `ŷᵢ`:

**MAE:**

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
\]

**RMSE:**

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
\]

**R²:**

\[
R^2=1-\frac{\sum_i(y_i-\hat{y}_i)^2}{\sum_i(y_i-\bar{y})^2}
\]

MAE/RMSE **càng nhỏ càng tốt**, R² **càng lớn càng tốt**; R² có thể âm khi mô hình kém hơn cách dự đoán giá trị trung bình trên tập test.

## 4. Code và quy trình chạy

- `process.py`: tiền xử lý, lưu train/test, lưu biểu đồ phân phối.
- `decision_tree.py`: cấu hình mô hình cây hồi quy.
- `random_forest.py`: cấu hình mô hình rừng ngẫu nhiên.
- `xgboost_regression.py`: cấu hình mô hình tăng cường gradient.
- `model.py`: huấn luyện, cross-validation, đánh giá, lưu mô hình và so sánh.
- `predict.py`: dùng lại mô hình đã lưu để minh họa dự đoán.

Các lệnh chạy chính:

```bash
python -m pip install -r requirements.txt
python process.py
python model.py
python predict.py --model xgboost --row 0
```

## 5. Kết quả thực nghiệm

**Kết quả thực nghiệm đã chạy** (dataset Diabetes, train/test 80/20, seed 42, 5-fold CV trên train). File kết quả máy tự tạo: `outputs/comparison.md` và `outputs/comparison.csv`.

| Mô hình | MAE (test) | RMSE (test) | R² (test) | CV RMSE (train) |
|---|---:|---:|---:|---:|
| Decision Tree | 49.3653 | 61.1187 | 0.2949 | 63.3916 |
| Random Forest | 43.8420 | 53.9043 | 0.4516 | 58.3017 |
| XGBoost | **42.9133** | **52.7283** | **0.4752** | **57.9703** |

**Nhận xét:** XGBoost có RMSE nhỏ nhất trên test (52.7283), thấp hơn Random Forest 1.1760 đơn vị và thấp hơn Decision Tree 8.3904 đơn vị. R² của XGBoost đạt 0.4752; mô hình vẫn còn sai số đáng kể. Random Forest cũng cải thiện nhiều so với cây đơn. Đây chỉ là kết quả của một lần chia dữ liệu, không thể suy ra XGBoost luôn tốt hơn ở mọi bài toán. Các số đo có thể thay đổi nhẹ khi dùng phiên bản thư viện hoặc môi trường tính toán khác.

Các biểu đồ đầu ra:
- `outputs/figures/target_distribution.png`: phân phối giá trị target.
- `outputs/figures/<model>_actual_vs_pred.png`: giá trị thực tế và dự đoán.
- `outputs/figures/<model>_feature_importance.png`: mức độ ảnh hưởng theo mô hình.
- `outputs/figures/comparison_rmse.png`: so sánh RMSE.

**Cách nhận xét:** mô hình có RMSE thấp nhất trên test cho sai số bình phương trung bình nhỏ nhất trong phép thử này; đồng thời xem MAE và R² trước khi kết luận. Nếu CV RMSE tốt nhưng test RMSE xấu, cần cân nhắc overfitting hoặc biến động do phép chia dữ liệu. Chỉ một lần chia dữ liệu chưa đủ để kết luận tuyệt đối mô hình nào luôn tốt nhất.

## 6. Kết luận

Ba mô hình thuộc cùng nhóm tree-based nhưng khác cơ chế. Decision Tree đơn giản, dễ giải thích; Random Forest kết hợp nhiều cây bằng bagging nhằm giảm biến động; XGBoost dùng boosting để cải thiện dần dự đoán, kết hợp tối ưu và regularization. Trong thực nghiệm, chọn mô hình dựa trên **kết quả test thật, độ phức tạp, tốc độ và khả năng giải thích**, thay vì mặc định XGBoost luôn thắng.

**Hướng phát triển:** kiểm thử trên dữ liệu lớn hơn; đánh giá bằng nested CV/repeated CV; thử thêm nhiều cấu hình, phân tích phần dư và feature importance bằng permutation importance hoặc SHAP.

## 7. Tài liệu tham khảo

1. scikit-learn, [DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html).
2. scikit-learn, [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html).
3. XGBoost, [Scikit-Learn API: XGBRegressor](https://xgboost.readthedocs.io/en/stable/python/python_api.html).
4. scikit-learn, [Diabetes dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html).
5. scikit-learn, [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html).
