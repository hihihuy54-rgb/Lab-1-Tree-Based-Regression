"""Random Forest Regression - có thể chạy độc lập: python random_forest.py."""
from sklearn.ensemble import RandomForestRegressor


def get_config():
    # Rừng ngẫu nhiên lấy trung bình dự đoán từ nhiều cây độc lập.
    estimator = RandomForestRegressor(random_state=42, n_jobs=1)
    params = {
        "n_estimators": [80, 150],
        "max_depth": [5, None],
        "min_samples_leaf": [1, 3],
    }
    return estimator, params


if __name__ == "__main__":
    from model import train_evaluate_save
    regressor, param_grid = get_config()
    train_evaluate_save("Random Forest", "random_forest", regressor, param_grid)
