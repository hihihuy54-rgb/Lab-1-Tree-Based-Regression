"""XGBoost Regression - có thể chạy độc lập: python xgboost_regression.py."""
from xgboost import XGBRegressor


def get_config():
    # Gradient Boosting: các cây nối tiếp học cách giảm sai số của cây trước.
    estimator = XGBRegressor(
        objective="reg:squarederror", tree_method="hist",
        random_state=42, n_jobs=1, verbosity=0
    )
    params = {
        "n_estimators": [100, 200],
        "max_depth": [2, 3],
        "learning_rate": [0.05, 0.10],
        "subsample": [0.9],
        "colsample_bytree": [1.0],
    }
    return estimator, params


if __name__ == "__main__":
    from model import train_evaluate_save
    regressor, param_grid = get_config()
    train_evaluate_save("XGBoost", "xgboost", regressor, param_grid)
