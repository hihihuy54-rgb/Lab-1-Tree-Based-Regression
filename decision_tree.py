"""Decision Tree Regression - có thể chạy độc lập: python decision_tree.py."""
from sklearn.tree import DecisionTreeRegressor


def get_config():
    # Cây hồi quy tối ưu theo tiêu chí squared_error (MSE).
    estimator = DecisionTreeRegressor(random_state=42)
    params = {
        "max_depth": [2, 4, 6, None],
        "min_samples_leaf": [1, 3, 8],
        "min_samples_split": [2, 5],
    }
    return estimator, params


if __name__ == "__main__":
    from model import train_evaluate_save
    regressor, param_grid = get_config()
    train_evaluate_save("Decision Tree", "decision_tree", regressor, param_grid)
