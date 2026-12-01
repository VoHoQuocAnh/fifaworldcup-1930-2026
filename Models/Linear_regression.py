from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from Models.preprocessor import build_pipeline


def run_linear_regression(
    x_train, x_test, y_train, y_test, snapshot_state=None, verbose=True
):
    pipeline = build_pipeline(
        Ridge(alpha=20.0, random_state=42),
        x_train,
        snapshot_state=snapshot_state,
    )
    pipeline.fit(x_train, y_train)
    y_predict = pipeline.predict(x_test)
    mse = mean_squared_error(y_test, y_predict)
    mae = mean_absolute_error(y_test, y_predict)
    r2 = r2_score(y_test, y_predict)
    if verbose:
        print("Linear Regression (Ridge) Model (Pipeline):")
        print("Mean Squared Error:", round(mse, 3), "| MAE:", round(mae, 3))
        print("R2 Score:", round(r2, 3))
    return pipeline
