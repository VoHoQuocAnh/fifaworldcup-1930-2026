from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from Models.preprocessor import build_pipeline


def run_random_forest(
    x_train, x_test, y_train, y_test, snapshot_state=None, verbose=True
):
    pipeline = build_pipeline(
        RandomForestClassifier(
            n_estimators=250,
            max_depth=6,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=42,
        ),
        x_train,
        snapshot_state=snapshot_state,
    )
    pipeline.fit(x_train, y_train)
    pre_rf = pipeline.predict(x_test)
    if verbose:
        print("Random Forest Classifier Model (Pipeline):")
        print("Accuracy:", round(accuracy_score(y_test, pre_rf), 4))
        print("Confusion Matrix:\n", confusion_matrix(y_test, pre_rf))
        print(
            "Classification Report:\n",
            classification_report(y_test, pre_rf, zero_division=0),
        )
    return pipeline
