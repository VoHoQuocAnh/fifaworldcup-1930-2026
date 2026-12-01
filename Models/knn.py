from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from Models.preprocessor import build_pipeline


def run_knn(x_train, x_test, y_train, y_test, snapshot_state=None, verbose=True):
    pipeline = build_pipeline(
        KNeighborsClassifier(n_neighbors=15, weights="distance"),
        x_train,
        snapshot_state=snapshot_state,
    )
    pipeline.fit(x_train, y_train)
    pre_knn = pipeline.predict(x_test)
    if verbose:
        print("KNN Model (Pipeline):")
        print("Accuracy:", round(accuracy_score(y_test, pre_knn), 4))
        print("Confusion Matrix:\n", confusion_matrix(y_test, pre_knn))
        print(
            "Classification Report:\n",
            classification_report(y_test, pre_knn, zero_division=0),
        )
    return pipeline
