from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Load the built-in Wine dataset: features are chemical measurements,
# and the target is one of three wine classes.
X, y = load_wine(return_X_y=True)

X_cls_dev, X_cls_test, y_cls_dev, y_cls_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

classifiers = {
    "dummy": DummyClassifier(strategy="most_frequent"),
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "svm": make_pipeline(StandardScaler(), SVC(kernel="rbf"))
}

print("Wine classification - 5-fold validation macro F1")
scores_by_model = {}
for name, model in classifiers.items():
    scores = cross_val_score(model, X_cls_dev, y_cls_dev, cv=5, scoring="f1_macro")
    scores_by_model[name] = scores.mean()
    print(name, "validation macro F1:", round(scores.mean(), 3))

best_name = max(scores_by_model, key=scores_by_model.get)
best_model = classifiers[best_name]
best_model.fit(X_cls_dev, y_cls_dev)
predictions = best_model.predict(X_cls_test)

print("\nSelected model:", best_name)
print("Held-out test accuracy:", round(accuracy_score(y_cls_test, predictions), 3))
print("Held-out test macro F1:", round(f1_score(y_cls_test, predictions, average="macro"), 3))
print("\nClassification report:")
print(classification_report(y_cls_test, predictions))
