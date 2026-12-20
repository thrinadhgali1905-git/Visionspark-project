import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error

# Synthetic data: y is based on a curved relationship plus small noise.
rng = np.random.default_rng(42)
X = np.linspace(0, 10, 120).reshape(-1, 1)
noise = rng.normal(0, 1.5, size=120)
y = 4 + 2.5 * X.ravel() + 0.8 * (X.ravel() ** 2) + noise

X_reg_dev, X_reg_test, y_reg_dev, y_reg_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

regressors = {
    "dummy_mean": DummyRegressor(strategy="mean"),
    "linear": LinearRegression(),
    "polynomial_degree_2": make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        LinearRegression()
    )
}

print("Synthetic regression - 5-fold validation MAE")
scores_by_model = {}
for name, model in regressors.items():
    scores = -cross_val_score(
        model, X_reg_dev, y_reg_dev, cv=5, scoring="neg_mean_absolute_error"
    )
    scores_by_model[name] = scores.mean()
    print(name, "validation MAE:", round(scores.mean(), 3))

best_name = min(scores_by_model, key=scores_by_model.get)
best_model = regressors[best_name]
best_model.fit(X_reg_dev, y_reg_dev)
predictions = best_model.predict(X_reg_test)

print("\nSelected model:", best_name)
print("Held-out test MAE:", round(mean_absolute_error(y_reg_test, predictions), 3))
print("First five actual values:", np.round(y_reg_test[:5], 2))
print("First five predictions:", np.round(predictions[:5], 2))
