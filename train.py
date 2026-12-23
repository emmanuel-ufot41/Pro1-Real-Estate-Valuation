import json, os
import joblib, matplotlib, numpy as np, pandas as pd, seaborn as sns
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from features import *

os.makedirs("reports", exist_ok=True); os.makedirs("models", exist_ok=True)
def save(name):
    plt.tight_layout(); plt.savefig(f"reports/{name}.png", dpi=130); plt.close()

df = load_data()
cols = RAW + [TARGET]

# 1. EDA
plt.figure(figsize=(9, 7)); sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0); save("correlation_heatmap")
for name, plot in [("histograms", sns.histplot), ("boxplots", sns.boxplot)]:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, c in zip(axes.flat, cols):
        plot(x=df[c], ax=ax)
    axes.flat[-1].axis("off"); save(name)
q1, q3 = df[cols].quantile(.25), df[cols].quantile(.75)
outliers = ((df[cols] < q1 - 1.5*(q3-q1)) | (df[cols] > q3 + 1.5*(q3-q1))).sum()
print("Missing:", int(df.isna().sum().sum()), "\nIQR outliers:\n", outliers[outliers > 0])

# 2-3. VIF report (price per sq ft is reporting only: it comes from the target, so never a feature)
eng = Engineer().fit(df[RAW]).transform(df[RAW])
vif = pd.Series(np.diag(np.linalg.pinv(eng[NUMERIC].corr())), index=NUMERIC).round(2)
vif.to_csv("reports/vif.csv"); print("VIF:\n", vif)
df.assign(price_ngn_per_sqft=ngn_per_sqft(df[TARGET])).to_csv("reports/data_with_ngn_per_sqft.csv", index=False)

# 4. Compare algorithms with 10-fold CV on the training split only
Xtr, Xte, ytr, yte = train_test_split(df[RAW], df[TARGET], test_size=.2, random_state=42)
cv = KFold(10, shuffle=True, random_state=42)
models = {
    "Linear": LinearRegression(), "Ridge": Ridge(), "Lasso": Lasso(alpha=.1),
    "ElasticNet": ElasticNet(alpha=.1), "KNN": KNeighborsRegressor(), "SVR": SVR(C=10),
    "RandomForest": RandomForestRegressor(random_state=42),
    "ExtraTrees": ExtraTreesRegressor(random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42)}
rows = []
for name, m in models.items():
    s = cross_validate(make_pipeline(m), Xtr, ytr, cv=cv,
        scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"])
    rows.append({"model": name, "RMSE": -s["test_neg_root_mean_squared_error"].mean(),
                 "MAE": -s["test_neg_mean_absolute_error"].mean(), "R2": s["test_r2"].mean()})
table = pd.DataFrame(rows).sort_values("RMSE").round(3)
table.to_csv("reports/cv_comparison.csv", index=False); print(table.to_string(index=False))

# 5. Tune the three best
trees = {"model__n_estimators": [200, 400, 700], "model__max_depth": [None, 6, 10, 16],
         "model__min_samples_leaf": [1, 2, 4], "model__max_features": [.5, .7, 1.0]}
grids = {
    "RandomForest": trees, "ExtraTrees": trees,
    "GradientBoosting": {"model__n_estimators": [100, 200, 400], "model__learning_rate": [.01, .03, .1],
                         "model__max_depth": [2, 3, 4], "model__subsample": [.7, 1.0]},
    "SVR": {"model__C": [1, 10, 50, 100], "model__gamma": ["scale", .03, .1], "model__epsilon": [.1, 1, 2]},
    "KNN": {"model__n_neighbors": [3, 5, 7, 11, 15], "model__weights": ["uniform", "distance"]},
    "Ridge": {"model__alpha": [.01, .1, 1, 10]}, "Lasso": {"model__alpha": [.01, .1, 1]},
    "ElasticNet": {"model__alpha": [.01, .1, 1]}, "Linear": {"model__fit_intercept": [True]}}
searches = {}
for name in table.model.head(3):
    s = RandomizedSearchCV(make_pipeline(models[name]), grids[name], n_iter=25, cv=cv,
        scoring="neg_root_mean_squared_error", random_state=42, n_jobs=-1).fit(Xtr, ytr)
    searches[name] = s; print(name, "tuned CV RMSE", round(-s.best_score_, 3), s.best_params_)
best_name = max(searches, key=lambda n: searches[n].best_score_)
best = searches[best_name].best_estimator_

pred = best.predict(Xte)
metrics = {"model": best_name, "RMSE": root_mean_squared_error(yte, pred),
           "MAE": mean_absolute_error(yte, pred), "R2": r2_score(yte, pred),
           "baseline_RMSE": root_mean_squared_error(yte, np.full(len(yte), ytr.mean()))}
print("HOLD-OUT:", metrics)
plt.figure(figsize=(6, 6)); plt.scatter(yte, pred); plt.plot([0, 120], [0, 120], "k--")
plt.xlabel("Actual"); plt.ylabel("Predicted"); save("actual_vs_predicted")

# 6. Interpretation
imp = permutation_importance(best, Xte, yte, n_repeats=30, random_state=42, scoring="neg_root_mean_squared_error")
imp = pd.Series(imp.importances_mean, index=RAW).sort_values(); print("Importance:\n", imp.round(3))
imp.plot.barh(title="Permutation importance (rise in RMSE)"); save("feature_importance")
PartialDependenceDisplay.from_estimator(best, Xtr.astype(float), RAW); plt.gcf().set_size_inches(14, 8); save("partial_dependence")

# Error band from out-of-fold residuals, then refit on all rows for deployment
resid = ytr - cross_val_predict(best, Xtr, ytr, cv=cv)
meta = {"metrics": metrics, "band": [float(resid.quantile(.1)), float(resid.quantile(.9))],
        "ranges": {c: [float(df[c].min()), float(df[c].max()), float(df[c].median())] for c in RAW},
        "importance": imp.to_dict()}
joblib.dump({"pipeline": best.fit(df[RAW], df[TARGET]), "meta": meta}, "models/model.joblib")
json.dump(meta, open("reports/metrics.json", "w"), indent=2)
