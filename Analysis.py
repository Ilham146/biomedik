# ================================================================
# 1. IMPORT LIBRARIES
# ================================================================
import pandas as pd
import numpy as np
from optbinning import OptimalBinning
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt


# ================================================================
# 2. LOAD DATASET TRAINING (.sav)
# ================================================================
df = pd.read_spss("optimalbinning1.sav")
print("DATASET TRAINING LOADED")
print(df.head())


# ================================================================
# 3. CLEANING DATA (FIX TARGET)
# ================================================================
print("\n===== CLEANING TARGET =====")

# 1. ganti string kosong menjadi NaN
df["overweightchildren"] = df["overweightchildren"].replace("", np.nan)

# 2. hapus baris tanpa target
df = df.dropna(subset=["overweightchildren"])

# 3. konversi Yes/No → 1/0
df["overweightchildren"] = df["overweightchildren"].replace({
    "Yes": 1,
    "No": 0
}).astype(int)

# Drop kolom tidak perlu
if "VAR00001" in df.columns:
    df = df.drop(columns=["VAR00001"])

print("CLEANING DONE")
print(df.head())
print("\nTARGET DISTRIBUTION:")
print(df["overweightchildren"].value_counts())


# ================================================================
# 4. SET TARGET & PREDICTORS
# ================================================================
target = "overweightchildren"

predictors = [
    "fruitvegetables",
    "unhealthysnacks",
    "fastfoodmeal",
    "physicalactivities"
]


# ================================================================
# 5. OPTIMAL BINNING
# ================================================================
bin_models = {}
binned = pd.DataFrame()
y = df[target].values

print("\n===== OPTIMAL BINNING PROCESS =====")
for col in predictors:
    X = df[col].values

    ob = OptimalBinning(
        name=col,
        dtype="numerical",
        solver="cp"
    )

    ob.fit(X, y)
    bin_models[col] = ob

    print(f"\n=== {col.upper()} ===")
    print("Cutpoints:", ob.splits)

    # Coba print binning table
    try:
        print(ob.binning_table.build())
    except Exception as e:
        print("Binning table error:", e)

    # Generate bin
    try:
        binned[col + "_bin"] = ob.transform(X, metric="bins")
    except:
        binned[col + "_bin"] = -1


# ================================================================
# 6. MERGE BINNING RESULT
# ================================================================
df_binned = pd.concat([df, binned], axis=1)
print("\n===== DATASET DENGAN BIN =====")
print(df_binned.head())


# ================================================================
# 7. LOGISTIC REGRESSION – CONTINUOUS MODEL
# ================================================================
X = df[predictors]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model_cont = LogisticRegression(max_iter=3000)
model_cont.fit(X_train, y_train)

pred_cont = model_cont.predict_proba(X_test)[:, 1]
auc_cont = roc_auc_score(y_test, pred_cont)

print("\n===== LOGISTIC REGRESSION (CONTINUOUS) =====")
print("AUC (Continuous Model):", auc_cont)


# ================================================================
# 8. LOGISTIC REGRESSION – BINNED MODEL
# ================================================================
bin_cols = [c+"_bin" for c in predictors]

X_bin = pd.get_dummies(df_binned[bin_cols], drop_first=True)

Xb_train, Xb_test, yb_train, yb_test = train_test_split(
    X_bin, y, test_size=0.3, random_state=42
)

model_bin = LogisticRegression(max_iter=3000)
model_bin.fit(Xb_train, yb_train)

pred_bin = model_bin.predict_proba(Xb_test)[:, 1]
auc_bin = roc_auc_score(yb_test, pred_bin)

print("\n===== LOGISTIC REGRESSION (BINNED) =====")
print("AUC (Binned Model):", auc_bin)


# ================================================================
# 9. PERBANDINGAN AUC
# ================================================================
print("\n===== COMPARISON =====")
print(f"AUC Continuous : {auc_cont:.4f}")
print(f"AUC Binned     : {auc_bin:.4f}")


# ================================================================
# 10. PLOT ROC CURVE
# ================================================================
fpr1, tpr1, _ = roc_curve(y_test, pred_cont)
fpr2, tpr2, _ = roc_curve(yb_test, pred_bin)

plt.figure(figsize=(7,5))
plt.plot(fpr1, tpr1, label=f"Continuous (AUC={auc_cont:.3f})")
plt.plot(fpr2, tpr2, label=f"Binned (AUC={auc_bin:.3f})")
plt.plot([0,1], [0,1], '--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(True)
plt.show()


# ================================================================
# 11. PREDIKSI DATA BARU (.sav)
# ================================================================
try:
    new = pd.read_spss("optimalbinning2.sav")
    print("\n===== DATA TEST LOADED =====")
    print(new.head())

    # perbaikan Yes/No
    if "overweightchildren" in new.columns:
        new["overweightchildren"] = new["overweightchildren"].replace("", np.nan)
        new = new.dropna(subset=["overweightchildren"])
        new["overweightchildren"] = new["overweightchildren"].replace({
            "Yes": 1,
            "No": 0
        }).astype(int)

    # apply binning
    for col in predictors:
        ob = bin_models[col]
        try:
            new[col + "_bin"] = ob.transform(new[col].values, metric="bins")
        except:
            new[col + "_bin"] = -1

    # dummy encoding
    new_bin = pd.get_dummies(new[[c+"_bin" for c in predictors]], drop_first=True)

    # samakan kolom
    train_columns = list(Xb_train.columns)
    for col in train_columns:
        if col not in new_bin.columns:
            new_bin[col] = 0

    new_bin = new_bin[train_columns]

    # prediction
    pred_new = model_bin.predict_proba(new_bin)[:, 1]

    print("\n===== PREDIKSI RISIKO OVERWEIGHT (TEST DATA) =====")
    print(pred_new)

except Exception as e:
    print("\nTidak dapat membaca optimalbinning2.sav")
    print("Error:", e)


# ================================================================
# END
# ================================================================
print("\n===== END OF SCRIPT =====")
