import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
import joblib
import numpy as np

def assign_user_profile(row):
    """Categorizes a user based on their dominant preference."""
    prefs = {
        'range': row['pref_range_importance'],
        'affordability': row['pref_affordability_importance'],
        'acceleration': row['pref_acceleration_importance']
    }
    # Handle cases where preference data might be missing before imputation
    if any(pd.isna(p) for p in prefs.values()):
        return 'unknown'

    # This lambda function is type-checker friendly
    max_pref_key = max(prefs, key=lambda k: prefs[k])
    max_pref_val = prefs[max_pref_key]

    # If the highest preference is significantly stronger than the others, assign a profile
    if max_pref_val > 3 and max_pref_val > sum(prefs.values()) / 3 + 1:
        if max_pref_key == 'acceleration':
            return 'performance_focused'
        elif max_pref_key == 'affordability':
            return 'budget_focused'
        else: # Range is dominant
            return 'range_focused'
    else:
        return 'balanced'


# --- 1. Load Data ---
print("Loading dataset...")
try:
    df = pd.read_csv("data/ev_user_pref_dataset.csv")
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: ev_user_pref_dataset.csv not found in the 'data' directory.")
    exit()

# --- 2. Data Cleaning & Preparation ---
print("Cleaning data...")
df.dropna(subset=["user_liked_score"], inplace=True)
print(f"Dataset shape after dropping missing targets: {df.shape}")


# --- 3. Feature Engineering ---
print("Performing feature engineering...")
# Create categorical user profiles
df['user_profile'] = df.apply(assign_user_profile, axis=1)
df = pd.get_dummies(df, columns=['user_profile'], prefix='profile', dummy_na=False)

# Create interaction "alignment" features
df["range_match_score"] = df["pref_range_importance"] * df["ev_range_score"]
df["affordability_match_score"] = (
    df["pref_affordability_importance"] * df["ev_affordability_score"]
)
df["acceleration_match_score"] = (
    df["pref_acceleration_importance"] * df["ev_acceleration_score"]
)

# Create "preference strength" feature
df["preference_strength"] = (
    df["pref_range_importance"]
    + df["pref_affordability_importance"]
    + df["pref_acceleration_importance"]
)


# --- 4. Define Features (X) and Target (y) ---
# Instead of a static list, we dynamically determine the feature columns.
# We exclude identifiers and the target variable itself.
target = "user_liked_score"
features = [
    col for col in df.columns if col not in ['user_id', 'vehicle_id', target]
]
print(f"Features used for training: {features}")

X = df[features]
y = df[target]

# --- 5. Split Data into Training and Testing sets ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")


# --- 6. Create a Preprocessing and Modeling Pipeline ---
print("Building model pipeline...")

preprocessor = ColumnTransformer(
    transformers=[("num", SimpleImputer(strategy="median"), features)],
    remainder="passthrough",
)

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(n_estimators=100, random_state=42, oob_score=True),
        ),
    ]
)


# --- 7. Train the Model ---
print("Training the model...")
model_pipeline.fit(X_train, y_train)
print("Model training complete.")


# --- 8. Evaluate the Model ---
print("Evaluating model performance...")
y_pred = model_pipeline.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Model Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"Model OOB Score: {model_pipeline.named_steps['regressor'].oob_score_:.4f}")


# --- 9. Save the Trained Model Pipeline ---
# Also save the list of feature columns with the model.
# This is crucial for ensuring the API uses the exact same features in the same order.
model_and_features = {
    'model': model_pipeline,
    'features': features
}
model_filename = "model.joblib"
joblib.dump(model_and_features, model_filename)
print(f"Model pipeline and features saved to '{model_filename}'")