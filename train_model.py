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
# Drop rows where the target variable 'user_liked_score' is missing, as they cannot be used for training.
df.dropna(subset=["user_liked_score"], inplace=True)
print(f"Dataset shape after dropping missing targets: {df.shape}")


# --- 3. Feature Engineering ---
# --- In train_model.py, after loading the data ---
print("Performing feature engineering...")
# APPLY THE FUNCTION TO CREATE THE NEW FEATURE
df['user_profile'] = df.apply(assign_user_profile, axis=1)

# THEN ONE-HOT ENCODE IT
df = pd.get_dummies(df, columns=['user_profile'], prefix='profile')

# Create "alignment" features that capture the interaction between user preferences and EV features.
# This is the core logic of the personalization model.
df["range_match_score"] = df["pref_range_importance"] * df["ev_range_score"]
df["affordability_match_score"] = (
    df["pref_affordability_importance"] * df["ev_affordability_score"]
)
df["acceleration_match_score"] = (
    df["pref_acceleration_importance"] * df["ev_acceleration_score"]
)

# Create a feature for the overall strength of a user's preferences.
# This helps distinguish between users who rate everything high vs. low.
df["preference_strength"] = (
    df["pref_range_importance"]
    + df["pref_affordability_importance"]
    + df["pref_acceleration_importance"]
)


# --- 4. Define Features (X) and Target (y) ---
# Select the features that will be used for training the model.
# We include both the raw preferences/features and our engineered match scores.
features = [
    "pref_range_importance",
    "pref_affordability_importance",
    "pref_acceleration_importance",
    "ev_range_score",
    "ev_affordability_score",
    "ev_acceleration_score",
    "range_match_score",
    "affordability_match_score",
    "acceleration_match_score",
    "preference_strength",
    'profile_balanced',
    'profile_budget_focused',
    'profile_performance_focused',
    'profile_range_focused',
    'profile_unknown'
]
target = "user_liked_score"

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

# Create a preprocessor to handle missing values in the feature set.
# Using SimpleImputer with the 'median' strategy is robust to outliers.
# This pipeline step ensures that the median is calculated ONLY from the training data
# and then applied to both the training and test sets, preventing data leakage.
preprocessor = ColumnTransformer(
    transformers=[("num", SimpleImputer(strategy="median"), features)],
    remainder="passthrough",  # Keep other columns if any (none in this case)
)

# Define the model pipeline by chaining the preprocessor and the regressor.
# A RandomForestRegressor is a good, robust choice that requires minimal tuning.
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
# Make predictions on the test set
y_pred = model_pipeline.predict(X_test)

# Calculate Root Mean Squared Error (RMSE)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Model Root Mean Squared Error (RMSE): {rmse:.4f}")

# Display the Out-of-Bag score, a useful internal validation metric for Random Forests
print(f"Model OOB Score: {model_pipeline.named_steps['regressor'].oob_score_:.4f}")


# --- 9. Save the Trained Model Pipeline ---
# The entire pipeline (preprocessor + model) is saved as a single file.
# This makes it easy to load and use for predictions, as it contains all necessary steps.
model_filename = "model.joblib"
joblib.dump(model_pipeline, model_filename)
print(f"Model pipeline saved to '{model_filename}'")
