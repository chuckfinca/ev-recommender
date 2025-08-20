import pandas as pd
import joblib

# --- Load Model and Data ---
# Load the pre-trained model pipeline and the list of features it was trained on.
# This ensures we use the exact same features and preprocessing steps.
try:
    model_data = joblib.load("model.joblib")
    model_pipeline = model_data["model"]
    model_features = model_data["features"]
except FileNotFoundError:
    raise RuntimeError(
        "Model file 'model.joblib' not found. Please run train_model.py first."
    )

# Load the raw dataset to look up user preferences and vehicle features.
# This acts as our "database" for this assignment.
try:
    df_raw = pd.read_csv("data/ev_user_pref_dataset.csv")
except FileNotFoundError:
    raise RuntimeError(
        "Dataset 'ev_user_pref_dataset.csv' not found in the 'data' directory."
    )


def assign_user_profile(row):
    """
    Categorizes a user based on their dominant preference.
    This function must be identical to the one used in train_model.py.
    """
    prefs = {
        "range": row["pref_range_importance"],
        "affordability": row["pref_affordability_importance"],
        "acceleration": row["pref_acceleration_importance"],
    }
    if any(pd.isna(p) for p in prefs.values()):
        return "unknown"

    max_pref_key = max(prefs, key=lambda k: prefs[k])
    max_pref_val = prefs[max_pref_key]

    if max_pref_val > 3 and max_pref_val > sum(prefs.values()) / 3 + 1:
        if max_pref_key == "acceleration":
            return "performance_focused"
        elif max_pref_key == "affordability":
            return "budget_focused"
        else:
            return "range_focused"
    else:
        return "balanced"


def get_recommendations(user_id: int, top_k: int = 5):
    """
    Generates top K EV recommendations for a given user ID.

    Args:
        user_id (int): The ID of the user to generate recommendations for.
        top_k (int): The number of recommendations to return.

    Returns:
        list: A list of dictionaries, where each dictionary contains a
              recommended 'vehicle_id' and its 'predicted_score'.
              Returns an error dictionary if the user is not found.
    """
    # --- 1. Find User Preferences ---
    user_prefs_row = df_raw[df_raw["user_id"] == user_id].iloc[0:1]
    if user_prefs_row.empty:
        return {"error": f"User with ID {user_id} not found."}

    # Impute any missing preferences for the user with the median of the entire dataset
    for col in [
        "pref_range_importance",
        "pref_affordability_importance",
        "pref_acceleration_importance",
    ]:
        if user_prefs_row[col].isnull().any():
            user_prefs_row[col] = user_prefs_row[col].fillna(df_raw[col].median())

    # --- 2. Get All Unique EV Candidates ---
    all_vehicles = (
        df_raw[  # type: ignore
            [
                "vehicle_id",
                "ev_range_score",
                "ev_affordability_score",
                "ev_acceleration_score",
            ]
        ]
        .drop_duplicates(subset=["vehicle_id"])
        .reset_index(drop=True)
    )

    # --- 3. Prepare Prediction DataFrame ---
    # Create a DataFrame with one row for each EV candidate, paired with the user's preferences.
    prediction_df = pd.DataFrame(
        {
            "user_id": user_id,
            "pref_range_importance": user_prefs_row["pref_range_importance"].iloc[0],
            "pref_affordability_importance": user_prefs_row[
                "pref_affordability_importance"
            ].iloc[0],
            "pref_acceleration_importance": user_prefs_row[
                "pref_acceleration_importance"
            ].iloc[0],
        },
        index=all_vehicles.index,
    )

    prediction_df = pd.concat([prediction_df, all_vehicles], axis=1)

    # Impute any missing vehicle scores with the median
    for col in ["ev_range_score", "ev_affordability_score", "ev_acceleration_score"]:
        if prediction_df[col].isnull().any():  # type: ignore
            prediction_df[col] = prediction_df[col].fillna(df_raw[col].median())

    # --- 4. Apply Feature Engineering (must be identical to training) ---
    prediction_df["user_profile"] = prediction_df.apply(assign_user_profile, axis=1)
    prediction_df = pd.get_dummies(
        prediction_df, columns=["user_profile"], prefix="profile"
    )

    prediction_df["range_match_score"] = (
        prediction_df["pref_range_importance"] * prediction_df["ev_range_score"]
    )
    prediction_df["affordability_match_score"] = (
        prediction_df["pref_affordability_importance"]
        * prediction_df["ev_affordability_score"]
    )
    prediction_df["acceleration_match_score"] = (
        prediction_df["pref_acceleration_importance"]
        * prediction_df["ev_acceleration_score"]
    )
    prediction_df["preference_strength"] = (
        prediction_df["pref_range_importance"]
        + prediction_df["pref_affordability_importance"]
        + prediction_df["pref_acceleration_importance"]
    )

    # --- 5. Align Columns and Predict ---
    # Ensure the prediction DataFrame has the exact same columns in the same order as the training data.
    # Add any missing columns (e.g., a user profile that didn't exist for this user) and fill with 0.
    for col in model_features:
        if col not in prediction_df.columns:
            prediction_df[col] = 0

    # Reorder columns to match the model's expectation
    X_pred = prediction_df[model_features]

    # Use the loaded pipeline to predict scores. The pipeline handles imputation automatically.
    predicted_scores = model_pipeline.predict(X_pred)
    prediction_df["predicted_score"] = predicted_scores

    # --- 6. Format and Return Top K Results ---
    # Sort by the predicted score in descending order and select the top K.
    top_recommendations = prediction_df.sort_values(
        by="predicted_score", ascending=False
    ).head(top_k)

    # Format the output as a list of dictionaries.
    result = top_recommendations[["vehicle_id", "predicted_score"]].to_dict(  # type: ignore
        orient="records"
    )

    return result
