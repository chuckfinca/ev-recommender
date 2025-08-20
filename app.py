from fastapi import FastAPI, HTTPException, Query
from typing import List
from pydantic import BaseModel
import logging

# Import the core recommendation logic from your recommend.py file
from recommend import get_recommendations

# --- API App Initialization ---
app = FastAPI(
    title="EV Recommender API",
    description="An API to get personalized electric vehicle recommendations.",
    version="0.1.0",
)

# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --- Pydantic Models for Data Validation ---
# This defines the structure of the response for a single recommendation.
# Using Pydantic models provides automatic data validation and documentation.
class Recommendation(BaseModel):
    vehicle_id: str
    predicted_score: float


# This defines the structure of the overall API response.
class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: List[Recommendation]


# --- API Endpoints ---
@app.get("/", tags=["Health Check"])
async def read_root():
    """A simple health check endpoint to confirm the API is running."""
    logger.info("Health check endpoint accessed.")
    return {"status": "ok", "message": "Welcome to the EV Recommender API!"}


@app.get(
    "/recommend",
    response_model=RecommendationResponse,
    tags=["Recommendations"],
    summary="Get EV Recommendations for a User",
    description="""
    This endpoint returns the top K recommended electric vehicles for a given user ID.
    
    - **user_id**: The unique identifier for the user.
    - **k**: The number of recommendations to return (defaults to 5).
    """,
)
async def recommend_for_user(
    user_id: int = Query(
        ..., description="The ID of the user to get recommendations for."
    ),
    k: int = Query(
        5, ge=1, le=20, description="The number of recommendations to return."
    ),
):
    """
    Handles the recommendation request, calls the ML logic, and formats the response.
    """
    logger.info(f"Received recommendation request for user_id: {user_id} with k={k}")

    # Call the recommendation function from recommend.py
    recommendations = get_recommendations(user_id=user_id, top_k=k)

    # Error handling: Check if the function returned an error (e.g., user not found).
    if isinstance(recommendations, dict) and "error" in recommendations:
        logger.warning(f"User not found for user_id: {user_id}")
        raise HTTPException(status_code=404, detail=recommendations["error"])

    if not recommendations:
        logger.warning(f"No recommendations could be generated for user_id: {user_id}")
        # Return an empty list but not an error, as the request was valid.
        return RecommendationResponse(user_id=user_id, recommendations=[])

    logger.info(
        f"Successfully generated {len(recommendations)} recommendations for user_id: {user_id}"
    )

    # The **rec syntax unpacks each dictionary into keyword arguments for the Recommendation model.
    validated_recs = [Recommendation(**rec) for rec in recommendations]  # type: ignore
    return RecommendationResponse(user_id=user_id, recommendations=validated_recs)
