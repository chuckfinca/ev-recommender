# EV Recommendation API

This project provides a personalized electric vehicle (EV) recommendation system. It uses a machine learning model trained on user preferences to predict vehicle satisfaction scores, which are then exposed via a RESTful API. The entire application is containerized with Docker for easy deployment and reproducibility.

## Key Features

*   **Personalized Recommendations:** A scikit-learn `RandomForestRegressor` model predicts how much a user will like a specific EV.
*   **RESTful API:** A robust API built with FastAPI exposes the recommendation logic through a `/recommend` endpoint.
*   **Containerized:** The application is fully containerized using Docker, ensuring a consistent environment for running the service.
*   **Interactive Docs:** The API includes auto-generated interactive documentation (Swagger UI) available at the `/docs` endpoint.

## Project Structure

```
.
├── app.py                 # FastAPI server implementation
├── recommend.py           # Core recommendation logic using the trained model
├── train_model.py         # Script to train and serialize the ML model
├── Dockerfile             # Instructions to build the application container
├── requirements.txt       # Pinned dependencies for production
├── pyproject.toml         # Project metadata and dependencies for development
├── model.joblib           # The serialized, trained model artifact
├── data/
│   └── ev_user_pref_dataset.csv
└── report.pdf             # A detailed report of the project
```

## Running the Application with Docker (Recommended)

This is the simplest way to run the application, as it handles all dependencies within a container.

### Prerequisites

*   [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.

### Instructions

1.  **Build the Docker Image:**
    From the root of the project directory, run the build command:
    ```bash
    docker build -t ev-recommender .
    ```

2.  **Run the Docker Container:**
    This command starts the container and maps port 8000 on your machine to port 8000 inside the container.
    ```bash
    docker run -p 8000:8000 ev-recommender
    ```

3.  **Access the API:**
    The API will now be running and accessible.
    *   **Interactive Docs:** Open your browser and navigate to `http://127.0.0.1:8000/docs`.
    *   **Direct API Call (Example):** You can use a tool like `curl` to get recommendations for user `4`.
        ```bash
        curl -X 'GET' 'http://127.0.0.1:8000/recommend?user_id=4&k=5'
        ```

---

## Local Development Setup

If you wish to run or modify the application outside of Docker, follow these steps.

This project uses `uv` for package and environment management.

1.  **Create and activate the virtual environment:**
    ```bash
    uv venv
    source .venv/bin/activate
    ```

2.  **Install dependencies:**
    This installs all required packages, including development tools.
    ```bash
    uv pip install -e ".[dev]"
    ```

3.  **Run the FastAPI server locally:**
    This command will start the server with live-reloading enabled.
    ```bash
    uvicorn app:app --reload
    ```
    The API will be available at `http://127.0.0.1:8000`.
