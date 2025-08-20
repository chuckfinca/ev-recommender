# EV Recommendation API

This project is a take-home assignment to build a personalized electric vehicle (EV) recommendation model and expose it via a FastAPI server.

## Project Setup

This project uses `uv` for package and environment management.

1.  **Create and activate the virtual environment:**
    ```bash
    uv venv
    source .venv/bin/activate
    ```

2.  **Install dependencies:**
    ```bash
    uv pip install -e ".[dev]"
    ```

3.  **(One-Time) Set up the Jupyter Kernel:**
    This command makes your project's virtual environment available inside Jupyter.
    ```bash
    uv run python -m ipykernel install --user --name=ev-recommender
    ```

## Running the Application

To run the FastAPI server locally:
```bash
uv run uvicorn app:app --reload