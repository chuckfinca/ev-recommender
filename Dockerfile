# --- Stage 1: Build Stage ---
# Use a full Python image to build our dependencies, which might require build tools.
FROM python:3.12-slim as builder

# Set the working directory
WORKDIR /app

# Install uv, our package manager
RUN pip install uv

# Copy only the dependency file first to leverage Docker's layer caching
COPY requirements.txt .

# Install dependencies using uv
RUN uv pip install --no-cache-dir --system -r requirements.txt


# --- Stage 2: Run Stage ---
# Use a slim, secure base image for the final application
FROM python:3.12-slim

# Create a non-root user for better security
RUN useradd --create-home appuser
USER appuser

# Set the working directory for the non-root user
WORKDIR /home/appuser/app

# Copy the installed dependencies from the 'builder' stage
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy the application code, model, and data into the image
# This includes app.py, recommend.py, train_model.py (optional), the model, and the data.
COPY --chown=appuser:appuser . .

# Expose the port the app runs on
EXPOSE 8000

# Define the command to run the application
# We use the full path to uvicorn to ensure it's found.
# The host 0.0.0.0 is crucial to make the server accessible from outside the container.
CMD ["/usr/local/bin/uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]