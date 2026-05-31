# Use a lightweight official Python image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file first to leverage Docker caching
COPY requirements.txt .

# Install the dependencies with robust timeouts and retries
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --default-timeout=1000 --retries=5 -r requirements.txt

# Copy the rest of the application files to the container
COPY . .

# Set working directory to the backend directory where models and app reside
WORKDIR /app/backend

# Expose port 8000 for the FastAPI server
EXPOSE 8000

# Run the FastAPI server bound to 0.0.0.0 so it is accessible from outside the container
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
