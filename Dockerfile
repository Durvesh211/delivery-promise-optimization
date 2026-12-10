
# 1. Use Python 3.10 as the base image
FROM python:3.10-slim

# 2. Set the working directory inside the container
WORKDIR /app    

# 3. Copy the API dependency file
COPY requirements-api.txt .

# 4. Install Python dependencies
RUN pip install --no-cache-dir -r requirements-api.txt

# 5. Copy application source code
COPY app/ ./app/

# 6. Copy trained ML models
COPY models/ ./models/

# 7. Document the port used by FastAPI
EXPOSE 8000

# Check whether FastAPI is responding
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# 8. Start the FastAPI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
