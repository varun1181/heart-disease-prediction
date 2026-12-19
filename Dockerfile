FROM python:3.11-slim

WORKDIR /app

# Install libraries first, so Docker can reuse this layer when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what the app needs at run time
COPY app.py monitoring.py artifacts.json model.keras preprocessor.pkl ./

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]