FROM python:3.12-slim 
WORKDIR /app
# XGBoost needs the OpenMP library
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
# xgboost-cpu is the same library without the large GPU dependencies
RUN sed -i 's/^xgboost==/xgboost-cpu==/' requirements.txt && pip install --no-cache-dir -r requirements.txt
COPY app.py xgb_best.pkl standard_scaler.pkl ./
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
