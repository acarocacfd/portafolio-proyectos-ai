FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -e ".[api]"
RUN python -m mlscience pipeline --out artifacts
EXPOSE 8000
CMD ["uvicorn", "mlscience.api:app", "--host", "0.0.0.0", "--port", "8000"]
