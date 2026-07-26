FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8080

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Keep the Cloud Run image in sync with the modular application. PocketQuant now
# loads research, portfolio, education, feature, chart, and generation modules
# from separate top-level Python files, so an explicit legacy file list silently
# deployed an old/incomplete application whenever a new module was added.
COPY *.py ./
COPY assets ./assets
COPY auth_component ./auth_component

EXPOSE 8080

CMD ["sh", "-c", "streamlit run frontend.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
