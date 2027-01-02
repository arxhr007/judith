# CPU image for the Judith HTTP server. The model folder is mounted at /model (it is not baked in):
#   docker build -t judith .
#   docker run --rm -p 8000:8000 -e JUDITH_API_KEY=change-me -v /path/to/judith-v2:/model:ro judith
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY pyproject.toml LICENSE NOTICE ./
COPY docs/pypi.md ./docs/
COPY judith ./judith
RUN pip install ".[serve]" && useradd --create-home judith
USER judith

EXPOSE 8000
CMD ["judith-serve", "/model", "--host", "0.0.0.0", "--port", "8000", "--device", "cpu"]
