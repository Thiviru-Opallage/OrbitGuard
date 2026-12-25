FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app
WORKDIR /app

RUN groupadd --gid 10001 orbitguard && useradd --uid 10001 --gid orbitguard --create-home orbitguard \
    && mkdir /var/lib/orbitguard && chown orbitguard:orbitguard /var/lib/orbitguard \
    && python -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY orbitguard ./orbitguard
RUN python -m pip install .

COPY dashboard ./dashboard
COPY configs ./configs
COPY checkpoints ./checkpoints
COPY .streamlit ./.streamlit
USER orbitguard
EXPOSE 8000 8501 5000
CMD ["uvicorn", "orbitguard.api:app", "--host", "0.0.0.0", "--port", "8000"]

