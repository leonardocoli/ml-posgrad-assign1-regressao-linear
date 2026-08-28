# Imagem de entrega: reproduz os resultados em qualquer máquina com Docker.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Dependências primeiro: essa camada só é reconstruída se requirements.txt mudar.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py main.py pytest.ini ./
COPY src/ ./src/
COPY experimentos/ ./experimentos/
COPY tests/ ./tests/
COPY docs/ ./docs/

RUN mkdir -p outputs
CMD ["python", "main.py"]


# Alvo opcional: ambiente interativo para explorar o código.
FROM base AS lab
RUN pip install --no-cache-dir jupyterlab==4.3.4
COPY notebooks/ ./notebooks/
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", \
     "--allow-root", "--ServerApp.token=", "--ServerApp.password=", \
     "--ServerApp.root_dir=/app"]
