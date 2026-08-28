#!/usr/bin/env sh
# Atalho para Linux/macOS.
set -e
cd "$(dirname "$0")"

echo "==> Construindo a imagem..."
docker compose build

echo "==> Rodando testes e experimentos..."
docker compose run --rm entrega

echo ""
echo "==> Pronto. Resultados em ./outputs/"
