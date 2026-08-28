# Atalho para Windows. Equivale a: docker compose build && docker compose run --rm entrega
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "==> Construindo a imagem..." -ForegroundColor Cyan
docker compose build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "==> Rodando testes e experimentos..." -ForegroundColor Cyan
docker compose run --rm entrega
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n==> Pronto. Resultados em .\outputs\" -ForegroundColor Green
