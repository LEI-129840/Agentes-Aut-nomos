#!/usr/bin/env bash
# Uso: ./make_zip.sh N        (N = número do grupo). Correr na pasta do agent.py.
set -euo pipefail
N="${1:?Uso: ./make_zip.sh <numero_do_grupo>}"
FILES=(agent.py .env requirements.txt README.md)

for f in "${FILES[@]}"; do
  [ -f "$f" ] || { echo "ERRO: falta o ficheiro $f"; exit 1; }
done
if grep -q "COLOCAR_" .env; then
  echo "ERRO: o .env ainda tem valores de exemplo (COLOCAR_...). Preencham-no."; exit 1
fi
if grep -qiE "^LANGSMITH_TRACING=true" .env; then
  echo "AVISO: LANGSMITH_TRACING=true envia traces para um serviço externo."
fi

OUT="../aa_project_group_${N}.zip"
rm -f "$OUT"
zip -q "$OUT" "${FILES[@]}"
echo "Criado: $OUT"
echo "--- conteúdo ---"
unzip -l "$OUT"

# Teste: extrair para pasta vazia e confirmar a estrutura
T="$(mktemp -d)"; unzip -q "$OUT" -d "$T"
[ -f "$T/agent.py" ] && [ -f "$T/.env" ] && echo "OK: agent.py e .env estão na raiz do ZIP." \
  || { echo "ERRO: estrutura incorreta."; exit 1; }
rm -rf "$T"
