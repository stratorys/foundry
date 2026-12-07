#!/usr/bin/env bash
# Run llama-bench on the synthetic scenario of a Foundry report: a 512-token
# prompt without cache, and 128 generated tokens at depth 512, which matches the
# contexts of Foundry's decode steps. Usage: llama_cpp_bench.sh GGUF OUT_DIR
set -euo pipefail

EXPECTED_COMMIT="1579b0254"
PROMPT_TOKENS=512
NEW_TOKENS=128
REPETITIONS=10

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 GGUF OUT_DIR" >&2
    exit 2
fi
gguf="$1"
out="$2"

if [ ! -f "$gguf" ]; then
    echo "GGUF file not found: $gguf" >&2
    exit 1
fi
commit="$(llama-bench --version 2>&1 | sed -n 's/.*commit \([0-9a-f]*\).*/\1/p')"
if [ "$commit" != "$EXPECTED_COMMIT" ]; then
    echo "llama-bench commit is '$commit', expected '$EXPECTED_COMMIT'." >&2
    exit 1
fi

mkdir -p "$out"
llama-bench \
    -m "$gguf" \
    -p "$PROMPT_TOKENS" \
    -n "$NEW_TOKENS" \
    -d "0,$PROMPT_TOKENS" \
    -r "$REPETITIONS" \
    -o json \
    > "$out/llama_cpp.json"
echo "Wrote $out/llama_cpp.json."
