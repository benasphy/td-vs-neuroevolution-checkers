#!/bin/zsh
# Build and install the Rust engine into the current Python, then verify it.
#   zsh engine/build.sh
set -e
cd "${0:A:h}"
export PATH="$HOME/.cargo/bin:$PATH"
PY=${PYTHON:-python3}
python3 tools/gen_zobrist.py
maturin build --release -i "$(command -v $PY)"
"$PY" -m pip install --force-reinstall --no-deps -q target/wheels/checkers_rs-*.whl
cd .. && "$PY" -m pytest -q -o addopts='' tests/test_rust_engine.py
