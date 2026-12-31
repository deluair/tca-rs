#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "1/6 Repository hygiene"
shopt -s nullglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
if (( ${#workflows[@]} )); then
    echo "Hosted workflows are prohibited" >&2
    exit 1
fi
junk=$(git ls-files -- .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md \
    '*.DONE' 'target/*' '*__pycache__*' '*.log' '*.dta' '.github/workflows/*.y*ml')
if [[ -n "$junk" ]]; then printf 'Tracked runner artifacts\n%s\n' "$junk" >&2; exit 1; fi
for path in .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md \
    tca-rs.SOTA2.DONE target/x __pycache__/x x.log x.dta; do
    git check-ignore -q "$path"
done
git diff --check
git diff --cached --check
if grep -rnE 'todo!\(|unimplemented!\(|FIXME|PLACEHOLDER' crates benchmarks/{reference.c,check.py}; then exit 1; fi

echo "2/6 Local prerequisites and source checks"
python=""
for candidate in "${PYTHON_BIN:-}" /tmp/sota-venv/bin/python "$(command -v python3 || true)"; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import numpy, scipy, pandas, statsmodels.api' >/dev/null 2>&1; then
        python="$candidate"
        break
    fi
done
if [[ -z "$python" ]]; then echo "Need NumPy, SciPy, pandas and statsmodels" >&2; exit 1; fi
rustfmt --edition 2024 --check crates/tca-core/src/lib.rs crates/tca-cli/src/main.rs
cargo clippy --all-targets --locked -- -D warnings

echo "3/6 Native optimized build"
export RUSTFLAGS="-D warnings -C target-cpu=native"
cargo build --release --locked
bin=target/release/tca
test -x "$bin"
if [[ "$(uname -s)" == Darwin ]]; then
    file "$bin" | grep -q Mach-O
    codesign --verify --strict "$bin"
fi

echo "4/6 Analytical and integration checks"
cargo test --release --locked
echo "5/6 CLI smoke checks"
"$bin" demo >/dev/null
"$bin" ac --shares 1000000 --horizon 5 --steps 5 --lambda 1e-6 >/dev/null

echo "6/6 Empirical inputs, inference and nine same-host kernel runs"
"$python" benchmarks/check.py 9
echo "ALL VERIFICATION GATES PASSED"
