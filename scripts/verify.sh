#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [Gate 1/6] Zero GitHub Actions hosted CI check ==="
if [ -d ".github/workflows" ] && ls .github/workflows/*.y*ml >/dev/null 2>&1; then
    echo "FAIL: .github/workflows/*.yml detected; all CI must remain 100% local." >&2
    exit 1
fi
echo "PASS: No GitHub Actions workflow files present."

echo "=== [Gate 2/6] Zero placeholder / todo / stub check ==="
if grep -rnE "todo!\(|unimplemented!\(|FIXME|PLACEHOLDER" crates/ benchmarks/reference.c benchmarks/check.py; then
    echo "FAIL: Placeholder or unimplemented stub found in source." >&2
    exit 1
fi
echo "PASS: Zero placeholders or unimplemented stubs."

echo "=== [Gate 3/6] Release build (-D warnings) + Mach-O / codesign verification ==="
RUSTFLAGS="-D warnings" cargo build --release
BIN="$ROOT/target/release/tca"
test -x "$BIN"
if [ "$(uname -s)" = "Darwin" ]; then
    file "$BIN" | grep -q "Mach-O"
    codesign --force --sign - "$BIN" >/dev/null 2>&1
    codesign --verify --strict "$BIN"
    echo "PASS: Release Mach-O binary built and codesigned."
else
    echo "PASS: Release binary built."
fi

echo "=== [Gate 4/6] Full unit & analytical parity test suite ==="
RUSTFLAGS="-D warnings" cargo test --release
echo "PASS: All cargo release tests passed."

echo "=== [Gate 5/6] CLI end-to-end smoke checks ==="
"$BIN" demo >/dev/null
"$BIN" ac --shares 1000000 --horizon 5 --steps 5 --lambda 1e-6 >/dev/null
echo "PASS: CLI demo and Almgren-Chriss commands succeeded."

echo "=== [Gate 6/6] Same-host 9-run Rust vs Clang(-O3) vs Python/NumPy parity & benchmarks ==="
PYTHON_BIN=""
for candidate in "/Users/ms5/.venv-fleet/bin/python" "$(command -v python3 || true)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ] && "$candidate" -c "import numpy" >/dev/null 2>&1; then
        PYTHON_BIN="$candidate"
        break
    fi
done
if [ -z "$PYTHON_BIN" ]; then
    echo "FAIL: No Python interpreter with NumPy available for benchmark parity check." >&2
    exit 1
fi

"$PYTHON_BIN" "$ROOT/benchmarks/check.py" 9
rm -f "$ROOT/benchmarks/reference_bin"

"$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("benchmarks/results.json").read_text())
assert data["iterations"] >= 7, "expected >= 7 benchmark iterations"
for name, w in data["workloads"].items():
    assert w["parity_ok"] is True, f"parity failed for {name}"
    assert w["rust_median_ms"] > 0.0
    assert w["c_o3_median_ms"] > 0.0
    assert w["python_numpy_median_ms"] > 0.0
print("PASS: benchmarks/results.json verified (all 3 workloads parity_ok=True, iterations=%d)." % data["iterations"])
PY

echo "ALL VERIFICATION GATES PASSED."
