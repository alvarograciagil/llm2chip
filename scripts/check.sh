#!/usr/bin/env bash
# Local CI: Rust tests and lints, then the web build and tests.
#
#   scripts/check.sh             the quick set, a couple of minutes: for every change
#   scripts/check.sh --full      also the whole chips in gates and the slow tests: before
#                                changes to the hardware go up
#   scripts/check.sh --rust      only the Rust tests and lints: what CI runs, as the demo
#                                workflow builds and tests the web in its own job
set -euo pipefail
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
cd "$(dirname "$0")/.."
slow=()
[ "${1:-}" = "--full" ] && slow=(-- --include-ignored)
cargo test --release --workspace --exclude llm2chip-wasm ${slow[@]+"${slow[@]}"}
cargo clippy --release --workspace --all-targets -- -D warnings
# Voice is two optional parts, listening and speaking: the engine builds with either alone
# and with neither, as a workspace build that unifies features never shows.
for features in "" listen speak; do
  cargo clippy --release -p sim -p server --no-default-features --features "$features" --all-targets -- -D warnings
done
# CI runs only this half: the demo workflow builds and tests the web in its own job.
[ "${1:-}" = "--rust" ] && exit 0
npm --prefix web run build
npm --prefix web test
