#!/usr/bin/env bash
set -euo pipefail

ZOLA_VERSION="${ZOLA_VERSION:-0.23.6}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f "${SCRIPT_DIR}/themes/tanuki/theme.toml" ]; then
  git -C "${SCRIPT_DIR}/.." submodule update --init --recursive docs/themes/tanuki
fi

ZOLA_BIN=""
if command -v zola >/dev/null 2>&1; then
  INSTALLED_VERSION="$(zola --version | awk '{print $2}')"
  if [[ "${INSTALLED_VERSION}" == 0.23.* ]]; then
    ZOLA_BIN="$(command -v zola)"
  fi
fi

if [ -z "${ZOLA_BIN}" ]; then
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT

  ARCHIVE="zola-v${ZOLA_VERSION}-x86_64-unknown-linux-musl.tar.gz"
  URL="https://github.com/getzola/zola/releases/download/v${ZOLA_VERSION}/${ARCHIVE}"

  echo "Downloading Zola v${ZOLA_VERSION}..."
  curl -fsSL "${URL}" | tar -xz -C "${TMP_DIR}"
  ZOLA_BIN="${TMP_DIR}/zola"
fi

BUILD_ARGS=()
LLMS_BASE_URL=""
if [ -n "${CF_PAGES_URL:-}" ] && [ "${CF_PAGES_BRANCH:-}" != "main" ]; then
  BUILD_ARGS+=(--base-url "${CF_PAGES_URL}")
  LLMS_BASE_URL="${CF_PAGES_URL}"
elif [ -n "${BASE_URL:-}" ]; then
  BUILD_ARGS+=(--base-url "${BASE_URL}")
  LLMS_BASE_URL="${BASE_URL}"
fi

cd "${SCRIPT_DIR}"
"${ZOLA_BIN}" build "${BUILD_ARGS[@]}"
LLMS_BASE_URL="${LLMS_BASE_URL}" python3 "${SCRIPT_DIR}/generate_llms.py"
