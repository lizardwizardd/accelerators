#!/usr/bin/env bash
set -euo pipefail

RUN_MODE="cpu"
SOC_VERSION="Ascend910B1"
CANN_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.1}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -r|--run-mode) RUN_MODE="$2"; shift 2 ;;
        -v|--soc)      SOC_VERSION="$2"; shift 2 ;;
        --)            shift; EXTRA_ARGS+=("$@"); break ;;
        *)             EXTRA_ARGS+=("$1"); shift ;;
    esac
done

# shellcheck disable=SC1090
source "${CANN_PATH}/set_env.sh"

BUILD_DIR="build_${RUN_MODE}"
# CANN's ascendc.cmake modifies preprocess .o files in-place; rebuild clean for sim/npu if CMake/sources are newer.
if [[ "${RUN_MODE}" != "cpu" && -d "${BUILD_DIR}" ]]; then
    if [[ ! -x "${BUILD_DIR}/matmul_ascendc" ]] || \
       [[ matmul_kernels.cpp -nt "${BUILD_DIR}/matmul_ascendc" ]] || \
       [[ main.cpp -nt "${BUILD_DIR}/matmul_ascendc" ]] || \
       [[ CMakeLists.txt -nt "${BUILD_DIR}/matmul_ascendc" ]]; then
        rm -rf "${BUILD_DIR}"
    fi
fi

if [[ ! -x "${BUILD_DIR}/matmul_ascendc" ]] || \
   [[ matmul_kernels.cpp -nt "${BUILD_DIR}/matmul_ascendc" ]] || \
   [[ main.cpp -nt "${BUILD_DIR}/matmul_ascendc" ]] || \
   [[ CMakeLists.txt -nt "${BUILD_DIR}/matmul_ascendc" ]]; then
    cmake -S . -B "${BUILD_DIR}" \
        -DRUN_MODE="${RUN_MODE}" \
        -DSOC_VERSION="${SOC_VERSION}" \
        -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}"
    cmake --build "${BUILD_DIR}" -j
fi

if [[ "${RUN_MODE}" == "sim" ]]; then
    export LD_LIBRARY_PATH="${CANN_PATH}/tools/simulator/${SOC_VERSION}/lib:${LD_LIBRARY_PATH:-}"
fi

"./${BUILD_DIR}/matmul_ascendc" "${EXTRA_ARGS[@]}"
