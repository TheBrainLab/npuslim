#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/work/build/custom
export TILINGKEY_PAR_COMPILE=1
export BIN_FILENAME_HASHED=1
export HI_PYTHON=python3
export TMPDIR=/tmp
export XDG_CACHE_HOME=/tmp/cache
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=1
mkdir -p /tmp/build /out/bin
cd /tmp/build
base=/work/build/binary/ascend910_93
binary=MegaMoe_0571806af2505f97714a1e388fa82aba
asc_opc "$base/src/mega_moe/MegaMoe.py" --main_func=mega_moe \
    --input_param="$base/gen/${binary}_param.json" --soc_version=Ascend910_9391 \
    --output=/out/bin --impl_mode=high_performance,optional --simplified_key_mode=0 --op_mode=dynamic
for suffix in o json; do
    test -s "/out/bin/$binary.$suffix"
    chmod a+r "/out/bin/$binary.$suffix"
    sha256sum "/out/bin/$binary.$suffix"
done
