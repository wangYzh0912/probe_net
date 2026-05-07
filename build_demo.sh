#!/bin/bash

# 指定你的 CANN 安装路径 (通常在 /usr/local/Ascend/ascend-toolkit/latest)
CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"

echo "Compiling Phase 1 Demo..."

gcc probe_demo.c -o probe_demo \
    -I${CANN_PATH}/include \
    -L${CANN_PATH}/lib64 \
    -lascendcl \
    -lpthread \
    -O2

if [ $? -eq 0 ]; then
    echo "Compilation successful! Run with: ./probe_demo"
else
    echo "Compilation failed."
fi
