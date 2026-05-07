import ctypes
import os
import time
import mindspore as ms
from mindspore import Tensor, ops, nn
import numpy as np

ms.set_context(mode=ms.PYNATIVE_MODE)
ms.set_device("Ascend", 0)
_ = Tensor(np.ones([1]), dtype=ms.float32) + Tensor(np.ones([1]), dtype=ms.float32)
ms.set_context(mode=ms.GRAPH_MODE)

host_lib = ctypes.CDLL("./libhost_mem.so")
host_lib.alloc_pinned_mem.restype = ctypes.c_uint64
flag_addr = host_lib.alloc_pinned_mem()

# =========================================================================
# 对照组：完全纯净的基线网络 (没有任何探针)
# =========================================================================
class BaselineNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.matmul = ops.MatMul()
    def construct(self, x, y):
        return self.matmul(x, y)

# =========================================================================
# 实验组：极限解耦的探针网络 (去掉 Cast 拷贝，零气泡)
# =========================================================================
class OptimizedProbeNet(nn.Cell):
    def __init__(self, so_path):
        super().__init__()
        self.matmul = ops.MatMul()
        self.probe_op = ops.Custom(f"{so_path}:probe_kernel",
                                   out_shape=[1],       
                                   out_dtype=ms.uint8,  
                                   func_type="aot")     
        self.probe_op.set_device("CPU")
        self.depend = ops.Depend()

    def construct(self, x, y, addr):
        result = self.matmul(x, y)
        
        # 建立安全依赖
        addr_device = addr + 0 
        addr_dep = self.depend(addr_device, result)
        
        # 发射探针
        probe_out = self.probe_op(addr_dep)
        
        return result, probe_out

# 准备测试数据
baseline_net = BaselineNet()
so_path = os.path.abspath("./libprobe_kernel.so")
optimized_net = OptimizedProbeNet(so_path)

X = Tensor(np.random.rand(4096, 4096).astype(np.float32))
Y = Tensor(np.random.rand(4096, 4096).astype(np.float32))
addr_tensor = Tensor(np.array([flag_addr], dtype=np.int64))

# ---------------------------------------------------------
# 1. 测量 Baseline 耗时
# ---------------------------------------------------------
print("\n--- Measuring Baseline (Pure MatMul) ---")
_ = baseline_net(X, Y) # Warmup
start = time.perf_counter()
for _ in range(10): # 循环 10 次取稳定平均值
    _ = baseline_net(X, Y)
base_time = (time.perf_counter() - start) * 1000 / 10
print(f"Baseline Avg Time: {base_time:.2f} ms")

# ---------------------------------------------------------
# 2. 测量 Probe 耗时
# ---------------------------------------------------------
print("\n--- Measuring Optimized Probe (Zero-Bubble) ---")
_ = optimized_net(X, Y, addr_tensor) # Warmup
start = time.perf_counter()
for _ in range(10):
    _ = optimized_net(X, Y, addr_tensor)
probe_time = (time.perf_counter() - start) * 1000 / 10

val = host_lib.check_flag(ctypes.c_uint64(flag_addr))

print("\n======================================================")
if val == 1:
    print("SUCCESS! The Decoupled Probe fired flawlessly!")
    print(f"Pure Baseline Time : {base_time:.2f} ms")
    print(f"With Probe Time    : {probe_time:.2f} ms")
    print(f"Actual Probe Overhead: {(probe_time - base_time):.2f} ms")
    print("======================================================\n")