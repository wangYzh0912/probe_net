import ctypes
import os
import time
import mindspore as ms
from mindspore import Tensor, ops, nn
import numpy as np

ms.set_context(mode=ms.PYNATIVE_MODE)
ms.set_device("Ascend", 0)
print("[Python] Forcing MindSpore hardware initialization...")

# _ = Tensor(np.ones([1]), dtype=ms.float32) + Tensor(np.ones([1]), dtype=ms.float32)

# 硬件就绪后，安全切回 GRAPH_MODE 进行探针注入
ms.set_context(mode=ms.GRAPH_MODE)
print("[Python] Switched safely to GRAPH_MODE.")

host_lib = ctypes.CDLL("./libhost_mem.so")
host_lib.alloc_pinned_mem.restype = ctypes.c_uint64

print("[Python] Allocating Pinned Memory via CANN...")
flag_addr = host_lib.alloc_pinned_mem()


if flag_addr == 0:
    print("[FATAL] Memory allocation failed! Exiting safely to prevent Segfault.")
    exit(1)

print(f"[Python] Pinned Memory Allocated at Address: {hex(flag_addr)}")

class ProbeNet(nn.Cell):
    def __init__(self, so_path):
        super().__init__()
        self.probe_op = ops.Custom(f"{so_path}:probe_kernel",
                                   out_shape=[1],       
                                   out_dtype=ms.uint8,  
                                   func_type="aot")     
        self.probe_op.set_device("CPU")

    def construct(self, addr):
        return self.probe_op(addr)

so_path = os.path.abspath("./libprobe_kernel.so")
probe_net = ProbeNet(so_path)

addr_tensor = Tensor(np.array([flag_addr], dtype=np.int64))

print("[Python] Launching MindSpore GRAPH with AOT Probe Operator...")
dummy_out = probe_net(addr_tensor)

val = host_lib.check_flag(ctypes.c_uint64(flag_addr))

if val == 1:
    print("\n======================================================")
    print("SUCCESS! The AOT Probe successfully flipped the Host Memory Flag!")
    print("======================================================\n")
else:
    print(f"\n[FAILED] The Flag is still {val}. Check if C++ printed anything above.\n")