import ctypes
import os
import time
import numpy as np
import mindspore as ms
from mindspore import Tensor, ops, nn, Parameter

class DualProbeNet(nn.Cell):
    def __init__(self, so_path, flag_addr):
        super().__init__()
        self.matmul = ops.MatMul()
        
        self.start_probe = ops.Custom(f"{so_path}:start_probe_kernel", out_shape=[1], out_dtype=ms.uint8, func_type="aot")
        self.start_probe.set_device("CPU")
        
        self.end_probe = ops.Custom(f"{so_path}:end_probe_kernel", out_shape=[1], out_dtype=ms.uint8, func_type="aot")
        self.end_probe.set_device("CPU")
        
        self.depend = ops.Depend()
        self.addr_param = Parameter(Tensor([flag_addr], dtype=ms.int64), requires_grad=False)

    def construct(self, x, y):
        addr_device = self.addr_param + 0
        
        # 1. 启动探针（输入：地址）
        start_sig = self.start_probe(addr_device)
        
        # 2. 核心计算
        out = self.matmul(x, y)
        
        # 3. 构建依赖链
        # 让地址变量等待 NPU 计算完成
        addr_waits_for_out = self.depend(addr_device, out)
        
        # 4. 结束探针（核心修复：双输入绑定）
        # 将等待完 MatMul 的地址，以及 CPU 上的 start_sig 一同作为输入
        # 这将强迫 GE 调度器必须等待前向探针彻底执行完毕，才会派发此探针
        end_sig = self.end_probe(addr_waits_for_out, start_sig)
        
        return out, end_sig

def main():
    ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
    
    so_host_path = os.path.abspath("./libhost_mem.so")
    host_lib = ctypes.CDLL(so_host_path)
    host_lib.alloc_pinned_mem.restype = ctypes.c_uint64
    flag_addr = host_lib.alloc_pinned_mem()
    
    if flag_addr == 0:
        print("[Error] Memory allocation failed.")
        return

    so_probe_path = os.path.abspath("./libprobe_kernel.so")
    net = DualProbeNet(so_probe_path, flag_addr)
    
    X = Tensor(np.random.rand(4096, 4096).astype(np.float32))
    Y = Tensor(np.random.rand(4096, 4096).astype(np.float32))
    
    print("Starting execution loop...")
    for step in range(1, 11):
        start_time = time.perf_counter()
        _ = net(X, Y)
        step_time = (time.perf_counter() - start_time) * 1000
        print(f"Step {step} python time: {step_time:.2f} ms")

if __name__ == "__main__":
    main()