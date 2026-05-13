import os
import time
import ctypes
import mindspore as ms
from mindspore import nn, Tensor, ops
import mindspore.dataset as ds
from mindspore.train.callback import Callback
from mindformers import GPT2LMHeadModel, GPT2Config, Trainer, TrainingArguments
from mindspore import Model

# =========================================================================
# 全局配置 & 测试开关
# =========================================================================
TRAIN_DATA_PATH = "./gpt2/wikitext2_data/gpt2_train_1025.mindrecord"
SO_PROBE_PATH = os.path.abspath("./libprobe_kernel.so")
SO_HOST_PATH = os.path.abspath("./libhost_mem.so")

USE_PROBE = True

# =========================================================================
# 1. 探针环境初始化
# =========================================================================
def init_probe_environment():
    ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
    host_lib = ctypes.CDLL(SO_HOST_PATH)
    host_lib.alloc_pinned_mem.restype = ctypes.c_uint64
    flag_addr = host_lib.alloc_pinned_mem()
    if flag_addr == 0:
        raise RuntimeError("[FATAL] Memory allocation failed!")
    return flag_addr

# =========================================================================
# 2. 宏观耗时分析回调 (针对数据下沉模式)
# =========================================================================
class SinkTimeProfiler(Callback):
    def __init__(self, sink_size):
        super(SinkTimeProfiler, self).__init__()
        self.sink_start_time = 0
        self.sink_size = sink_size

    def step_begin(self, run_context):
        # 在数据下沉模式下，这里的 step 实际上是指一个 sink batch（例如 10 步）
        self.sink_start_time = time.perf_counter()
        print(f"\n[Python Profiler] ---> Pushing {self.sink_size} steps to NPU...")

    def step_end(self, run_context):
        sink_time_ms = (time.perf_counter() - self.sink_start_time) * 1000
        cb_params = run_context.original_args()
        cur_epoch = cb_params.cur_epoch_num
        
        print(f"[Python Profiler] <--- NPU finished {self.sink_size} steps. Epoch: {cur_epoch} | Time taken: {sink_time_ms:.2f} ms")

# =========================================================================
# 3. 外层探针训练微栏 (双探针 + Math Blocker)
# =========================================================================
class ProbeTrainOneStepCell(nn.Cell):
    def __init__(self, network, optimizer, so_path, flag_addr):
        super().__init__(auto_prefix=False)
        self.network = network
        self.network.set_grad()
        self.optimizer = optimizer
        
        # 保持原生自动求导，不破坏内部元组
        self.grad_fn = ops.value_and_grad(self.network, grad_position=None, weights=self.optimizer.parameters)
        
        self.start_probe = ops.Custom(f"{so_path}:start_probe_kernel", out_shape=[1], out_dtype=ms.uint8, func_type="aot")
        self.start_probe.set_device("CPU")
        self.end_probe = ops.Custom(f"{so_path}:end_probe_kernel", out_shape=[1], out_dtype=ms.uint8, func_type="aot")
        self.end_probe.set_device("CPU")
        
        self.addr_param = ms.Parameter(ms.Tensor([flag_addr], dtype=ms.int64), requires_grad=False)
        self.depend = ops.Depend()

    def construct(self, *inputs):
        addr = self.addr_param + 0
        
        # 1. 发令：触发 I/O
        addr_start = self.depend(addr, inputs[0])
        start_sig = self.start_probe(addr_start)
        
        # 2. 原生前向+反向
        loss, grads = self.grad_fn(*inputs)
        
        # 3. 拦截：等待 I/O
        addr_end = self.depend(addr, grads[0])
        end_sig = self.end_probe(addr_end, start_sig)
        
        # 4. 核心修复：无损依赖控制
        # 放弃加法操作，直接让整个梯度元组依赖于 end_sig
        safe_grads = self.depend(grads, end_sig)
        
        # 5. 放行优化器
        opt_res = self.optimizer(safe_grads)
        loss = self.depend(loss, opt_res)
        
        return loss

# =========================================================================
# 4. 主函数 
# =========================================================================
if __name__ == "__main__":
    print(f"\n[Setup] Running Native Model Benchmark. USE_PROBE = {USE_PROBE}")
    
    flag_addr = 0
    if USE_PROBE:
        flag_addr = init_probe_environment()
    else:
        ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")

    # 1. 基础模型
    config = GPT2Config(
        seq_length=1024, vocab_size=50257, hidden_size=1600, 
        num_layers=48, num_heads=25, compute_dtype=ms.float16,
        layernorm_compute_type=ms.float32, softmax_compute_type=ms.float16, use_past=False
    )
    base_model = GPT2LMHeadModel(config)

    # 2. 数据集
    dataset = ds.MindDataset(dataset_files=TRAIN_DATA_PATH)
    dataset = dataset.batch(batch_size=2, drop_remainder=True)
    dataset = dataset.take(20) # 取 20 步

    # 3. 探针包装与原生 Model 实例化
    sink_size = 10
    profiler_cb = SinkTimeProfiler(sink_size=sink_size)
    lr = 1e-5
    
    if USE_PROBE:
        print("[Setup] Injecting Custom Dual-Probe Wrapper into ms.Model...")
        base_opt = nn.AdamWeightDecay(base_model.trainable_params(), learning_rate=lr)
        
        # 实例化我们的探针外壳
        probe_wrapper = ProbeTrainOneStepCell(base_model, base_opt, SO_PROBE_PATH, flag_addr)
        
        # 核心：直接使用 MindSpore 原生 Model 接收自定义单步训练网
        ms_model = Model(probe_wrapper)
    else:
        print("[Setup] Using pure baseline Model...")
        base_opt = nn.AdamWeightDecay(base_model.trainable_params(), learning_rate=lr)
        # Baseline 使用框架原生的 TrainOneStepCell
        baseline_wrapper = nn.TrainOneStepCell(base_model, base_opt)
        ms_model = Model(baseline_wrapper)
    
    print("\n Starting Training Loop (Dataset Sink Enabled)...\n")
    
    # 4. 执行原生数据下沉训练
    ms_model.train(
        epoch=1,
        train_dataset=dataset,
        callbacks=[profiler_cb],
        dataset_sink_mode=True,  # 开启数据下沉
        sink_size=sink_size      # 每 10 步向 NPU 下发一次计算图
    )