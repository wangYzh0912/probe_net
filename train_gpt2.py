import os
import time
import ctypes
import numpy as np
import mindspore as ms
from mindspore import nn, Tensor, ops
import mindspore.dataset as ds
from mindspore.train.callback import Callback
from mindformers import GPT2LMHeadModel, GPT2Config, Trainer, TrainingArguments
from mindformers.models.modeling_utils import PreTrainedModel

# =========================================================================
# 全局配置 & 测试开关
# =========================================================================
TRAIN_DATA_PATH = "./gpt2/wikitext2_data/gpt2_train_1025.mindrecord"
SO_PROBE_PATH = os.path.abspath("./libprobe_kernel.so")
SO_HOST_PATH = os.path.abspath("./libhost_mem.so")

# 先设为 False 跑一次记录 Baseline；再设为 True 跑一次记录 Probe 耗时
USE_PROBE = True

# =========================================================================
# 1. 极致精度的性能分析回调 (Profiler Callback)
# =========================================================================
class StepTimeProfiler(Callback):
    def __init__(self, warmup_steps=1):
        super(StepTimeProfiler, self).__init__()
        self.step_times = []
        self.warmup_steps = warmup_steps
        self.step_start_time = 0

    def step_begin(self, run_context):
        # 记录每一步开始的绝对物理时间
        self.step_start_time = time.perf_counter()

    def step_end(self, run_context):
        # 计算单步耗时 (毫秒)
        step_time_ms = (time.perf_counter() - self.step_start_time) * 1000
        cb_params = run_context.original_args()
        cur_step = cb_params.cur_step_num

        # 核心：必须跳过前几步！因为第一步包含了巨长的图编译时间
        if cur_step > self.warmup_steps:
            self.step_times.append(step_time_ms)
            print(f"   [Profiler] Step {cur_step} Execution Time: {step_time_ms:.2f} ms")

    def end(self, run_context):
        if self.step_times:
            avg_time = sum(self.step_times) / len(self.step_times)
            print("[Final Performance Summary]")
            print(f"Mode: {'With Probe (Zero-Bubble)' if USE_PROBE else 'Baseline (Pure Model)'}")
            print(f"Total valid steps recorded: {len(self.step_times)}")
            print(f"Average Step Time (excl. warmup): {avg_time:.2f} ms")

# =========================================================================
# 2. 探针包装器 (继承自 PreTrainedModel)
# =========================================================================
class ProbeWrappedModel(PreTrainedModel):
    def __init__(self, model, so_path, flag_addr):
        super(ProbeWrappedModel, self).__init__(model.config)
        self.model = model
        self.probe_op = ops.Custom(f"{so_path}:probe_kernel",
                                   out_shape=[1],       
                                   out_dtype=ms.uint8,  
                                   func_type="aot")     
        self.probe_op.set_device("CPU")
        self.depend = ops.Depend()
        self.addr_param = ms.Parameter(Tensor(np.array([flag_addr], dtype=np.int64)), 
                                      requires_grad=False, name="probe_flag_addr")

    def construct(self, input_ids, input_mask=None, labels=None):
        output = self.model(input_ids, input_mask, labels)
        
        if isinstance(output, tuple):
            loss = output[0]
            rest = output[1:]
        else:
            loss = output
            rest = None
            
        addr_device = self.addr_param + 0
        addr_dep = self.depend(addr_device, loss)
        probe_out = self.probe_op(addr_dep)
        final_loss = self.depend(loss, probe_out)
        
        if rest is not None:
            return (final_loss,) + rest
        return final_loss

# =========================================================================
# 3. 探针环境初始化
# =========================================================================
def init_probe_environment():
    ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
    host_lib = ctypes.CDLL(SO_HOST_PATH)
    host_lib.alloc_pinned_mem.restype = ctypes.c_uint64
    flag_addr = host_lib.alloc_pinned_mem()
    if flag_addr == 0:
        print("[FATAL] Memory allocation failed!")
        exit(1)
    return flag_addr

# =========================================================================
# 4. 主函数 
# =========================================================================
if __name__ == "__main__":
    print(f"\n[Setup] Running Benchmark. USE_PROBE = {USE_PROBE}")
    
    flag_addr = 0
    if USE_PROBE:
        flag_addr = init_probe_environment()
    else:
        # Baseline 模式也需要设置基本 Context
        ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")

    config = GPT2Config(
        seq_length=1024, vocab_size=50257, hidden_size=1600, 
        num_layers=48, num_heads=25, compute_dtype=ms.float16,
        layernorm_compute_type=ms.float32, softmax_compute_type=ms.float16, use_past=False
    )
    
    # 构建模型
    model = GPT2LMHeadModel(config)
    if USE_PROBE:
        print("[Setup] Wrapping model with NPU Probe...")
        model = ProbeWrappedModel(model, SO_PROBE_PATH, flag_addr)
    else:
        print("[Setup] Using pure baseline model...")

    # 构建数据集
    dataset = ds.MindDataset(dataset_files=TRAIN_DATA_PATH)
    dataset = dataset.batch(batch_size=2, drop_remainder=True)
    
    dataset = dataset.take(100) 

    args = TrainingArguments(
        output_dir="./output",
        num_train_epochs=1,
        batch_size=2,
        learning_rate=1e-5,
        sink_mode=False # 【关键】关闭数据下沉，确保 StepTimeProfiler 能精确拦截每一步
    )
    
    profiler_cb = StepTimeProfiler(warmup_steps=1)

    trainer = Trainer(
        task='text_generation',
        model=model,
        args=args,
        train_dataset=dataset,
        callbacks=[profiler_cb]
    )
    
    print("\nStarting Training Loop...\n")
    # 将 Callback 传入 Trainer
    trainer.train()