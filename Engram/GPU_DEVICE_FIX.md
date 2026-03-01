# GPU 设备不匹配修复总结

## 问题
```
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cuda:1!
```

## 原因
脚本使用 `device_map='auto'` 加载模型，导致模型被分散到多个 GPU（cuda:0, cuda:1, ... cuda:7）。但数据加载器中的张量只在 cuda:0 上，导致设备不匹配。

## 解决方案

### 1. 修改 DeepSeekWithEngram.__init__()
```python
# ❌ 旧代码
self.base_model = AutoModelForCausalLM.from_pretrained(
    ...,
    device_map='auto',  # 会分散到多个 GPU
    ...
)

# ✅ 新代码
def __init__(self, model_path: str, use_engram: bool = True, device: str = 'cuda:0'):
    self.device = device
    self.base_model = AutoModelForCausalLM.from_pretrained(
        ...,
        device_map=device,  # 仅使用指定的单个 GPU
        ...
    )
```

### 2. 修改 forward() 方法
确保所有输入张量在正确的设备上：
```python
def forward(self, input_ids, attention_mask=None, labels=None):
    # 确保输入在正确设备上
    input_ids = input_ids.to(self.device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(self.device)
    if labels is not None:
        labels = labels.to(self.device)
    
    # ... rest of forward pass
```

### 3. 修改 main() 函数
```python
# 仅使用 GPU 0
device_str = 'cuda:0'
device = torch.device(device_str if torch.cuda.is_available() else 'cpu')

# 清空 GPU 0 缓存
if torch.cuda.is_available():
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
```

### 4. 更新模型初始化调用
```python
# 传入 device 参数
model_baseline = DeepSeekWithEngram(model_path, use_engram=False, device=device_str)
model_engram = DeepSeekWithEngram(model_path, use_engram=True, device=device_str)
```

## 关键改变

| 方面 | 修改前 | 修改后 |
|------|--------|--------|
| 设备映射 | `device_map='auto'` | `device_map='cuda:0'` |
| 模型初始化 | `DeepSeekWithEngram(path)` | `DeepSeekWithEngram(path, device='cuda:0')` |
| 输入处理 | 无设备转移 | 显式转移到 `self.device` |
| GPU 设置 | 默认 | 设置 `CUDA_VISIBLE_DEVICES=0` |

## 文件修改

- ✅ `/mnt/geogpt-doc-new/default/cx/Engram/engram_paper_reproduction.py`
  - 行 429: `__init__()` 方法 - 添加 device 参数
  - 行 463: `forward()` 方法 - 添加设备转移逻辑
  - 行 619: `main()` 函数 - 设置 GPU 0 专用
  - 行 651, 674: 模型初始化 - 传入 device 参数

## 运行方式

```bash
# 方式 1: 直接运行脚本
cd /mnt/geogpt-doc-new/default/cx/Engram
source /home/cx/miniconda3/bin/activate engram
python engram_paper_reproduction.py

# 方式 2: 使用启动脚本（推荐 - 自动管理 GPU）
bash run_training_gpu0.sh

# 方式 3: 后台运行（推荐用于长时间训练）
nohup bash run_training_gpu0.sh > training.log 2>&1 &
tail -f training.log
```

## 环境变量

设置 `CUDA_VISIBLE_DEVICES=0` 确保系统只能看到 GPU 0：
```bash
export CUDA_VISIBLE_DEVICES=0
python engram_paper_reproduction.py
```

## 验证修复

检查脚本是否正常工作：
```bash
# 快速语法检查
python -m py_compile engram_paper_reproduction.py

# 验证导入和配置
python << 'EOF'
import torch
from modelscope import AutoModelForCausalLM
from transformers import AutoConfig

model_path = '/mnt/geogpt-doc-new/default/cx/Engram/model/deepseek-moe-16b-base'
config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
print(f"✓ Config loaded: {config.num_hidden_layers} layers")

# 测试单 GPU 加载
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    config=config,
    torch_dtype=torch.bfloat16,
    device_map='cuda:0',
    trust_remote_code=True
)
print(f"✓ Model loaded on cuda:0")
EOF
```

## 预期行为

修复后，训练应该：
1. ✅ 模型仅在 GPU 0 上加载
2. ✅ 所有张量在同一 GPU 上
3. ✅ 正常的前向/反向传播
4. ✅ 更低的显存碎片化

## 性能影响

- **显存使用**: 更稳定，无碎片化
- **速度**: 可能稍慢（全部在一个 GPU 而非多 GPU）
- **稳定性**: 显著改善（无设备不匹配错误）

---

**修复日期**: 2025-02-09
**脚本状态**: ✅ 已验证
**下一步**: 运行 `bash run_training_gpu0.sh`
