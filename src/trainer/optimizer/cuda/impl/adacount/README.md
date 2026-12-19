# AdaCount Ascend C 实现

## 功能与范围

本目录将 `golden/trainer/optimizer/cuda/impl/adacount/adacount.h` 中的
`AdaCountCUDAImpl::opt_ctx_functor` 移植为 Ascend C 单步更新算子，目标为
Ascend950PR / DAV_3510，使用 RegBase 向量寄存器计算，当前支持 FP32。

每行对应一个权重向量，整行共享一个 FP32 计数。一次调用对各行分别执行一次更新；
各行共用本次调用的学习率、batchsize 和配置。梯度须由调用方提前完成聚合或平均。

文件组成：

| 文件 | 用途 |
| --- | --- |
| `adacount.asc` | RegBase kernel、计数初始化 kernel 和 C 直调入口 |
| `adacount.h` | 不依赖 Erdos 的公开 C 接口 |
| `build.sh` | 使用 BiSheng 编译 `libhelios_adacount.so` |
| `verify.py` | 实际 NPU kernel 与独立 NumPy FP32 参考的验证 |
| `README.md` | 算法、接口、构建、调用与验证说明 |
| `build/libhelios_adacount.so` | 本次编译、上板验证后的可调用动态库 |
| `verification.json` | 逐用例结果、环境信息及源码/动态库 SHA256 |

## 数学定义

对每行 `r`，原始计数为 `n[r]`，权重和梯度为 `w[r,i]`、`g[r,i]`：

```text
effective_n = init_state_value,                    if n[r] < 0
              n[r],                               otherwise
new_n = effective_n + float(batchsize)
if clip_state_value > 0 and new_n > clip_state_value:
    new_n = clip_state_value
eta = lr / sqrt(new_n)

decay_i = 0,                                      if ignore_zero_grad and g[r,i] == 0
          weight_decay,                           otherwise
dx_i = g[r,i] + decay_i * w[r,i]
candidate_i = w[r,i] - eta * dx_i
w_out[r,i] = candidate_i,                          if candidate_i is finite
             w[r,i],                              otherwise

n_out[r] = new_n,                                  if candidate_0 is finite
           n[r],                                  otherwise
flags[r] = 1,                                     if any candidate_i is non-finite
           0,                                     otherwise
```

乘、加、乘、减保持独立运算，不使用 FMA 合并。实现不额外添加 epsilon、
最小计数保护或异常回滚。计数使用 FP32；例如 `n=2^24, batchsize=1` 时，
舍入后计数可以不增加。`clip_state_value <= 0` 关闭截断。

### 与 CUDA 的异常行为对齐

Erdos 的 `cuda_optimizer.h` 在 `element_opt` 中创建线程局部
`bool nan_inf_found=false`，再把地址传给 AdaCount。`__syncthreads()`
没有对各线程的标志进行 OR 归约。因此在每线程处理一个元素的单步路径中，
线程零依据自己的候选权重决定是否提交共享计数。

本实现保留这一行为：第零列有效就提交计数；其他列异常只保留对应旧权重，
并上报行级 `flags[r]=1`。成功更新的元素不回滚。行级异常 OR 仅用于报告，
不会改变计数提交条件。

本接口每次覆盖行级 `flags`；原包装层的全局 `update_nan_flag` 只置 1，
具有累计性质。需要全局累计标志时，由调用方对各行和各次调用的结果做 OR。

### 与上游包装层的边界

- `ignore_zero_grad` 对齐 AdaCount 配置，只关闭零梯度元素的权重衰减。
  仍会执行该元素的乘加与有限性判断；整行零梯度也会按规则增加计数。
- `CudaOptimizer` 的 `params.ignore_zero_grad` 是独立的整行全零跳过策略，
  未包含在本接口中；调用方需要该策略时应先筛选更新行。
- 本接口不包含 FID 位置梯度聚合、`update_by_avg`、mini-batch 队列、
  Hessian Sketch 或整个 Embedding 更新链路。
- 单次 kernel 提交完成后，再通过同一 stream 发起下一步。实现不复现原 CUDA
  包装层在缺少后置同步时可能出现的计数读取竞态。
- `get_functor` 的作用是直接读取现有权重，调用方可读取 `weights`；
  `helios_adacount_init` 仅覆盖 `init_functor` 的计数初始化，不初始化权重。

## 接口原型

```cpp
int helios_adacount(
    void* stream, void* weights, const void* grads, void* state, void* flags,
    uint32_t rows, uint32_t dim, float lr, uint64_t batchsize,
    float init_state_value, float clip_state_value, float weight_decay,
    uint32_t ignore_zero_grad);

int helios_adacount_init(
    void* stream, void* state, uint32_t rows, float init_state_value);
```

| 参数 | 位置 / 方向 | 类型与说明 |
| --- | --- | --- |
| `stream` | Host / 输入 | `aclrtStream`，调用方负责创建、同步和销毁 |
| `weights` | Device / 原地更新 | 连续 FP32 `[rows, dim]` |
| `grads` | Device / 只读 | 连续 FP32 `[rows, dim]`，已完成聚合的梯度 |
| `state` | Device / 原地更新 | 连续 FP32 `[rows]`，每行一个共享计数 |
| `flags` | Device / 输出 | 连续 `uint32_t [rows]`，每次调用覆盖为 0 或 1 |
| `rows` | Host / 输入 | 权重向量数；0 表示不启动 kernel |
| `dim` | Host / 输入 | 每行权重数，支持 `1..1024` |
| `lr` | Host / 输入 | 本次调用各行共用的 FP32 学习率 |
| `batchsize` | Host / 输入 | 各行共用的计数增量，先转换为 FP32；不是权重维度 |
| `init_state_value` | Host / 输入 | 初始化计数，或负计数参与本次计算时使用的替代值 |
| `clip_state_value` | Host / 输入 | 正值启用计数上限；非正值关闭 |
| `weight_decay` | Host / 输入 | FP32 权重衰减系数 |
| `ignore_zero_grad` | Host / 输入 | 0 或 1，控制元素级零梯度衰减策略 |

约束：

- 支持 Ascend950PR / DAV_3510，编译参数为 `--npu-arch=dav-3510`。
- 输入必须为有效 Device 地址，容量符合上述 shape，且 tensor 连续。
- 四个 tensor 的存储区域应互不重叠。仅 `weights` 和 `state` 按接口约定原地更新。
- 非空输入的 `dim` 必须为 `1..1024`，与原 CUDA 同步型优化器的维度限制相符。
- 各行使用不同 batchsize 或配置时，需要按配置分组调用，或逐行调用。
- Host 入口不验证 Device 地址、tensor dtype、容量或跨 stream 数据依赖。

返回 `0` 表示已提交 kernel，或空输入无需执行；返回 `-1` 表示 Host 参数不合法
（空 Device 指针、非法 dim 或非法零梯度开关）。直调接口为异步提交，
调用方必须检查 `aclrtSynchronizeStream` 的返回值来确认运行完成。

## 实现结构

最多启动 32 个 AIV block，每个 block 以固定步长遍历其负责的行。
每行先将权重和梯度搬入 UB，再在 `__simd_vf__` 中按 64 个 FP32 lane
执行计算、有限性选择和异常归约，最后写回权重与行状态。

UB 使用三个 4096 字节队列缓冲，加一个 128 字节元数据缓冲，共 12416 字节；
中间计算保留在 `RegTensor<float>` 中。尾部通过 `UpdateMask` 控制，GM/UB
搬运使用 `DataCopyPad` 按真实字节数执行，不要求每行长度是 32 字节倍数。

VF 元数据到标量读取使用 `V_S` 同步。计数和异常标志通过 4 字节 MTE3 搬运写回，
使用 `S_MTE3` / `MTE3_S` 保护缓冲区，避免多核标量 GM 写回覆盖相邻行的计数。

## 构建与验证

在已安装完整 CANN 开发工具链的环境中，从本目录执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh

# 示例选择物理卡 8；在实际环境中换成空闲卡。
ASCEND_RT_VISIBLE_DEVICES=8 python3 verify.py \
  --library build/libhelios_adacount.so --device 0 \
  --report verification.json
```

构建只依赖 CANN 的 BiSheng 和运行库，不依赖 Erdos、CMake 或 PyTorch。
`verify.py` 需要 NumPy、PyTorch 和 torch_npu，直接加载动态库并调用真实 NPU kernel。
`--device` 使用过滤后的逻辑编号。可通过 `ASCEND_HOME_PATH` 指定 CANN 根目录，
通过 `BISHENG` 指定编译器。

默认动态库保留在本目录的 `build/` 下，可把其他输出目录作为 `build.sh` 的第一个参数。
编译中间文件在 `/tmp/adacount_ascendc_work/compile.*` 中生成，构建结束后自动删除。
`verify.py` 每次通过 C 直调前先同步 PyTorch 当前 stream，确保 task queue 中的输入
准备操作已完成；连续多步逐步核对权重、计数和标志，计数按 FP32 位模式比较。

本次验证记录（2026-12-18）：

最终核验时间为北京时间 `2026-12-18 11:49:29`。

| 项目 | 结果 |
| --- | --- |
| 环境 | `whn_compile` 容器，CANN `9.3.0` / `V100R001C25B046` |
| 芯片 | `Ascend950PR_9579`，物理卡 8，逻辑卡 0 |
| 编译 | BiSheng、DAV_3510，动态库编译通过 |
| C++ 示例 | 本文示例编译并上板运行通过，输出 `0.999183 2 6 0` |
| 功能 | 41 项用例全部通过 |
| 权重容差 | `rtol=1e-5, atol=1e-6`；最大绝对误差 `2.38418579e-07` |
| 计数与标志 | 计数逐步按位一致，标志与独立 FP32 参考完全一致 |
| 异常元素 | 被拒绝的候选权重逐位保留，包含 NaN payload 和正负零 |
| 边界 | 输入和输出两端的保护元素均保持原值；梯度按位不变 |

验证环境：`torch=2.10.0a0+git75cb33e.aml`、
`torch_npu=2.10.0.post7.dev20261116`、`numpy=1.26.4`。

动态库 SHA256：

```text
0c3e75c5d15dca6a2a4542360b94e7e1828052a8188fc8276e9f96a9a1a7be5f
```

逐用例结果及源码指纹见 [verification.json](verification.json)。

用例覆盖 `dim=1/7/63/64/65/127/128/129/257/1023/1024`、行数超过 block 数、
负计数恢复、正上限截断、关闭截断、零梯度、零 batchsize、`2^24` 浮点计数、
零分母、NaN/Inf、首列/中间/尾部异常、权重溢出、连续五步更新和计数初始化。
另覆盖极小正上限经 FP32 转换为零、负计数且首列异常时保留旧负值，
以及 NaN payload 和零符号的保留。
新增覆盖 `batchsize=2^64-1`、零/负学习率、NaN 上限、NaN 衰减、FP32 最大有限值、
负零计数、1025 行连续三步更新、各 Device 指针为空的 Host 参数检查；
所有更新用例同时检查梯度不被修改。

参考是独立 NumPy FP32 计算，未执行原 CUDA kernel 的跨设备对照；
不声称 CUDA/NPU 逐位一致，也未进行性能基准或整网接入验证。
本次动态库和验证证据保留在数据盘上的本算子目录，临时目录已清理。

## C++ 调用示例

下面展示一行两元素的完整 Host 调用。`Check` 在错误时抛出异常，实际服务应按自身
资源管理策略处理错误路径。保存为 `example.cpp`，与本目录头文件和动态库链接。

```cpp
#include "adacount.h"
#include <acl/acl.h>
#include <iostream>
#include <stdexcept>

static void Check(int code) {
    if (code != 0) throw std::runtime_error("AdaCount/ACL call failed");
}

int main() {
    Check(aclInit(nullptr));
    Check(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    Check(aclrtCreateStream(&stream));
    void *w = nullptr, *g = nullptr, *n = nullptr, *flags = nullptr;
    Check(aclrtMalloc(&w, 8, ACL_MEM_MALLOC_NORMAL_ONLY));
    Check(aclrtMalloc(&g, 8, ACL_MEM_MALLOC_NORMAL_ONLY));
    Check(aclrtMalloc(&n, 4, ACL_MEM_MALLOC_NORMAL_ONLY));
    Check(aclrtMalloc(&flags, 4, ACL_MEM_MALLOC_NORMAL_ONLY));
    float hostW[2] = {1.0f, 2.0f}, hostG[2] = {0.1f, -0.2f};
    Check(aclrtMemcpy(w, 8, hostW, 8, ACL_MEMCPY_HOST_TO_DEVICE));
    Check(aclrtMemcpy(g, 8, hostG, 8, ACL_MEMCPY_HOST_TO_DEVICE));
    Check(helios_adacount_init(stream, n, 1, 2.0f));
    Check(helios_adacount(stream, w, g, n, flags, 1, 2,
                         0.01f, 4, 2.0f, 0.0f, 0.1f, 0));
    Check(aclrtSynchronizeStream(stream));
    float hostN;
    uint32_t hostFlag;
    Check(aclrtMemcpy(hostW, 8, w, 8, ACL_MEMCPY_DEVICE_TO_HOST));
    Check(aclrtMemcpy(&hostN, 4, n, 4, ACL_MEMCPY_DEVICE_TO_HOST));
    Check(aclrtMemcpy(&hostFlag, 4, flags, 4, ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout << hostW[0] << " " << hostW[1] << " "
              << hostN << " " << hostFlag << "\n";
    Check(aclrtFree(w)); Check(aclrtFree(g));
    Check(aclrtFree(n)); Check(aclrtFree(flags));
    Check(aclrtDestroyStream(stream));
    Check(aclrtResetDevice(0));
    Check(aclFinalize());
}
```

```bash
g++ -std=c++17 example.cpp -I. -I"$ASCEND_HOME_PATH/include" \
  -L"$PWD/build" -L"$ASCEND_HOME_PATH/lib64" \
  -Wl,-rpath,"$PWD/build" \
  -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" \
  -lhelios_adacount -lascendcl -o build/example
ASCEND_RT_VISIBLE_DEVICES=8 build/example
```
