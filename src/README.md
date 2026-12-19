# Helios Ascend C

本目录为 `golden/` 中 45 项 API 提供 Ascend C 实现，目标平台为
Ascend950PR / DAV_3510，当前构建环境为 CANN 9.3.0。
原 CUDA 的 19 个 `.cu` 文件移植为 `.asc`，头文件统一使用 `.h`。
Embedding 中与宿主头文件重名的设备头文件使用 `_device.h`。`golden/` 保持原样。

统一构建及 NPU 验证结果：

| 模块 | API 数量 | 结果 |
| --- | ---: | --- |
| Pooling / 数据整理 / 求和 | 12 | 57/57 通过 |
| 稠密优化器 | 12 | 181/181 通过 |
| 稀疏优化器 | 12 | 209/209 通过；36/36 named 方法覆盖 |
| Embedding | 9 | 74/74 检查通过；AdaCount / SGD 链路 |

另有 12 个 `dim=1024` 稀疏边界用例通过。最终 RNG 实现的两个生成器
各 8 组 NPU 对照中，integer、uniform、整数状态逐位一致；128 个 normal
值在 `rtol=1e-5 / atol=1e-6` 下通过，最大绝对误差 `2.384185791e-7`。
30 个原 kernel 参数列表及 36 个稀疏方法签名核对一致。
这些结果属于源码接口与独立 NPU 验证；真实 SDK ABI、CUDA GPU 对照
及整网训练尚未验证。

## 接口与组织

NPU 自有的目录、文件和符号使用 `npu` 命名。池化和转置的直调入口
使用 `helios_npu_*`。模板参数与指针类型可通过 `tests/check_interfaces.py`
与原 CUDA 签名核对，路径与符号的对应关系见接口报告。
`src/include/erdos/` 提供 NPU 路径的桥接头。第三方 SDK 声明仍引用其原名，
例如 `Eigen::GpuDevice` 和 `tensorflow::GetGpuLaunchConfig`。
原 AdaCount C API、旧 RegBase 实现及验证记录保留，
`adacount_impl.h` 新增原 `AdaCountCUDAImpl` 的 Ascend C functor。

| 模块 | API 数量 | 聚合编译入口 | 原接口及补充调用头 |
| --- | ---: | --- | --- |
| Embedding | 9 | `trainer/embedding/module.asc` | 叶子 `.h`；`standalone_api.h` |
| Pooling / 数据整理 / 求和 | 12 | `trainer/ops/comm/comm_launch.asc` | 叶子 `.h`；`comm_launch.h` |
| 稀疏优化器 | 12 | `trainer/optimizer/cuda/common/cuda_optimizer/sparse_optimizers.asc` | 原 CUDAImpl `.h`；`sparse_optimizers.h` |
| 稠密优化器 | 12 | `optimizer/module.asc` | 原 TensorFlow functor `.h`；`optimizer/launch.h` |

`helios_*` C 函数用于独立上板验证；各模块的参数顺序以补充调用头为准。
kernel 参数中的指针指向 Device 内存，
调用方负责分配、输入依赖、stream 同步和输出缓冲初始化。

独立构建使用明确标注的 standalone 配置/元数据，便于在缺少 Erdos
完整源码时验证 kernel。它们不作为原 Erdos 结构体 ABI 的证明。
真实 SDK 路径由 `HELIOS_WITH_ERDOS` / `HELIOS_WITH_TENSORFLOW` 启用，
使用原 SDK 头文件。直接以普通 host C++ 包含旧 `adacount.h` 时，
默认保留 C API；原 functor 通过 canonical `erdos` 桥接头或
`HELIOS_EXPOSE_OPTIMIZER_FUNCTORS` 暴露。

## 构建

只编译聚合入口，避免与其包含的叶子 `.asc` 重复链接。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash src/build.sh
```

BiSheng 参数为 `-x asc -cce-enable-puresimt --npu-arch=dav-3510`
及 `-O2 -std=c++17 -ffp-contract=off -fPIC -shared`。
输出在 `src/build/libhelios_{comm,dense,sparse,embedding}.so`。
可通过 `ASCEND_HOME_PATH` / `BISHENG` 指定工具链，构建脚本的首个参数
指定输出目录。编译临时文件在 `/tmp/` 中生成并自动清理。

本次环境可从 host 执行：

```bash
docker exec whn_compile bash -c 'source /usr/local/Ascend/cann/set_env.sh; bash /data02/whn/train/helios-master-14be7a3932ca91320b5c88f3f61b997cacd69005/src/build.sh'
```

## 保留的数值与状态行为

- Pooling/SegmentSum 累加到调用方提供的输出；Assign 的重复索引遵循原
  原子竞争规则，调用方初始化 sentinel 与 counter。
- Embedding 保留 chunk 指针表、CSR 位置、过滤/封禁、时间戳、求和与逐次
  mini-batch 更新；平均路径按原规则原地修改梯度。
- TF32 是原软件压缩布局：高16位与3位尾数打包，末项原32位保存。
  XORWOW 和 Philox 使用原 seed/subsequence/offset 及状态布局。
- DAV_3510 不直接执行 FP64 算术。原 double 存储/中间计算通过整数
  IEEE754 SoftFloat 实现，没有降为 FP32；保留原 float 转换边界。
- FTRL 使用正确舍入的 float sqrt，避免原生 sqrt 的末位误差在 sigma
  相减中放大。编译关闭 FMA 合并。
- kernel 内跨指针/结构体的 GM、UB 访问使用 Ascend 原语与相应访问器，
  保留对外的 normal typed pointer 签名。

软件 FP64 的许可证、来源与最小依赖在 `third_party/softfloat/`；
RNG 原版对照构建及来源在 `tests/rng/`。

## 验证入口

先选定可用物理卡，`--device` 使用过滤后的逻辑编号。示例：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 src/tests/check_interfaces.py
ASCEND_RT_VISIBLE_DEVICES=0 python3 src/tests/verify_comm.py --library src/build/libhelios_comm.so --device 0 --report src/build/comm_verification.json
ASCEND_RT_VISIBLE_DEVICES=0 python3 src/tests/verify_dense.py --library src/build/libhelios_dense.so --device 0 --report src/build/dense_verification.json
ASCEND_RT_VISIBLE_DEVICES=0 python3 src/tests/verify_sparse.py --library src/build/libhelios_sparse.so --device 0 --report src/build/sparse_verification.json
ASCEND_RT_VISIBLE_DEVICES=0 python3 src/trainer/embedding/verify.py --library src/build/libhelios_embedding.so --rng-reference src/build/libhelios_rng_reference.so --device 0 --output src/build/embedding_verification.json
```

稀疏用例支持 `--algorithm` / `--case` 聚焦。设备上下文发生错误后停止
继续发射，未执行项标为 `not_run`。数值参考是独立 NumPy / 原 CUDA
functor 的 CPU 计算；原 NVIDIA 头用于 RNG 对照。这些记录不代表已执行
CUDA GPU 对照或整网训练。

最终逐项状态见 `api_manifest.json`，实测报告与源/库指纹在 `build/`，
任务进度在 `PROGRESS.md`。以报告中的实际通过、失败和未执行状态为准。

## SDK 接入边界

当前快照缺少完整 Erdos 配置、注册、allocator/stream 和
`HessianSketcherGPU` 等依赖。容器具备真实 TensorFlow 头文件，但原
`Eigen::GpuDevice` 的头文件路径需要 CUDA SDK/相应 Ascend TensorFlow
后端适配，尚未完成真实框架链接及 ABI 验证。

完整 SDK 接入应提供原 Erdos include 根以及 Ascend 设备、内存和 stream
实现。不能将 standalone 类型作为原 SDK 的替代。公共 Host 内存拷贝
适配在 `include/helios/runtime_compat.h`：stream-ordered 分配在 CANN 9.3
使用同步退路；Host callback 需要框架订阅回调处理线程。

性能基准、真实训练回归及 SDK 完整链接验证尚需独立验收。
