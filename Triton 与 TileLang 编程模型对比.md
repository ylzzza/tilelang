---
title: Triton 与 TileLang 编程模型对比
tags: [学习/TileLang, Triton, GPU]
created: 2026-11-20
---

# Triton 与 TileLang 编程模型对比

本篇围绕两个问题展开：一个 kernel 实例处理多少数据，以及程序员怎样描述这些数据的搬运和计算。先读过 [GPU 执行模型入门](<GPU 执行模型入门.md>) 会更容易理解。编译器部分可以对照 [TVM 基础与 TIR 入门](<TVM 基础与 TIR 入门.md>)。

本文先比较 **Triton 的标准 `triton.language` API** 与 **本仓库的 TileLang API**，采用 NVIDIA CUDA、普通单 CTA/Block 的例子。第 8 节再介绍 Triton 的 Gluon，它提供更显式的布局、Shared Memory 与异步操作控制。接口说明核对于 2026-11-20，TileLang 用法以本地源码为准。

## 1. tile 是一块逻辑数据

例如计算 `C = A + B`，可以把长度 1000 的向量划成四个 tile，每个 tile 的逻辑容量是 256 个元素。

```text
tile 0    元素   0～255
tile 1    元素 256～511
tile 2    元素 512～767
tile 3    元素 768～999，另外 24 个逻辑位置超出边界
```

这描述了数据划分。承载一个 tile 的线程数是另一项配置。若使用 128 个线程协作处理 256 个逻辑元素，均匀分配时平均每线程处理两个元素，具体元素分布由布局决定。

GEMM 的 tile 可以是二维的。一个实例负责输出的 `BM × BN` 区域，再沿 K 循环读取 `BM × BK` 和 `BK × BN` 的输入块。

```mermaid
flowchart TD
    O["整个输出矩阵 C"] --> P["一个程序实例负责 BM × BN 输出 tile"]
    P --> K["沿 K 维循环，每轮处理 BK 个元素"]
    K --> A["A tile · BM × BK"]
    K --> B["B tile · BK × BN"]
    A --> M["矩阵乘加到 BM × BN 累加 tile"]
    B --> M
    M --> W["写回这一块输出"]
```

## 2. Triton 的 program instance 怎样工作

Triton 使用 **SPMD（Single Program, Multiple Data）** 组织 kernel。多个 program instance 执行相同程序，通过不同的 program ID 选择各自的数据区域。在本篇普通单 CTA 的 NVIDIA 例子中，一个 program instance 通常对应一个 CUDA thread block。

`tl.program_id(0)` 取得当前实例在 Grid 第 0 维的编号。实例内通过 `tl.arange` 构造索引张量，用 `tl.load` 读取一组元素，再对这些值进行向量/矩阵运算。编译器把逻辑张量的元素分配到线程和寄存器，并生成所需的访存与通信。[Triton 向量加法教程](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)

这里的 SPMD 描述多个 program instance 的组织，前面学习的 SIMT 描述 NVIDIA GPU 如何按 Warp 执行线程。一个 SPMD kernel 可以编译为 SIMT 线程代码。

| Triton 写法 | 含义 |
| --- | --- |
| `grid = (4,)` | 启动 4 个 program instance |
| `tl.program_id(0)` | 当前 program instance 的编号 |
| `BLOCK: tl.constexpr` | 编译时已知参数，可用于确定逻辑 tile 的形状 |
| `tl.arange(0, BLOCK)` | 构造 tile 内的逻辑索引，形状为 `(BLOCK,)` |
| `num_warps=4` | 常规 NVIDIA 配置中每实例 4 个 Warp，即 128 个线程 |
| `tl.load / tl.store` | 根据指针张量读写数据，可带逐元素 mask |

本例 `tl.arange(0, BLOCK)` 采用 256 这样的 2 的幂作为 BLOCK，满足该 API 的形状限制。整个输入长度 N 仍可以是 1000 等任意正整数，尾部通过 mask 处理。复杂的多 CTA 和 Warp specialization 路径还有额外的组织方式，此处的线程数关系限定在本篇基础配置。[Triton Config](https://triton-lang.org/main/python-api/generated/triton.Config.html) · [tl.arange](https://triton-lang.org/main/python-api/generated/triton.language.arange.html)

## 3. 向量加法的两种写法

下面三个代码块可以依次放入同一个 Python 文件，在安装了 Triton、匹配本仓库的 TileLang、PyTorch 且有 CUDA GPU 的环境中运行。设输入是连续的一维 FP32 tensor，长度 `N > 0`。

### 3.1 Triton 直接操作一个逻辑张量

```python
import torch
import triton
import triton.language as tl


@triton.jit
def add_triton(X, Y, Z, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N

    x = tl.load(X + offsets, mask=valid, other=0.0)
    y = tl.load(Y + offsets, mask=valid, other=0.0)
    tl.store(Z + offsets, x + y, mask=valid)
```

`offsets` 是 `(BLOCK,)` 形状的整数索引张量。`X + offsets` 是一组地址，`x`、`y` 是 load 产生的逻辑值张量。`x + y` 对这一组值逐元素计算。mask 为假的位置跳过读取，并用 `other=0.0` 填充值；写回时同样只允许有效位置。

这些中间 tensor 属于 kernel 内部的编译表示。正常 lowering 会把它们分配到寄存器和必要的内部存储。表达式写法带有张量形状，实际代码仍由 GPU 线程协作执行。[Triton 向量加法教程](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)

### 3.2 TileLang 描述一个并行迭代区域

```python
import tilelang
import tilelang.language as T


@tilelang.jit(target="cuda")
def make_add_tilelang(N: int, BLOCK: int = 256):
    @T.prim_func
    def add_kernel(
        X: T.Tensor((N,), "float32"),
        Y: T.Tensor((N,), "float32"),
        Z: T.Tensor((N,), "float32"),
    ):
        with T.Kernel(T.ceildiv(N, BLOCK), threads=128) as bx:
            for j in T.Parallel(BLOCK):
                offset = bx * BLOCK + j
                if offset < N:
                    Z[offset] = X[offset] + Y[offset]

    return add_kernel
```

外层 Python 函数接收构造 kernel 时的参数，并返回 `PrimFunc`。这个例子采用仓库支持的显式返回 PrimFunc 的 JIT 用法，便于与 TVM 笔记衔接。

`T.Kernel` 描述 Grid 和协作线程数。`T.Parallel(BLOCK)` 声明 BLOCK 个逻辑迭代，编译器根据线程布局把它们分配到 128 个线程。函数参数 `Z` 是调用方提供的输出存储。边界判断放在访问外侧，使最后一个 tile 的行为清晰可见。[TileLang Language Basics](docs/programming_guides/language_basics.md) · [TileLang JIT 接口](tilelang/jit/__init__.py)

### 3.3 使用相同输入调用两份实现

```python
N = 1000
BLOCK = 256
x = torch.randn(N, device="cuda", dtype=torch.float32)
y = torch.randn_like(x)
z_triton = torch.empty_like(x)
z_tilelang = torch.empty_like(x)

grid = (triton.cdiv(N, BLOCK),)
compiled_triton = add_triton[grid](x, y, z_triton, N, BLOCK=BLOCK, num_warps=4)

compiled_tilelang = make_add_tilelang(N, BLOCK)
compiled_tilelang(x, y, z_tilelang)

reference = x + y
torch.testing.assert_close(z_triton, reference)
torch.testing.assert_close(z_tilelang, reference)
```

这里有 4 个实例，每个实例使用 128 个线程，共有 1024 个逻辑元素位置。最后 24 个位置越界，由 mask 或条件阻止访问。不能仅从这 24 个逻辑位置推断有多少个物理线程完全空闲，因为一个线程可能承担多个位置。

| 对照项 | Triton | TileLang |
| --- | --- | --- |
| 数据分块的起点 | `pid * BLOCK` | `bx * BLOCK` |
| 一块内的逻辑位置 | `tl.arange(0, BLOCK)` | `for j in T.Parallel(BLOCK)` |
| 编译时的 tile 大小 | `BLOCK: tl.constexpr` | 外层函数中的 BLOCK 参数 |
| 边界保护 | load/store 的 mask | 索引访问外的条件 |
| 协作线程数 | `num_warps=4` | `threads=128` |
| 值的计算 | 对逻辑值张量做 `x + y` | 对 Buffer 索引读写表达式做加法 |

两份示例对 N 的处理也有区别。Triton 示例将 N 作为可在运行时传入的标量，TileLang 示例把 N 作为外层构造函数的编译时参数。实际程序可以根据需要选择形状特化或动态形状；TileLang 也提供动态维度的表达方式。改变输入长度时，应留意是否触发了新的编译。[TileLang 动态形状说明](docs/programming_guides/language_basics.md)

在这个简单例子中，每个输入只使用一次，程序直接读输入并写输出就能表达计算。下一节的 GEMM 存在大量 tile 内复用，存储层级和布局的作用会更明显。

## 4. GEMM 对比，同一个 tile 算法如何表达

设 `C = A @ B`，A、B、C 都按 row-major 连续存储，A、B 是 FP16，累加为 FP32，最终 C 为 FP16。先取 `M=N=K=1024`，`BM=BN=64`、`BK=32`。Grid 中有 `16 × 16` 个输出 tile，每个实例循环 32 次。

下面两段是 **kernel 内部的核心片段**，省略函数签名、张量分配和启动。它们假设 M、N、K 可以被对应 tile 大小整除。完整的 TileLang GEMM 可阅读仓库 `quickstart.py`，其中 tile 参数与本节可能不同。[quickstart.py](examples/quickstart.py)

### 4.1 Triton 用指针张量定位输入，用 `tl.dot` 更新值张量

```python
pid_m = tl.program_id(0)
pid_n = tl.program_id(1)

rows = pid_m * BM + tl.arange(0, BM)
cols = pid_n * BN + tl.arange(0, BN)
local_k = tl.arange(0, BK)
acc = tl.zeros((BM, BN), dtype=tl.float32)

for ko in range(K // BK):
    ks = ko * BK + local_k
    a_ptrs = A + rows[:, None] * K + ks[None, :]
    b_ptrs = B + ks[:, None] * N + cols[None, :]
    a = tl.load(a_ptrs)
    b = tl.load(b_ptrs)
    acc = tl.dot(a, b, acc)

c_ptrs = C + rows[:, None] * N + cols[None, :]
tl.store(c_ptrs, acc.to(tl.float16))
```

`rows[:, None]` 的形状是 `(BM, 1)`，`ks[None, :]` 是 `(1, BK)`，广播相加得到 `(BM, BK)` 的地址张量。B 类似得到 `(BK, BN)`。加载出的 a、b 经过 `tl.dot`，产生或更新 `(BM, BN)` 的累加结果。

编译器需要为 dot 选择合适的线程布局、矩阵指令和数据搬运方式。目标硬件与 dtype 满足条件时，可以使用 Tensor Core 等矩阵硬件。FP32 输入的 dot 还涉及 `input_precision` 等精度设置，评估结果时要与参考实现对齐。[tl.dot API](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)

### 4.2 TileLang 显式分配输入 tile 和累加 fragment

```python
with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
    A_shared = T.alloc_shared((BM, BK), "float16")
    B_shared = T.alloc_shared((BK, BN), "float16")
    C_acc = T.alloc_fragment((BM, BN), "float32")
    T.clear(C_acc)

    for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=3):
        T.copy(A[by * BM, ko * BK], A_shared)
        T.copy(B[ko * BK, bx * BN], B_shared)
        T.gemm(A_shared, B_shared, C_acc)

    T.copy(C_acc, C[by * BM, bx * BN])
```

程序直接写出 A、B 的 Shared Memory 缓冲区和 C 的 fragment 累加器。`T.copy` 的范围由上下文中 Buffer 的形状推导，这里搬的是整个 tile。`T.gemm` 按选定布局把两块输入乘加到 C_acc。输出 Buffer 的 dtype 为 FP16 时，写回涉及类型转换。[TileLang 内存作用域与拷贝](docs/programming_guides/language_basics.md) · [GEMM 指令接口](tilelang/language/gemm_op.py)

程序员确定 tile 尺寸、存储作用域与流水线意图后，编译器仍负责布局推导、元素到线程的分配、tile 操作展开和相应同步。`T.alloc_fragment((BM, BN), ...)` 表示整个协作线程组的逻辑结果，每个线程持有其中一部分，具体物理分配要看 lowering 和最终代码。

### 4.3 输出 tile 相同，Grid 轴顺序要读清楚

本节 Triton 使用 `(pid_m, pid_n)` 对应 Grid 的 `(0, 1)` 维。TileLang 片段沿用仓库惯例，`(bx, by)` 分别代表输出列块和行块。两者覆盖相同的输出区域，但用不同顺序组织坐标。

| 参数 | 本节数值 | 表达的工作量 |
| --- | ---: | --- |
| `BM × BN` | `64 × 64` | 一个实例负责 4096 个输出元素 |
| `BK` | 32 | 一轮沿归约维读 32 个元素 |
| Warp 数 | 4 | 基础配置使用 128 个协作线程 |
| K 迭代数 | 32 | 每个输出元素累加完 1024 个 K 元素 |

`tl.dot` 和 `T.gemm` 都可能展开成多条 MMA。一次 tile 计算的形状可以远大于单条矩阵指令的形状。[Tensor Core 与 MMA 入门](<Tensor Core 与 MMA 入门.md>)

## 5. 处理边缘 tile 时要补齐计算语义

若 `K=70、BK=32`，第三轮只有 6 个 K 元素有效，其余 26 个位置应对乘加贡献零。输出行、列越界的位置则跳过写回。

在 Triton 中，可以在上一节核心片段中把迭代数改为 `tl.cdiv(K, BK)`，并给相应 load/store 加 mask。下面展示已有 `rows、cols、ks、a_ptrs、b_ptrs` 后的访问。

```python
a = tl.load(
    a_ptrs,
    mask=(rows[:, None] < M) & (ks[None, :] < K),
    other=0.0,
)
b = tl.load(
    b_ptrs,
    mask=(ks[:, None] < K) & (cols[None, :] < N),
    other=0.0,
)
# 完成所有 K 分块的累加后，再按输出边界写回。
tl.store(
    c_ptrs,
    acc.to(tl.float16),
    mask=(rows[:, None] < M) & (cols[None, :] < N),
)
```

TileLang 默认编译流程中有安全访存合法化，可以为相应访问补充保护。理解原理时，也可以显式写出 A tile 的搬运逻辑。下面片段位于某轮 `ko` 内。

```python
for i, k in T.Parallel(BM, BK):
    row = by * BM + i
    kk = ko * BK + k
    if row < M and kk < K:
        A_shared[i, k] = A[row, kk]
    else:
        A_shared[i, k] = T.float16(0)
```

B 同样按 K、N 边界补零。随后整个协作线程组参与 GEMM，最后按 M、N 边界写回。进入矩阵指令前，参与计算的每个输入位置都必须已经定义，缓冲区跨迭代复用时尤其需要防止残留上一轮的值。[安全访存 Pass 测试](testing/python/transform/test_tilelang_transform_legalize_safe_memory_access.py)

## 6. 程序员和编译器分别决定什么

| 设计问题 | 标准 Triton API 的常见写法 | TileLang 的常见写法 |
| --- | --- | --- |
| 每实例处理什么数据 | program ID、索引张量、指针运算、tile 参数 | `T.Kernel` 坐标、Buffer 区域、tile 参数 |
| 元素计算 | `+`、`tl.exp`、`tl.maximum` 等张量操作 | `T.Parallel` 内的表达式和 Buffer 赋值 |
| 矩阵计算 | `tl.dot` | `T.gemm` |
| 暂存与复用 | 逻辑张量及编译器生成的存储/搬运安排 | `alloc_shared`、`alloc_fragment`、`T.copy` 显式表达存储需求 |
| 元素到线程的布局 | 常规 `tl` 程序中主要由编译器选定和传播 | 编译器布局推导，并可使用 `T.annotate_layout` 等提示或约束 |
| 循环流水线 | 编译选项 `num_stages`，以及相关循环 API | `T.Pipelined` 的阶段参数与编译器流水线变换 |
| 需要手动控制异步步骤时 | 可进一步使用 descriptors、Gluon 等接口 | 显式异步拷贝、WGMMA、barrier 等后端接口 |

两者都需要编译器把 tile 程序变成硬件执行计划。TileLang 的一项明显特点，是让 Shared Memory、fragment 和搬运阶段在普通 kernel 源码中直接可见，同时保留 tile 级布局推导与指令生成。对学习 GPU 内存层级和编译器 lowering，这些对象能提供清晰的观察入口。[TileLang 编程指南](docs/programming_guides/language_basics.md) · [Triton 配置项](https://triton-lang.org/main/python-api/generated/triton.Config.html)

两个 API 的 `num_stages=3` 都与软件流水线有关，但会经过各自的流水线分析和缓冲规划。数字相同不保证产生相同的缓冲数量、Shared Memory 占用或指令时序。比较性能时应查看最终编译结果。[TileLang 软件流水线](docs/programming_guides/software_pipeline.md)

## 7. 前面学过的访存优化怎样迁移

### 7.1 Coalescing

两种 DSL 都要把逻辑元素映射到 lane，最后由具体 load/store 指令触及内存 sector。Triton 的指针张量形状与 stride、TileLang 的 Buffer 布局与并行循环映射，都会影响合并效果。阅读源码时先算逻辑地址，进一步定位性能时再查看生成指令和线程布局。

### 7.2 Bank conflict

TileLang 里通常能直接找到 Shared Memory Buffer 和其布局注解。标准 Triton dot 路径也可能生成 Shared Memory 暂存、布局转换和同步，只是这些细节更多出现在编译后的 GPU IR 中。最终 bank 冲突都取决于实际指令中的地址分布。[TritonGPU IR 操作与布局](https://triton-lang.org/main/dialects/TritonGPUOps.html) · [TileLang 布局可视化](docs/tools/layout_visualization.md)

### 7.3 L2 复用与 program ID 重映射

Triton 官方 GEMM 教程通过重新计算 program ID 对应的输出行列块，让共享输入的 tile 尽量接近。TileLang 的 `T.use_swizzle` 同样可以改变 Block 到逻辑 tile 的映射。这些做法都尝试改善执行时间接近的实例之间的数据复用。实际 Block 执行顺序由 GPU 调度决定，算法的正确性应独立于这一顺序。[Triton GEMM 的 program 重排](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) · [TileLang swizzle 接口](tilelang/language/annotations.py)

### 7.4 算子融合

若要计算 `relu(A @ B + bias)`，两种语言都可以在累加 tile 写回前加 bias、做 ReLU，再写最终输出。这可能省去中间 tensor 的显存写入和后续 kernel 启动，同时增加当前 kernel 的寄存器与指令需求。是否更快需要按输入尺寸测量。

## 8. Triton 的 Gluon 提供更显式的控制

截至本文核对版本，Triton 项目还提供 `triton.experimental.gluon`。它基于 Triton 编译栈，显式暴露布局、Shared Memory、Warp specialization 和目标相关操作。官方教程包含 TMA、WGMMA 和 TCGEN05。比较 TileLang 与 Triton 的硬件控制能力时，应注明是在比较标准 `tl` 还是 Gluon。[Gluon 概览](https://triton-lang.org/main/gluon/index.html) · [Gluon 教程](https://triton-lang.org/main/getting-started/tutorials/gluon/index.html)

例如 Gluon 的 `BlockedLayout` 可以明确描述每线程拥有多少元素、线程在 Warp 内怎样组织，以及 Warp 在 CTA 内怎样组织。这和前面“逻辑 tile 的元素怎样分配给线程”的问题直接对应。Shared Memory 也有自己的 layout，布局转换可能引入线程通信。[Gluon Tensor Layouts](https://triton-lang.org/main/getting-started/tutorials/gluon/layouts.html)

本阶段先读懂标准 `tl` 的 program、tile、load/store、dot。之后学习 TileLang 的 Layout Inference、异步流水线时，可以对照 Gluon 看另一种显式描述同类硬件问题的方式。

## 9. 编译链路与 TileLang 定位

### 9.1 两条 CUDA 编译路径的简化对照

```text
Triton 标准前端
Python @triton.jit
  → Triton IR（TTIR）
  → 带 GPU 布局与目标信息的 IR（TTGIR 等）
  → LLVM IR
  → PTX → cubin → GPU 启动

本仓库 TileLang CUDA 路径
Python DSL
  → TIRx PrimFunc / IRModule
  → 布局、流水线、Tile Op lowering 等 Pass
  → CUDA 设备源代码 / 模板调用
  → 目标编译器 → GPU 启动
```

上图省略了许多分支和运行时细节，便于定位该去哪里观察布局、硬件操作和最终代码。Triton 的 NVIDIA 后端定义了各级编译步骤；TileLang 的 lowering 经由后端 context 选择 pipeline 和 codegen。[Triton NVIDIA 后端源码](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py) · [TileLang lower.py](tilelang/engine/lower.py) · [TileLang CUDA pipeline](tilelang/cuda/pipeline.py)

### 9.2 对你的学习目标意味着什么

你在学习计划里希望最终能做新硬件后端适配。以 TileLang 为主线时，可以围绕一条 `T.gemm` 逐步追踪。

1. 前端如何将参数、Buffer、循环和 tile 调用构造成 PrimFunc。
2. Layout Inference 如何决定 fragment、Shared Memory 和并行循环的映射。
3. LowerTileOp 如何根据目标，把拷贝与计算展开成底层操作。
4. 目标后端怎样表达存储作用域、矩阵指令、同步，以及代码生成和运行时启动。

Triton 的对照阅读帮助你区分“算子本身需要什么”与“某个 DSL 用什么方式表达”。向量加法的地址覆盖、GEMM 的 K 维累加和数据复用，在两条路径中都是需要满足的计算约束。

## 10. 学习实验与验证范围

先做向量加法，再读 GEMM 核心片段。每一步只改变一项。

1. 把向量长度从 1000 改成 257，画出第二个实例的有效元素和被屏蔽位置，并对比 PyTorch 结果。
2. 固定线程数，把 BLOCK 从 256 改成 512，重新计算实例数和平均每线程元素数。
3. 固定 BLOCK，比较 Triton `num_warps=4/8` 与 TileLang `threads=128/256`，观察元素到线程的分配变化。这里的可比关系限定为普通 NVIDIA Warp 配置。
4. 阅读两种 GEMM，分别标出输出 tile、K 循环、输入搬运和累加器，随后跟踪一个输出元素依次累加了哪些 K 范围。

第 3 节调用结束后，可以用下面的接口开始查看生成物。Triton 的可用键以当前后端返回内容为准。

```python
print(compiled_triton.asm.keys())
print(compiled_tilelang.get_kernel_source())
```

性能比较时，固定 GPU、输入形状、dtype、精度策略、布局和输出语义；完成 JIT 预热后用 GPU 计时工具或各框架的 benchmark 工具测量。第一轮包含编译时间，对 GPU 异步调用只计 Python 返回时间也无法反映 kernel 耗时。至少同时看耗时、寄存器/Shared Memory 占用，以及上一节讨论的访存指标。

本文代码已按本地源码与官方接口核对。当前编写环境没有可直接导入的 TVM、Triton 和完整 TileLang 运行环境，示例的 GPU 编译与运行仍需在已配置的机器上验证；第 4～5 节明确标注的核心片段需要放入完整 kernel 中。

## 11. 自测与阅读入口

1. `tl.arange(0, 256)` 表达多少个逻辑位置？能否仅凭它判断线程数？
2. Triton `x = tl.load(...)` 中的 x，和 TileLang `X: T.Tensor(...)` 中的 X，各表达什么？
3. 为什么 GEMM 的 `BLOCK_K`、K 循环次数、MMA 指令的 K 维是三个不同层次的量？
4. 对 K 维尾部只跳过越界 load，却不定义参与后续 dot/gemm 的对应值，会有什么问题？
5. TileLang 源码中写出了 Shared Memory 和 fragment 后，编译器还要决定哪些内容？
6. 如果需要显式描述线程布局、Shared Memory 和 TMA，Triton 项目中可以继续读哪个前端？

> [!success]- 参考答案
> 1. 256 个逻辑位置。线程配置与元素布局还要结合 `num_warps` 和编译结果看。
> 2. x 是加载得到的 kernel 内逻辑值张量；X 是输入 Buffer 的描述，索引它才表示读取对应值。
> 3. BLOCK_K 是一轮程序 tile 的归约长度，循环次数用于覆盖全部 K，单条 MMA 的 K 维由硬件指令形状规定。一轮 tile 计算可以包含多条 MMA。
> 4. 无效位置可能保留旧值或未定义值并参与累加。应按算法语义补零或做等价处理。
> 5. 元素到线程的映射、存储布局、指令展开、相应同步与最终资源分配等。
> 6. Gluon，可从布局和 Shared Memory 教程开始。

建议对照阅读 [Triton 向量加法](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)、[Triton 矩阵乘法](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)、本地 [TileLang Language Basics](docs/programming_guides/language_basics.md) 和 [quickstart.py](examples/quickstart.py)。返回 [TileLang 学习计划](<TileLang 学习计划.md>)。
