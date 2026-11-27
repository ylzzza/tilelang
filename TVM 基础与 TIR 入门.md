---
title: TVM 基础与 TIR 入门
tags: [学习/TileLang, TVM, 编译器]
created: 2026-11-20
---

# TVM 基础与 TIR 入门

前面三篇介绍了 GPU 上的线程、内存和矩阵指令。本篇介绍编译器如何表示这些计算，以及 TileLang 怎样逐步把 tile 操作变成设备代码。

学习目标是读懂 `PrimFunc`、`IRModule`、`Buffer`、TIR 的 `Stmt / Expr`，并能解释 `mod = SomePass()(mod)` 做了什么。建议先读第 1～6 节，再跟第 7～9 节看一次小型转换。关联 [TileLang 学习计划](<TileLang 学习计划.md>)。

## 1. 从 Python DSL 到 GPU 执行，中间发生了什么

**IR（Intermediate Representation，中间表示）** 是编译器用来分析和改写程序的数据结构。它记录函数参数、循环、访存、表达式、线程绑定和注解等信息。编译器可以检查依赖关系，决定数据布局，再把计算展开为目标设备支持的操作。

```mermaid
flowchart TD
    S["TileLang Python DSL"] --> P["解析和构造 IR"]
    P --> F["PrimFunc · 参数、Buffer、函数体"]
    F --> M["IRModule · 函数集合"]
    M --> X["Pass 序列 · 检查、布局推导、降低抽象层级"]
    X --> H["Host IR · 参数处理与启动"]
    X --> D["Device IR · 线程与硬件操作"]
    D --> C["设备代码生成与目标编译"]
    H --> R["Runtime · 传参和启动 kernel"]
    C --> R
```

这是一张学习用的概览。当前仓库的 `lower_to_host_device_ir()` 会把单个 `PrimFunc` 包装成 `IRModule`，执行语义检查和后端 lowering，再按函数属性取得 host/device 部分。JIT adapter 还会负责设备代码编译和运行时对接，具体流程随后端而变。[编译入口 lower.py](tilelang/engine/lower.py)

`@T.prim_func` 参与构造 IR。装饰后的对象可以被打印、遍历和交给 Pass。真正对张量数值执行计算，还需要编译与调用。Python 写法在这里承担了一种描述程序的语法角色。

## 2. 先对齐本仓库的版本与命名

本文以 **2026-11-20 这份本地 TileLang 源码**为准。当前代码使用 `tvm.tirx`，部分调度与相关转换使用 `tvm.s_tir`。网上较早的 TVM 教程经常统一写作 `tvm.tir`。这些名称变化不妨碍先学习“函数—语句—表达式—Buffer—Pass”的关系。[当前编译入口](tilelang/engine/lower.py) · [TVM TensorIR 概览](https://tvm.apache.org/docs/deep_dive/tensor_ir/index.html)

| 要找的概念 | 本仓库常见名称 | 旧教程常见名称 |
| --- | --- | --- |
| TIR 基础对象 | `tvm.tirx.PrimFunc`、`Buffer`、`For` | `tvm.tir.PrimFunc`、`Buffer`、`For` |
| 计算块节点 | `SBlock`、`SBlockRealize` | `Block`、`BlockRealize` |
| 可调度 TIR 的调度接口 | `tvm.s_tir.Schedule` | `tvm.tir.Schedule` |
| 基础 IR 变换 | `tirx.transform`、`s_tir.transform`，以及 TileLang 自己的 `transform` | 许多接口位于 `tir.transform` |

本篇示例统一使用以下导入。`T` 指 TileLang 的 DSL，`tirx` 指 IR 对象的 Python API。这样读 `T.serial(...)` 和 `tirx.For(...)` 时，可以辨认“写 DSL”与“直接构造节点”两种操作。

```python
from tilelang import tvm
from tvm import tirx
import tilelang.language as T
```

示例需要已有可导入的 TileLang/TVM 环境。查看 IR 和运行基础 Pass 可以在 CPU 上完成。本文提供的设备 kernel 学习路径则需要相应后端环境。旧版安装遇到缺少 `tirx` 时，应先核对安装版本和它配套的源码，按对应版本的接口阅读。

## 3. `PrimFunc` 表示一个底层计算函数

从长度为 16 的向量加法开始。

```python
from tilelang import tvm
from tvm import tirx
import tilelang.language as T


@T.prim_func
def add16(
    A: T.Tensor((16,), "float32"),
    B: T.Tensor((16,), "float32"),
    C: T.Tensor((16,), "float32"),
):
    for i in T.serial(16):
        C[i] = A[i] + B[i]


print(type(add16))
print(add16.script())
```

从逻辑上看，这个 `PrimFunc` 有三个 buffer 参数，函数体有一个循环，循环里读取 A、B 并写 C。这里的串行循环用于学习 IR 结构，尚未声明 GPU 的 Grid、Block 或线程映射。

| `PrimFunc` 成员 | 用途 | 在本例中如何理解 |
| --- | --- | --- |
| `params` | 形式参数序列 | 对应 A、B、C 的参数变量。也可以包含运行时标量 |
| `buffer_map` | 将参数变量映射到 Buffer 描述 | 参数与形状 `(16,)`、类型 `float32` 的对应关系 |
| `body` | 函数体的语句节点 | 循环、写回、条件等组成的树 |
| `ret_type` | 返回值类型 | 常见 kernel 通过写输出 Buffer 传出张量结果 |
| `attrs` | 函数属性 | 导出符号、目标设备、调用约定等 |

`PrimFunc` 的“primitive”指它描述底层张量计算。一个这样的函数可以包含许多循环和操作，也可以融合矩阵乘法与激活。前端一个函数在后续编译阶段还可能拆成 host 包装和设备函数，不能仅凭函数数量推断最终启动的 GPU kernel 数量。

可以继续检查参数与 Buffer 的关联。下面代码接在前一个片段之后。

```python
for param in add16.params:
    print("parameter:", param.name, param.dtype)
    if param in add16.buffer_map:
        buffer = add16.buffer_map[param]
        print("buffer:", buffer.name, buffer.shape, buffer.dtype, buffer.scope())

print("body node:", type(add16.body).__name__)
```

打印后的 IR 可能有 root 计算块、属性或其他包装。`body` 的顶层节点随解析和编译阶段变化，找循环时可以使用第 6 节的遍历方法。构造方式与对象访问可对照仓库测试。[Simplify 的 IR 构造示例](testing/python/transform/test_tilelang_transform_simplify.py) · [TileLang Language Basics](docs/programming_guides/language_basics.md)

## 4. `IRModule` 把函数组织起来

`IRModule` 保存一组函数及模块信息，函数通过 `GlobalVar` 标识。学习时可以先把它理解成“带全局符号的函数容器”，通过名字取出函数。

```python
mod = tvm.IRModule({"add16": add16})

print(mod.script())
func = mod["add16"]
print(func.script())

for global_var, function in mod.functions.items():
    print(global_var.name_hint, type(function).__name__)
```

函数在模块中的符号和函数上的 `global_symbol` 属性承担不同用途。前者用于 IR 里的函数查找和引用，后者常用于导出/代码生成。构造自己的实验时，可以让名称一致，减轻阅读负担。

一个 `IRModule` 可以包含多个 `PrimFunc`，也可以在 TVM 的其他流程中同时包含 Relax 等高层函数。学习 TileLang 的 kernel 编译，先跟踪其中的 `PrimFunc` 即可。Pass 使用模块作为统一的输入输出接口，因此即使只优化一个函数，也经常先把它装进模块。[TVM IRModule 教程](https://tvm.apache.org/docs/get_started/tutorials/ir_module.html)

## 5. `Buffer` 描述数据怎样被访问

**Buffer 记录一块数据的类型、形状和地址解释方式。** 运行时的 PyTorch tensor 提供实际存储，IR 中的 Buffer 帮助编译器解释 `A[i, j]` 这样的索引。

| 信息 | 作用 |
| --- | --- |
| `data` | 与底层存储相关的指针变量 |
| `shape` | 每一维的元素数，也可以包含符号表达式 |
| `dtype` | 元素类型，如 `float16`、`float32` |
| `strides` | 各维索引增加 1 时跨过的元素数，紧凑布局可使用默认表示 |
| `elem_offset` | 相对底层数据的元素偏移 |
| `scope()` | 存储作用域，例如 global、shared 或 fragment 相关作用域 |

对普通二维 strided Buffer，可以用下面的式子理解字节地址。步长和 `elem_offset` 在这里均以元素为单位。

```text
元素偏移 = elem_offset + i * stride_0 + j * stride_1
字节地址 = data + 元素偏移 * sizeof(dtype)
```

紧凑的 `A[3, 4]` 若形状为 `(M, 8)`，其元素偏移是 `3 * 8 + 4 = 28`。若行跨度为 10，偏移就是 `34`。TileLang 的 fragment 和 swizzled Shared Memory 还带有更具体的布局映射，编译器 lowering 后才确定相应物理访问。

要分清三个动作。

1. **声明访问视图**。例如 `T.Tensor((16,), "float32")`、`tirx.decl_buffer(...)`，给编译器提供 Buffer 信息。
2. **描述分配**。例如 `T.alloc_shared(...)`，在 IR 中提出存储需求，后续 Pass 决定具体分配和复用方式。
3. **在运行时持有数据**。例如一个已经分配的 CUDA tensor，或者由 JIT 接口分配的输出 tensor。

多份 Buffer 描述可能指向同一片底层存储，做重写时需要考虑别名。普通 Buffer 索引本身也不保证自动边界检查。TileLang 的 `LegalizeSafeMemoryAccess` 是后续变换的一部分，手写底层 TIR 时仍应满足对应访存的合法性要求。[TileLang 内存作用域与拷贝说明](docs/programming_guides/language_basics.md) · [当前 CUDA Pass 流水线](tilelang/cuda/pipeline.py)

## 6. `Stmt / Expr` 把函数体组成一棵树

### 6.1 `PrimExpr` 表示一个值，`Stmt` 表示执行动作或结构

在语句 `C[i] = A[i] + B[i]` 中，右侧两次读取各产生一个值，加法再产生一个值，写回语句把值放到 C。循环节点负责组织这条写回语句执行多少次。

```text
PrimFunc
└── body：For(i, min=0, extent=16)
    └── BufferStore(C, indices=[i])
        └── value：Add
            ├── BufferLoad(A, indices=[i])
            └── BufferLoad(B, indices=[i])
```

这张树省略了前端可能插入的包装节点。

| 类别 | 常见节点 | 表达的含义 |
| --- | --- | --- |
| `PrimExpr` | `IntImm`、`FloatImm` | 常量 |
| `PrimExpr` | `Var` | 一个符号值，如循环变量或形状变量 |
| `PrimExpr` | `Add`、`Mul`、`FloorDiv`、`Cast` | 数值、索引计算或类型转换 |
| `PrimExpr` | `BufferLoad` | 从 Buffer 的某个索引读取值 |
| `PrimExpr` | `Call` | 调用操作或 intrinsic，实际效果由被调用对象定义 |
| `Stmt` | `BufferStore` | 向 Buffer 写入值 |
| `Stmt` | `For`、`IfThenElse` | 循环与条件执行 |
| `Stmt` | `SeqStmt` | 按顺序执行多个语句 |
| `Stmt` | `Evaluate` | 执行表达式而不使用其返回值，常用于带副作用的调用 |
| `Stmt` | `Bind`、`AttrStmt`、`SBlockRealize` | 值绑定、属性作用域、计算块实例等结构 |

`Expr` 在 TVM 其他 IR 中也有自己的类型体系。本篇说的 TIR 表达式具体指 `PrimExpr`。一个节点属于表达式，不足以证明它可任意删除或交换顺序，尤其 `Call` 要看副作用。旧教程中还会看到 `Let`、`LetStmt`，当前仓库的一些值绑定使用 `Bind`，具体以该阶段 IR 为准。

### 6.2 循环的 extent 是迭代次数

底层 `tirx.For(i, min, extent, kind, body)` 的第三个参数是迭代次数。`min=4、extent=3` 对应 `i=4,5,6`。

同一个循环还可能带有 serial、unrolled、vectorized 或 thread-binding 等属性。这些属性影响后续编译，并不总在声明时立即展开。例如描述为 unrolled 的循环，通常由相应 Pass 把循环体复制成多个带常量索引的语句。

### 6.3 TIR 计算块与 GPU Block 各负责什么

TIR 的 `SBlock` 记录一个计算区域，通常包含迭代轴、读写区域、初始化和计算体等信息。GPU 的 thread block 则是一组协作线程。一个 TIR 计算块在调度后可以覆盖很多 GPU Block，也可以对应一个 Block 内的部分计算。

理解矩阵乘法的计算块时，`i、j` 是空间轴，改变它们会选中不同输出。`k` 是归约轴，改变它会向同一个输出继续累加。初始化需要在开始累加该输出前执行一次。旧教程的 `T.axis.remap("SSR", [i, j, k])` 就是在声明这两个空间轴和一个归约轴。这样的信息能帮助调度器判断哪些循环可并行、哪些存在归约依赖。[TVM TensorIR 抽象](https://tvm.apache.org/docs/deep_dive/tensor_ir/learning.html)

### 6.4 用 visitor 查看节点

下面继续使用第 4 节的 `mod`。后序遍历会先访问子节点，再访问父节点，适合观察循环体和表达式结构。

```python
def show_node(node):
    if isinstance(node, tirx.For):
        print("For:", node.loop_var, node.min, node.extent)
    elif isinstance(node, tirx.BufferLoad):
        print("Load:", node.buffer.name, node.indices)
    elif isinstance(node, tirx.BufferStore):
        print("Store:", node.buffer.name, node.indices)


tirx.stmt_functor.post_order_visit(mod["add16"].body, show_node)
```

这是读取 IR 的 visitor。真正修改 IR 通常采用 mutator/重写 API，构造替换节点并返回更新后的函数。节点存在共享关系和类型约束，使用官方重写接口更容易维护这些关系。当前 CUDA 流水线里也用 `post_order_visit` 检查 Shared Memory barrier。[CUDA pipeline 中的节点遍历](tilelang/cuda/pipeline.py)

## 7. Pass 如何把一个 IR 变成另一个 IR

Pass 可以检查合法性、收集信息、添加注解，也可以重写函数与模块。统一接口可以理解成 `new_mod = pass(old_mod)`，其前提是输入 IR 满足该 Pass 的要求。

| 形式 | 它能看到什么 | 常见用途 |
| --- | --- | --- |
| Module Pass | 整个模块及其中的函数 | 拆分或添加函数、跨函数处理 |
| PrimFunc Pass | 被访问的 PrimFunc，并带有模块/上下文参数 | 重写循环、索引、访存或函数属性 |
| Sequential | 按顺序组织多个 Pass | 构造可配置的转换流水线 |
| PassContext | 运行 Pass 时的配置 | 优化级别、特定 Pass 配置、instrumentation |

`Simplify()` 返回一个 Pass 对象，随后 `(mod)` 才把这个 Pass 应用到模块上。

```python
simplifier = tirx.transform.Simplify()
new_mod = simplifier(mod)

# 常见的紧凑写法
new_mod = tirx.transform.Simplify()(mod)
```

多 Pass 通过 `tvm.transform.Sequential([...])` 组合。`PassContext(opt_level=...)` 可以影响 Sequential 对 Pass 的启用选择。一个具体 Pass 直接被调用时，还要看其自身与调用方的行为。设置优化级别并不会自动推断一条完整的编译流程，前置变换和顺序仍需由 pipeline 明确安排。[TVM Pass Infrastructure](https://tvm.apache.org/docs/arch/pass_infra.html)

## 8. 动手构造一次能看见的简化

下面是一个**独立的 IR 实验**，可保存为 Python 文件，在匹配本仓库的 TileLang/TVM 环境中执行。它用节点构造器保留一个显式的整数 `i + 0`，然后观察 `Simplify` 把索引恢复为 `i`。程序只构造和变换 IR，无需启动 GPU。

```python
from tilelang import tvm
from tvm import tirx

A = tirx.decl_buffer((16,), "float32", name="A")
B = tirx.decl_buffer((16,), "float32", name="B")
C = tirx.decl_buffer((16,), "float32", name="C")
i = tirx.Var("i", "int32")

index = tirx.Add(i, tirx.IntImm("int32", 0))
value = tirx.BufferLoad(A, [index]) + tirx.BufferLoad(B, [index])
store = tirx.BufferStore(C, value, [index])
loop = tirx.For(i, 0, 16, tirx.ForKind.SERIAL, store)

func = tirx.PrimFunc([A, B, C], loop).with_attr("global_symbol", "add16")
before = tvm.IRModule({"add16": func})
after = tirx.transform.Simplify()(before)

print("BEFORE")
print(before.script())
print("AFTER")
print(after.script())
```

重点观察索引节点，具体的打印格式、类型标注与包装随版本变化。此处选择整数恒等式，因为浮点优化还需要考虑舍入、NaN、正负零等语义，不能把普通代数规则无条件应用到浮点表达式上。构造器用法可对照当前仓库中的单元测试。[Simplify 测试源码](testing/python/transform/test_tilelang_transform_simplify.py)

### 8.1 给一个函数添加属性的自定义 Pass

接在上述独立实验之后运行。这个小 Pass 用来观察“回调处理单个函数，而外层仍接收模块”的接口。

```python
@tirx.transform.prim_func_pass(opt_level=0)
def mark_for_learning(func, mod, ctx):
    return func.with_attr("learning_note", "add16_demo")


pipeline = tvm.transform.Sequential([
    mark_for_learning,
    tirx.transform.Simplify(),
])

with tvm.transform.PassContext(opt_level=3):
    annotated = pipeline(before)

print(annotated["add16"].attrs)
```

`learning_note` 只是本例自行添加的元数据，没有注册对应的 lowering 行为。实际编译 Pass 可能改函数体、布局或调用约定。它们的正确性要求是保持约定的程序语义，并满足后续 Pass 的输入条件。仓库中也有通过 `prim_func_pass` 注册 Python Pass 的实际用法。[布局可视化 Pass](tilelang/analysis/layout_visual.py)

### 8.2 为什么顺序很重要

例如展开循环后，原来的变量会变成常量，后续 Simplify 才能折叠更多表达式。确定 fragment 布局后，LowerTileOp 才能按选定布局把 tile 操作展开。多维索引扁平化后，又会出现可以继续化简的整数运算。因此同一个 Simplify 在 pipeline 中多次出现是合理的，每次面对的 IR 已经不同。

## 9. 在本仓库里找 Pass 流水线

实际顺序位于各后端自己的 pipeline。`tilelang/backend/pass_pipeline/pipeline.py` 定义通用的 `PassPipeline` 包装，它负责调用后端提供的 lowering 函数和错误上下文；CUDA 的具体变换在 `tilelang/cuda/pipeline.py`。[通用 PassPipeline](tilelang/backend/pass_pipeline/pipeline.py) · [CUDA pipeline](tilelang/cuda/pipeline.py)

下面摘出当前 CUDA 流程的部分步骤，省略许多中间 Pass 和架构分支，用于建立阅读顺序。

| 顺序 | 代表性步骤 | 在 IR 中寻找的变化 |
| --- | --- | --- |
| 1 | `BindTarget`、`MaterializeKernelLaunch` | 目标信息和 kernel/thread 组织逐渐明确 |
| 2 | 验证、规范化、`Simplify` | 检查访问与并行语义，简化表达式 |
| 3 | `PipelinePlanning`、`InjectSoftwarePipeline` | 搬运与计算的阶段、缓冲区版本和同步结构 |
| 4 | `LayoutInference` | Shared Memory、fragment、并行循环的布局信息 |
| 5 | `LowerTileOp` | `T.copy / T.gemm` 等高层 tile 操作展开 |
| 6 | `LowerOpaqueBlock`、`FlattenBuffer` | 计算块包装降低，多维访问转为更具体的存储索引 |
| 7 | 向量化、存储复用、同步与 host/device 处理 | 更接近目标代码的访问、分配和启动形式 |
| 8 | `LowerIntrin` 与后端 codegen | intrinsic 转换，生成 C/CUDA 等设备源代码 |

上述“流水线在布局推导之前”的顺序来自当前源码。换一个版本或后端时，应重新查看其 pipeline，不能照一张概览图推定实际执行顺序。Stage、布局和同步的关系将在学习计划阶段 4 深入阅读。

### 9.1 查看每个 Pass 的前后变化

在已经能运行 `examples/quickstart.py` 的 CUDA 环境中，从仓库根目录执行下面命令。禁用 kernel 编译缓存可以确保本次触发编译，Lower Trace 会记录每个 Pass 的输入输出。

```bash
TILELANG_DISABLE_CACHE=1 TL_LOWER_TRACE=both python examples/quickstart.py
```

先找到三个位置观察就够了。

1. **LayoutInference 前后**，看 Buffer、fragment 和循环布局新增了哪些信息。
2. **LowerTileOp 前后**，看一条 tile 操作如何变为低层循环、加载或指令调用。
3. **FlattenBuffer 前后**，把一个二维索引的地址计算与上一节的 stride 公式对应起来。

`get_kernel_source()` 展示最终设备源码，Lower Trace 则帮助定位这个结果由哪一步变换产生。输出目录和 HTML 报告说明见 [IR Lower Trace](docs/tools/lower_trace.md)。

## 10. 与前面三篇 GPU 笔记怎样联系

| GPU 概念 | 在 IR/Pass 中观察什么 |
| --- | --- |
| Grid / Block / Thread | kernel launch、线程绑定、线程索引表达式 |
| Shared Memory | Buffer 的存储作用域、分配生命周期、同步 |
| 寄存器 fragment | 元素到线程的布局与 lowering 后每线程的局部值，最终寄存器分配由更后面的编译阶段完成 |
| Coalescing | 一条访存指令里不同 lane 对应的地址，循环映射与向量化是否合适 |
| Bank conflict | Shared Memory 的布局和 swizzle，指令级访问模式 |
| MMA / WGMMA / TMA | Tile Op 降低后选择的 intrinsic、参数布局和等待操作 |

阅读 IR 时，可以从一个目标问题出发，例如“`A_shared[i, j]` 最后由哪个线程写、哪个线程读、两者之间在哪里等待”。沿着该 Buffer 的读写经过各个 Pass，比一次记住全部节点名称更容易建立联系。

## 11. 自测与阅读入口

1. 为什么一个只有一个 kernel 的编译任务还要构造 `IRModule`？
2. `BufferLoad(A, [i])` 与 `BufferStore(A, value, [i])` 哪个产生值，哪个描述写入？
3. `For(i, 4, 3, ...)` 中 i 会取哪些值？
4. 为什么 `T.alloc_shared((128, 32), "float16")` 不等价于现在就在 Python 进程分配一块 GPU Shared Memory？
5. 为什么不能任意交换 `LayoutInference` 和 `LowerTileOp`？
6. 一个 Pass 没改变打印出来的 IR，是否意味着它没有工作？

> [!success]- 参考答案
> 1. 模块提供统一的函数容器、全局符号和 Pass 接口，后续还可能出现多个 host/device 函数。
> 2. `BufferLoad` 是产生值的表达式，`BufferStore` 是写入语句。
> 3. 4、5、6。3 是 extent。
> 4. 它先把存储需求写进 IR，实际存储由编译和 kernel 执行时的资源分配落实。
> 5. LowerTileOp 需要此前建立的布局等信息，转换顺序有前置条件。
> 6. 该 Pass 可能执行了验证、收集分析信息，或者当前输入没有可改写的部分。

本文核对了本地源码、Python 语法与示例中的索引计算。当前编写环境缺少可直接导入的 TVM/完整 TileLang 运行环境，IR 实验尚未进行运行验证。执行时请使用与本仓库配套的环境，并以实际打印结果为准。

继续阅读 [Triton 与 TileLang 编程模型对比](<Triton 与 TileLang 编程模型对比.md>)，把同一类 tile 计算与两种 DSL 的表达方式对应起来。
