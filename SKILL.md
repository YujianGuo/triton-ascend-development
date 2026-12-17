---
name: triton-ascend-development
description: 开发、迁移、调试和优化昇腾 NPU 上的 Triton 算子时使用。适用于 Vector、Cube、CV 融合、TLA、Autotune 和 AOT；涉及具体 API 签名时联网查阅官方参考。
---

# Triton Ascend 算子开发

以目标芯片、Triton Ascend/CANN 版本和真实输入布局为准。先确认 shape、stride、dtype、边界、别名和精度要求，建立 PyTorch 参考结果，再实现和测量。

## 通用开发原则

- 根据计算类型选择核。纯向量运算优先按可用 Vector Core 组织；含 tl.dot 或 CV 融合通常按 Cube Core 组织。读取设备属性，不硬编码核数。持久化方案让 program 按 grid 步长循环处理多个 tile。
- 独立逻辑 program 可由 AutoBlockify 折叠到物理核，前提是通过后端 IR 安全分析。检查编译告警；有顺序依赖或折叠被跳过时显式核内循环。留意 coreDim 的 65535 上限。
- 用实际 stride 构造地址，尾块 load/store 加 mask，归约的填充值须满足运算中性元。尽量连续访问。指南给出的 Vector/CV 尾轴对齐目标分别为 32/512 字节，结合目标架构与实际布局验证。短尾轴可尝试转置或借轴转置，写回恢复布局。
- 按同时存活的输入、输出、中间值、对齐和多缓冲副本估算 UB；Cube 还需考虑 L1 等存储。用编译结果校正估算。不要把某一芯片的容量当作通用常量。
- 控制每次搬运规模，必要时用 BLOCK_SIZE_SUB 和核内循环。保留 multibuffer 以探索搬运计算重叠，UB 紧张时比较关闭后的性能。检查循环中的指针依赖是否妨碍流水。
- 外部多个指针参数指向同一内存可能违反后端别名假设。设计单一读写入口或显式分离缓冲区，并核对原地更新语义。

## 按需阅读

- Vector、离散访存、Cube 或融合实现时，读 [算子开发](references/operators.md)。
- GPU 迁移、TLA、架构差异时，读 [迁移与架构](references/migration.md)。
- 调优、Autotune、性能分析时，读 [性能与调优](references/performance.md)。
- 精度、编译、UB 溢出或环境故障时，读 [调试](references/debugging.md)。
- 需要 C/C++ 无 Python 解释器部署时，读 [AOT](references/aot.md)。

## 验证

测试正常、非整除、极小和大尺寸，以及实际支持的 dtype、stride、mask 和空输入边界。对照参考检查数值与写入范围。在目标 NPU 上编译并运行；无设备时明确验证边界。性能结论使用预热后的相同输入、相同环境和多次测量，保留基线、时延分布和精度结果。

## 文档

指南入口 https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide 。具体 API 的签名、支持范围及版本变化按需联网查官方 Python API 或对应版本源码。
