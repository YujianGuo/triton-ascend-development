# 迁移与架构

[GPU 迁移](https://triton-ascend.readthedocs.io/zh-cn/latest/migration_guide/migrate_from_gpu.html) · [NPU 高性能编程](https://triton-ascend.readthedocs.io/zh-cn/latest/migration_guide/performance_guidelines.html) · [架构](https://triton-ascend.readthedocs.io/zh-cn/latest/architecture_design_and_core_features.html) · [TLA](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide/tla.html)

先迁移设备创建、torch_npu、stream/event/synchronize 等运行时路径，验证 kernel 正确性。再检查 GPU grid 是否过大、自动映射是否生效、尾轴填充和 UB。必要时用一维持久化 grid 和内层循环。增大 BLOCK 可降低 coreDim，但可能引发 UB overflow，使用子块循环协调两者。

GPU 线程布局不能直接推导 NPU 最优布局。对离散访存检查 TTIR/适配 IR 和标量循环；在精度允许时尝试更受支持的 dtype。A2/A3 与 950 的向量、SIMT 能力和存储容量不同，查询目标芯片支持范围。

TLA 是显式控制布局和搬运的进阶路径。GM 用 view，UB/L1/L0C 用对应分配，Vector/SIMD/Cube scope 分别表达执行域。Cube 输入布局与累加输出布局转换需匹配；跨核交接在生产者搬运完成后设置 flag，消费者使用前等待，并防止缓冲区过早复用。指南硬件示例以 950 为主，先核实目标支持。具体接口联网查询。
