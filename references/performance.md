# 性能与调优

[性能调优指南](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide/performance.html) · [Autotune](https://triton-ascend.readthedocs.io/zh-cn/latest/autotune_guide.html)

先用 msprof 或适用的 Proton 采集稳态数据，区分 Host 发射、设备执行、MTE2/MTE3、Vector、Cube 和同步等待。核时间总和与重叠潜力不能直接代表端到端时延。按 shape、dtype、阶段筛选，结合时间线找瓶颈。

- 核利用率低或负载不均：检查 grid、折叠告警，考虑持久化、轮转或按任务量缩减核数。Split-K 需要额外归约和精度验证。
- 搬运主导：减少 padding、离散小搬运及 GM 往返；尝试连续批量搬入、片上重排和融合。
- 流水空泡：核内多 tile 循环、外提循环不变量，检查 RAW 依赖和 multibuffer 的 UB 成本。CV 失衡时观察两类核等待，再评估切片与编译选项。
- Mask 开销：对齐且可证明无尾块时用 constexpr 分支消除冗余 mask；其他情况保留保护。预计算 mask 须计入额外访存与生成成本。
- 调参：按 shape、dtype 等影响配置的参数设 key，控制动态长度引起的重复调优。显式配置先剪除不满足容量和对齐的组合，再测 BLOCK 和必要的编译参数。
- Ascend 扩展启用后 configs=[] 可生成候选 tiling，需先导入对应 runtime 扩展并让 autotune 紧贴 jit 外层。要调的 constexpr 不设默认值，launch 不固定传入；grid 依赖块大小时用 meta lambda。具体导入方式查目标版本。自动 tiling 不覆盖所有编译参数，复杂场景比较显式 Config 或 max_autotune。
- Benchmark 会重复执行，有原地写入、累加或原子操作时使用合适的 reset/restore hook。记录调优开销和缓存行为。

最终使用相同工作负载预热后重复比较，报告中位数、分位数、吞吐和数值一致性；服务收益需独立端到端验证。
