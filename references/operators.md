# 算子开发

官方入口 [通用指南](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide.html)、[Vector](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide/vector_operator.html)、[Cube](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide/cube_operator.html)、[CV 融合](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide/cv_fusion_operator.html)。

## Vector

逐元素、行归约和转换从连续 tile 开始。用物理核数和工作量决定 grid，核内分批处理剩余 tile。索引可在范围允许时用 int32，地址乘积可能溢出时先扩宽。部分运算在特定芯片和 dtype 下退化为标量，检查 IR 和精度后再考虑转换。

Gather/Scatter 先按行或 token 聚合索引，再按 UB 预算切 hidden 轴。离散小块可批量搬入后在 UB 选择或重排，使用 insert_slice/extract_slice 等扩展前查版本支持。分别处理索引、列和分组边界；scatter 检查重复索引及写冲突。以 profiler 验证批量搬运收益。

## Cube

把输出按 M/N 切 tile，沿 K 循环加载 A/B，使用 tl.dot 累加，通常用 FP32 累加器。显式使用各维 stride，处理 M/N/K 尾块并校验输出转换。联合搜索 BLOCK_M/N/K，考虑 L1、累加器和后处理的占用。批量或 grouped GEMM 先明确 batch 到 program 的映射。离散 KV 可先连续搬运再在片上重排，检查编译器是否生成标量循环。

## CV 融合

先验证 Cube 主计算，再加入 bias、scale、激活等 Vector 后处理。大累加器按子块处理，避免 UB 超限。Attention 逐步加入 causal mask、在线 softmax 的最大值与归一化统计、长序列循环和分页 KV；验证数值稳定性。跨 tile 共享状态需要明确同步和 workspace。显式子块绑定与流水参数依硬件和版本而定，先采用普通切片路径，再根据时间线判断 Cube/Vector 等待。
