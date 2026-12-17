# AOT

[官方 AOT 指南](https://triton-ascend.readthedocs.io/zh-cn/latest/aot_guide.html)

适用于固定特化或 C/C++ 部署。先在 JIT 验证并确定配置，构建期用 python -m triton.tools.compile 为 dtype、constexpr、对齐等生成特化，再用 triton.tools.link 为同一 kernel 的版本生成分发器。不同 kernel 分别链接。运行期不进行 autotune；无匹配特化会返回错误，调用方应处理。

核对构建和运行 CANN、驱动、芯片及共享库兼容性。生成的 launcher 可能依赖 libpython、TorchNPU 库和 npu_utils.so，即使运行环境没有 Python 解释器。检查库路径与缓存布局。带 global scratch 或 profile scratch 的 kernel 在指南所述版本不支持 AOT。构建 C/C++ 调用程序后用完整输出与参考比较，并验证不匹配分发路径。
