# 调试

[调试入口](https://triton-ascend.readthedocs.io/zh-cn/latest/debug_guide/index.html) · [调试指南](https://triton-ascend.readthedocs.io/zh-cn/latest/debug_guide/debugging.html) · [UB 排查](https://triton-ascend.readthedocs.io/zh-cn/latest/debug_guide/ub_overflow.html) · [Proton](https://triton-ascend.readthedocs.io/zh-cn/latest/debug_guide/proton_guide.html) · [msDebug](https://triton-ascend.readthedocs.io/zh-cn/latest/debug_guide/triton_msdebug_user_guide.html) · [Warmup](https://triton-ascend.readthedocs.io/zh-cn/latest/debug_guide/warmup_guide.html)

精度异常先缩小输入，检查 stride、mask、归约初值、累加 dtype 和写冲突。用参考计算、解释器或 device_print 分段定位；解释器不能证明 NPU 编译行为。

编译链主要为 TTIR → ttadapter → 毕昇编译产物。设置 TRITON_DEBUG=1 获取 dump，缓存命中可能跳过编译；按版本设置独立缓存目录或临时禁用缓存以复现。对比 IR 中访存、标量循环和失败 pass，保留最小复现与完整错误日志。

UB overflow 读取 requires/available 单位，缩小 tile 或长序列内循环分块，检查对齐和中间值。仍不足时比较 multibuffer=False，重新编译并验证精度和性能。coreDim 超限可采用固定核循环，或调整块大小并同时检查 UB。

Proton profiling 的设备时间不含 Host 发射；核内 instrumentation 可定位区间周期。按版本检查 CANN、MSPTI 和进程启动前的 LD_PRELOAD 要求。预热排除编译和首次运行，注意 warmup 与真实输入配置一致。

环境错误先用 npu-smi info -m 确认芯片，核对 CANN、镜像和 Triton/TorchNPU 版本。检查库搜索路径中 lib64 与 devlib 顺序，确认自定义 OPP 路径。参数默认值和编译选项见 [环境变量与编译选项](https://triton-ascend.readthedocs.io/zh-cn/latest/environment_variable_and_compiler_options_reference.html)，常见问题见 [FAQ](https://triton-ascend.readthedocs.io/zh-cn/latest/FAQ.html)。
