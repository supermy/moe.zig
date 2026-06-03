1. 用zig and tilelang 复刻 /Users/moyong/project/ai/ds4 项目；
2. 测试模型home/my/ai/models/GLM-4.7-Flash-UD-Q2_K_XL.gguf
3. 

| 优化维度         | 具体提升                                              |
| ---------------- | ----------------------------------------------------- |
| Prefill 阶段     | 相比现有系统**4.62–19.74×** 加速              |
| Decode 阶段      | 相比现有系统**1.25–4.09×** 加速               |
| CPU MoE 内核     | 单路**21.3 TFLOPS**，PyTorch 的 **3.9×** |
| NUMA 并行        | 解码吞吐提升**63%**                             |
| Expert Deferral  | 额外**1.45×** 吞吐，精度损失 **<0.5%**   |
| GPU 内核启动开销 | 从**>20% 降至接近 0%**                          |
