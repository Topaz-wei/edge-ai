# H3.2-D1/D2 真实范围干预

用户已授权 D1→D2。原 ONNX、Entropy cache、128个C2边界、2GiB、INT8+FP16 fallback、TF32 OFF、46development 与原门槛固定。不执行D3/D4/最终validation。

- 公共Builder增加默认空的网络配置回调；RTMDet模块严格校验名称/形状/指针唯一性、已存在范围冲突、setDynamicRange返回值及读回值。
- 独立build-range目录，不重编历史runner/builder可执行文件。保存改动前Builder源码，历史Engine/cache保持不变；报告区分历史源码哈希与当前新增接口。
- D1使用128个原Entropy范围；D2只换成C2的MSE范围。两轮使用同一新构建入口。
- Cache-only EntropyCalibrator2：审计原285张来源，但构建实际消费0张；必须读取原cache，禁止静默重校准。
- 保存注入记录、cache读取证据、Engine/Inspector/build log/来源哈希。对比D0↔D1↔D2的融合/格式/tactic与最终输出。
- 两条输入路径、ORT/FP32/FP16/Entropy/MinMax对照、固定575个ORT前景anchor分支分析、46图可视化；不修改验收门槛。
