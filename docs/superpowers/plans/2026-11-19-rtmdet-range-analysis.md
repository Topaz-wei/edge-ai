# H3.2 激活分布与cache范围分析计划

用户要求先解释实际模型整体结构，再统计与可视化calibration285/development46的激活分布。

- [x] 记录实际ONNX整体结构、三尺度2100候选、输入/预后处理边界。
- [x] 只用ORT派生诊断图采集20个位置（输入、Stem/Stage1详细点、后续Stage与Head入口）；不构建TRT、不改原始资产、不用validation。
- [x] 全量精确分位数P0.1/P1/P50/P99/P99.9，min/max/mean/std、绝对值分位数、每通道min/max，cal/dev独立统计；共同bins直方图。
- [x] cache按IEEE754 scale解析；分别报告±127s对称包络外比例与[-128s,127s]网格外比例。仅作为参考激活与cache范围的对照，不能叫真实TRT clipping率。
- [x] Inspector列出实际可见I/O；cache里有值不证明实际INT8使用。固定scale模拟QDQ仅表示孤立张量误差，不是网络真实误差。
- [x] 输出结构图、逐Tensor分布/range图、通道范围图、HTML与报告，数据/来源/完成记录哈希核验，正式资产保持不变。
