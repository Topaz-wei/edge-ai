# H3.2-C2 全网络量化范围审计与 MSE-selected scale

用户已批准全网络审计，跳过 C1，不构建 Engine，不使用 final validation。

1. 关联 ONNX、Entropy/MinMax cache、原 Entropy Inspector。直接名称匹配或同形单输入输出 Reformat 链证明逻辑边界；否则 unresolved。MinMax Inspector 另行记录，不混淆基线覆盖率。
2. 每组最多 8 个输出，独立 ORT 诊断副本，285cal/46dev；最终输出对冻结参考逐元素检查。原始数据以组为单位 mmap，保留最多五个残余误差最高的候选用于oracle，其他本轮临时数组删除。
3. 全元素直方图65536bins筛选候选，保存基本及通道统计、近似分位数。对直方图MSE前5及Entropy、MinMax cache、AbsMax、已知前轮best候选做完整元素精确QDQ。最终range仅由calibration精确SSE选择。不能称连续全局最优或所有候选精确搜索。
4. 对全部可审计边界运行以上流程，dev验证同组固定候选。按cal精确残余误差选前5个oracle，执行逐通道候选搜索，保证包含最佳per-tensor。
5. 导出manifest/inventory/mapping/stats/sweep/selected_ranges及三份排行、可视化与报告。selected_ranges仅为C3候选，不自动应用，带算法与来源哈希。

审计涵盖可映射量化边界，不声称覆盖融合层内部。排行榜为孤立QDQ重建误差，不是检测敏感性排序。单独记录直方图筛选的数值近似边界及精确复核差异。
