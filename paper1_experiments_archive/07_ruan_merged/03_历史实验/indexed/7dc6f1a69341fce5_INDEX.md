# ForTy 160k 与 PASTIS 交付索引

**当前分工（2026-12-15）**　阮业诚负责完成全部剩余任务，统一核验 ForTy 与 PASTIS 结果、汇总 Table 4，并向组长提交。既有交接文件仅作历史记录。

**勘误（2026-12-15）**　早期交接文件中的 PASTIS 待办和 ForTy 终测封存说明对应当时状态。ForTy 已完成统一运行 `forty-test-20148-20261215`，以 [正式终测 Table 1 与回执](ForTy_test_20148_正式终测_Table1与回执.zip) 为准。包内权重溯源 CSV 保留了历史字段 `candidate_only`，实际评测权重以逐模型 SHA-256 和访问回执为准。该字段不能作为组长独立签字的凭证。PASTIS 另有五折终测，结果以最终 Table 4 为准。

| 项 | 回执或核对结论 |
|---|---|
| 1 · DualSup 三种子扫描 | [验证结果](DualSup_三种子未见浓度扫描_验证结果.zip) |
| 2 · CAC* 三种子扫描 | [验证结果](CACstar_三种子未见浓度扫描_验证结果.zip) |
| 3 · A+R 160k 三种子正式推理及 SHA | [正式终测包](ForTy_test_20148_正式终测_Table1与回执.zip) 中的 AR13、AR14、AR15 和权重溯源表 |
| 4 · A 与 A+R 三种子基线曲线 | [验证结果](A与A+R_三种子基线浓度曲线_验证结果.zip) |
| 5 · PASTIS G1 联调 | [两组 200 步联调回执](../Stage0_组长确认后_20261213/pastis-g1/PASTIS_Fold1_G1_两组联调回执.zip) |
| 6 · PASTIS G2 小批过拟合 | [两组回执](../Stage0_组长确认后_20261213/pastis-g1/PASTIS_Fold1_G2_两组过拟合回执.zip) |
| 7 · PASTIS G3 Fold 1 | [DualSup 与 CAC* 验证与回执](PASTIS_Fold1_G3_DualSup与CACstar_验证与回执.zip) |
| 8 · PASTIS Fold 2–5 和五折汇总 | 核对时已完成 9 组训练及终测推理，尚余 Fold 5 CAC* 训练、推理和 Table 4 |
| 9 · 归档索引勘误 | 本页顶部。原归档目录的旧 INDEX 未核实 |
| 10 · G15 25 轮及评测 | 已核对验证评测的训练溯源记录中第 23、24、25 轮选模分数。选中第 23 轮，正式终测与 G 扫描使用同一 SHA-256 |
| 11 · G 三种子扫描 | [验证结果](G_三种子未见浓度扫描_验证结果.zip) |
| 12 · ForTy test_20148 一次开盒 | [正式终测包及统一运行访问回执](ForTy_test_20148_正式终测_Table1与回执.zip)。主线单独签字记录尚未核实 |
