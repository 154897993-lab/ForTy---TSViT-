# PASTIS 重测数值与官方 Table 4 差异的口径核查说明

**书面结论（一句）**：`cac-finetune-*` 的 `47.864 / 21.190` 与 E14 纯 A 的 `6.450` 是五折源/冻结权重在各折 **validation manifest**（`fold{k}_val.csv`）上按 5 折无权重均值聚合的 clean/cloud mIoU（分别来自各折 `result.json/baseline.json` 的 `before` 与 `e14_per_fold.csv` 的 `source_checkpoint_eval_reference`），而官方 Table 4 的 `47.72 / 20.97` 与 A `6.27` 是同一批折权重在官方 **test manifest**（`fold{k}_test.csv`，见 `g4-official-20261215/PASTIS_Table4_official.zip` 与 `fold1-supplement-20261215/*/A_test.json`）上按 5 折无权重均值聚合的 mIoU；两套脚本都是「逐折算 18 类 crop mIoU 后取 5 折等权均值」，差异（0.14–0.22 pp）来自逐折评估切分不同（val 与 test 是不同 held-out subfold，例如 fold1 val SHA `7a875414…` 对应官方 fold5 test），不是公式、权重或类别集合差异，正文 Table 4 必须统一采用官方 test 口径，val 口径仅可作为附录/复核并明确标注，两套数字不得混用。

## 数值复算与来源

| 项 | 5 折 val 口径（重测/复核） | 5 折 test 口径（官方 Table 4） | 差值（val − test） |
|---|---:|---:|---:|
| CAC* clean mIoU | 47.8644%（`cac-finetune-*/result.json` `before.clean.miou`，逐折 48.4734/47.3737/48.5040/47.2074/47.7637） | 47.7219%（`PASTIS_Table4_official.zip/Table4_mean_sd.csv`，CACstar clean miou） | +0.1425 pp |
| CAC* cloud mIoU | 21.1900%（同一 `before.cloud.miou`，逐折 20.3167/20.9878/22.1684/21.1070/21.3701） | 20.9742%（`Table4_mean_sd.csv`，CACstar cloud miou） | +0.2158 pp |
| 纯 A cloud mIoU | 6.4504%（`E14/e14_per_fold.csv` `source_checkpoint_eval_reference` 5 折均值） | 6.2659%（`fold1-supplement-20261215/*/A_test.json` 的 5 折 cloud miou 均值） | +0.1845 pp |

- 官方 `g4-official-20261215/PASTIS_Table4_official.zip` 的 `Table4_mean_sd.csv` 明确写着 5 折 unweighted fold mean；`Table4_by_fold.csv` 逐折值与 `Table4_mean_sd.csv` 完全一致。
- `cac-finetune-fold1-20261216/result.json` 的 `val_manifest_sha256=7a875414ef98d1a0e9b7b547b5c2d1a0c52b921dce2894d97b952a296513d4d4`，该 SHA 等于官方 `fold5_test_manifest`；`fold2_val` SHA `8541a8fa…` 等于官方 `fold1_test`，其余折同理（Stage0 `fold{k}_val.csv` 与官方 test manifest 呈循环错位）。test 口径与 val 口径的 5 折均值不能直接拼接或混用。
- 说明：本核查只读取已归档的聚合 JSON/CSV 与 manifest 哈希，未访问任何 PASTIS 原始 test 数据或重跑 test 推理。
