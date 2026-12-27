# 美国 2021 年森林四季晴云配对集

## 用途与边界

为已有的森林分割模型提供外部零训练迁移验证样本。本次只构建数据集，不使用模型预测选图，不读取 ForTy 测试集，也不根据迁移分数调整阈值。美国结果需独立列示。该样本按森林占比、清晰程度和可配对性筛选，无法代表美国全部森林。

## 数据来源

- 森林参考采用 [USGS Annual NLCD](https://www.usgs.gov/centers/eros/science/annual-nlcd-data-access) 2021 年 CU C1V1 Land Cover，源文件为 `s3://usgs-landcover/annual-nlcd/c1/v1/cu/mosaic/Annual_NLCD_LndCov_2021_CU_C1V1.tif`。依照 [MRLC 分类](https://www.mrlc.gov/data/legends/annual-nlcd-land-cover-legend)，将 41、42、43 合为森林，90 类木本湿地保留原值，不并入森林。原图 30 米，最近邻映射到 10 米，实际标注精度仍按 30 米理解。
- [ESA WorldCover 2021 v200](https://esa-worldcover.org/en/data-access) 的 10 米类别 10 表示树木覆盖。单独保留作筛选和敏感性核查，不能直接称作同一森林真值。两套图都是公开土地覆盖产品，存在分类误差，不能代替人工独立标注。
- 卫星影像采用 [Sentinel-2 L2A Collection 1](https://registry.opendata.aws/sentinel-2-l2a-cogs/) 的真实观测。SCL 为自动场景分类。云覆盖率是面积比例，不能用来推断云光学厚度。

## 入选规则

1. 同地点固定 UTM 网格，每个地块 264 × 264 像素，10 米间距。地块中心距 ForTy 原训练或验证地块中心至少 4 公里。使用与旧版相同的等距近似。训练和验证坐标先按美国搜索区预裁并留边距，最终复查所有中心均位于边界内。未使用测试集坐标。两套标签分别要求覆盖占比在 20% 到 85% 之间。
2. 四季均需合格晴空图，SCL 整块仅允许 4、5、6。冬季为 12、1、2 月，春季 3 至 5 月，夏季 6 至 8 月，秋季 9 至 11 月。全部限在 2021 年。与欧洲版的差异在于年度森林图缺少逐季原始采集日期，所以预先固定 1、4、7、10 月的 15 日为锚点，晴空图距对应锚点最多 30 天，冬季按年内循环日序判断。晴云配对仍按实际日期相差天数计算，不跨年。
3. 至少一组同地同季的晴云配对。真实云图与对应晴空相隔 1 至 30 天。整块无 SCL 0、1、11，云区取 SCL 8、9、10，总覆盖率 10% 至 75%。在原生 20 米网格上看每个 2 × 2 标签窗口，云区内纯森林和纯非森林各至少 100 个格子。WorldCover 也单独满足该计数。纯格子只说明重采样标签同质，不能保证地面实测纯净。
4. 每季优先选择可配对日期较多的晴空图，再按锚点距离、日期决定。每季最多保留时间差最小的 3 个有效云日期。按地块标识哈希顺序每个网格上限 40 个地块。先用 10 × 10 网格试筛，再在未处理区域用 20 × 20 和 29 × 29 网格增加空间采样。各批应用相同的影像条件，最后按地块 ID 顺序去掉重叠地块。
5. 十个波段全部有效，只保留严格通过的观测。缺任一季晴空则剔除整块。仅某个云日期失败时，保留仍有完整晴空和合格配对的地块。中间目录可含孤立影像，正式统计只依据 release 清单。

## 文件

- `release/summary.json` 包含最终计数和清单的 SHA-256、ETag、写入及回读请求 ID。若尚未生成，请只把 `progress/summary.json` 作为阶段进度。
- `release/sites.csv` 每个独立地块一行，包含位置、两套覆盖率、四季晴空日期、配对季节数和影像数。筛选 paired_seasons 等于 4 可得到四季均有真实云对照的子集。
- `release/pairs.csv` 每个地块云日期一行。晴空日期可能复用。地块数是空间样本量，影像数按地块和日期去重，另列去重卫星产品数。研究显著性应按空间分组重抽样。
- `release/plan.json.gz` 为可机器读取的清单，键为地块 ID。inputs 的每个值包含相对键、SHA-256、原始 SCL URL。各影像的 `offset_subtract` 取自产品 STAC 元数据。
- `chips/<id>/<date>.npz` 含 dn、bands、scl、forest_type、nlcd、worldcover、epsg、transform、source、date、kind、boa_offset_subtract。十个波段顺序为 B02 B03 B04 B05 B06 B07 B08 B8A B11 B12。10 米波段原样裁剪，20 米波段双线性对齐，SCL 最近邻对齐。反射率用 (dn.astype(float32) - boa_offset_subtract) / 10000，注意先转有符号浮点。forest_type 是二值标签，原始类别见 nlcd。
- `release/receipts.csv` 记录每张影像的相对键、字节数、SHA-256、ETag 和 S3 写入、回读请求 ID。逐对象执行写入和回读比对，发布时复核对象清单的字节数和 ETag。
- `protocol/` 保存执行脚本与读取核验记录。`screen/` 记录逐网格筛选。`final/unresolved.json` 保存未通过影像检查的记录。`release/overlaps.json` 记录空间去重。
