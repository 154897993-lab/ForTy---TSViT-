# A-1.6 微测回执

a16_00109_20261229T160850Z_f64e67794951

仅工程验证，未读取分割成绩。全量 NO_GO，独立泛化与预算尚待核验。

分支、合成平移与远端仿射方向测试 PASS，明细见 selftest.log 与 config.json。

账本、分支和一致性检查 REVIEW。批次差异 1 像元，中心 SCL 差异 8，中心最大反射率差 0.0010129809379577637。

负值与 nodata 探针 observed，需对照 ocm_runtime.json 源码与中心输入，不以类别 0 推断有效性。

H4b 主门槛（含补采） False。每点原日期优先，补采只替弱峰，不替超限。

## H4b 全分母与双可靠条件分母

H4b original all 双日 24/37，地点中位 28/37，双可靠子集对应 24/29 与 28/29，dx/dy 中位 -0.05/0.07500000000000001。

H4b original north 双日 18/29，地点中位 21/29，双可靠子集对应 18/21 与 21/21，dx/dy 中位 -0.025/-0.024999999999999994。

H4b original south 双日 6/8，地点中位 7/8，双可靠子集对应 6/8 与 7/8，dx/dy 中位 -0.0875/0.35000000000000003。

H4b original crosszone 双日 4/7，地点中位 5/7，双可靠子集对应 4/5 与 5/5，dx/dy 中位 0.07500000000000001/0.15000000000000002。

H4b supplemented all 双日 26/37，地点中位 31/37，双可靠子集对应 26/32 与 31/32，dx/dy 中位 -0.037500000000000006/0.1125。

H4b supplemented north 双日 20/29，地点中位 24/29，双可靠子集对应 20/24 与 24/24，dx/dy 中位 -0.025/6.938893903907228e-18。

H4b supplemented south 双日 6/8，地点中位 7/8，双可靠子集对应 6/8 与 7/8，dx/dy 中位 -0.0875/0.35000000000000003。

H4b supplemented crosszone 双日 5/7，地点中位 6/7，双可靠子集对应 5/6 与 6/6，dx/dy 中位 0.07500000000000001/0.21250000000000002。

H4b_src_crs_crop original all 双日 4/7，地点中位 5/7，双可靠子集对应 4/5 与 5/5，dx/dy 中位 0.07500000000000001/0.15000000000000002。

H4b_src_crs_crop original north 双日 3/6，地点中位 4/6，双可靠子集对应 3/4 与 4/4，dx/dy 中位 0.07500000000000001/0.08750000000000002。

H4b_src_crs_crop original south 双日 1/1，地点中位 1/1，双可靠子集对应 1/1 与 1/1，dx/dy 中位 -0.05/0.4。

H4b_src_crs_crop original crosszone 双日 4/7，地点中位 5/7，双可靠子集对应 4/5 与 5/5，dx/dy 中位 0.07500000000000001/0.15000000000000002。

H4b_src_crs_crop supplemented all 双日 5/7，地点中位 6/7，双可靠子集对应 5/6 与 6/6，dx/dy 中位 0.07500000000000001/0.21250000000000002。

H4b_src_crs_crop supplemented north 双日 4/6，地点中位 5/6，双可靠子集对应 4/5 与 5/5，dx/dy 中位 0.07500000000000001/0.15000000000000002。

H4b_src_crs_crop supplemented south 双日 1/1，地点中位 1/1，双可靠子集对应 1/1 与 1/1，dx/dy 中位 -0.05/0.4。

H4b_src_crs_crop supplemented crosszone 双日 5/7，地点中位 6/7，双可靠子集对应 5/6 与 6/6，dx/dy 中位 0.07500000000000001/0.21250000000000002。

## 未裁剪三种尺度

下列为槽等权，SCL 非独立真值。

extreme n=15 raw128 {"cloud_shadow": 0.45657958984375, "thick": 0.44994710286458334, "thin": 0.00048421223958333335, "shadow": 0.006148274739583333, "changed_vs_raw128": 0.0, "changed_vs_raw512": 0.15615641276041667, "context_missing": 0.0}

extreme n=15 raw256 {"cloud_shadow": 0.5995768229166667, "thick": 0.5390299479166667, "thin": 0.054976399739583334, "shadow": 0.005570475260416667, "changed_vs_raw128": 0.15273030598958334, "changed_vs_raw512": 0.06451822916666666, "context_missing": 0.0}

extreme n=15 raw512 {"cloud_shadow": 0.60484619140625, "thick": 0.5971598307291667, "thin": 0.00484619140625, "shadow": 0.0028401692708333332, "changed_vs_raw128": 0.15615641276041667, "changed_vs_raw512": 0.0, "context_missing": 0.0}

control n=24 raw128 {"cloud_shadow": 0.6480280558268229, "thick": 0.44320424397786456, "thin": 0.08786773681640625, "shadow": 0.11695607503255208, "changed_vs_raw128": 0.0, "changed_vs_raw512": 0.1612548828125, "context_missing": 0.0}

control n=24 raw256 {"cloud_shadow": 0.6355387369791666, "thick": 0.36741383870442706, "thin": 0.14905548095703125, "shadow": 0.11906941731770833, "changed_vs_raw128": 0.14981842041015625, "changed_vs_raw512": 0.08391316731770833, "context_missing": 1.2715657552083333e-06}

control n=24 raw512 {"cloud_shadow": 0.6225026448567709, "thick": 0.39556884765625, "thin": 0.1224517822265625, "shadow": 0.10448201497395833, "changed_vs_raw128": 0.1612548828125, "changed_vs_raw512": 0.0, "context_missing": 9.5367431640625e-07}

## 冷读与分账

按每档 4 槽平衡情景估算 80592 槽，只含选中光学窗口。单价未知，金额 NA。费用按实际请求、GB 与实例小时分别计价。

{"128": {"requests": 370, "gets": 250, "bytes": 108232704, "seconds": 255.26960829200107, "ratio": 1.0, "cross_read_rate": 0.0, "max_rss_kib": 178932, "estimated_80592_bytes": 726890840064, "estimated_80592_requests": 2484920, "estimated_serial_hours": 476.21963591363306}, "256": {"requests": 382, "gets": 262, "bytes": 122880000, "seconds": 190.07645192498967, "ratio": 1.1353315168029066, "cross_read_rate": 0.0, "max_rss_kib": 178932, "estimated_80592_bytes": 825262080000, "estimated_80592_requests": 2565512, "estimated_serial_hours": 354.59818086895297}, "512": {"requests": 424, "gets": 294, "bytes": 151027712, "seconds": 209.7495819460055, "ratio": 1.3953981229185588, "cross_read_rate": 0.08333333333333333, "max_rss_kib": 178932, "estimated_80592_bytes": 1014302113792, "estimated_80592_requests": 2847584, "estimated_serial_hours": 391.2994978748258}}

{"reuse": {"events": 106, "requests": 0, "bytes": 0, "retry_attempts": 0, "failures": 0, "request_seconds": 0}, "re_crop": {"events": 1340, "requests": 1340, "bytes": 363118592, "retry_attempts": 0, "failures": 0, "request_seconds": 678.6883984070191}, "grid_control": {"events": 2042, "requests": 2042, "bytes": 981547223, "retry_attempts": 2, "failures": 1, "request_seconds": 1994.013795694089}, "ocm_context": {"events": 616, "requests": 616, "bytes": 329678476, "retry_attempts": 0, "failures": 0, "request_seconds": 577.800614429998}, "cold_bench": {"events": 1176, "requests": 1176, "bytes": 382140416, "retry_attempts": 0, "failures": 0, "request_seconds": 573.2332448190355}}

本次复用 106 槽，重读 42 槽。86180/MAM 换日，91420/JJA 和 45664/DJF 换档。原包不修改。

verified_index.json 由 Windows 校验端生成，须等待 seal 包和全部先前包验证成功。
