# OC20NEB 吸附物补库

数据来自 [FAIR Chemistry OC20NEB](https://facebookresearch.github.io/fairchem/oc20neb/) 的 2024-04-23 版 DFT 轨迹，参见 [Wander 等，CatTSunami](https://arxiv.org/abs/2405.02078)。下表对应的 25 个分子片段坐标由该数据集修改而来，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。使用模型时还需检查元素覆盖范围。

每条轨迹取最后一组 10 帧的两端，只使用 tag 2 原子，按周期性成键切分。独立 C 也参与片段图匹配。普通表面识别对基底碳的过滤逻辑保持原样。按元素标记的键图去重，不区分键级。选取实际吸附态，优先让重原子处于最低点，再选择排序后键长接近样本中位数的构型。沿键跨胞展开，以最低原子为原点，单位 Å。只有 CH3COH 的可用样本均为 H 最低，使用时建议检查取向。每个物种仅保留一个代表构型。

H–H 默认上限取 0.80 Å，包含边界。原有下限及其他元素对的窗口不变。专用 TS 和约束参数独立设置。OHNH2 和 HONH2 归入 NH2OH，ONOH 归入 HONO，ONH 归入 HNO，COCH3 归入 CH3CO，NONH 按实测 O–N–N–H 键图归入 ONNH。保留已有 CHC、C2H4 等命名，避免同图异名。

932 条轨迹，1,864 个端点。初次切分 2,918 个片段，616 个未匹配。调整 H–H 后 3 组双 H 合并为 H2。复核 2,915 个片段全部唯一匹配，1,858 个端点的物种多重集与标注一致。剩余 5 处 C–H 和 1 处 O–O 超过默认上限，未根据标注强制补键。此统计是已知端点片段的库内匹配结果，不能作为未知表面识别或过渡态搜索成功率。

|物种|IS 次数|FS 次数|代表轨迹|端点|原始原子序号（从 0 开始）|
|---|---:|---:|---|---|---|
|NH|42|56|`dissociation_id_212_7241_50_011-0_neb1.0.traj`|FS|[76, 78]|
|N|42|44|`dissociation_id_104_2948_48_111-1_neb1.0.traj`|FS|[49]|
|NO|40|9|`dissociation_ood_153_6035_49_211-0_neb1.0.traj`|FS|[62, 63]|
|NH2|10|35|`transfer_id_653_2156_9_222-1_neb1.0.traj`|FS|[64, 65, 68]|
|NH2OH|21|21|`desorption_id_60_1340_14_100-0_neb1.0.traj`|IS|[51, 52, 49, 48, 50]|
|NHNH|23|17|`desorption_ood_284_9833_11_211-0_neb1.0.traj`|IS|[64, 67, 66, 65]|
|N2|19|16|`desorption_ood_166_6522_1_211-6_neb1.0.traj`|IS|[81, 82]|
|CH2CHOH|15|15|`desorption_ood_158_10169_10_111-8_neb1.0.traj`|IS|[91, 95, 94, 90, 92, 96, 93]|
|NH2NH2|16|13|`desorption_id_26_2520_12_111-2_neb1.0.traj`|IS|[60, 61, 62, 64, 65, 63]|
|CHOCHO|16|10|`dissociation_id_183_7231_38_211-0_neb1.0.traj`|IS|[69, 68, 65, 64, 67, 66]|
|HONO|13|13|`desorption_ood_141_2070_15_111-1_neb1.0.traj`|IS|[48, 49, 51, 50]|
|HNO|0|24|`transfer_ood_253_7447_12_100-0_neb1.0.traj`|FS|[41, 40, 43]|
|COHCOH|13|9|`desorption_ood_193_6770_7_100-5_neb1.0.traj`|IS|[55, 54, 59, 57, 58, 56]|
|CN|13|0|`dissociation_ood_378_9169_48_211-0_neb1.0.traj`|IS|[48, 49]|
|COCHO|8|1|`dissociation_id_234_6939_25_111-3_neb1.0.traj`|IS|[48, 51, 49, 52, 50]|
|CH3CO|8|0|`dissociation_ood_10_7166_43_222-1_neb1.0.traj`|IS|[80, 85, 84, 81, 83, 82]|
|NH3|7|0|`dissociation_id_551_7975_51_122-0_neb1.0.traj`|IS|[66, 69, 67, 68]|
|COHCHO|6|0|`dissociation_ood_149_10496_39_222-3_neb1.0.traj`|IS|[77, 80, 76, 81, 78, 79]|
|NNH|0|6|`transfer_id_14_8952_19_100-0_neb1.0.traj`|FS|[32, 33, 34]|
|ONNH|4|0|`dissociation_ood_153_6035_49_211-0_neb1.0.traj`|IS|[63, 62, 60, 61]|
|COCOH|4|0|`dissociation_ood_453_8993_52_211-0_neb1.0.traj`|IS|[65, 64, 67, 66, 68]|
|H2|3|0|`dissociation_id_289_7265_53_222-1_neb1.0.traj`|IS|[80, 81]|
|ONNH2|0|3|`transfer_id_608_11223_11_211-2_neb1.0.traj`|FS|[78, 79, 77, 75, 76]|
|CH3COH|0|2|`transfer_id_227_1127_13_111-0_neb1.0.traj`|FS|[55, 54, 56, 52, 49, 50, 51]|
|OOH|2|0|`transfer_id_390_10567_24_111-1_neb1.0.traj`|IS|[48, 49, 50]|
