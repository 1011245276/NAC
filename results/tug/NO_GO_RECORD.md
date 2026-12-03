# TUG NO-GO 记录（owner 裁决 2026-12-03）

## 结论

TUG（trajectory-utility gate，预注册 41.3 签字版）按执行阶梯运行至**阶梯⑤校准**后判定 **NO-GO**：
TUG 不进入论文，回退方案 C（NAC + GAX，审计报告 40），SIVP 冻结稿与 arXiv 版均无需改动。
阈值从未冻结（`tug_thresholds.json` 不存在），官方测试（gt1–gt4）未启动，无正式结果可供论文使用。

## 判定依据

预注册 41.3 G-T4 判据：S ≥ S_target 且配对 bootstrap（B=2000，批次级重采样）95% CI 下界 > 0，逐口径判定；
S_target = 0.5 × S_cal，仅当 S_cal 的 CI 下界 > 0 时才可锁定，否则该口径为 "not evaluable"，不得声称。

校准实测（`tug_calibration.json`，n=9999，CIFAR-10 train[0:9999]，E-B 历史已在 provenance 披露）：

| 口径 | S_cal 均值 | CI 下界 | 判定 |
|---|---|---|---|
| total（D-compact vs B） | −13.69% | −14.49% | not evaluable |
| incremental（D-compact vs B+GAX） | −14.41% | −15.42% | not evaluable |

两个口径均 not evaluable → G-T4 无通过路径 → 按预登记 NO-GO。owner 于 2026-12-03 裁决终止，
不再消耗 GPU 运行 gt1–gt4（G-T4 已无通过路径，gt1–gt3 即使通过也无法改变判定）。

## 校准计时明细（32 图/批，3 轮中位）

| 组 | 耗时 | 相对 B |
|---|---|---|
| B（无早退） | 0.651 s | — |
| B+GAX（批级退出） | 0.647 s | −0.4% |
| D-mask（判停不压缩） | 0.661 s | +1.5% |
| D-compact（逐样本活跃集） | 0.741 s | +13.9% |

## 机制归因（作为局限性记录，非论文声明）

1. 校准流量为 ε=4/255 对抗样本，s-gate 开放率高，可跳过的迭代预算本身有限；
2. 逐样本压缩路径的 `index_select` / 子集状态管理在 bs=32 下引入每步多次小核启动与
   Python 开销，超过跳过已停样本前向的收益；
3. 批级早退（GAX）在对抗流量上无收益属预期——其收益来自干净批次的整批退出
   （gax_latency_v2：mixed 流量 K=4 下 28.16 → 18.24 ms/img，约 35%），该结论不受本 NO-GO 影响。

## θ 校准产物（未冻结，仅存档）

θ 决策规则触发独立阈值（|median(Q²)−median(Q³)|=5.946 > 0.5×pooled IQR=3.005）：
θ₂=6.336，θ₃=0.713，T_s2=0.333，T_s3=0.254，h=2。仅作为校准存档，未写入 `tug_thresholds.json`。

## 执行阶梯记录（实现证据链）

| 阶梯 | 结果 | 证据 / commit |
|---|---|---|
| ① CPU 数学测试 | 13/13 通过 | `cc3b3bc` |
| ② n=32 功能验证 | compact 逐位等价 0.0（含 forced-t3）、锚点对比 0.0 | `76a0ecd`，`functional.json` |
| ③ 显存预检 | 通过 | — |
| ④ 冒烟 n=256 | ok=true：VRAM 2746MB < 6500，compact 逐位等价 0.0，预测一致 100% | `d0990c9`，`2ae08b0`，`smoke.json` |
| ⑤ 校准 | 完成；S_cal 双口径为负 → NO-GO | `bec5e8f`/`384b0f5`/`fedfe70`（实现修复），`8916848`（证据） |
| ⑥ 全量 gt1–gt4 | 未执行（owner 裁决终止） | — |

实现修复历史：子集路径 z 锚点不匹配崩溃、冒烟单大批量 VRAM 虚高、全量 224px 张量 OOM
（改为 CPU 驻留 + 逐块上 GPU）、u_log/c_log 嵌套列表展平。全部修复先于运行 commit。

## 后续状态

- 方案 C（NAC + GAX）为唯一入文方案，与当前 SIVP 冻结稿一致，无代码/论文改动。
- arXiv 版如含逐样本早退表述，需与 40 号审计 P0 修改一并清理（挂起待 owner 指令）。
- 远端推送仍挂起（github 不可达，待网络恢复后 fetch→比对→push）。
