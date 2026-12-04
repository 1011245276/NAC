# 归档说明：gax_latency.json（v1，无效绝对值）

v1 计时文件存在 2.5× 分母 bug（每计时轮 640 vs 256 图），见
`results/gax/gax_latency_v2.json` 的 note 字段（prereg 2026-11-26）：
旧比率仍有效，旧绝对值无效。

正式计时证据以 `results/gax/gax_latency_v2.json` 为准。
原文件完整保留于本目录，未删除，仅隔离以防脚本误读。

归档执行：2026-12-04，owner 裁决 P2-6。
