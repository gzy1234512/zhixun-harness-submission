# 文档索引

| 文件 | 内容 |
| --- | --- |
| [experiment-record-2026-11-30.md](experiment-record-2026-11-30.md) | 当前官方 A/B 替换、数据导入、30 轮本地验证与旧版效果差异 |
| [数据采集说明](../data_sources/README.md) | 平台任务包下载/本机导入、来源与文件校验依据 |
| [整合验收结果.md](整合验收结果.md) | 统一镜像的整合验收：A/B/C 指标、测试计数、C 计时修复、导出与上传说明 |
| [experiment-record-2026-11-26.md](experiment-record-2026-11-26.md) | 训练记录：A/B/C 各 10 轮逐轮父/子实测、gain、模型建议与实际选择；平台第二次试运行结果 |
| [c-prediction-timing.json](c-prediction-timing.json) | C 全量预测计时证据：修复前后耗时、输出 sha256、逐行开销 |
| [交接-C计时修复与镜像重建-2026-11-26.md](交接-C计时修复与镜像重建-2026-11-26.md) | 本轮交接：根因、修复、逐步构建、验收、导出 |

## 复现顺序

1. 按 `README.md` 构建镜像并跑 `describe` 自检；
2. 跑 `tests/` 三组单测与 `vendor/contest-harness-sdk-1.0.4` 的 SDK 回归；
3. 用 `scripts/check_contest_104.py --mode fixture` 跑本地闭环（不需 API Key）；
4. 对照 `整合验收结果.md` 与 `reports/contest-submission-1.0.4/` 核对指标。
