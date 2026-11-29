# 官方 A/B 替换与 ABC 整合验收（2026-11-30）

以 `ABC整合-CV2-2026-11-26-final2-源码.zip` 为底稿，将 A 的当前入口替换为 `cpu-a-guide-20261110-v1`，将 B 的当前入口替换为 `cpu-b-rul-20261110-v1`。两份官方源码完整保留于 `vendor/reference/A`、`vendor/reference/B`，C 沿用原 V2 实现。

## 实现与数据

- `contest_submission.train` 将 A/B 分派给 `contest_engine/official_ab.py`，直接调用对应包的 `train_run`；C 继续使用原整合流程。
- A/B 每轮从挂载父检查点续训 1、2 或 4 个 epoch，保留权重、Adam、归一化与 seed。父模型和候选在同一轮公开验证投影上测量，由模型建议后再按实测收益检查是否采用。预测从选定原生检查点加载官方 Model。
- A 为六类气体分类、128 个特征；B 为剩余寿命回归、34 个特征、单位分钟。B 不使用旧健康类别配置。
- `scripts/prepare_contest_data.py` 支持本机任务包导入和平台认证下载。本次实际验证的是本机导入；认证下载需要有效平台会话，本次没有执行联网下载。
- 导入校验包标识、权重/训练/验证/配置哈希、行数、字段顺序、标签合法性及训练/验证 ID 不重叠；不改写输入或不同内容的既有目标文件。

| 任务 | 公开训练行数 | 公开验证行数 | 特征 |
| --- | ---: | ---: | ---: |
| A | 445 | 1,244 | 128 |
| B | 7,032 | 1,679 | 34 |
| C | 113,089 | 23,049 | 24 |

实际文件哈希、大小和行数见 [公开投影清单](../data_sources/public-projections.json)，两份官方源码的原始哈希见 [源码清单](../data_sources/official-source-sha256.json)。原始数据源与采集命令见 [数据采集说明](../data_sources/README.md)。

## 本地公开验证结果

统一镜像：`zhixun-harness:official-ab-1130`，Linux/amd64，SDK 1.0.4。

镜像 ID：`sha256:3ab952161e1b79b2f85c931c1972f8c6f2656b836726921d6ab3bcec90df3e0b`。

CPU 2 核、内存 4 GiB、容器断网和只读根文件系统，各任务 10 轮。工业训练、测量、上传、状态保存与重载预测均实际执行；模型决策使用离线固定回复，不代表真实 Qwen 决策或平台隐藏成绩。付费 API 调用次数为 0。

| 任务与指标 | 官方起点 | 本次最终 | 接受轮数 / 总轮数 |
| --- | ---: | ---: | ---: |
| A Macro-F1 ↑ | 0.714029722079 | 0.725782044485 | 2 / 10 |
| B RMSE，分钟 ↓ | 681.159832604311 | 647.239489813779 | 3 / 10 |
| B MAE，分钟 ↓ | 563.105841451489 | 544.113237267347 | — |
| C RMSE，循环 ↓ | 52.868572566112 | 47.494268775152 | 2 / 10 |
| C MAE，循环 ↓ | 38.899829826664 | 33.752979746823 | — |

完整的逐轮测量、配置、候选、模型固定回复和最终选择见 [本次 JSON 报告](../reports/contest-submission-1.0.4/contest-104-official-ab-abc-1130.json)。三任务均通过最终独立重载与全量预测一致性检查。

与 [11 月 26 日原增强版](experiment-record-2026-11-26.md)相比，本次替换改变了算法：原 A Macro-F1 为 0.911493143862，原 B RMSE 为 635.572112536348，本次官方 A/B 版本低于原增强版的公开验证表现。A 的乙醛验证集 109 条中本次仍有 0 条命中，不能将这次源码替换描述为效果升级。C 的最终 RMSE、MAE、NASA 分数与旧版完全一致。旧增强版归档保持可用。

## 验收

| 检查 | 结果 |
| --- | --- |
| 工程回归：当前 A/B、采集导入、历史扩展、C、网关输入 | 43 / 43 通过 |
| SDK 1.0.4 回归 | 18 / 18 通过 |
| A 包自带测试 | 9 / 9 通过 |
| B 包自带训练、预测与续训测试 | 10 / 10 通过 |
| A/B SDK 候选与官方 train_run 输出 | 检查点字节一致，父文件不变 |
| 模型建议接受劣化候选 / 非法回复 | 保留父模型，状态和决策证据完整 |
| 镜像 describe、三任务各 10 轮离线协议与重载 | 全部通过 |
| 原归档/备份完整性 | 11 个既有文件的大小与 SHA-256 不变 |

B 原包另附的 2 个主办方打包测试依赖 `scripts.package_baselines`，该脚本未随指定源码包交付，因此不计入已通过的 10 项。两份官方源码及其测试未为此修改。原 A 的 P0/P1 测试现明确调用保留的历史扩展实现；当前 A/B 的实际 SDK 路由由新增测试覆盖。网关的大历史复现数据已改为仓库内公开事实 fixture，不依赖本机旧运行目录。

## 复现

```bash
python -m scripts.prepare_contest_data --source-root /mnt/e/ai比赛 --tasks ABC
python -m unittest discover -s tests -v
(cd vendor/contest-harness-sdk-1.0.4 && python -m unittest discover -s tests -t . -v)
docker build --network none --build-arg PYTHON_IMAGE=zhixun-python:ubuntu24 \
  -f Dockerfile.contest -t zhixun-harness:official-ab-1130 .
CONTEST_104_VALID_FIXTURE=1 python -m scripts.check_contest_104 --mode fixture \
  --run-id contest-104-official-ab-reproduce --tasks ABC --rounds 10 \
  --image zhixun-harness:official-ab-1130
```

本机工作目录为 `E:\ai比赛\zhixun-harness-submission`。旧 ZIP、TAR、SHA 文件及 `_tools/superseded` 内归档均未修改，校验记录见 [备份完整性清单](backup-integrity-2026-11-30.json)。本次没有向比赛平台提交新版本或消耗试运行次数。
