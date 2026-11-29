# 智训引擎 · 官方 A/B 与 C V2 整合版

2026-11-30：A 替换为 `cpu-a-guide-20261110-v1`，B 替换为 `cpu-b-rul-20261110-v1`；C 沿用 11 月 26 日的 V2 实现。
两份官方源码按原始字节保存于 `vendor/reference/{A,B}/baselines`，由 SDK 适配器直接调用各自的 `train_run`。

平台 Harness SDK 1.0.4 的三任务闭环实验。每轮从平台挂载的父检查点出发，用公开训练投影拟合一个候选，
在**同一份**公开验证投影上对比父与候选，由 Qwen 给出「保留/采用 + 下一步」，程序再按指标与风险门槛复核，
决定本轮提交的工业模型。A 记 Macro-F1，B/C 记 RMSE。

| 项 | 值 |
| --- | --- |
| 统一镜像 | `zhixun-harness:official-ab-1130`（linux/amd64，SDK 1.0.4） |
| 镜像与源码绑定 | `SOURCE_MANIFEST.txt`（镜像 id、源码哈希清单、构建与自检命令） |
| 当前验收 | 本地公开数据与离线协议验收；尚未提交新平台版本 |
| 起点 | 平台「训练起点」随包检查点：A 4,326 / B 865 / C 833 参数 |
| 轮次 | A/B/C 各 10 轮 |

## 目录

| 路径 | 说明 |
| --- | --- |
| `contest_submission.py` | 平台入口：`train(rnd)` 与 `predict(sample, model_dir)` |
| `contest_engine/official_ab.py` | A/B 官方续训适配、检查点与单位校验、同轮测量与模型决策 |
| `vendor/reference/{A,B}/baselines/` | A/B 官方模型、数据读取、训练、预测、配置与原始测试 |
| `contest_engine/model.py` | C 通用模型工具及历史扩展实现；A/B 当前入口由 official_ab 接管 |
| `contest_engine/c_rul.py` | C 的工况聚类残差头、±30/15 限幅、0.5 收缩候选、原生小步续训与缓存 |
| `scripts/check_contest_104.py` | 本地宿主：真实交付协议、分块上传、公开验证评分、断点恢复 |
| `scripts/contest_live_gateway.py` | 真实 Qwen 网关（本地使用，按次计量） |
| `tests/` | 当前 A/B 续训与决策、数据导入、C 契约、历史扩展及网关输入回归 |
| `scripts/prepare_contest_data.py` | 从平台下载或从本机任务包导入公开数据，校验哈希、行数和特征 |
| `data_sources/` | 数据采集说明、官方源码哈希与公开投影清单 |
| `docs/` | 验收结果、C 计时证据、实验记录、交接说明 |
| `vendor/` | SDK 1.0.4 与 A 参考基线；不含平台任务数据与权重 |

## 环境与构建

Ubuntu 24.04 x86-64 或 WSL2 Ubuntu 24.04，可访问的 Docker，Python 3.12 + `python3.12-venv`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links docker/wheels \
  --find-links docker/v17-training-wheels -r requirements-contest.lock
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

docker build --platform linux/amd64 -f Dockerfile.contest-base -t zhixun-python:ubuntu24 .
docker build --network none --platform linux/amd64 --no-cache \
  --build-arg PYTHON_IMAGE=zhixun-python:ubuntu24 -f Dockerfile.contest \
  -t zhixun-harness:official-ab-1130 .
```

首次构建基础镜像需要 Ubuntu 软件源；训练镜像只用仓库内 wheel，构建期不需要网络。

## 数据准备

```bash
python -m scripts.prepare_contest_data --source-root /mnt/e/ai比赛 --tasks ABC
```

Windows 的输入路径使用 `E:\ai比赛`；新机器可从平台下载任务包。详见 [数据采集说明](data_sources/README.md)。

## 自检

```bash
docker run --rm --network=none zhixun-harness:official-ab-1130 describe   # sdk_version 1.0.4
python -m unittest discover -s tests -v
(cd vendor/contest-harness-sdk-1.0.4 && python -m unittest discover -s tests -t . -v)
```

## 本地闭环（不计费）

固定模型回复，跑真实工业拟合、公开验证与独立预测，不需要 API Key。

```bash
CONTEST_104_VALID_FIXTURE=1 python -m scripts.check_contest_104 --mode fixture \
  --run-id contest-104-local-abc-10 --tasks ABC --rounds 10 \
  --image zhixun-harness:official-ab-1130
```

使用数据准备命令将指定任务包导入 `vendor/reference/{A,B,C}/`。初始权重和公开数据不进入 Git 或运行镜像。运行记录写入 `runs/<run-id>/`，汇总写入 `reports/contest-submission-1.0.4/<run-id>.json`。

## 来源与分工

- **数据**：平台下发的公开训练/验证投影。A 来自 UCI 气体传感器阵列漂移数据集，B 来自 XJTU-SY 轴承加速退化数据，
  C 来自 NASA C-MAPSS（FD001–FD004）。不使用隐藏标签。
- **第三方**：numpy、scipy、scikit-learn，wheel 随仓库附带，构建期离线安装。
- **工程实现**：由团队成员与 Harness 调用的大模型协作完成。方法取舍、动作顺序、每轮的接受/拒绝与最终验收由成员确认；
  模型负责读写代码、跑实验、汇总结果。逐轮证据见 `runs/`，结论见 `reports/` 与 `docs/`。
- **边界**：不在镜像内打包平台权重，不提交密钥，不把本地最终检查点当作平台父模型。

## 变更记录

- **2026-11-30**：替换 A/B 的运行入口为两份指定官方源码，增加原生 MLP 的 1/2/4 epoch 续训候选；B 保留分钟回归标签；增加平台任务数据下载/本机导入、完整性校验和来源清单。新增实验见 [本次记录](docs/experiment-record-2026-11-30.md)，11 月 26 日结果保留为历史版本。

- **2026-11-26**：合并 C V2（`contest_engine/c_rul.py`）；修复预测入口对挂载产物的重复校验
  （C 全量 23,049 行 105.6 s → 4.0 s，输出逐字节相同，指标不变）；补 11 条测试与验收文档；
  当时的统一镜像归档 `126.2 MiB`，作为历史平台提交版本 v2 使用。
- **2026-11-25**：A 增加比例支路与逐类事实、重复候选去重；C 状态支持多文件（`memory.json`、`c_core.npz`、
  `c_native/`）。
- **2026-11-18**：SDK 1.0.4 初版，A/B/C 全量本地闭环与第一次平台试运行。

## 许可与致谢

赛题与 SDK 由主办方提供；数据集版权归原作者所有，仅用于本次比赛。参考实现的网络结构来自官方 A CPU 任务包。
