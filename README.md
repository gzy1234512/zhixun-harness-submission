# 智训引擎 v4：新 A/B 与原 C 整合

v3 已完整保留于 `E:/ai比赛/版本归档/v3`。v4 使用用户本次提供的 `A(1).zip`、`B(1).zip`，并保留原 `c_rul.py` 的 C V2 训练、风险门槛、缓存和预测流程。新 A/B 的 20/19 个原始文件全部通过 SHA-256 对照，共用文件完全一致。新 A/B 入口只改文件名为 `ab_submission.py`；根入口按 dataset_key 路由。C 的模型与残差模块逐字节不变，原入口只替换包名引用，避免新 A/B 的同名模块影响 C。

镜像：`zhixun-harness:v4`，Linux/amd64，SDK 1.0.4。

- 整合测试 14/14、SDK 测试 18/18 通过。
- A/B/C 各 10 轮离线闭环通过，包含训练、测量、上传、状态保存和最终独立重载预测。
- 起始公开集结果：A Macro-F1 0.8880027566、Accuracy 0.9525723473；B RMSE 658.5532484922 分钟、MAE 540.7332049772 分钟；C RMSE 47.4942687752 循环、MAE 33.7529797468 循环。
- C 的最终两份检查点文件与修改前官方 AB/C 整合版完全一致。
- 本轮没有真实 Qwen 请求，也未向比赛平台提交。离线模型回复为固定 fixture，不能代替真实平台成绩。

v4 是新来件的整合版，并非已证明效果优于 v3：补充相同起点、数据、10 轮和固定模型回复的对照中，v3 A Macro-F1 为 0.914014，v4 为 0.888003，v4 低 0.026011。v3 此前真实 Qwen 的 0.929449 属于另一种规划过程。请保留 v3，先试运行 v4 后再决定正式评测。

## 文件与证据

- `docs/作品说明-v4.md`：平台可上传的作品说明，Markdown 格式，小于 2 MiB。
- `docs/提交步骤-v4.md`：按当前平台界面整理的逐步提交说明。
- `docs/input-manifest.json`：三个来件的 SHA-256。
- `docs/supplied-ab-sha256.json`：新 A/B 原始文件逐项校验值。
- `reports/verification.json`：整体验证结果。
- `reports/contest-submission-1.0.4/contest-104-v4-abc-1130.json`：30 轮完整记录。
- `reports/c-source-lineage.json`：旧 C 代码血缘。
- `reports/image-source-sha256.json`：镜像内 25 个运行源码与工作区的对应关系。

## 使用与重建

```bash
docker load -i harness-v4.tar
docker run --rm --network none --read-only --cpus 2 --memory 4g zhixun-harness:v4 describe
```

重建可使用提供的原始 `harness.tar` 作为依赖环境：

```bash
docker load -i harness.tar
docker tag zhixun-harness:contest-v35-reuse zhixun-harness:v4-input-runtime-1130
docker build --network none --platform linux/amd64 -f Dockerfile.contest -t zhixun-harness:v4-rebuild .
```

也可先加载本次整合镜像，再执行：

```bash
docker build --network none --platform linux/amd64   --build-arg RUNTIME_IMAGE=zhixun-harness:v4   -f Dockerfile.contest -t zhixun-harness:v4-rebuild .
```

测试与离线复现需将原官方 A/B/C 检查点和公开 train/validation 放入 `vendor/reference/{A,B,C}/`。源码包不转发这些数据，也不包含密钥。

```bash
python -m unittest discover -s tests -v
(cd vendor/contest-harness-sdk-1.0.4 && python -m unittest discover -s tests -t . -v)
CONTEST_104_VALID_FIXTURE=1 python -m scripts.check_contest_104 --mode fixture   --run-id contest-104-v4-reproduce --tasks ABC --rounds 10 --image zhixun-harness:v4
```

## 版本与恢复

v3 图像标签为 `zhixun-harness:v3`，原 A 优化 Git 提交为 `3b78e0beb0faa5d18241e85f3a90684097fe3f8e`。v3 的源码、镜像、Git bundle、结果、日志和校验记录均保留。此前 B P1 实验归档仍在 `E:/ai比赛/_backups/20261130-p1-b-low-lr-validated`。

本地 v4 命名与平台自动生成的提交序号分别记录，实际平台版本号以保存后页面为准。
