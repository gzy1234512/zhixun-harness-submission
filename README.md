# v3 + B 振动校正整合版（2026-11-30）

[本次训练记录](docs/experiment-v3-b-vibration-2026-11-30.md) · [作品说明](docs/work-submission-v3-b-vibration-2026-11-30.md)

以归档 v3 为基础，仅移入提供源码包中的 B 振动校正。A 的 drift_blend、drift_kernel 和原有保护逻辑、C 的全部实现保留。原 v3 的源码包和镜像归档保持原样。

运行代码只涉及三处：新增 `contest_engine/b_correction.py`；在 `contest_engine/model.py` 注册、训练和预测 B 校正；在 `contest_submission.py` 增加 B 每阶段尝试与 RMSE/MAE/临近失效保护。共用文件中 A/C 分支没有修改。B 校正模块与收到的 ZIP 内容逐字节相同。

镜像：`zhixun-harness:v3-b-vibration-1130`；Linux amd64；Harness SDK 1.0.4。

```bash
docker build --network none --platform linux/amd64 --build-arg PYTHON_IMAGE=zhixun-python:ubuntu24 -f Dockerfile.contest -t zhixun-harness:v3-b-vibration-1130 .
docker run --rm --network none --read-only --cpus 2 --memory 4g zhixun-harness:v3-b-vibration-1130 describe
docker save -o harness-v3-B振动校正.tar zhixun-harness:v3-b-vibration-1130
```

46 项工程测试、18 项 SDK 测试通过。B 完成 4 轮真实容器协议闭环，原 v3 与整合版的 A/C 各完成 1 轮同条件对照，指标完全一致。网关使用本地合成回复，没有付费调用。训练、上传、状态继承和最终独立重载均使用实际容器完成。本地公开数据上 B 校正的同批父子 RMSE 为 658.982174 / 651.076955 分钟；不代表平台隐藏得分。

证据见 `reports/integration-b-1130/` 和 `reports/contest-submission-1.0.4/contest-104-v3-*-1130.json`。`docs/b_final2_*.json` 是收到的 B 源包附带的历史结果；其起始父模型与本次不同，应以本次整合复验记录为准。此前 A 结果保留在原有报告中，原 v3 简介见 `docs/README-v3-before-B.md`。

源码包不包含公开数据、检查点、训练产物或密钥。复验时将授权公开任务包中的 `checkpoint.npz` 和 `public/*.jsonl` 放到 `vendor/reference/{A,B,C}/`；本地原有 `zhixun-python:ubuntu24` 为离线构建基础镜像，构建依赖轮子已随源码提供。

```bash
python -m unittest discover -s tests -v
(cd vendor/contest-harness-sdk-1.0.4 && python -m unittest discover -s tests -t . -v)
CONTEST_104_VALID_FIXTURE=1 python -m scripts.check_contest_104 --mode fixture --run-id contest-104-v3-b-reproduce --tasks B --rounds 4 --image zhixun-harness:v3-b-vibration-1130
```
