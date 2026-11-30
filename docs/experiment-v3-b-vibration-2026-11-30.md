# v3 与 B 振动校正整合实验记录

日期：2026 年 11 月 30 日。

本记录对应 `zhixun-harness:v3-b-vibration-1130`。本版本使用基础模型 `Qwen/Qwen3.8-27B`，未微调该大模型，没有本版本的 Sampler 权重。工业训练由容器中的 NumPy 原生模型与修正头完成；平台部署时每轮通过 `host_gateway_rpc` 请求模型进行决策。

## 源码与镜像

基础为已归档 v3，源码包 SHA-256 为 `7290c03a0c2de11fb6b86f0ca38ca254ecd6e430c99701f637af78739b6764db`。B 更新包 SHA-256 为 `eb9fca6ce66c0e6f523e5f90bc80b734b7161cbe98d9b68952c084d30144513b`。

本次运行代码改动为 `contest_engine/b_correction.py`、`contest_engine/model.py` 和 `contest_submission.py`。B 模块与收到的更新包逐字节相同；共用文件只加入 B 分支，A/C 原实现保留。

镜像 ID：`sha256:0b884f75c2cdcb0a469d39142f30b6ee7752b459be251d06a6af987b718cb62c`。提交用 TAR 的 SHA-256 为 `d7ea7c9d1b68b838a1a31da09ae111635ac40bbcf67e1dbb9306d29a28eea574`，大小 132,304,896 字节。

## 本次本地实验

公开数据规模：A 训练 445 条、验证 1,244 条；B 训练 7,032 条、验证 1,679 条；C 训练 113,089 条、验证 23,049 条。训练从授权训练投影拟合，父子比较使用相同公开验证投影。

运行环境为 Linux amd64，2 CPU、4 GiB，工业容器断网、根文件系统只读，Harness SDK 1.0.4。网关采用本地合成回复，验证协议与程序分支；实际训练、测量、上传、状态保存、检查点继承与最终独立重载均在真实容器执行。本次付费调用 0 次。

B 四轮回放 ID 为 `contest-104-v3-b-vibration-1130`。初始原生父模型 RMSE 为 681.159833 分钟，第 1 轮采用残差头后为 658.982174 分钟，第 2 轮采用振动校正后为 651.076955 分钟，第 3、4 轮候选未采用，最终保持第 2 轮结果。

| B 第 2 轮同批指标 | 父模型 | 振动校正候选 |
| --- | ---: | ---: |
| RMSE 分钟 | 658.982174 | 651.076955 |
| MAE 分钟 | 538.347850 | 533.194455 |
| 临近失效组 MAE 分钟 | 220.510869 | 210.170198 |

临近失效组共 164 条，条件为真实剩余寿命不超过 60 分钟。三项风险门槛通过，候选经合成决策明确选择后采用。

A/C 对照运行分别为 `contest-104-v3-original-ac-check-1130` 与 `contest-104-v3-b-ac-check-1130`。两个镜像使用相同检查点和投影，各跑一轮，两组结果如下。

| 任务与指标 | 原 v3 | 本次整合版 |
| --- | ---: | ---: |
| A Macro-F1 | 0.880621901829 | 0.880621901829 |
| A Accuracy | 0.944533762058 | 0.944533762058 |
| C RMSE 周期 | 47.661360083998 | 47.661360083998 |
| C MAE 周期 | 33.913513797606 | 33.913513797606 |
| C NASA 非对称分数 | 1718228347.949543 | 1718228347.949543 |

这是同条件一致性复验。A 的十轮优化结果属于 v3 历史实验，不能拿本次一轮对照与历史十轮最终模型直接比较。

## 历史真实模型实验

v3 的 A 优化曾用 `Qwen/Qwen3.8-27B` 进行原版与优化版各 10 轮真实闭环，共 20 次模型调用。历史公开验证 Macro-F1 为原版 0.918739143582、优化版 0.929449037363，错判数 40 降至 19。该记录来自 v3 已归档材料，本次没有重新进行付费调用。

历史原始回执为 `reports/contest-submission-1.0.4/contest-104-a-drift-original-live-1130.json` 与 `contest-104-a-kernel-guard-live-1130.json`。本次整合验证与这些历史实验分开记录，平台隐藏表现由正式平台评测产生。

## 回归与证据

工程测试 46/46、SDK 测试 18/18 通过。B 新增测试 7 项。A/C 源码保持不变的合并核对、镜像与源码哈希核对、完整测试日志见 `reports/integration-b-1130/`；三次本地容器回放完整结果见 `reports/contest-submission-1.0.4/` 下对应运行 ID 的 JSON。

复验命令：

```bash
python -m unittest discover -s tests -v
(cd vendor/contest-harness-sdk-1.0.4 && python -m unittest discover -s tests -t . -v)
CONTEST_104_VALID_FIXTURE=1 python -m scripts.check_contest_104 --mode fixture --run-id contest-104-v3-b-reproduce --tasks B --rounds 4 --image zhixun-harness:v3-b-vibration-1130
```

源码包和镜像不包含密钥、训练数据或本机预训练产物。复现时将已授权公开任务包的检查点和公开数据放到 `vendor/reference/{A,B,C}/` 对应路径。
