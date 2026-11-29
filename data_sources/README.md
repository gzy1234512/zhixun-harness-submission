# 官方任务数据采集与导入

训练入口使用平台任务包里的公开投影。A 的 128 维输入、B 的 34 维输入和分钟寿命标签，以及 C 的 24 维输入，均按任务包原样读取。原始数据来源只用于追溯；不以自行重算的特征或标签替换平台投影。

| 任务 | 指定任务包 | 原始来源 |
| --- | --- | --- |
| A | `cpu-a-guide-20261110-v1` | [UCI Gas Sensor Array Drift Dataset](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) |
| B | `cpu-b-rul-20261110-v1` | [作者发布的 XJTU-SY 数据说明](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) |
| C | `cpu-c-guide-20261110-v1` | [NASA C-MAPSS 数据目录](https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data) |

本机历史原始数据位于 `E:\ai比赛\datasets`；历史下载包位于其 `_download` 子目录。上述数据、旧任务包和备份均不因导入操作而修改。

在仓库根目录运行以下命令，将已有任务包导入本地复现目录：

```powershell
python -m scripts.prepare_contest_data --source-root 'E:\ai比赛' --tasks ABC
```

WSL 中将路径写为 `/mnt/e/ai比赛`。默认输出为 `vendor/reference/{A,B,C}`。脚本先检查所有任务的包标识、检查点哈希、训练/验证哈希、配置哈希、行数、特征顺序、标签及样本 ID 交集，再写入。已有同内容文件可重复导入，已有不同内容文件直接报错；输入包保持原样。`--verify-only` 只校验，不写入。

新机器可从[平台训练起点](https://rsi-index.115.zone/#baselines)下载并解压任务包，再使用上述命令。也可设置环境变量 `RSI_PLATFORM_TOKEN`，运行：

```bash
python -m scripts.prepare_contest_data --download --tasks ABC
```

这里使用平台会话 token，不是 PyTRiO API Key。脚本从环境变量读取 token，不写入数据清单。联网下载方式需要有效的平台登录态；本次验收使用本机任务包导入。

`public-projections.json` 记录本次导入的文件哈希、大小、行数和单位。`official-source-sha256.json` 记录 A/B 源码与说明书的原始文件哈希。仓库保存采集代码和校验依据；数据文件与初始权重由任务包导入，不进入源码镜像。
