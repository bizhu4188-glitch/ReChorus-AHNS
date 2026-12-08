# AHNS 协同过滤论文复现

在 ReChorus 2.0 上实现论文《Adaptive Hardness Negative Sampling for Collaborative Filtering》的算法1。给每个训练正例抽取候选负例，按模型当前得分计算目标分数，选择与目标分数绝对差最小的候选，再计算单负例 BPR 损失。[论文](https://doi.org/10.1609/aaai.v38i8.28709) · [作者实现](https://github.com/Riwei-HEU/AHNS/tree/735b0a75ccedbac6b0578fcc5830bebd3a7e88ac) · [ReChorus](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5)

## 入口与文件

| 文件 | 内容 |
| --- | --- |
| AHNS复现.ipynb | 手算示例、运行入口、课程对照和论文评估结果 |
| adaptive_mf.py | 继承 ReChorus 的 BPRMF，加入 RNS、DNS、AHNS、单负例训练与难度统计 |
| experiment.py | 用 ReChorus 的 Reader、模型和 Runner 运行训练、验证和测试 |
| paper_eval.py | 全物品打分，按用户计算多正例 Recall 和 NDCG |
| prepare_data.py | 准备四套实验数据并生成各自的 metadata.json |
| framework.py | 加载父目录的 ReChorus-master，或在单独的项目目录中拉取固定提交 |
| results/ | 每次运行的测试结果、配置、每轮记录和本地最佳权重 |

## 运行

在仓库根目录用 Python 3.11 和 Git 运行。安装依赖后可直接打开 Notebook。首次运行时，将 Notebook 运行设置中的 run_training 设为 True 以准备数据并完成实验。也可依次执行以下命令，再打开 Notebook 查看结果。

```powershell
python -m pip install -r requirements.txt
python framework.py
python prepare_data.py all
python experiment.py course
python experiment.py paper
jupyter lab
```

默认使用 CPU、2 个 PyTorch 线程、训练批大小 2048、随机种子 42。每组最多训练 100 轮，第 1 轮和每 5 轮验证一次。连续 20 轮未出现更好验证结果时，在验证时点早停。恢复验证分数最高的权重后评估测试集。环境为 Python 3.11.16、PyTorch 2.14.1+cpu、NumPy 2.4.6、Pandas 3.0.5。已装 GPU 版 PyTorch 的机器可传入 --device cuda。

```powershell
python experiment.py course --datasets grocery --methods BPRMF NeuMF "MF+AHNS(-2)" --epochs 2 --eval-every 1 --output 临时文件/smoke
python experiment.py paper --datasets paper_phones --seeds 43 44 --output results-extra-seeds
python experiment.py course --datasets movielens --methods "MF+AHNS(-2)" --alpha 0.5 --beta 0.1 --candidates 32 --output results-tuning
```

相同数据、训练设置及环境下已完成的运行可以复用对应目录。修改模型或评估代码后，用 --output 指定新目录。训练中途可通过 history.csv 查看每轮记录。完成后 result.json 包含最终指标和运行配置，best.pt 是本地最佳检查点。数据、训练结果和权重均由上述命令在本地生成。

## 课程对照

Grocery 的三个文件和每条评估记录的 99 个固定负候选项沿用 ReChorus。上游部分候选列表含重复项，课程指标沿用框架的计名次方式。MovieLens-1M 使用 GroupLens 的评分，按框架 Notebook 的流程保留评分≥4的交互并进行迭代 5-core 筛选。按 UTC 全局时间跨度的 80% 和 90% 划分，验证与测试仅保留训练见过的用户和物品。UTC 时间边界和固定候选的随机抽样序列由本实现确定，每个正例配 99 个不同负例。[ReChorus 数据说明](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data) · [GroupLens](https://grouplens.org/datasets/movielens/1m/)

每套数据运行内置 BPRMF、NeuMF 和扩展的 MF+RNS、MF+DNS、MF+AHNS。各方法共用数据划分、评估候选和验证 NDCG@20 选型规则。测试输出 HR@10、NDCG@10、HR@20 和 NDCG@20。BPRMF 和 NeuMF 的学习率及正则沿用框架 Grocery 示例，两套课程数据使用相同超参数。NeuMF 用 64 维嵌入、64 单元的隐藏层和 0.2 的 dropout。

## 论文评估

MovieLens-1M 和 Amazon Phones 使用作者发布的数据。以固定种子 2026 从原训练部分随机留出约 10% 为独立验证，同时保留原训练集的用户和物品覆盖。保留原测试交互，包含少量在训练部分未出现的用户或物品。验证时屏蔽训练交互，测试时屏蔽训练和验证交互，两者都保留当前的真实正例。按验证 Recall@20 选型，测试输出 Recall@20、NDCG@20、NDCG@50。[作者数据](https://github.com/Riwei-HEU/AHNS/tree/735b0a75ccedbac6b0578fcc5830bebd3a7e88ac/data)

受控比较中的 MF 统一使用 64 维嵌入、Xavier 初始化、Adam、学习率 0.001、批内嵌入 L2 系数 0.0001。DNS 和 AHNS 在同一随机种子下共用各轮候选池与训练顺序。RNS 均匀抽一条候选。AHNS 超参数如下。

| 数据集 | alpha | beta | 候选数 M | p |
| --- | ---: | ---: | ---: | --- |
| Grocery | 0.5 | 0.1 | 16 | -2 |
| ReChorus MovieLens-1M | 0.1 | 0.4 | 16 | -2 |
| 论文 MovieLens-1M | 0.1 | 0.4 | 16 | -1、-2 |
| 论文 Amazon Phones | 1.0 | 0.1 | 32 | -1、-2 |

MovieLens-1M 和 Phones 采用作者为 p=-2 公开的参数，同时用同一组参数检验 p=-1。Grocery 参数为本次课程选择。计算 p=-2 时，正例得分加 alpha 的绝对值下限取 10^-8，保留原符号。难度只在正例原始得分大于 10^-6 时统计，并记录参与统计的样本数。

作者公开脚本缺少独立验证时按测试 Recall@20 早停，采用种子 2022，每隔 5 轮评估，耐心为 10 次评估，并舍弃不足批大小的最后一批。本项目保留尾批，采用独立验证和 20 轮耐心，以单种子和表中配置对照论文表2中的四种方法。[作者训练入口](https://github.com/Riwei-HEU/AHNS/blob/735b0a75ccedbac6b0578fcc5830bebd3a7e88ac/main.py)

各实验在本机并行运行，日志中的耗时供估计运行时间。
