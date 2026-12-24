# 电影用户偏好预测与画像查询

基于 610 位用户的 100,836 条评分预测高分偏好，测试集 AUC 从 0.664 提升至 0.844。用 Qwen3 调用只读工具解释用户偏好。查看 [模型实测记录](演示结果.txt) 和 [评估指标](metrics.json)。

## 复现

先按 GroupLens 的使用条件下载 [MovieLens Latest Small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip)，将压缩包改名为 ratings.zip 放在项目根目录，不解压。运行 main.py 生成画像后再查询。

在 VS Code 打开整个文件夹，用菜单「终端 → 运行生成任务」重新训练。「终端 → 运行任务 → 查询用户画像」可换用户。Python 3.9+，只用标准库。

    python3 main.py
    python3 assistant.py --user 1
    python3 -m unittest -v

在本机 VS Code 选择「终端 → 运行任务 → Agent 真实模型演示」，或运行 python3 demo.py。脚本会按需启动本机 Ollama，使用 qwen3-profile:1.7b，并保存演示结果.txt。安装 Ollama 后可执行 ollama pull qwen3:1.7b 和 ollama cp qwen3:1.7b qwen3-profile:1.7b。默认量化版本与实测 Q8_0 可能不同，生成文本可能有差异。自定义提问时先启动 Ollama，将 MODEL 替换为本机模型名。

    python3 assistant.py --model MODEL --user 1 --ask "最常给高分的电影类型有哪些？样本有多少？"

## 评估口径

预测已评分的用户与电影组合是否获得至少 4 星。未评分电影没有负标签，不能把该结果解释成点击率或推荐转化率。按全局时间戳切分训练、验证和测试，边界整批归入后一段。每批先预测再更新历史，验证和测试期使用此前已揭晓的评分，模型权重固定。离线画像 profiles.json 是全量期末快照，不作为训练输入。

以影片历史高分率为基线，加入用户整体偏好、类型偏差、最近 20 条评分偏差和类型熟悉度。高分率用 (高分数+3)/(总数+6) 平滑。两组逻辑回归用 SGD 训练 5 轮，按验证集 LogLoss 选择 L2 强度。metrics.json 含权重、样本数及测试指标。AUC 对并列分数计半分。

| 测试集 | 样本数 | 影片基线 AUC | 个性化 AUC |
|---|---:|---:|---:|
| 全部 | 15126 | 0.66424 | 0.84439 |
| 评分历史少于5条 | 332 | 0.61466 | 0.69797 |
| 其余 | 14794 | 0.65795 | 0.84392 |

少历史组样本有限。用户打分尺度和集中补录行为可能抬高预测表现。下一步可按用户留出评估泛化性。画像只展示至少 5 条评分的类型，按平滑高分率排序。工具只读，限制在当前用户和全局评估报告。已用 Qwen3 1.7B Q8_0 实测 profile 工具调用。自动化测试另用模拟响应验证调用协议。

## 数据

GroupLens MovieLens Latest Small，2018 年发布。原始数据不随仓库发布，使用和再分发遵循包内 README.txt 的研究使用条件，商业使用须另获授权。作品展示只提供代码与汇总指标即可。
https://grouplens.org/datasets/movielens/latest/

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5(4), Article 19. https://doi.org/10.1145/2827872
