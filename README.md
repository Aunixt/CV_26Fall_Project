# Agentic 条件目标检测

业务代码集中在 [cv_agent/](cv_agent/)。团队比较 SAM 3、直接 VLM、完整 Agent 与无裁剪 Agent 在同一批图文对上的表现。当前已验证离线流程，真实 D³ 数据、GPU 权重和云端接口仍待联调。

[安装与真实实验命令](docs/Runbook.md) · [分工、接口与实验设计](docs/Team-Plan.md) · [课程题目](docs/Agentic%20Visual%20Perception%20with%20Segmentation%20Foundation%20Models.md)

## 首次加入项目

从 [Aunixt/CV_26Fall_Project](https://github.com/Aunixt/CV_26Fall_Project) 克隆私有仓库。已有本地工作副本的成员直接在项目根目录操作。推荐 Python 3.12，以下命令在已激活的独立 Python 环境中执行。

```bash
python -m pip install -e ".[dev,vision]"
python -m unittest discover -v
cv-agent replay
```

[pyproject.toml](pyproject.toml) 管理 Python 包、命令入口和 Ruff。纯离线模拟可直接使用 `python -m cv_agent`，无需安装。vision 增加 Pillow，dev 增加 Ruff，report 增加 ReportLab。真实 SAM 3、CUDA 和 D³ 工具包按[运行手册](docs/Runbook.md)单独安装。

## 实验参数

[configs/d3.json](configs/d3.json) 管抽样种子和每层配额，[configs/pilot.json](configs/pilot.json) 管联调方法、SAM 置信度、NMS、VLM 名称和温度。两份配置可在没有 GPU 和密钥的机器上预览。

```bash
cv-agent prepare datasets/images datasets/annotations datasets/fixed --version D3_VERSION --config configs/d3.json --dry-run
cv-agent run datasets/fixed/pilot/inputs.jsonl runs/pilot --config configs/pilot.json --dry-run
```

命令行显式传参优先于 JSON，最后才使用程序默认值。预览只检查参数，不读取图片或验证权重与连通性。云端调用必须显式传入 `--allow-upload`，环境变量名见 [.env.example](.env.example)。本地试验可使用 `configs/*.local.json`，不要把密钥放入配置。开发集调参完成后另存并提交冻结配置，保留 pilot 原案。

## 三个人分别从哪里开始

在项目根目录执行命令。Python 3.10+ 即可跑离线模拟。每次模拟使用新的输出目录。

| 负责人 | 日常修改范围 | 独立测试 |
| --- | --- | --- |
| 肖健 | [vision](cv_agent/vision/) 里的 SAM 3、掩码转框、编号与裁剪 | `python -m unittest tests.test_vision -v` |
| 蒋锦豪 | [dataset](cv_agent/dataset/) 的 D³ 转换和 [language](cv_agent/language/) 的 Qwen 客户端、直接检测 | `python -m unittest tests.test_dataset tests.test_language -v` |
| 徐贤天 | [agent](cv_agent/agent/) 的策略和提示词、[evaluation](cv_agent/evaluation/) 的评分及 [app](cv_agent/app/) 的联调 | `python -m unittest tests.test_agent tests.test_evaluation -v` |

各自用固定回复模拟一次推理，三条命令可单独运行。每条命令在目标目录写入 config.json 和 predictions.jsonl。

```bash
python -m cv_agent replay runs/a-sam --method sam_raw
python -m cv_agent replay runs/b-vlm --method direct
python -m cv_agent replay runs/c-agent --method agent
```

开发 Agent 时可按[离线场景与提示词对照步骤](docs/Agent-Eval.md)检查提前退出、过滤误检、裁剪救回与误删。`run` 和 `replay` 默认使用开发策略 v2，传 `--agent-policy v1` 可复现旧模板和编号输入。

## 模块之间如何协作

```text
cv_agent/
  core/         共享协议、坐标、轨迹、用量与文件读写
  vision/       SAM.segment 与 VisualTools.overlay / crop
  language/     VLM.ask 与 Direct.predict
  dataset/      D³ 标注转换与数据集划分
  agent/        接收 SAM、VLM 和 VisualTools，控制检索、验证与复核
  evaluation/   从清单、真值、预测和轨迹离线评分
  app/          按需加载后端、组装实验和保存结果
  simulation.py 供开发和测试使用的模拟后端
tests/          每个模块一份测试，另有依赖检查和跨模块联调测试
data/           随项目分发的合成样例
docs/           课程文件、团队方案与运行手册
```

**五个业务模块只依赖自己的代码和 core。** 单人开发时，各模块通过 [公共接口](cv_agent/core/contracts.py) 和 [轨迹格式](cv_agent/core/trace.py) 对接。跨模块的对象组装集中在 [app/wiring.py](cv_agent/app/wiring.py)，真实模型和提示词由 [app/live.py](cv_agent/app/live.py) 按需加载。

- 改 SAM、编号或裁剪，只需保持原图像素坐标、稳定候选 ID 和返回类型一致。
- 改 Qwen 通信逻辑，编辑 [qwen.py](cv_agent/language/qwen.py)。直接检测提示在 [direct.py](cv_agent/language/direct.py)，Agent 的三轮提示在 [prompts.py](cv_agent/agent/prompts.py)。
- [policy.py](cv_agent/agent/policy.py) 管理概念词检查、候选坐标和每轮上下文。[controller.py](cv_agent/agent/controller.py) 管理执行顺序、停止和调用预算。两组 Agent 通过 `predict_pair` 共享候选及核验决定。
- 改指标，只读取已保存的数据。推理模块拿不到真值。若必须改公共字段，同步更新对应的样例、读写逻辑和测试。

## 合并前联调

建议每个任务单开短分支，如 `feat/vision-nms`、`feat/data-vlm`、`feat/agent-review`。从最新 main 创建分支，经 Pull Request 合并。改动公共接口时同步更新样例和测试，并请使用该接口的组员一起复核。

```bash
ruff check .
ruff format --check .
python -m unittest discover -v
python -m cv_agent replay runs/team-01
python -m cv_agent compare data/demo_inputs.jsonl data/demo_truth.jsonl runs/team-01
```

[依赖检查](tests/test_boundaries.py) 会在临时目录中移除其他业务模块的影响，验证独立入口。完整模拟才会同时加载各组代码。正式对照使用 `run --method all`，单独运行的 Agent 结果不能拼成共享候选的消融实验。

[GitHub Actions 检查](.github/workflows/checks.yml) 在向 main 提交 Pull Request 或手动触发时运行。使用 Python 3.12 检查格式、模块依赖、单元测试和四组模拟，无需 GPU 或云端密钥。真实实验请使用已审核的提交和固定清单。

## 旧版迁移

原有六条根目录脚本命令继续可用。它们只转发调用，开发时请修改包内代码。旧版 JSONL 和运行目录可直接复算。开发脚本中原来的 Python 导入路径需要更新，例如 `from contracts import Sample` 改为 `from cv_agent.core.contracts import Sample`，`from agent.controller import Controller` 改为 `from cv_agent.agent.controller import Controller`。原 experiment.py 中的 run 在 app/wiring.py，批处理与单组运行在 app/runner.py。
