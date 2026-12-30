# 安装、运行与复现

[返回项目首页](../README.md) · [三人计划与接口](Team-Plan.md) · [题目](Agentic%20Visual%20Perception%20with%20Segmentation%20Foundation%20Models.md) · [课程要求](Computer%20Vision%2026Fall%20Projects.md)

**目前只完成离线验证。** D³ 转换、SAM 3、Qwen 适配代码还需在真实数据、权重和授权云端 API 上验证。所有命令在项目根目录执行。运行 `python -m cv_agent --help` 查看入口，下面的模拟命令不会发起网络请求。

## 先在每个人的电脑上跑通

纯协议和模拟只需 Python 3.10+。安装 Pillow 后可再测掩码、像素裁剪与合成图数据导出，实测 Python 3.12 + Pillow 13。用 `python -c "import sys;print(sys.executable)"` 确认终端和 IDE 指向同一个环境。

在独立环境执行 `python -m pip install -e ".[dev,vision]"` 后，`cv-agent` 等价于 `python -m cv_agent`。打包配置遵循 [setuptools 项目配置](https://setuptools.pypa.io/en/latest/userguide/quickstart.html)。只安装 wheel 时，先在空工作目录运行 `cv-agent demo` 生成本地 data/ 样例，之后再运行批量 replay。不要在已有自定义 demo 文件的目录重复生成。

### 参数和版本管理

共享预设使用 JSON，保留 Python 3.10 的标准库离线能力。下方命令中的路径、版本标记、权重均需按实际环境填写。加入 `--dry-run` 只预览参数，省略它会实际执行。显式 CLI 参数覆盖同名预设。预设只接受项目定义的字段，不接受 API Key、端点或上传授权。

每次运行都使用新目录。config.json 中的 source 记录 Python 版本、本仓库提交号与工作区是否有未提交修改。未从 Git 工作副本运行时，提交号可为 null。正式汇报请保留干净的代码提交、实际版本标签、冻结预设、SAM 3 代码和权重版本、数据清单摘要，并另存执行环境的依赖清单。不要提交真实图片、权重、账单或 API 凭据。

```bash
python -m unittest discover -v
python -m cv_agent evaluate data/demo_inputs.jsonl data/demo_truth.jsonl data/demo_pred.jsonl
python -m cv_agent replay
python -m cv_agent replay runs/my-smoke-01
python -m cv_agent compare data/demo_inputs.jsonl data/demo_truth.jsonl runs/my-smoke-01
```

- Pillow 未安装时会跳过三项图像读写测试。安装像素工具可执行 `python -m pip install -r requirements-vision.txt`。
- 单独评分使用四个手工构造样本，应得 TP 3、FP 3、FN 1、F1 0.60、MAE 0.50。`python -m cv_agent demo` 会重建 data/demo_*，单元测试只写临时目录。
- replay 无参数时打印一次配对复核。给新目录时生成四组脚本预测、轨迹和失败清单。模拟路径不指向真实图片，模拟预测与上面的手工框不同，四行 F1 为 0 属预期。重复运行请换新的运行目录，防止误覆盖。
- compare 用输入、真值、保存的预测和轨迹复算，在运行目录生成汇总 summary.json 与逐样本诊断 cases.jsonl。用[六个手写场景](Agent-Eval.md)可检查裁剪胜负和漏检。标记为 simulation 的运行仅用于程序验证。

## 三人各自的第一项交付

| 人员 | 入口与任务 | 建议的联调标准 |
| --- | --- | --- |
| 肖健 | [SAM 后端](../cv_agent/vision/sam3_backend.py)、[视图](../cv_agent/vision/tools.py)、[原描述基线](../cv_agent/vision/baseline.py) | 同一批开发样本的 mask、框、编号图、裁剪图和峰值显存。手查边界与编号 |
| 蒋锦豪 | [D³ 转换](../cv_agent/dataset/d3.py)、[Qwen 客户端](../cv_agent/language/qwen.py)、[直接基线](../cv_agent/language/direct.py) | 零、单、多目标各一对，原图尺寸、真值和预测可对齐，核对一次 Token 和实际账单 |
| 徐贤天 | [契约](../cv_agent/core/contracts.py)、[Agent 提示](../cv_agent/agent/prompts.py)、[控制器](../cv_agent/agent/controller.py)、[调度](../cv_agent/app/runner.py)、[统一对照](../cv_agent/evaluation/compare.py) | 先用模拟验证提前结束、复核、错误与费用，再接两位组员的同一组样本 |

### B · 准备开发集与测试集

从 [D³ 官方仓库](https://github.com/shikras/d-cube) 按说明准备图像、可信的原始 PKL 标注和 d_cube 工具包，另需 Pillow。工具包加载 pickle，只使用可信来源。参考 [组内描述文档](https://github.com/shikras/d-cube/blob/main/doc.md) 和 [实际标注读取逻辑](https://github.com/shikras/d-cube/blob/main/d_cube/d3.py)。示例中的版本号需换成实际版本或下载日期。

```bash
python -m cv_agent prepare datasets/images datasets/annotations datasets/fixed --version D3_VERSION --config configs/d3.json
```

只生成一次 fixed。**fixed/pilot 是从 fixed/dev 抽出的三对联调样本**，零、单、多目标各一对。默认合计开发 30 对、测试 150 对，联调样本已计入开发集。样本配额是组内提案。若不足会报错，调整前先查看跳过图片的原因。每次导出会检查图像是否可读及宽高，完整数据可能耗时。

- 输入来自图片所属组的 inner_sent_id，用 raw_sent 作为查询。按图内实例 ID 去重，匹配 sent_id，接受平铺或单层嵌套 xywh。否定词与零目标分别统计。人工核对无标注图、群体标注及漏标风险。
- 同一划分的每张图仅出现一次，路径以项目根目录为基准。两份清单和 split_metadata.json 放在各自的 dev/、test/ 下。冻结后原样传递，换行转换也会改变摘要。推理只读取 inputs 和清单摘要，评估时校验 truth。摘要不覆盖图像字节，三人需使用同版原图。

### A · 只跑本地 SAM 3

按 [官方安装和权重说明](https://github.com/facebookresearch/sam3#installation) 单独准备 GPU 环境。官方列出 Python 3.12+、PyTorch 2.7+、CUDA 12.6+，本适配器使用支持 BF16 的 CUDA GPU。使用获准访问的 SAM 3 图像权重、相应版本的 sam3 和 Pillow。只加载本地 checkpoint。替换示例路径和版本标记。

```bash
python -m cv_agent run datasets/fixed/pilot/inputs.jsonl runs/pilot-sam --config configs/pilot.json --method sam_raw --checkpoint weights/sam3.pt --revision PROJECT_AND_SAM_VERSION
python -m cv_agent evaluate datasets/fixed/pilot/inputs.jsonl datasets/fixed/pilot/truth.jsonl runs/pilot-sam/predictions.jsonl
```

该命令不需要 API Key。用开发集比较置信度 0.2、0.4、0.6 与 NMS 0.5、0.7 的六种组合，每组换运行目录。官方 [图像处理器](https://github.com/facebookresearch/sam3/blob/main/sam3/model/sam3_image_processor.py) 内做置信过滤，本地从掩码取半开外接框并做一次按分数排序的框 NMS。核查所安装版本的输出形状和去重行为。保存 mask 文件用于案例分析，导出时间包含在单图时延中。

### B · 单独试跑直接 VLM

仅在获准把相应图片上传给服务商并确认费用后执行。设置环境变量 DASHSCOPE_API_KEY 与 QWEN_ENDPOINT，后者为所在工作空间完整的 HTTPS 地址，结尾是 /chat/completions。核对 [百炼视觉接口](https://help.aliyun.com/zh/model-studio/qwen-vl-compatible-with-openai) 和 [模型设置](https://help.aliyun.com/zh/model-studio/vision)。只使用可信的清单和端点。下例会发送清单中的所有图片，不需要 GPU。

```bash
python -m cv_agent run datasets/fixed/pilot/inputs.jsonl runs/pilot-direct --config configs/pilot.json --method direct --revision PROJECT_VERSION --allow-upload
python -m cv_agent evaluate datasets/fixed/pilot/inputs.jsonl datasets/fixed/pilot/truth.jsonl runs/pilot-direct/predictions.jsonl
```

客户端只发送当前轮图片和任务文本，不自动重试。提示要求 JSON 与 0–1000 的 xyxy，必须先用非方形开发图画回核对。遇到版本坐标约定不符，统一修改提示与解码。解析失败记为 error，合法空框记为 ok。Token 读取服务端 usage，未核实的价格返回 null。真实汇报前按运行日期、区域、模型的价格阶梯和实际账单补费用，不能把 null 当成 0。

### C · 共用候选跑四组

若要单独调试 Agent，可在下面的推理命令中使用 pilot 清单，指定新目录并将方法改成 `--method agent` 或 `--method agent_no_crop`。只跑单组会生成独立预测，四组运行才保存配对轨迹。

在开发集联调成功后再冻结阈值、提示、模型快照及预算。按 pilot.json 的结构把确定的参数另存为 configs/frozen.json 并提交。当前没有真实开发集结果，因此未预填正式配置。在测试集上运行一次统一调度，避免重复付费。

```bash
python -m cv_agent run datasets/fixed/test/inputs.jsonl runs/test-v1 --config configs/frozen.json --method all --checkpoint weights/sam3.pt --revision PROJECT_AND_SAM_VERSION --allow-upload
python -m cv_agent compare datasets/fixed/test/inputs.jsonl datasets/fixed/test/truth.jsonl runs/test-v1
```

- sam_raw、direct、agent、agent_no_crop 各存一份 predictions.jsonl。两条 Agent 路线共享 plan、segment、overlay、verify，只有 uncertain 非空才分别 review。裁剪区域为疑难框并集四侧各扩 15%，裁到图像边界后放大两倍，编号不变。每条路线最多 3 次 VLM、3 次工具，SAM 算一次工具。候选阶段只能删框，补检未实现。
- traces.jsonl 保存原图路径、候选、编号图、首次核验结果及复核图片和决定。`Prefix.from_dict(row["prefix"])` 可恢复阶段状态。真实调用 finish 会重新复核并计费。只需分析旧结果时用 compare。views/ 保存视图与裁剪区域，masks/ 保存二值掩码，gpu_peaks.json 记录每次 SAM 显存峰值，config.json 记录配置和清单摘要。
- 主表按 IoU ≥ 0.5 最大基数匹配后汇总 micro-P/R/F1。exact 表示框数完全相等，perfect_detection 表示该图没有 FP 和 FN。summary.json 另列核验前候选、减少的 FP、损失的 TP、复核 ID、裁剪纠错与退化，以及两基线均失败且完整组全对的样本 ID。成功轨迹仍需人工检查可见证据。
- 各方法的平均用量包含共同步骤。physical_usage 只计一次共享部分，不含其他运行和预热。GPU 加载不计入推理时间，当前入口未自动预热。正式比较前统一预热并记录，单独核对重试、解析失败率、计费与推理环境。
- 四组缺样本、有错误、清单不一致或轨迹与预测对不上时，拒绝生成新成绩。查 failures.jsonl 和 stop_reason。修复后保留原运行与失败成本，另起目录复跑。未实现自动续跑、合并重试、云账单核销或自动生成失败分析。不要把密钥、原图、权重、开发日志或带有隐私的轨迹提交到仓库。

## 提交前

[阶段报告 PDF](../output/pdf/Agentic-Milestone.pdf) 和 [可编辑稿](Milestone.md) 供三人核对。Windows 有微软雅黑和 ReportLab 时可用 `python docs/build_milestone.py` 按现有两页结构重新导出。12 月 31 日为阶段截止日，具体时间以平台为准。

1 月 19 日提交 CVPR 2026 模板的实名 PDF 和单独 ZIP。正文最多 6 页，参考文献前加入作者贡献、AI 使用、代码复用三项声明。ZIP 必含可复现代码和 README。记录确切的软件、模型、提示和版本。区分官方 SAM 3 推理、D³ 工具、云服务与本组的控制器、视觉工具和评分代码，按实际采用情况披露 GPT/Codex 参与方案、代码、调试和文稿的部分。
