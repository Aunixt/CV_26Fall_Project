# Agent 与评估开发顺序

徐贤天负责 [Agent 策略](../cv_agent/agent/)、[离线评分](../cv_agent/evaluation/) 和 [实验集成](../cv_agent/app/)。第一步可以在本地完成，无需图片、GPU 或密钥。

## 1. 用六个手写场景检查决策与评分

从仓库根目录运行。重复回放时换一个新的输出目录，已有结果可以直接重复评分。

```bash
python -m unittest tests.test_agent tests.test_evaluation tests.test_agent_eval -v
python -m cv_agent replay runs/agent-eval-01 --fixtures examples/agent_eval
python -m cv_agent compare examples/agent_eval/inputs.jsonl examples/agent_eval/truth.jsonl runs/agent-eval-01
```

[样例目录](../examples/agent_eval/) 中的回复全部由人工指定，不能用来推断真实模型表现或评估提示词优劣。回放只读输入与回复，评分才读真值。

| 样本 | 要检查的行为 | 预期结果 |
| --- | --- | --- |
| empty | 没有候选，立即结束 | 1 次 VLM、1 次 SAM，无编号图 |
| filter | 核验足以排除一个误检 | 保留 c01，无需复核 |
| multi | 已确认的 c02 和待复核的 c01 共存 | 两组都应保留两个目标，按候选原顺序输出 |
| zoom-win | 两个基线均定位错误，裁剪组识别出正确候选 | 仅裁剪组全对 |
| zoom-loss | 原图复核正确，裁剪组删掉真目标 | 仅对照组全对 |
| miss | SAM 候选没有覆盖真目标 | 两组框数正确，位置均错 |

本例触发 4 次成对复核，裁剪赢 1 例、退步 1 例。两组总 F1 恰好一样。完整 Agent 相对核验前的候选少了 2 个误检，也损失了 1 个正确检测。

- `summary.json` 汇总四组指标、核验前的候选、复核率、胜负样本和实际用量。`exact` 只检查数量，`perfect_detection` 要求 IoU ≥ 0.5 一对一匹配后 FP 和 FN 均为零。
- `cases.jsonl` 按输入顺序给出各组 TP、FP、FN。按 `crop_outcome` 查裁剪胜负，按 `agent_rescue` 找两个基线都未全对而完整 Agent 全对的案例。两种标记分别回答不同问题。
- 用 `sample_id` 回查 `traces.jsonl` 的共享候选、待审 ID、复核指令和图片路径。旧版轨迹缺少指令，`review_instructions_checked` 只统计两组指令实际比对过的样本。路径检查无法验证图片内容，真实联调仍要看图。

新增样例时，三个文件使用同一 `sample_id`，每个样本分配一个唯一的虚拟图片路径。`responses.jsonl` 的 `sam` 按原始查询和规划后的概念分别返回像素框，依次编号 c01、c02 等。`direct` 使用 0 到 1000 的归一化坐标。`review_full` 对应原图与编号图，`review_crop` 额外带局部图。改动后同步更新[预期结果测试](../tests/test_agent_eval.py)。

## 2. 开发时对照两版策略

[pilot.json](../configs/pilot.json) 中的 `agent_policy` 默认选用 v2，仍在开发验证阶段。v1 保留原提示和编号列表。用同一组输入切换版本，两个版本都沿用三轮 VLM、三次工具调用的上限，SAM 计入工具次数。直接 VLM 和原始 SAM 基线不使用 Agent 模板。

```bash
python -m cv_agent run datasets/fixed/pilot/inputs.jsonl runs/preview --config configs/pilot.json --dry-run
python -m cv_agent replay runs/dev-v1 --fixtures examples/agent_eval --agent-policy v1
python -m cv_agent replay runs/dev-v2 --fixtures examples/agent_eval --agent-policy v2
python -m cv_agent compare examples/agent_eval/inputs.jsonl examples/agent_eval/truth.jsonl runs/dev-v2
```

`--dry-run` 可预览模板，不发请求。四组运行的 `config.json` 保存策略版本和模板，`traces.jsonl` 中 `instructions` 保存实际执行的规划和核验输入，两个分支的 `instruction` 保存复核输入。离线回放使用固定回复，两版预期给出相同结果。

| 阶段 | v2 的做法 | 调试时先看什么 |
| --- | --- | --- |
| Plan | 保留目标主体和复合名词，把关系、否定等条件留到核验。要求单行英文短语，最多 8 个词 | 对照原查询和 `prefix.prompt`。格式错误会在调用 SAM 前终止。主体选错、英文是否自然仍需人工看 |
| Verify | 输入原句、图像宽高与候选 ID 对应的原图像素框。先确定参照物和排序，只把有望看清的局部细节留给复核 | 检查无目标时能否全部拒绝，遮挡是否被误读成物品不存在，多人场景是否弄错属性归属 |
| Review | 仅允许判断待审编号，同时给出已保留框 `locked_keep` 供去重。关系和画面外信息回看原图，证据仍不足时拒绝 | 核对两组待审 ID 和文字相同，注意保守拒绝可能损失召回 |

例如 `multi` 样本的 c02 已通过核验。两组复核收到同一段数据，只能对 c01 作答。

```json
{"query":"people wearing hats","image_wh":[100,100],"candidates":{"c01":[10,10,40,90]},"locked_keep":{"c02":[60,10,90,90]}}
```

修改静态文本看 [prompts.py](../cv_agent/agent/prompts.py)，修改上下文与格式检查看 [policy.py](../cv_agent/agent/policy.py)。维持当前 JSON 输出字段和原框回填规则。模板或坐标输入变化后运行 `python -m unittest tests.test_agent tests.test_agent_eval tests.test_config tests.test_integration -v`。

## 3. 三条 pilot 先验证无裁剪流程

让蒋锦豪从开发集各取一条零、单、多目标样本，提供清单和 Qwen 结构化返回。让肖健用同一批输入提供 SAM 候选、编号图和裁剪图。先检查两个独立基线，再按[运行手册](Runbook.md)用 `--method agent_no_crop` 跑通规划、分割、核验与必要的复核。逐条对照概念词、候选 ID、原图像素框和停止原因。提前退出、错误响应和未触发的分支可用手写场景与单元测试补查。

## 4. 开发集先查漏检来源，再做裁剪消融

1. 先看 `candidate_only` 的召回率。目标在候选里就缺失时，检查规划提示和 SAM 阈值。当前 Agent 只能筛选已有候选。
2. `after_verify` 包含已接受和待复核的框。`stage_changes.verify` 比较它与全部候选，`review_crop` 和 `review_full` 分别比较两组最终结果与 `after_verify`。每一步重新做一对一匹配，`removed_fp` 与 `lost_tp` 是净变化。两条复核分支平行，不能相加。
3. 在相同开发集、模型和阈值下比较 v1 与 v2 的 F1、空集拒识率、多目标召回、复核率和输入 Token。v2 同时改变模板与上下文，单项收益需要再固定其他环节，每轮只改一个因素。若误删集中在复核阶段，先固定前两轮和候选，单改复核提示，记录救回和退步的样本编号。

用 `--method all` 从同一批候选分出两组，确认复核指令相同，只有完整组多看一张局部图。开发集若始终没有触发复核，按[团队方案](Team-Plan.md)提前确定是否将核验前后对照作为主消融。记录失败数、调用次数、耗时和费用。

## 5. 冻结后再跑测试集

按现行计划用 30 对开发样本调参，冻结提示词、模型版本、阈值、预算、代码提交和数据清单后，再跑 150 对测试样本。每次用同一次四组运行生成主表，保留救回、退步与候选漏检轨迹，按实测结果写结论。
