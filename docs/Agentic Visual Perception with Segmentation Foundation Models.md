# Agentic Visual Perception with Segmentation Foundation Models

**Responsible TA:** Sitong Wei

## Background

Open\-vocabulary segmentation, detection, and object counting are core visual perception tasks in computer vision\. Recent foundation models have advanced these problems from two complementary directions:

- **Foundation segmentation models \(SAM 3 \[1\]\)** produce pixel\-level masks and bounding boxes from text or geometric prompts, excelling at localizing common categories and handling large numbers of objects\. However, they lack complex semantic and logical reasoning, often generating false positives on implicit descriptions, negations, or spatial/functional constraints \(e\.g\., *"people using a phone without headphones"* or *"the rightmost bottle on the second shelf"*\)\. They are also sensitive to confidence thresholds and tend to miss or merge adjacent instances in crowded or small\-object scenes\.

- **Vision\-Language Models \(VLMs\)** excel at complex semantic understanding, attribute reasoning, and spatial relationship judgment, yet frequently suffer from localization drift, under\-/over\-counting, and numerical hallucination when asked to predict pixel\-accurate contours, tight bounding boxes, or large counts directly from a raw image\.

The **agentic vision paradigm** \(e\.g\., **SAM 3 Agent \[1\]**, **Counting Agent \[2\]**, **Visual Sketchpad \[3\]**, and **V\* \[4\]**\) combines both strengths: a VLM iteratively invokes SAM 3, zoom\-in cropping, and visual annotation tools in a closed loop—decomposing complex queries, overlaying numbered masks back onto the image for visual verification, filtering out false positives that violate constraints, zooming into crowded regions to recover missed small objects, or refining coarse boundaries with interactive point/box prompts\.

## Tasks

### Overview

Focusing on **open\-vocabulary visual perception** \(covering **segmentation, detection, and counting**\), this project asks you to systematically compare three paradigms on a fixed test set: **pure SAM 3 inference \(Task 1\)**, **direct zero\-shot VLM inference \(Task 2\)**, and a **tool\-augmented visual perception agent combining a VLM with SAM 3 \(Task 3\)**\.

**Codebase\.** You may reuse official inference code from [SAM 3](https://github.com/facebookresearch/sam3) \(including its `sam3_agent.ipynb` example\), and consult community agent skill implementations such as [sam3\-segmentation](https://github.com/lillyguisnet/sam3-segmentation) \[8\] or tiled counting pipelines such as [SAM3Count](https://github.com/Joan947/SAM3Count) \[7\]\. You should implement your own evaluation scripts, visual verification/cropping utilities, and agent workflow or `SKILL.md` design, and clearly distinguish reused code from your own implementation in the Codebase Usage Statement\.

**Data\.** Depending on your interest, you may focus on one task category or combine multiple categories to build your own fixed test set \(sampled from public benchmarks, optionally supplemented with a small number of self\-annotated photos\)\. Recommended public benchmarks and metrics include:

- **Referring / reasoning segmentation:** RefCOCO / RefCOCOg \[5\], ReasonSeg \[6\] \(recommended metrics: mIoU / cIoU\)\.

- **Fine\-grained conditional detection:** OmniLabel, D³, or multi\-target subsets of RefCOCO \(recommended metrics: Precision / Recall / F1 @ IoU=0\.5\)\.

- **Dense or conditional counting:** PixMo\-Count \[9\], FSC\-147 \[10\], CountBench, TallyQA \(recommended metrics: MAE / RMSE / Exact Match Accuracy\)\.

We recommend setting aside a small split for prompt and threshold tuning and keeping the remaining images as a fixed test set\. Save the sample list and ground\-truth annotations before running comparisons so that all three tasks use the **exact same test set**, and record average runtime per image and API cost alongside accuracy\.

**Hardware notes\.** Running **SAM 3** \(848M parameters\) in half precision requires roughly **8–16 GB of GPU memory** \(running smoothly on a single 24 GB GPU\)\. For the VLM, you may use either closed\-source models \(e\.g\., GPT\-6\.3 Astra\) or open\-weight VLMs \(e\.g\., Qwen\-VL\); we recommend keeping the underlying VLM consistent between Tasks 2 and 3 for a fair comparison\.

### Task 1\. SAM 3 Baseline

Build a direct baseline using **SAM 3 \[1\]** \(text\-prompted concept segmentation\), deriving task outputs directly from single\-pass predicted instance masks \(masks for segmentation, bounding boxes derived from masks for detection, and instance counts for counting\)\.

**Inference and threshold sensitivity**

- Define a consistent text\-prompt rule for each query \(e\.g\., passing the raw query directly or extracting the target noun phrase\)\.

- Experiment with different confidence/NMS threshold settings to observe the precision–recall \(or counting error\) trade\-off, then freeze one configuration for test evaluation\.

**Failure mode categorization**

- Categorize typical failure modes of standalone SAM 3—such as false positives ignoring attribute, negation, or spatial constraints; missed small targets or merged adjacent masks in dense scenes; and cross\-scene threshold sensitivity\.

**What to report**

- Model version, text\-prompting rules, and the final frozen configuration\.

- Quantitative results table on the test set, average inference time per image, and peak GPU memory\.

- Mask visualizations of representative success and failure cases\.

### Task 2\. Direct VLM Baseline

Evaluate your chosen VLM directly on the same fixed test set without invoking any external vision tools\.

**Zero\-shot evaluation**

- Feed the raw image and task instruction directly to the VLM and enforce a structured output format \(an integer for counting, normalized bounding boxes `[x1, y1, x2, y2]` for detection, and bounding boxes or coarse polygons as a localization reference for segmentation\)\.

**Comparison with Task 1**

- Compare Task 1 and Task 2: analyze which scenarios the VLM clearly outperforms standalone SAM 3 \(e\.g\., complex semantic filtering and implicit reasoning\) and where direct VLM perception falls behind SAM 3 \(e\.g\., pixel\-accurate boundaries, under\-/over\-counting in dense scenes, and coordinate drift\)\.

**What to report**

- VLM model/API version, prompt template, decoding parameters, and output parsing rules\.

- Quantitative metrics on the test set, average latency, and API token/cost statistics\.

- A comparative analysis against Task 1 summarizing the complementary weaknesses of the two single\-model baselines in semantic reasoning versus spatial precision\.

### Task 3\. Tool\-Augmented Visual Perception Agent \(Agent \+ SAM 3\)

Build a closed\-loop visual perception agent that combines a VLM with SAM 3 to address the bottlenecks observed in Tasks 1 and 2\. You may choose either of the following implementation paths:

- **Path A — Self\-built lightweight mini\-agent:** use the same affordable VLM API as in Task 2 \(e\.g\., Qwen\-VL\) to write a clean tool\-calling loop in Python \(e\.g\., ReAct\-style\), implementing prompt/skill loading, tool execution, multimodal image feedback, context management, and step\-budget control yourself \(outperforming commercial coding agents is not expected\)\.

- **Path B — Coding agent \+ custom tools \& skill:** build on an existing coding agent \(e\.g\., Codex or Claude Code\) by wrapping your own SAM 3 CLI toolset and writing a structured `SKILL.md` workflow \(if the underlying VLM differs from Task 2, we recommend adding a no\-tool baseline with that same model for a fair comparison\)\.

**Tooling and closed\-loop workflow design**

- Expose your Task 1 SAM 3 pipeline as a callable tool for the agent, and design visual utilities, feedback mechanisms, or workflows \(such as `SKILL.md`\) targeting the bottlenecks observed in Tasks 1 and 2\.

- **Example design direction** \(the following is only one possible approach; you are strongly encouraged to explore other ideas tailored to your tasks, such as integrating additional lightweight vision models, image enhancement, multi\-candidate ensembling/rollback strategies, or custom interactive tools\):

    - **Numbered mask overlay verification \(Visual Sketchpad \[3\]\):** draw indexed candidate masks/boxes \(`#1, #2, ...`\) back onto the image for the VLM to inspect, filter out false positives violating attribute or spatial constraints, and spot missed regions\.

    - **Adaptive crop \& zoom\-in with deduplication \[4, 7, 8\]:** run overlapping close\-up crops on crowded or small\-object regions, then map local masks back to image coordinates and deduplicate overlapping proposals \(e\.g\., via mask IoU / NMS\)\.

    - **Query decomposition and iterative refinement \[1, 2\]:** decompose complex queries into coarse candidate retrieval, local crop verification, and boundary refinement via point/box prompts or adjusted thresholds, paired with clear stopping criteria and a step budget\.

**Controlled evaluation and ablation**

- Run your agent across the entire test set under a fixed maximum step/tool\-call budget\.

- Conduct at least **one controlled ablation** isolating the contribution of a key tool or skill/harness design choice \(e\.g\., with vs\. without numbered visual verification overlays, with vs\. without crop/zoom\-in, or free\-form tool access vs\. a structured `SKILL.md` workflow\)\.

**What to report**

- System architecture diagram, tool interface definitions, `SKILL.md`/prompt design, and budget/stopping policies\.

- A unified comparison table covering **Task 1 \(SAM 3\)**, **Task 2 \(Direct VLM\)**, **Task 3 \(Agent \+ SAM 3\)**, and your **ablation variant\(s\)**, reporting accuracy metrics, average tool calls, per\-image runtime, and API cost\.

- **Representative success trajectories** \(cases where both Task 1 and Task 2 failed, but the agent succeeded through multi\-step tool use\), accompanied by intermediate overlays/crops and step\-by\-step decision analysis\.

- A discussion of accuracy–cost–latency trade\-offs and remaining unsolved failure modes\.

## References

1. Carion, N\. et al\. *SAM 3: Segment Anything with Concepts*\. arXiv:2511\.16719, 2025\. [Paper](https://arxiv.org/abs/2511.16719) · [Official codebase](https://github.com/facebookresearch/sam3)

2. Amini\-Naieni, N\. and Kajić, I\. *Agentic Text\-Guided Object Counting and Detection*\. arXiv:2612\.13047, 2026\. [Paper](https://arxiv.org/abs/2612.13047)

3. Hu, Y\. et al\. *Visual Sketchpad: Sketching as a Visual Chain of Thought for Multimodal Language Models*\. NeurIPS 2024\. [Paper](https://arxiv.org/abs/2406.09403)

4. Wu, P\. and Xie, S\. *V\*: Guided Visual Search as a Core Mechanism in Multimodal LLMs*\. CVPR 2024\. [Paper](https://arxiv.org/abs/2312.14135)

5. Kazemzadeh, S\. et al\. *ReferItGame: Referring to Objects in Photographs of Natural Scenes* \(RefCOCO\)\. EMNLP 2014\. [Paper](https://aclanthology.org/D14-1086/)

6. Lai, X\. et al\. *LISA: Reasoning Segmentation via Large Language Model* \(ReasonSeg\)\. CVPR 2024\. [Paper](https://arxiv.org/abs/2308.00692)

7. Owusu, J\. K\. and Sheshappanavar, S\. V\. *SAM3Count: Zero\-Shot Open Vocabulary Counting in Images and Videos*\. CVPRW 2026\. [Codebase](https://github.com/Joan947/SAM3Count)

8. Guisnet, L\. *sam3\-segmentation: Agent skill for SAM 3 segmentation and counting*\. 2026\. [Codebase](https://github.com/lillyguisnet/sam3-segmentation)

9. Deitke, M\. et al\. *Molmo and PixMo: Open Weights and Open Data for State\-of\-the\-Art Vision\-Language Models*\. CVPR 2025\. [Paper](https://arxiv.org/abs/2409.17146)

10. Ranjan, V\. et al\. *Learning To Count Everything* \(FSC\-147\)\. CVPR 2021\. [Paper](https://arxiv.org/abs/2104.08391)

