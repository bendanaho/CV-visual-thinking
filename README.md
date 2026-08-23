# nankai-CV-visual-thinking

南开大学 Visual Thinking 复现任务（杨巨峰老师任务书）的代码与实验结果仓库。

**项目一句话**：多模态大模型面对高分辨率图像会"看不清"。路线 A（TreeVGR）把"主动放大关键区域"训练进模型权重；路线 B（ECP）在模型外搭两阶段流程（先定位、后裁剪放大再作答）。本仓库复现两者并将二者结合，在 HR-Bench / V*Bench / TreeBench 上做定量实验与可视化验证。

## 目录结构

```
├── README.md
├── code/
│   ├── ecp/             ECP 管道本体（ecp_*.py）+ 全部实验配方（run_*.sh）
│   ├── treevgr/         TreeVGR 推理/判分/smoke 脚本
│   ├── analysis/        诊断、坐标修正、失败分析、统计检验脚本
│   └── *.sh             环境安装与数据下载
├── results/             全部实验批次：*_r0/r1.jsonl（原始输出）→ *_scored.csv（逐题判分）→ *_scored_summary.json（汇总）
│   ├── demo/            真实场景演示（超市货架实拍图，①②③④ 四臂 + 放开版）
│   └── viz_cases/       可视化验证案例素材
└── docs/                汇报文稿、任务书、汇报 PPT、真实场景图片说明
```

## 环境

- Python 3.9 + conda 环境 `vlmeval`（PyTorch / transformers / VLMEvalKit），安装见 `code/setup_env.sh`
- 双卡 RTX 3090（AutoDL），所有 run 脚本按 `--shard r --nshard 2` 双卡并行
- 权重（不进库，自行下载）：[Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)、[TreeVGR-7B](https://github.com/TreeVGR/TreeVGR)
- 数据：`code/download_data.sh`（HR-Bench 4K/8K、V*Bench、TreeBench）

## 判分与统计口径

- 判分：VLMEvalKit 规则抽取；失败样本交 DeepSeek 裁判（盲于模型身份）。ECP 第一阶段定位失败的行，第二阶段退化为仅用全图作答（§六起生效的框架级兜底；§五忠实复现不打兜底）。
- 显著性：以题为独立单位（200 题 × 4 轮选项轮转）的聚类 McNemar 检验（Durkalski 2003）+ 按题聚类自助法 95% CI，脚本见 `code/analysis/mcnemar.py`、`w_ci.py`。**不用行级检验**（800 行内部相关，会把 p 值低估 4~40 倍）。

## 表格 ↔ 数据 ↔ 配方 映射表

### §四 路线A - TreeVGR 复现

| 报告数字 | 结果文件 | 产生方式 |
|---|---|---|
| TreeBench 49.38 / 43.41 | `results/treevgr_treebench_full/` | TreeVGR 官方仓库评测脚本（VLMEvalKit） |
| V*Bench 85.86 | `results/treevgr_vstarbench/` + `rejudge/tree_vstar_rejudged.csv` | `code/treevgr/inference_vstar_local.py` → `score_vstar.py` |
| HR-Bench 76.5 / 73.0 | `results/treevgr_hrbench/` + `rejudge/tree_hr*_rejudged.csv` | VLMEvalKit 推理 → 统一判分 |
| 基座 Qwen2.5：V* 75.39、HR 68.875 / 64.75（重判后） | `results/qwen_base_vstarbench/`、`qwen_base_hrbench/` + `rejudge/base_*_rejudged.csv` | 同上管线，模型换基座 |

### §五 路线B - ECP 复现

| 报告数字 | 结果文件 | 配方 |
|---|---|---|
| 论文口径复现（Qwen2）：4K 57.75→67.88、8K 54.88→65.25 | `results/ecp_repro/` | `code/ecp/run_repro.sh` |
| 单阶段基线 (b) 2240：63.12 / 56.50 | `results/ecp_abl/hr4K_tok2240_*`、`hr8K_tok2240_*` | `code/ecp/run_tok2240.sh` |
| 底座更换 Qwen2.5（坐标修正前）：67.25 / 54.13 | `results/ecp/` | `code/ecp/run_ecp.sh` |
| **坐标修正后**：71.75 / 63.25（含兜底 72.75 / 64.12） | `results/ecp_fix/` | `analysis/fix_points.py` 重解析 + `run_fix4k.sh` / `run_fix8k.sh` |
| 视觉 token 预算扫描（960→16384） | `results/ecp_abl/` | `run_ablation.sh`、`run_abl8k.sh` |
| 窗口口径对比（论文固定 1024² vs 仓库 ratio=0.25） | `results/ecp_fixwin/` | `run_fixwin.sh` |
| Qwen2.5 原生分辨率裸跑：68.25 / 64.5 | `results/qwen_base_hrbench/` | VLMEvalKit |

### §六 TreeVGR + ECP 结合

| 报告数字 | 结果文件 | 配方 |
|---|---|---|
| 提示词风格 smoke test（50 题） | `results/tree_smoke/` | `code/treevgr/smoke_*.py`、`code/ecp→treevgr/smoke_tree.py` |
| 步骤0：坐标系与取框规则确定 | `results/step0/` | `analysis/step0_probe.py` |
| W 系列（W0–W3′）：W2=75.88 等 | `results/tree_w/` | `run_w.sh`、`run_w2fix.sh`、`run_w3p.sh`、`run_w0fb.sh`、`run_w2fb.sh` |
| W 系列 @ T2（3500+1280）：W1t2=75.63、W3t2=76.75；W0/W2 由 scan_t2 的 t2_2/t2_4 兼任 | `results/tree_w_t2/` | `run_w_t2.sh` |
| T1 档（960+1280 / 裸跑 2240） | ① `ecp_abl/hr4K_q25tok2240_*` ② `ecp_fix/hr4K_fixFB_*` ③ `scan_t1/t1_c_*` ④ `tree_w/W2fixFB_*` | 见各格对应配方 |
| T2 / T3 档（3500 / 7000） | `results/scan_t2/`、`results/scan_t3/` | `run_scan_t2.sh`、`run_scan_t3.sh` |
| T1-c 零假设对照（960+5120） | `results/scan_rest/t1c_*` | `run_t1c.sh` |
| 8K 档与 crop 修复点（960+3100） | `results/scan_rest/r8k_*`、`r8k_fix_*` | `run_scan_rest.sh` |

### §七 可视化验证与真实场景

| 内容 | 结果文件 | 说明 |
|---|---|---|
| 测试集案例（6 例，HR-4K T1 档） | 各案例原始输出在 `results/tree_w/` 等批次中按题号检索；图片素材 `results/viz_cases/` | 按"底座救回 / 框架救回 / 全对 / 全错"类型取样，不做挑拣 |
| 真实场景样例（超市货架 4000×5333，两道题 × 四臂 + 放开版） | `results/demo/`（demo_1~4 + demo_4free + demo_s1_fixed） | 题面生成 `code/demo/gen_demo_tsv.py`；图片来源与许可见 `docs/demo_真实场景说明.md` |

## 如何核查报告里的一个数字

四步（详见学习笔记《实验数据整理与溯源》）：

1. 在上表找到该数字所在格 → 确定结果文件；
2. 读 `*_scored_summary.json` 得脚本汇总值；
3. 对 `*_scored.csv` 的 `hit` 列分组求均值独立重算（Overall=全表均值；FSP/FCP=按 `category` 分组；题号=`index//4`）；
4. 两者一致且 n=800，与表格比对（表格四舍五入，Δ 由未舍入值计算）。
