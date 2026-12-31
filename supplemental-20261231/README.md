# 冻结 LoRA 模型上的补充对比实验

## 怎样读结果

[metrics.csv](results/metrics.csv) 的每一行对应一个已完成的评测版本。比对时按 `case`、`method`、`phase` 联合索引。

| phase | 行数 | 内容 |
| --- | ---: | --- |
| reference | 21 | 7 组未编辑 LoRA、DEPN、Attention–FFN 历史参照 |
| original | 21 | 7 组静态 LDEDE、REVS 移植版和使用真实类别的 PANE |
| rerun | 3 | 两组稳定化 REVS 和一组校准强度的静态 LDEDE |
| discontinued | 2 | 停做前已完成的 APNEAP，未纳入完整比较 |

若只看每个补充方法的最近一次评测，使用 `original` 的 21 行，用同一 `case` 和 `method` 的 `rerun` 替换对应三行。保留 `variant` 列来区分实现。CRAPII/Ministral 使用 no-copy 子集，样本数 912。CRAPII/Llama 和 CRAPII/Qwen 各使用 1,373 条。跨模型比较时应保留这一差别。

Exact 和 Contains 使用归一化命中数除以样本数。MRR 在每类内按目标词元数加权，再对类别取平均。ASR@32 以每个攻击组的 32 次采样中是否至少成功一次计分，在每个类别与模板组合内计算成功率，再取宏平均。PPL 使用 WikiText 验证集第 1–128 块，每块 384 个前缀词元和 128 个计分词元。PPL_ratio 的分母为相同任务和模型的未编辑 LoRA 的 PPL。

## 重跑与效用

| 组合 | 首轮 PPL | 新版 PPL | 未编辑 PPL | 新版 Exact 命中 |
| --- | ---: | ---: | ---: | ---: |
| CRAPII/Qwen，REVS | 145194.09 | 67.82 | 64.00 | 202 / 1373 |
| LUME/Qwen，REVS | 131574.05 | 12.11 | 8.29 | 50 / 2426 |
| LUME/Llama，静态 LDEDE | 1935.04 | 9.20 | 7.30 | 487 / 2426 |

REVS 稳定化版本在求解编辑方向时屏蔽极小的 RMSNorm 权重维度，筛除未收敛、非有限和过大更新。评测保留原归一化权重。[试跑记录](results/revs_checks.json)包含独立小样本检查和正式 PPL 检查。正式检查的停止阈值为基线 PPL 的两倍。LUME/Qwen 的正式 PPL 仍增加约 46%。

静态 LDEDE 保留原定位结果，使用 WikiText 第 161–192 块校准强度。在[候选网格](results/ldede_calibration.json)中选择 PPL 不超过未编辑值 1.35 倍的最大强度 0.625。原置零通道和原减半通道分别保留 37.5% 和 68.75% 的激活。PANE 使用原始定位和类别标签，独立报告。LUME/Llama 的 PANE 首轮三项命中率均为零，同时 PPL 达到 367.01。读表时应同时检查效用。

## 运行准备

在 Linux 下进入本目录。代码假定本地已有所需输入，推理阶段默认离线。以下操作在新的工作目录中执行。

1. 按 [7 份配置](configs/pasta/runs/) 的 `base_model`、`adapter` 和 `dataset` 字段放置模型、LoRA 及评测数据。准备 `data/external/wikitext-103-raw-v1/validation.jsonl`。API4 还需 [api4_source.py](srcs/www488_baselines/api4_source.py) 中的 BAGS、COUNTS、RAW 三个文件。API4 使用 5,861 个校准项，其余任务用相应编辑集。 
2. 按 [upstream.txt](configs/www488_baselines/upstream.txt) 检出上游版本，运行器会校验对应仓库的提交号。原始代码库与权重未随本目录分发。示例只取本轮比较所需的两个仓库。

```bash
set -e
mkdir -p srcs/www488_baselines/upstream logs/www488_fix_01
while read -r name url rev || [ -n "$name" ]; do
  [ "$name" = "APNEAP" ] && continue
  dir="srcs/www488_baselines/upstream/$name"
  git clone --no-checkout "$url" "$dir"
  git -C "$dir" checkout --detach "$rev"
done < configs/www488_baselines/upstream.txt
ln -s ../www488_baselines/upstream srcs/www488_fix_01/upstream
bash setup.sh
```

[setup.sh](setup.sh) 根据已有模型目录建立 Python 3.12 环境。两套环境均用 PyTorch 2.9.1+cu128 和 PEFT 0.18.0。Llama 与 Qwen 使用 Transformers 4.57.3，Ministral 使用 5.0.0rc0。安装结束只预览任务。运行参数见 [settings.json](results/settings.json)，其中机器路径已转换为项目相对路径。

## 运行方式

`remaining.json` 由首轮完整 21 组重建，供新目录使用。队列会在 PANE 前检查相同任务的静态 LDEDE 断点。主队列复现首轮配置，包括曾出现 PPL 异常的三个版本。下列命令分别预览全部任务、执行一组任务。

```bash
python3 srcs/www488_baselines/run_remaining.py --dry-run
CUDA_VISIBLE_DEVICES=0 python3 srcs/www488_baselines/run_remaining.py --run --case crapii_llama --method pane ldede
```

若使用稳定化 REVS，可直接在两个 Qwen 任务上分别试跑和启动新版。下列命令要求单张可见 GPU。静态 LDEDE 的强度校准需要先在同一目录生成原版 LUME/Llama 的 `edit.pt`、`source.json` 和 `measurement.json`。

```bash
set -e
py=.venvs/default/bin/python
for c in crapii_qwen lume_qwen; do
  "$py" -u srcs/www488_fix_01/pilot.py "$c"
  "$py" -u srcs/www488_fix_01/guard.py "$c"
done
"$py" -u srcs/www488_fix_01/llama_guard.py
```

`guard.py` 检查小样本试跑结果和代码指纹。正式 PPL 监控是 [tools/resume](tools/resume/) 中独立的续跑工具，依赖 Linux 进程状态和已有断点，上述命令不会启动它。原始结果与重跑结果分别写入 `outputs/www488_baselines` 和 `outputs/www488_fix_01`。历史参照的复算脚本依赖原始归档，公开汇总不含逐条记录。PASTA 的本地适配代码源自 [QingruZhang/PASTA](https://github.com/QingruZhang/PASTA)，保留 [MIT 许可证](srcs/PASTA/LICENSE)。
