# ECE C247A Final Project — 实验手册

截止：**2026-12-07 23:59 PST**。被试 #89335547，指标 CER（越低越好）。

本 repo 在 `Calvin-Pang/emg2qwerty` baseline 上加了：

| 位置 | 内容 |
|---|---|
| `emg2qwerty/encoders.py` | RNN / LSTM / GRU（单/双向）、TDS+RNN 混合、Transformer、Conformer |
| `emg2qwerty/lightning.py` | `EMGCTCModule`（通用 前端→encoder→CTC）；长序列分块推理；数据量开关 |
| `emg2qwerty/transforms.py` | 通道 mask、降采样、增益/噪声/通道 dropout/时间拉伸增强 |
| `config/model/*.yaml` | `tds_conv_ctc`(baseline) `rnn` `gru` `lstm` `lstm_uni` `tds_lstm` `tds_gru` `transformer` `conformer` |
| `config/transforms/project.yaml` | 默认与 baseline 完全相同，所有新开关默认是恒等 |
| `experiments/0*.sh` | 每个研究方向一个脚本 |
| `scripts/collect_results.py` / `plot_results.py` | 汇总成 CSV + LaTeX 表 + 报告用图 |
| `report/` | NeurIPS 2024 模板（`[final]`），Methods 已写，Results/Discussion 留 TODO |

## 1. 环境与数据

```bash
pip install -r requirements.txt          # Colab / GCP GPU 机器
```

数据：从 handout 里的 UCLA Box 链接下载被试 89335547 的 `.hdf5`，全部放进 `data/`（文件名需与 `config/user/single_user.yaml` 一致，共 18 个）。

本地没有 GPU 时可以先用合成数据冒烟测试（结果无意义，只验证流程）：

```bash
python scripts/make_fake_data.py --out data_fake --seconds 30
EPOCHS=1 ACCEL=cpu NUM_WORKERS=0 BATCH=4 DATA_ROOT=$PWD/data_fake \
  EXTRA="+trainer.limit_train_batches=2 +trainer.limit_val_batches=2" \
  MODELS="tds_conv_ctc lstm" bash experiments/01_arch.sh
```

## 2. 跑实验

所有脚本都读这些环境变量：`EPOCHS`(默认 40) `SEEDS`(默认 "1501") `ACCEL` `NUM_WORKERS` `BATCH` `DATA_ROOT` `DRY=1`(只打印命令) `EXTRA`(附加 hydra override)。

| 脚本 | 方向 | 训练次数 | 说明 |
|---|---|---|---|
| `01_arch.sh` | (a) 必做 | 9 | `MODELS="lstm gru"` 可只跑子集 |
| `02_augment.sh` | (b) | 10 | `MODEL=<01 里最好的>` |
| `03_channels.sh` | (c) | 7 | 每手 16/8/4/2/1 电极 + 单手 |
| `04_sampling.sh` | (e) | 5 | 2000→125 Hz |
| `05_data_efficiency.sh` | (d) | 5 | 1/2/4/8/16 个训练 session |
| `06_decode_lm.sh <run_dir>...` | (f) | 0（只评测）| beam search + 6-gram 字符 LM |
| `07_channel_robustness.sh` | (f) | 2 + 8 评测 | 测试时去掉电极，有/无通道 dropout 训练对比 |

单独跑一次：
```bash
python -m emg2qwerty.train model=lstm exp_name=arch tag=lstm trainer.max_epochs=40
```
只评测已有 checkpoint（路径里有 `=`，要加引号）：
```bash
python -m emg2qwerty.train model=lstm train=False "checkpoint='logs/arch/.../checkpoints/epoch=12-step=xxx.ckpt'" decoder=ctc_beam
```

每次运行写入 `logs/<exp_name>/<时间>_<tag>/`，含 `results.json`、checkpoint、`lightning_logs/*/metrics.csv`。

**重复的 run 可以省掉**：如果 02–05 用的 `MODEL` 和 01 里某个一样，那 `*_default`、`*_c16`、`*_2000Hz`、`*_sess16` 就是同一个配置，可以直接复用（`VARIANTS=` / `SESSIONS=` 去掉对应项，再把 01 的结果目录拷过去或在报告里注明）。

## 3. 汇总 → 报告

```bash
python scripts/collect_results.py      # results/summary.csv + report/tables/*.tex
python scripts/plot_results.py         # report/figures/*.pdf
```
把 `report/` 整个上传到 Overleaf 编译（本机没有 LaTeX）。`main.tex` 里所有 `\todo{}` 是要你们填的。

注意：原代码的 `IER`/`DER` 是从 target 视角命名的（和惯例相反），`collect_results.py` 已换成惯例：Ins = 模型多输出的字符。

## 4. 算力预算

handout 参考：TDS 40 epoch ≈ 1 小时（Colab GPU）。全部方向大约 38 次训练，约 40 GPU 小时，三人分摊每人约 13 小时。RNN/Transformer 的实际耗时要先跑 1 个 epoch 看一下再估算。建议：

1. 先跑 `01_arch.sh` 的 `tds_conv_ctc` 确认复现约 30% val CER；
2. 每个新模型先 `EPOCHS=2` 试跑看显存和速度；
3. 关键对比（baseline vs 最佳模型）用 `SEEDS="1501 1502 1503"` 给误差棒；
4. 最终最佳模型可以再训更久（例如 `EPOCHS=100`）。

## 4.5 GCP（$50 教育 credit）

价格是大致数字（us-west1，按需计费），以 GCP 定价页为准：

| 配置 | 约 $/小时 | $50 能跑多久 |
|---|---|---|
| n1-standard-8 + T4（推荐） | ~0.73 | ~65 小时 |
| 同上，Spot（可能被随时抢占） | ~0.25 | ~190 小时 |
| 100 GB 磁盘 | ~0.014（关机也计费） | — |

步骤：
1. 在 GCP Console 把 credit 绑定到一个 project 的 billing account。设一个 **Budget alert**（Billing → Budgets，$40 提醒）。
2. **申请 GPU quota**：IAM & Admin → Quotas，搜 `GPUs (all regions)`，申请改成 1（新 project 默认是 0，不申请就建不了 GPU 机器）。通常几分钟到一天内批。
3. 本机装 gcloud CLI，执行 `gcloud auth login`，然后：`PROJECT=<id> bash scripts/gcp/create_vm.sh`
4. 按脚本最后打印的命令上传代码和数据，ssh 进 VM，运行 `bash ~/emg2qwerty/scripts/gcp/setup_vm.sh`
5. 在 **tmux** 里跑实验（SSH 断开不影响）。脚本会**跳过已完成的 run**，VM 重启或被抢占后重跑同一个脚本即可。
6. **不用时一定关机**：`gcloud compute instances stop emg-t4 --zone us-west1-b`。关机后只收磁盘费。
7. 结果拉回本地：`gcloud compute scp --recurse --zone us-west1-b emg-t4:~/emg2qwerty/logs .`（checkpoint 比较大，可以只拉 `results.json` 和 `metrics.csv`）。

## 5. 分工（建议）

| | A：基础设施 + Transformer | B：循环网络 | C：数据方向 |
|---|---|---|---|
| 跑 | 01 里 `tds_conv_ctc transformer conformer`；06 | 01 里 `rnn gru lstm lstm_uni tds_lstm tds_gru` | 02 03 04 05 07 |
| 写 | Intro + Methods 校对 | 架构结果 + Discussion | 消融结果 + Abstract |

每个人都要能讲清全部代码与结果（课程保留 oral exam 的权利）。
