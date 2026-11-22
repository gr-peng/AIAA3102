# AIAA 3102 | General Algorithm SuperAgent

AIAA 3102 L01 期末项目。SuperAgent 按同一流程分析数据、提出实验、评估候选并自动选模。冻结版 v1.0.0 在指定测试集取得标题偏好 **70.17%**（2,268/3,232）和优惠券接受 **77.77%**（1,973/2,537）。

[报告 PDF](report/report.pdf) · [LaTeX 源码与编译说明](report/) · [正式结果](release/results.csv) · [AI 使用声明](AI_USAGE.md)

## 克隆与运行

以下命令以 Linux 或 WSL 的 Python 3.11 为例。首次安装依赖后，可以直接运行演示。预测使用随仓库提供的冻结模型，在本地运行。

```bash
git clone https://github.com/gr-peng/AIAA3102.git
cd AIAA3102
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python scripts/demo.py
```

演示先读取中间实验及其理由，再用标题模型预测一对示例标题。也可以提供自己的两段英文标题。

```bash
.venv/bin/python scripts/demo.py --headline-a "A new night bus route opens" --headline-b "Can the new night bus cut the ride home?"
```

## 目录

| 路径 | 内容 |
| --- | --- |
| [superagent/](superagent/) | Python 统一入口、数据适配、规划、实验、选模、预测、审计 |
| [configs/](configs/) | 两项课程任务契约、学校模型配置和新任务模板 |
| [data/](data/) | 从 Canvas 获取数据后应使用的文件名与目录 |
| [runs/](runs/) | 冻结模型、正式预测、候选实验和调用日志 |
| [report/](report/) | PDF、可编译的 LaTeX、插图和 Markdown 源稿 |
| [release/](release/) | 冻结清单、正式成绩表和模型调用明细 |
| [scripts/](scripts/) · [tests/](tests/) | 本地演示、费用核查工具和自动化测试 |

## 验证、预测与新任务

从仓库根目录执行。下列检查使用随仓库保存的运行记录。

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m superagent audit --run runs/final_headlines_v100
.venv/bin/python -m superagent audit --run runs/final_coupons_v100
```

使用课程数据做批量推理时，先按 [data/README.md](data/README.md) 放好文件，再运行下列命令。这两个模型包含预处理。优惠券 NPY 包含 Python 对象，从课程来源取得后才使用 `--allow-pickle`。

```bash
mkdir -p output
.venv/bin/python -m superagent predict \
  --model runs/final_headlines_v100/solution/model.joblib \
  --format csv --features headline_A headline_B \
  --input data/headlines_ctr_clean/val.csv --output output/headlines.csv
.venv/bin/python -m superagent predict \
  --model runs/final_coupons_v100/solution/model.joblib \
  --format npy --allow-pickle \
  --input data/in_vehicle_coupon_recommendation/C_val.npy --output output/coupons.csv
```

运行正式新任务需要校内连接和自己的课程 API key。运行 `.venv/bin/python configure_key.py` 把 key 保存在本机。复制 `configs/new_task.example.json` 为 `configs/new_task.json`，按公布的列和分割修改契约；数据路径相对于契约文件。保留同一任务的费用台账。

```bash
bash run_school.sh configs/new_task.json runs/unseen \
  --max-trials 8 --confirm-top 2 --cv-folds 3 \
  --trial-seconds 300 --time-budget 1800 --threads 4 --seed 3102
.venv/bin/python -m superagent audit --run runs/unseen
```

未见任务若提供无标签测试输入，用 `predict` 导出预测。若课程要求用提供的测试标签打分，选模和训练完成后执行一次 `evaluate --run runs/unseen`。原正式运行的两份预测已保存在各自目录。历史用量中有三笔开发请求按上限预留，明细见 [费用记录](docs/unresolved_usage.csv)。
