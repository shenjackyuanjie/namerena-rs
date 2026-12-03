# PBB 扫描 + 实时开箱

用一个脚本串起整条流水线：**`pbb-cuda` 在 GPU 上扫编号 → 过门候选一出来立刻送给 `tswn-cli` 跑满 100% 实战 → 达标的继续送 `openbox-cli` 跑单人组 CQP**。一边扫一边出最终分数，不用干等扫描跑完再批量开箱。

## 准备组件

| 组件 | 说明 |
| --- | --- |
| `pbb-cuda.exe` | 含五字填充与 5–50 字节前核的版本，例如 `target/pbb-cuda-multi-final/pbb-cuda.exe` |
| `tswn-cli.exe` | `tswn-core` release 构建，提供 `namer-pf` |
| `openbox-cli.exe` | `tswn-core` release 构建，提供 `cqd`（= `cqp`）；工作目录里必须有 `setting/settings.toml` |

## 启动命令

~~~powershell
python gpu-mine/examples/live-openbox/live_openbox.py `
  --miner  target/pbb-cuda-multi-final/pbb-cuda.exe `
  --tswn-cli  ../tswn-core/target/release/tswn-cli.exe `
  --openbox-cli ../tswn-core/target/release/openbox-cli.exe `
  --cqp-workdir ../tswn-core `
  --plan gpu-mine/examples/live-openbox/plan-qp5200.kv `
  --out target/live-openbox-1t `
  --start 0 --count 1000000000000 `
  --team qyb --name-template "xpxd工作流测试1 []" `
  --pf-batch 32 --pf-thread 10 `
  --cqp-mode qualified --cqp-min-qp 6000
~~~

扫满 1 万亿（`1,000,000,000,000`）编号大概 22 分钟；如果想按时长停，可以换成 `--seconds 3600`。

## 参数说明

| 参数 | 说明 |
| --- | --- |
| `--plan` | PBB 评分计划；本目录附带的 `plan-qp5200.kv` 只算 QP 一族 |
| `--start` / `--count` / `--seconds` | 编号范围或运行时长；`--count` 与 `--seconds` 互斥 |
| `--team` / `--name-template` | 模板带一个 `[]`，最终完整名字是 `前缀 + 五字填充 + @队伍` |
| `--pf-n` | PF 实战场次，10,000 对应 100% |
| `--pf-batch` / `--pf-thread` | 每批送多少个候选给 `tswn-cli` 以及线程数 |
| `--cqp-mode` | `off` 跳过、`all` 全跑、`qualified` 只跑 PF QP 达标的（默认） |
| `--cqp-min-qp` | `qualified` 模式的 PF QP 门槛 |
| `--cqp-preset` | 靶池预设 ID，`1` 为「单人组」 |
| `--cqp-n` | 每靶场次，10,000 对应 100% |

## 输出产物

| 文件 | 内容 |
| --- | --- |
| `scan/results.csv` | `pbb-cuda` 原始结果（含 `keep` 列） |
| `candidates.jsonl` | 每个过门候选的 ID、完整名字和模型分 |
| `scored.jsonl` | PF 满 100% 后的 `qp`/`pp`/`pd`/`qd`/`sum` |
| `cqp.jsonl` | 单人组 CQP 百分比 |
| `status.json` | 进度、积压与 `next_id`，每隔 `--report-interval` 秒刷新 |
| `miner.log` | 矿工运行日志 |

跑一半停掉后，从 `status.json` 读出 `next_id` 填回 `--start` 就能接着扫（需要换个新输出目录）。

## 实测产能（RTX 5060 Ti + Ryzen 7 5800X）

模板 `"xpxd工作流测试1 []"` + 队伍 `qyb`（21 字节前缀）：

| 环节 | 实测速度 |
| --- | ---: |
| 纯 GPU 扫描 | **66.72 T/天**（7.72 亿候选/秒） |
| GPU 扫描 + 10 线程 PF 并发 | 66.65 T/天（-0.1%） |
| PF 满 100%，6 线程 | 11.6 个/秒 |
| PF 满 100%，8 线程 | 14.2 个/秒 |
| PF 满 100%，10 线程 | 16.0 个/秒 |
| CQP 单人组满 100%（50 靶 × 10,000） | 0.43–0.45 秒/候选 |
| CQP 全量跑 12,470 个候选 | 95 分钟（0.457–0.513 秒/候选） |
| CQP 只跑 QP 前 10%（1,247 个） | **9 分 43 秒**（0.468 秒/候选） |
| CQP 全量但每靶减为 10% 场次（`-n 1000`） | 0.060 秒/候选，12,470 个约 12 分钟 |
| PF 持续满载时拖累后的扫描速率 | 60.1 T/天（-10%，给扫描留 2 核即可恢复 66.7） |

## 阈值与候选量参考

单族计划的实测通过率，方便估算每扫 1 T 会涌出多少个候选：

| 计划门槛 | 通过率 | 每秒候选 | 1 T 候选 | 满速 6 小时 |
| --- | ---: | ---: | ---: | ---: |
| `qp ≥ 4900` | 1.774e-7 | 137 | 17.7 万 | 296 万 |
| `qp ≥ 5200` | 1.269e-8 | 9.8 | **1.27 万** | 21.2 万 |
| `qp ≥ 5400` | 2.06e-9 | 1.6 | 2,060 | 3.4 万 |
| `qd ≥ 5800` | 3.42e-10 | 0.27 | 342 | 5,470 |
| `qd ≥ 6200` | 4.74e-11 | 0.03 | 47 | 790 |

**注意 PBB 的门控是 OR（「任一达标」），不是 AND。** 同时设 `min_qp` 和 `min_qd` 时只要过一条就保留，总数会接近偏宽的那个门槛。另外 `score_mode=all` 只影响输出里算不算完其他族，不影响 `keep` 筛选。

## 会不会积压？

10 线程 PF 上限大概在 **16 个/秒**，扫描产出高于这个值队列就会越堆越高：

- `qp ≥ 5200`（9.8 个/秒）→ 吃得消，不积压；
- `qp ≥ 4900`（137 个/秒）→ 超负荷 8.6 倍，得提高门槛或降扫描速度。

CQP 用 `--cqp-min-qp` 卡一道的话开销几乎可忽略；如果开了 `--cqp-mode all`，单候选要 ~0.45 秒，必须把前面候选择到每秒 2 个以内才跟得上。
