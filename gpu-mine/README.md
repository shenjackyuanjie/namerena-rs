# gpu-mine

| 评分 | WGSL | CUDA |
| --- | --- | --- |
| XP/XD 2.0 | `gpu-mine --backend wgsl` | `gpu-mine --backend cuda` |
| PBB | `pbb-wgsl --mine`，GPU 跑 Q 门、技能和保守 G3，CPU 原版精算 | `pbb-cuda --mine`，全程 GPU 完成评分 |

四条路线均支持按 ID 范围测号、写 CSV 和 Ctrl+C 安全停手。XP/XD 沿用八围/XP/XD 门槛；PBB 支持十族评分、PTT 潜力和蓝号收集。CUDA、WGSL 和 [CPU 矿工 `tswn pbb`](../miner/docs/pbb-cpu.md) 共用一套 PBB 评分计划、填充编码、编号置换与输出格式，详情见 [PBB 构建与用法](docs/pbb-cuda.md)。

## 一分钟实测汇总

| 路线 | 候选/秒 | T/天 | T/周 |
| --- | ---: | ---: | ---: |
| XP/XD WGSL | 86,244,621 | 7.45 | 52.16 |
| XP/XD CUDA | 122,815,187 | 10.61 | 74.28 |
| PBB WGSL 双门控 + 原版 CPU 评分，两轮中位数 | **439,769,881** | **38.00** | **265.97** |
| PBB CUDA，两轮中位数 | **866,525,870** | **74.87** | **524.07** |
| XP/XD CPU，6 线程 | 2,636,930 | 0.23 | 1.59 |
| PBB CPU，6 线程原版标量 | 3,877,412 | 0.34 | 2.35 |

硬件平台为 RTX 5060 Ti + Ryzen 7 5800X（T = 10¹²，日/周产量按 60 秒端到端速率折算）。表中 PBB 数据基于旧 18 字节填充；目前默认五字填充的速度见 [CPU / CUDA 一分钟对照](../miner/docs/pbb-cpu.md#1-分钟性能对比) 和 [新填充短测](docs/pbb-cuda.md#新填充短测)。XP/XD 测号使用 `p550/x4000/d5000`，PBB 使用十族足球计划 + 五族 PTT；另见 [XP/XD CPU 与 WGSL 对比](docs/wgsl-pbb-2026-11-23.md) 和 [PBB 历代实测](docs/pbb-cuda.md#实测)。

可用下面脚本按 60 秒口径重测 XP/XD 吞吐（在写完 CSV 表头后开始计时，脚本退出时自动清理临时 CSV 和日志）：

~~~powershell
$env:WGPU_BACKEND = 'vulkan'
py -3 -B ./gpu-mine/benchmarks/timed-mine.py --mode wgsl --binary target/release/gpu-mine.exe --seconds 60 --batch-size 3145728 --gpu-input generated
py -3 -B ./gpu-mine/benchmarks/timed-mine.py --mode cuda --binary target/release/gpu-mine.exe --seconds 60 --batch-size 2097120 --gpu-input generated
~~~

## 学习 GPU 实现

刚接触这块代码的话，可以从 [GPU 测号学习路线](docs/gpu-learning-00-start.md) 开始看：里面有零基础背景介绍，还把四份 WGSL 着色器全文按顺序加上了逐行中文注释。

## XP/XD 测号用法

在仓库根目录执行。CUDA 版本需要在 Windows x64 下装好 CUDA Toolkit 与 MSVC；默认编译目标为 Blackwell `sm_120`，其他 NVIDIA 显卡可通过 `-Arch` 指定架构。

```powershell
cargo build -p gpu-mine --release --locked
./target/release/gpu-mine.exe --backend wgsl --team shenjack -p 550 -x 4000 -d 5000 -m "我也不知道我要测多少 []"

& ./gpu-mine/benchmarks/build-cuda-ab.ps1 -CudaOnly
./target/release/gpu-mine.exe --backend cuda --team shenjack -p 550 -x 4000 -d 5000 -m "我也不知道我要测多少 []"
```

CUDA 模式默认走 GPU 生成 Base16384、packed S-box 与稀疏模型，过筛候选再回传 CPU 精算；如果自定义了 DLL 输出路径，启动时用 `--cuda-dll` 指定即可。WGSL 支持全部四种名字编码。

不指定范围终点时会一直扫到 `u64::MAX`（不含）。运行中按 Ctrl+C 会在当前批写入 flush 后停下并打印下一编号，换新文件用 `--start` 接着扫就行。

```powershell
# 跑指定范围；指定输出文件如果已存在会报错，避免误覆盖
./target/release/gpu-mine.exe -t 6 -p 550 -x 4000 -d 5000 --team shenjack -r 10 -m "我也不知道我要测多少 []" --start 0 --count 1000000 --output target/gpu-results.csv
# 同等语义的完整 CPU 对照（不含旧版有损预筛）
./target/release/gpu-mine.exe --backend cpu -t 6 -p 550 -x 4000 -d 5000 --team shenjack -m "我也不知道我要测多少 []" --count 1000000 --output target/cpu-results.csv
```

### 常用参数

| 参数 | 含义 |
| --- | --- |
| `--backend` | `wgsl`（默认，别名 `gpu`）、`cuda`、`cpu` |
| `--start` / `--end` | 左闭右开区间 `[start, end)`，支持空范围与贴近 `u64::MAX` 的终点 |
| `--count` | 从 `start` 起的候选数量，与 `--end` 互斥；加法溢出时直接报错 |
| `-t` / `--thread-count` | CPU 对照、验证或上传路径的线程数（默认 6）；纯 GPU 生成模式无需并发产名 |
| `-p` / `-x` / `-d` | 八围严格 `> p`，XP/XD 按 Rust `as u32` 饱和截断后 `>= x/d`，三者 AND |
| `-m` / `--name-template` | 替换所有 `[]`，最终名字最多 256 个 UTF-8 字节 |
| `-n` / `--name-gen` | `base16384`（默认）、`base64-std`、`base64-url`、`number`；二进制编码使用 `u64` 大端字节 |
| `-b` / `--batch-size` | GPU/CPU 批大小（默认 65536），不会为凑线程整除而悄悄改终点 |
| `-r` / `--report-interval` | 进度刷新间隔秒数（默认 10） |
| `--output` / `-o` | 指定输出 CSV 文件（已存在则报错）；传 `-` 可把 CSV 输出到 stdout，日志走 stderr |
| `--output-dir` | 未传 `--output` 时在该目录下按时间戳生成文件（默认 `namerena`） |
| `--gpu-input` | `auto`（默认）、`uploaded`、`generated`；固定宽度编码默认 GPU 直接生成，`number` 回退上传 |
| `--sbox` | `packed`（默认）或 `wide` |
| `--workgroup-size` | `32`（默认）、`64`、`128`（`wide` 模式仅支持 32） |
| `--dense-model` | 切换到旧版稠密遍历对照（同一模型权重，默认只遍历非零特征） |
| `--exact-scores` | 对所有回传候选都重算 f64（默认只重算非零阈值 ±10 分附近的候选） |
| `--verify` | 对最终命中再用 CPU 从名字重跑一遍完整属性/技能/分数校验（用于验收，不适合测速） |
| `--validate N` | 跳过正常筛选，全量捕获前 N 个候选并逐条对照 CPU 检查误差 |
| `--e2e-bench` | 对同一范围交替跑 GPU 与 CPU 并核对 CSV（整数和名字完全一致，分数误差 `< 10`） |
| `--metrics` | 指定 `--validate` 或 `--e2e-bench` 的指标输出文件（已存在则报错） |

CSV 固定 16 列：`full_name,id,name,team,hp,attack,defense,speed,agility,magic,resistance,wisdom,property,xp,xd,skills`。`full_name` 为 `name@team`（`team` 为空时退回 `name@name`），技能是按 ID 排过序的 `id:freq;` 列表，特殊字符由 `csv` crate 规范转义。零命中同样写出表头，写入或 flush 失败会返回非零退出码。

## 评分精度与误差控制

- GPU 直接使用同源 2.0 模型权重，用 f32 同时算 44 维特征的 1034 项 XP/XD；队伍、属性和技能保持精确整数运算，没有做权重简化或经验门控。
- GPU 粗筛会在非零阈值下留出 **10 分余量**，距离阈值 10 分以内的候选由 CPU 用整数属性、技能和影子分子重算一遍精确 f64；离阈值很远的高分命中直接采信 GPU 评分，避免逐个回传精算拖慢高命中吞吐。
- `--exact-scores` 和 `--verify` 依然受前置 GPU 粗筛约束；想做完全不依赖 GPU 粗筛的兜底对照请用 `--backend cpu`。
- 阈值为 `0` 时遵循 Rust 负浮点数转 `u32` 饱和归零的语义，不会误删负分候选。
- 没有沿用老版矿工 `replace_name` 里的 `24/165/250/380` 有损早退，名字和队伍也按完整 UTF-8 字节分别处理（不再把其中的 `@` 错当成拼接分隔符）。
- 10 分余量是基于当前模型实测出来的经验界；更换模型、显卡或后端后建议重新跑一遍 `--validate`。另外运行时指标 `refined_*_max_error` 只统计经过 CPU 重算的回传候选，为 `0` 不表示没回传的候选误差也是零。

### 误差抽检数据

| 数据集 | 样本数 | 触发 shadow | XP 最大绝对误差 | XD 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| `shenjack` + 原中文模板 + Base16384 | 100,000 | 18,808 | 0.00514504 | 0.05530066 |
| 中文 `@` 队伍 + `@` 名字 + Number（非零起点） | 50,000 | 9,495 | 0.00507856 | 0.04769579 |

全部 15 万样本的 8 项属性、16 个技能 ID/频率和 shadow 分子与 CPU 逐项完全相等，分数最大误差不超过 0.06，远小于 10 分容差：

```powershell
./target/release/gpu-mine.exe --team shenjack -t 6 -m "我也不知道我要测多少 []" --validate 100000 --metrics target/validation-new.csv
```

## 首轮 E2E 跑分对比（极限优化前）

以下为 2026-10-30 在 Ryzen 7 5800X（6 线程）+ RTX 5060 Ti / Vulkan 下的首轮对比（批大小 65536，预热 1 轮后交替跑 3 轮取中位数）：

> 当时后台一直挂着一个旧测号进程（占用约两颗核），GPU 和 CPU 对照是在同一桌面背景负载下轮流跑完的，所以这里体现的是同环境对比，而非完全空载的峰值。

| 负载 | 候选 / 命中 | GPU E2E | 包内 CPU 6 线程 E2E | 加速比 |
| --- | ---: | ---: | ---: | ---: |
| 原参数 `p550/x4000/d5000` | 5,000,000 / 0 | 414.2 万名/s (1.2071s) | 118.4 万名/s (4.2235s) | 3.50× |
| 中等输出 `p550/x1500/d3000` | 1,000,000 / 173,579 | 137.4 万名/s (0.7278s) | 76.9 万名/s (1.2999s) | 1.79× |
| 大量输出 `p550/x0/d0` | 100,000 / 66,707 | 47.8 万名/s (0.2091s) | 38.6 万名/s (0.2589s) | 1.24× |

每一轮所有命中和属性技能都一致，分数误差 `< 10`。表里的「包内 CPU 6 线程」是 `gpu-mine` 自带的纯朴素参考池；如果拿 [独立优化后的 CPU 版 `tswn.exe`](../miner/docs/cpu-2026-10-30.md) 来比，它在同批五百万零命中下达到 **167.2 万名/s**（含进程启动的墙钟为 **166.1 万名/s**），因此 GPU 相对于优化版 CPU 的首轮倍率约为 **2.48×**（而不是 3.50×）。

### 计时口径说明

- 吞吐统计覆盖从建表开始到生成/打包名字、GPU 计算压缩、回读候选、边界精算以及 CSV 写入/flush 的全流程（非单独 kernel 耗时）。
- GPU 管线初始化和进程启停（约 2.7～8.8 秒）单独统计，不摊进每轮速度；范围太短时算上冷启动不如 CPU 划算，长跑才能摊平开销。
- 414 万名/s 是在零命中条件下跑出来的；一旦阈值放低、命中数暴涨，瓶颈会转到回读与 CSV 写入（高命中场景哪怕只做边界精算也受限于 I/O，当时做到约 1.24×）。
- flush 保证写入系统缓存，不做逐行 fsync。

```powershell
./target/release/gpu-mine.exe --e2e-bench --team shenjack -t 6 -p 550 -x 4000 -d 5000 -m "我也不知道我要测多少 []" --count 5000000 --rounds 3 --warmup 1 --metrics target/e2e-new.csv --output-dir target/e2e-new-results
```

## 核心代码与测试

主要文件：[CPU 对照逻辑](src/core.rs)、[WGSL 内核](shaders/mining.wgsl)、[GPU 调度与回读](src/mining_gpu.rs)、[并行工作池](src/pool.rs)、[输入与范围](src/input.rs)、[CSV 输出](src/output.rs)、[CLI 集成测试](tests/cli.rs)。

当时 `gpu-mine` 默认单测 **43 项全过**，另 **5 项硬件测试**串行手动运行全过，Clippy `-D warnings` 与 Release 构建全过。测试集覆盖固定数组对照、完整属性技能分支、1034 项模型索引、空/中文/emoji/`NUL`/`@`、256 字节极值、各类尾批、`u64` 边界、多线程一致性、错误恢复、CSV 转义、拒绝覆盖和取消游标。

另注：`base16384` 到最高合法码点 `U+8DFF` 时，第三方库自带的解码器有一个上界判断 bug；好在测号本身只做编码（行为对齐原逻辑），单测里用一段独立的 14-bit 解码验证边界，没有跳过高位编号。

```powershell
cargo test -p gpu-mine --locked -j 2
# 硬件测试需串行跑，避免和性能测试抢显卡
cargo test -p gpu-mine --locked -j 2 -- --ignored --nocapture --test-threads=1
cargo clippy -p gpu-mine --all-targets --locked -j 2 -- -D warnings
```

早期纯 RC4 试验基准仍保留在 `--bench` 里，详见 [RC4 实验记录](docs/rc4-experiment.md)。

## 历次提交节点

极限优化阶段（`1881569`、`2444285`、`79283d4`）的细节见 [GPU 极限报告](docs/gpu-extreme.md)。早期记录：

- `6aff41b`：依赖升级与 RC4 基线
- `d786074`：完整 CPU/GPU 属性、技能、shadow 与模型链路
- `878e440`：E2E CLI、工作池、名字范围、CSV 与集成测试
- `773beb7`：改为仅边界精算、补全精确选项与取消/轮数边界检查

CPU 端早期修复与优化记录（`edbf51e`、`e8d3525`）见 [CPU 优化与验证报告](../miner/docs/cpu-2026-10-30.md)。
