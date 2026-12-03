# PBB：纯 Rust CPU 测号与 CUDA 多长度前核

## 构建和使用

`tswn pbb` 默认使用纯 Rust 实现（无 C++ 编译或 `PBB_SOURCE_DIR` / `gpu-mine` 依赖）；原先的 XP/XD 入口不受影响。如需与旧版 C++ 精算/调度后端做 A/B 对照，可额外启用 `--features cpp-pbb`（需要 C++17 与 `PBB/source/pbb/native/src`）。

~~~powershell
cargo build -p tswn --bin tswn --release --locked
$exe = './target/release/tswn.exe'
$plan = './gpu-mine/benchmarks/pbb-cuda/fixtures/football-real.kv'
& $exe pbb --mine --out target/pbb-cpu-demo --plan $plan --start 460745962 --count 65537 --threads 6
$fill = & $exe pbb --encode-id 4294967296 --shuffle mix --seed 0
& $exe pbb --decode-fill $fill --shuffle mix --seed 0
~~~

`tswn pbb` 和 CUDA 使用同一份 [PBB 计划、名字模板和填充布局](../../gpu-mine/docs/pbb-cuda.md#填充编码和编号置换)。将 GPU 命令的程序换成 `tswn pbb`，去掉 CUDA 专用参数（如 `--backend cuda`、`--cuda-path`）。原始 ID、五字填充、`affine`/`mix`/`feistel`、字表词库、十族评分、潜力、蓝号、导出的 CSV 都对齐。旧六字填充只能解析，生成使用五字。Ctrl+C 写完当前批次后报告 `next_id`；续跑只切换后端时保持模板、字表顺序、队伍、评分计划、置换及种子不变。

- 默认 `--cpu-path fast`；`--cpu-path scalar` 使用原版标量作为基线。
- `--validate N` 逐 ID 对照原版 Q 门档位、属性、技能、各族评分、潜力和输出集合，内部双跑；不用于吞吐计时。
- 默认由纯 Rust 前核（`miner/src/pbb_front.rs`）负责一阶 Q 门筛选，过 Q 门候选直接进入纯 Rust 精算引擎（`miner/src/pbb_score.rs`）做严格浮点评分；可通过环境变量 `TSWN_PBB_FRONT=rust|scalar`（以及 `--cpu-path fast|scalar`）在同一二进制内做 A/B 对照，全程零 C++、零 CUDA/Vulkan 依赖。

## 保留的优化

- **CPU（纯 Rust 2×8 路交错前核，默认）**：在 `miner/src/pbb_front.rs` 实现完整的一阶 Q 门热路径：ID 置换 `mix/affine/feistel`、SSE2 五字 UTF-8 交错键字直出、**2×8 路并行流水交错 `[u64; 256]` 双轮 KSA**（SSE2 游标推进隐藏单路递推延迟）、第二轮 **80 槽裁剪**、AVX2 32 字节属性窗口（末段掩码截断防脏读）+ BMI2 `pdep/pext` 稳定压缩、四平面整数门控与 29 路无分支排序网络；批量 FFI（`tswn_rust_front_scan_hits`）一次扫描 4096 候选只回传非零命中。并发层（`miner/native/pbb.cpp`）采用 `alignas(64) Part` 消除伪共享、原子自旋屏障（长等退让条件变量）及 4096 块动态窃取并按 `index` 确定性归并。收不满 31 项属性时在 Rust 内复核，过 Q 门候选由原版 C++ 标量严格浮点完整评分。保留 `TSWN_PBB_FRONT=rust|cpp|scalar` 与 `TSWN_PBB_SCHED=dynamic|static` 同二进制 A/B 开关。
- **CUDA**：五字填充的 **5–50 字节前缀**共用一个通用内核，支持有后缀和无后缀。宿主预打包固定键字节，按绝对地址对齐每两槽的完整交换；第二轮保留 88 个精确槽，随后每四槽只提交仍有影响的随机写。前核收不齐属性时由 G3 重建完整排列复核。原 34 字节专用路径保留，其他长度和自定义词表继续走原通用路径。

### 已撤回：顺序枚举的批次内前缀共享

试过让 `Device::work` 在进入循环前比较本 worker 那段连续 ID 的首尾名字，把 `PRELEN` 从 `prefix_len + 1` 抬到共同字节前缀长度并只做一次 `load_prefix`，与原版 `consume_mode1` 非 SIMD 分支对齐。小区间验证通过（`min_qp=4700`、`[0, 2000 万)`、8 线程 scalar，18 条命中 sha256 与改动前一致），但长扫描出现随机漏命中：

| 运行 | 扫描量 | 缺失的 id |
| --- | ---: | ---: |
| fast 6 线程 | 6 4592 2816 | 44 5960 52 |
| fast 8 线程 | 7 0542 9504 | 3 3780 7838 |
| scalar 100 秒 | 4.70e8 | 3 3780 7838 |

回退后的二进制在同样档位严格单调、一条不缺。根因没有查清：原版做的是同一件事，推测 rs 侧还依赖了「`PRELEN` 恒等于 `prefix_len + 1`」这个隐含前提。

该优化理论上限只有约 2.4%（KSA 固定做满 256 步，42 字节名字只省 29 步），实测在噪声带内，不值得带着未知风险保留。复现方式：任何能扫过 340M 的 `--mine` 或 `--seconds` 运行，核对命中 id 集合即可。

这些优化不改变筛选条件、权重或浮点运算次序。改填充本身会换名字；对照都固定同一个五字编码和置换。

## 验证

[CPU / CUDA 跨后端矩阵](../benchmarks/verify-pbb-cpu.ps1)覆盖 5–50 的每一个字节宽度及有/无后缀、跨 u32、u64 上界、最大 252 字节名字、词库、全部三种置换及旧号解码。两端各逐项核对 53 组、260 6225 个候选；对 41 字节实战句式、全族足球、短语词库、蓝号和潜力样本，CPU fast / scalar / CUDA 的实测 CSV 也逐字节一致。Linux GCC（WSL x86-64）用严格浮点参数构建，41 字节 mix 的 209 7153 个候选同样通过逐字段对拍。另实测 Ctrl+C 返回 130，按 `next_id` 接续后与同区间整段任务的 190 条命中逐行一致。

~~~powershell
& ./miner/benchmarks/verify-pbb-cpu.ps1 -Cpu $exe -Cuda ./target/pbb-cuda/pbb-cuda.exe -OutputDir target/pbb-verify
~~~

## 一分钟对照

首轮八路 CPU 前核与 CUDA 多长度前核：Ryzen 7 5800X、RTX 5060 Ti 16 GB。每项前后版本各跑一次，均为 **60.00–60.04 秒**。从 ID 1651 5491 4304 开始，五字 Base16384、mix、种子 0；CPU 批 26 2144，CUDA 批 1677 7216、工作组 96。QP 项使用原实战句式、队伍 shenjack 和 PBB 模型 QP5200 门槛，不含 TS​​WN 实战开箱；CUDA 的 5/50 字节用同样评分计划、仅改该项的固定前缀。足球项使用十族评分和五族 PTT。

| 路线与负载 | 基线 T/天 | 优化 T/天 | 增幅 | 公共区间相同命中 |
| --- | ---: | ---: | ---: | ---: |
| CPU 1 线程，QP5200，41 字节 | 0.0634 | 0.1011 | +59.57% | 0 |
| CPU 6 线程，QP5200，41 字节 | 0.3373 | 0.4612 | +36.74% | 1 |
| CPU 6 线程，全族足球 | 0.3354 | 0.4516 | +34.66% | 1 |
| CUDA，QP5200，5 字节 | 43.20 | 59.19 | +37.00% | 353 |
| CUDA，QP5200，41 字节 | 49.45 | 64.08 | +29.59% | 427 |
| CUDA，QP5200，50 字节 | 50.08 | 64.71 | +29.21% | 374 |

CUDA 优化前使用本机保留的五字版，优化后使用新通用前核。GPU 公共区间合计 1154 条命中逐行相同。41 字节的实战句式下，CUDA 折合约 **22 分 28 秒/T**；六线程 CPU 约 **52 小时/T**。其余长度的覆盖来自逐长度正确性对拍，不是每种长度都跑了 60 秒。

[测速脚本](../benchmarks/measure-pbb.ps1)串行配对运行，默认每项实跑 60 秒。设 `-Target cpu` 或 `-Target cuda` 可以只测一条路线。CPU 在同一二进制内切换 scalar/fast；CUDA 可以给 `-CudaBefore` 指定原五字版 binary，省略则在同一个新版二进制中强制走原通用前核。计时包含生成、门控、评分和写 CSV，不含预热。脚本核对公共编号区间的命中逐行一致。

~~~powershell
& ./miner/benchmarks/measure-pbb.ps1 -Cpu $exe -CudaAfter ./target/pbb-cuda/pbb-cuda.exe -OutputDir target/pbb-60s
~~~

### 四路转置复测

对照还原了上轮比较中的编译差异：同一份旧八路前核仅把 MSVC 换成 Clang-cl，两个反序短样本的平均速度从 0.444 升到 0.491 T/天（约 +10%）；仍低于原版 AVX2。原版 KSA 本身是四条交错的标量链，AVX2 用在后续整数属性提取等处。保留的优化不依赖换编译器：把四路固定槽合并为一个 32 位字，在 MSVC 常规构建中用 SSE2 逐字节更新四个游标，完整评分仍走原版严格标量。

Windows x86-64，Ryzen 7 5800X，六线程，41 字节实战前缀，五字填充、PBB 模型 QP5200，从 ID 1651 5491 4304 开始。各跑完一个有限区间，以下是至少 60 秒的有效样本；原版以 Clang-cl `/O2 /arch:AVX2 /fp:precise` 编译未修改的 `engine_main.cpp`，用顺序多字符集生成等价的五字编号；两版 `tswn pbb` 都是常规 MSVC `/fp:strict` 构建。顺序／mix 分开记录。

| 版本 | 模式 | 计时秒数 | 候选/秒 | T/天 |
| --- | --- | ---: | ---: | ---: |
| 旧八路 tswn | 顺序 | 63.22 | 550 4337 | 0.4756 |
| 原版 PBB AVX2 | 顺序 | 63.52 | 746 2011 | 0.6447 |
| **四路转置 tswn** | 顺序 | 62.89 | 925 4204 | **0.7996** |
| 四路转置 tswn | mix，种子 0 | 60.78 | 908 2395 | 0.7847 |

新版顺序较旧 tswn 快 **68.1%**，较同轮原版 AVX2 快 **24.0%**。顺序三路在公共的 **3.48 亿**候选中命中 **3** 条，名字与 QP 完全一致。新版 mix 每 T 约 **30.6 小时**，不含实战复测。另复跑 5–50 字节、混合填充、跨 32 位进位等 53 组独立对拍，各后端 260 6225 个候选全部通过，收集与评分规则不变。

### 八路转置与填充直出

把四路的 32 位槽扩成八路 64 位槽，减少每候选的固定槽读写和循环调度。默认五字填充先沿用同一个 ID 置换，再用 SSE2 直接产出 KSA 要消耗的 15 个八路键字。不会给每个候选单独构造名字缓冲区；完整名字仍在评分复核和写出时按原规则生成。自定义字表／词库沿用通用填充。

按分阶段思路对照了同一 worker 先生成 packed key 再转置的方案。在六线程的两轮反序 4 秒筛选中，八路原填充、先打包再转置、直接生成交错键的平均分别是 0.974、1.029、1.054 T/天；因此保留同线程直出，不增设专用生产者或跨线程队列。这些短样本只用于选择方案。

以下为 Windows x86-64、Ryzen 7 5800X、常规 MSVC 严格浮点构建的串行一分钟对照。使用 41 字节实战前缀、五字 `--shuffle mix --seed 0`、PBB 模型 QP5200、每批 26 2144、从 ID 1651 5491 4304 开始。线程数相同的行才是优化前后对照。计时包含候选生成、门控、评分与 CSV，不含 TS​​WN 实战复测。

| 工作线程 | 旧四路 T/天 | 新八路 T/天 | 增幅 | 新版扫 1 T | 公共区间同一命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.7571 | 0.9622 | +27.10% | 24.94 小时 | 6 |
| 8 | 0.9882 | **1.1482** | +16.19% | 20.90 小时 | 8 |

每项实跑 60.00–60.02 秒。六线程公共区间 **5 2586 0864** 个候选，八线程 **6 8629 2992** 个候选，命中 CSV 逐行一致。5–50 字节等 53 组、**260 6225** 个候选的 CPU／CUDA 逐字段对拍全部通过，评分和筛选保持原值。Linux GCC 另比对顺序及三种置换的 42 6816 个候选，每个 15 字节均与共用生成器相同；实战区间的 209 7153 个候选也通过逐字段对拍。

~~~powershell
# 旧二进制是本轮优化前备份的四路版本；$exe 为当前八路版。
& ./miner/benchmarks/measure-pbb.ps1 -Target cpu -Cpu $exe -CpuBefore $oldCpu -PbbThreads 6,8 -OutputDir target/pbb-eight-60s
~~~
