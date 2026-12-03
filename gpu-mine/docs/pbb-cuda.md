# PBB 长跑测号与历代性能记录

PBB CUDA 在 GPU 上跑完整个筛选与评分流程；PBB WGSL 在 Vulkan 上生成候选、过整数 Q 门、洗牌技能并运行保守 G3 筛选，把极少数留下来的候选交给 CPU 精算和收集。两条路线和 [CPU 矿工 `tswn pbb`](../../miner/docs/pbb-cpu.md) 共用一套队伍、填充编码、编号置换、评分计划、CSV 格式以及中断续跑机制。

## 日常构建与用法

CUDA 版依赖 CUDA Toolkit 12.8、MSVC x64 与 Python 3；WGSL 版需要可用的 Vulkan 驱动、Rust 和 C++17 工具链（支持 Windows x86_64 与 Linux x86_64）。两边共用的 PBB 源码头默认在相邻目录 `PBB/source/pbb/native/src` 查找，如果路径不同，构建 CUDA 传 `-PbbSource`，编 WGSL 设环境变量 `PBB_SOURCE_DIR`。

下面在仓库根目录构建并用一段包含真实命中的测试区间（默认五字布局下该区间命中 ID `460778730`）验证输出：

~~~powershell
& ./gpu-mine/benchmarks/pbb-cuda/build.ps1 -OutputDir target/pbb-cuda
cargo build -p pbb-wgsl --features native-pbb --release --locked
$plan = './gpu-mine/benchmarks/pbb-cuda/fixtures/football-real.kv'
./target/pbb-cuda/pbb-cuda.exe --mine --out target/pbb-cuda-demo --plan $plan --start 460745962 --count 65537
./target/release/pbb-wgsl.exe --mine --out target/pbb-wgsl-demo --plan $plan --start 460745962 --count 65537
~~~

用 `--out` 指定全新输出目录，结果会写入里面的 `results.csv`。扫描区间是左闭右开 `[start, end)`，可用 `--count` 或 `--end` 控制终点；省略时有限词库会在总容量处自动停下，五字 Base16384 则一直跑到 `u64::MAX`（不含）。按 Ctrl+C 会写完手上已提交的批次、flush CSV 并输出 `next_id`；换一个新输出目录把 `next_id` 填进 `--start`（模板、词表顺序、置换方式、种子和评分计划保持一致），就能接着扫。

可以用 `--team` 和 `--name-template` 覆盖配置文件或默认值，模板带一个 `[]`，拼完不超过 252 个 UTF-8 字节。复制调整 `.kv` 计划里的 `min_*`、`ptt_*`、`score_list`、`score_mode`、`collect_mode` 就能定制自己的筛选规则；主命中和蓝号进同一张 CSV，靠 `keep` 和 `blue` 两列区分。

### 填充编码和编号置换

名字模板里的 `[]` 会按 ID 替换成填充串。下面这几个子命令只调试编解码，不写文件也不用传 `--out`：

~~~powershell
$exe = './target/pbb-cuda/pbb-cuda.exe'  # 也可换为 pbb-wgsl.exe
& $exe --encode-id 0                   # 一一一一一
& $exe --decode-fill '一一一一一'      # 0
& $exe --decode-fill '一一一一一㴁'    # 0，旧六字填充仅支持解码

$opts = @('--shuffle', 'feistel', '--seed', '42')
$fill = & $exe --encode-id 4294967296 @opts
& $exe --decode-fill $fill @opts       # 4294967296
~~~

- 默认 Base16384 用五个汉字（15 个 UTF-8 字节），等价于早期六字版的前五个字；旧版末尾那个标志字 `㴁`（共 18 字节）已停产，`--decode-fill` 仍能反解旧格式（不叠加新置换）。别拿现在五字布局接着跑老 18 字节任务，因为生成的名字已经不同了。
- `--shuffle affine|mix|feistel` 在编码前对编号做可逆打乱，默认不打乱；开启置换时默认 `--seed 0`（`seed` 是 `u64`，不能脱离 `--shuffle` 单用）。逆解时置换和种子必须和编码时一致，而 CSV 里记的 `id` 和 `--start`/`--end` 始终是打乱前的原始编号。
- 单独的编解码子命令覆盖全 `u64` 范围（含 `18446744073709551615`），正式扫描仍按左闭右开上限截断。

### 自定义填充布局

通过 `--fill-plan <路径>` 加载自定义 UTF-8 `.kv` 布局文件（与评分 `--plan` 互相独立），比如 [汉字示例](../benchmarks/pbb-cuda/fixtures/fill-hanzi.kv)：

~~~ini
format={abc}{hanzi}字面{digits}
chars.abc=甲乙丙
~~~

- `format` 至少包含一个 `{族名}`，括号外字面量原样保留。越靠右的占位符变化越快，总容量等于各个族条目数的乘积，编号覆盖 `[0, 容量)`。
- `chars.<族名>` 直接列字符；`file.<族名>` 按行读取词库文件（相对该 `.kv` 的路径）。同一族内的条目必须非空、无重复且 UTF-8 **字节长度相同**，不同族之间宽度可以不一样。
- 内置词族有 `digits`（`0–9`）、`lower`（`a–z`）、`upper`（`A–Z`）、`alnum`（数字+小写+大写）和 `hanzi`（基础区 `U+4E00–U+9FFF`）。
- 仓库里还附带了 [字母数字布局](../benchmarks/pbb-cuda/fixtures/fill-alnum.kv)、[简短词组布局](../benchmarks/pbb-cuda/fixtures/fill-words.kv) 和 [完整四词库短语布局](../benchmarks/pbb-cuda/fixtures/fill-phrase.kv)（「形容词的名词副词地动词」，现有词库组合容量 `19,178,507,248,992`）。词组布局默认指向旁边 `PBB` 仓库里的 `charsets`，路径变了改一下配置即可。

~~~powershell
$layout = './gpu-mine/benchmarks/pbb-cuda/fixtures/fill-hanzi.kv'
& $exe --encode-id 10 --fill-plan $layout                    # 甲丁字面0
& $exe --decode-fill '甲丁字面0' --fill-plan $layout          # 10
& $exe --mine --out target/pbb-hanzi --plan $plan --fill-plan $layout --shuffle mix --seed 42 --start 10000 --count 5000
~~~

## 新填充短测

早期通用 CUDA 前核与 WGSL 在五字/自定义短语下的 8 秒端到端短测（RTX 5060 Ti 16 GB，足球计划，41 字节实战前缀，批 4,194,304，CUDA 96 线程 / WGSL 128 线程，单位 T/天 = 10¹² 候选/天）：

| 布局 | CUDA split | WGSL |
| --- | ---: | ---: |
| 默认五字 Base16384，无置换 | 48.52 | 21.75 |
| [完整四词库短语](../benchmarks/pbb-cuda/fixtures/fill-phrase.kv)，`--shuffle feistel --seed 2026` | 28.18 | 18.67 |
| 34 字节前缀、默认五字，无置换 | 65.16 | — |

注：当时是通用前核；最新多长度通用前核的一分钟跑分见 [CPU / CUDA 一分钟对照](../../miner/docs/pbb-cpu.md#1-分钟性能对比)。另外完整短语下两边在 `[0, 1732247552)` 公共区间的 6 条命中逐行一致；34 字节那行测的是专用特化路径，不和上面两行构成同负载对比。

## 实测

以下历次优化对比记录用的是早期 **18 字节旧填充**，仅作迭代历史参考；想重现当时的具体数字需要切回对应老提交编译。

### CUDA 分段调优：74.87 T/天

RTX 5060 Ti 16 GB，驱动 621.24，`sm_120`，同一[完整足球计划](../benchmarks/pbb-cuda/fixtures/football-real.kv)从 ID 0 起步、批大小 `16,777,216`。旧版 `f59548a` 与新版各串行跑两轮（每轮至少 60 秒，端到端计入回读、评分和写盘，第二轮反序）；另补测了一轮 128 线程对照：

| 路线 | Q 工作组 | 各轮 T/天 | 候选/秒 | T/天 | T/周 | 相对同轮旧版 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 旧版（两轮中位数） | 128 | 69.58 / 69.41 | 804,339,856 | 69.49 | 486.46 | — |
| 新版（同参数单轮） | 128 | 72.68 | 841,203,918 | 72.68 | 508.76 | +4.6% |
| **新版（两轮中位数）** | **96** | **74.85 / 74.88** | **866,525,870** | **74.87** | **524.07** | **+7.7%** |

五轮在公共编号区间里的 **247 条命中逐行一致**；两轮新版在共同区间里的 **266 条命中**也完全一致。

优化点：

- **Q 前核**：保留原有写序并消掉别名转发后的冗余选择；96 线程工作组在 5060 Ti 上每 SM 可常驻 4 个 CTA（合计 12 warp/SM）。
- **G3 中核**：固定模板生产路径从 64 提到 96 线程。
- **尾评分**：一个 warp 拆成 4 个 8 线程小组各自算一个候选，覆盖 PTT 基线、HP、7 属性和 18 个技能扰动（点积和取整顺序完全不变，小组内仅规约最大值），按 `12 × SM` 派发减少慢候选拖累同块。

分段耗时诊断显示，Q/G3/尾评分设备用时占比从旧版的 **85% / 7% / 8%** 变为 **88% / 6% / 6%**（实测强改共享内存 carveout 或额外上传快照都没有提速，所以没有采用）。

### CUDA 与 WGSL 同轮复测：+10.6% / +6.4%（上轮）

RTX 5060 Ti 16 GB + Ryzen 7 5800X，同样[完整足球计划](../benchmarks/pbb-cuda/fixtures/football-real.kv)，Q 工作组 128、批 `16,777,216`，WGSL 尾部用 6 线程 CPU，每轮实跑 60.00–60.04 秒，第二轮反转新旧顺序：

| 路线 | 两轮 T/天 | 候选/秒（中位数） | T/天 | T/周 | 同轮提升 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA 旧版 | 60.36 / 58.80 | 689,531,263 | 59.58 | 417.03 | — |
| **CUDA 新版** | 67.36 / 64.46 | **762,869,851** | **65.91** | **461.38** | **+10.6%** |
| WGSL 旧版 | 35.71 / 35.68 | 413,154,454 | 35.70 | 249.88 | — |
| **WGSL 新版** | 38.03 / 37.96 | **439,769,881** | **38.00** | **265.97** | **+6.4%** |

新版 WGSL 吞吐做到同轮新版 CUDA 的 **57.6%**。各路线之间公共区间命中逐行一致（四轮新版共同 130 条，全八轮共同 125 条，CUDA 新旧四轮共同 210 条）。

- **CUDA**：简化固定布局地址和游标算术，Q 前核四字节打包转换属性，G3 中核在共享内存原位重建排列，在 16M 批容量下少占了 512 MiB 快照空间。
- **WGSL**：双步换位改有序覆写处理同址别名，裁剪区四步拆两对读写，Q 扫描四字节展开；两轮里 Q 占 ~56.0 秒、G3 ~2.5 秒，瓶颈仍在 Q 前核。

旧版对应 `8ad8b30` 提交。

### WGSL 双门控：39.19 T/天（早期历史）

工作组 Q=128、G3=64，6 线程 CPU 精算，每批 `16,777,216`：

| 版本 | 实际秒数 | 完成候选 | 候选/秒 | T/天 | T/周 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧 WGSL 同机复测（524,288/批） | 60.001244 | 3,973,578,752 | 66,224,939 | 5.72 | 40.05 |
| 新 WGSL 第 1 轮 | 60.029284 | 27,296,530,432 | 454,720,242 | 39.29 | 275.01 |
| **新 WGSL 第 2 轮（中位数）** | **60.024581** | **27,229,421,568** | **453,637,845** | **39.19** | **274.36** |
| 新 WGSL 第 3 轮 | 60.041882 | 27,212,644,352 | 453,227,703 | 39.16 | 274.11 |

相对旧 WGSL 提速 **6.85 倍**，达到同次 CUDA（**65.13 T/天**）的 **60.4%**。中位数轮过 Q 约 3.47 亿个、GPU 保守 G3 后只回读约 199 万个；GPU 时间戳合计 **59.03 秒**（Q 57.04s + G3 1.99s），CPU 精算大部分和下一批 GPU 计算重叠在一起（注意 GPU 时间戳之外的 ~1 秒不能当成总 CPU 用时）。各轮在公共区间内和 CUDA（137 条）及旧 WGSL（22 条）完全对齐。

核心机制：WGSL 在 GPU 上跑 16.16 定点 G3 上界筛除（暗影分不参与上界估算，三项上界全低于保守阈值且比较门下移 1/65536 容错才淘汰；FREE 项或不确定的全部留给 CPU 精算），一次提交同时跑 Q 和 G3，平常只需回读压缩后的极少尾队列。

### CUDA 共享技能中核：64.93 T/天（早期历史）

| 轮次 | 实际秒数 | 完成候选 | E2E 候选/秒 | T/天 | T/周 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 60.018733 | 45,181,042,688 | 752,782,348 | 65.04 | 455.28 |
| **2（中位数）** | **60.012079** | **45,097,156,608** | **751,467,998** | **64.93** | **454.49** |
| 3 | 60.012925 | 45,080,379,392 | 751,177,838 | 64.90 | 454.31 |

中核把完整 S-box 放进线程独占的共享内存列里避开局部内存随机读写，并利用技能频次只看后 68 项的性质简化筛选，比前一版（50.15 T/天）再快 **29.5%**；公共区间 229 条命中逐行一致。RTX 4090 已验证能编过 `sm_89`，但还没上真机实测（按算力粗估 ~200 T/天，具体能跑到多少还是得以实测为准）。

### 前缀裁剪版：RTX 5060 Ti 16 GB（早期历史）

针对 31 字节字面前缀、无后缀模板做前缀裁剪：第二轮只保前 88 个观测槽，后面交换读不到影响未来槽的值，省去多余读写；万一某候选收不齐 31 项属性，保留进后核重建完整排列再复核，过门候选也一律重建完整排列。三轮中位数做到 **49.48 T/天**（显式共享访存版提到 **50.15 T/天**，同批前一版 41.42 T/天）。`--batch 16777216 --block 128` 约占 5.4 GiB 显存缓冲。

### 三核版：RTX 5060 Ti 突破 40 T/天（早期历史）

| 三核版 | 实际秒数 | 完成候选 | 候选/秒 | T/天 | T/周 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 1 轮 | 60.016366 | 28,462,546,944 | 474,246,425 | 40.97 | 286.82 |
| **第 2 轮（中位数）** | **60.017583** | **28,437,381,120** | **473,817,501** | **40.94** | **286.56** |
| 第 3 轮 | 60.009773 | 28,328,329,216 | 472,061,928 | 40.79 | 285.50 |

相对同期旧两阶段（20.52 T/天）翻了一倍：拆成前核（仅 Q 门）、中核（从快照恢复全排列 + 精确 G3）、尾核（单候选整 warp 并行算 PTT 27 路变体并规约最大值）。

~~~powershell
# RTX 5060 Ti 16 GB 持续测号参考
./target/pbb-cuda/pbb-cuda.exe --mine --out target/pbb-live --batch 16777216 --block 96
# RTX 4090（Ada `sm_89`）构建与 60 秒测试
& ./gpu-mine/benchmarks/pbb-cuda/build.ps1 -Arch sm_89 -OutputDir target/pbb-cuda-ada
./target/pbb-cuda-ada/pbb-cuda.exe --out target/pbb-ada-minute --backend cuda --seconds 60 --batch 16777216 --block 128
~~~

### 两阶段与首次移植基线（早期历史）

- **两阶段优化**（20.92 T/天 vs 旧两阶段 4.31 T/天，**4.86 倍**）：稀疏模型点积把后核栈帧从 21,648 B 降到 4,080 B（保留 `--fmad=false` 与原累加顺序）；按 `8 × SM`（288 block）铺开后核；前核两步 KSA 合并共享内存读。
- **两阶段入口复测**：WGSL（GPU 一级 Q 门 + 6 线程 CPU 评分，524,288/批）**5.30 T/天**（回读约 1.276% 即 46,995,215 候选），同期两阶段 CUDA **20.79 T/天**，公共区间 18 条命中一致。
- **首次移植基线**（批次 1,048,576）：原版 6 线程标量 CPU **0.34 T/天**（3,877,412 候选/秒）；CUDA 单核 **2.54 T/天**；CUDA 两阶段 **4.29 T/天**（单核的 1.69 倍，标量 CPU 的 12.80 倍；过 Q 率 1.277%）。

## 为什么早期 WGSL 和 CUDA 差很多

早期 PBB WGSL 只在 GPU 上跑了第一道 Q 门，剩下 ~1.276% 的候选（平均每批 ~6,690 个，超过 4,096 槽位经常触发二次同步回读）全部扔回 6 线程原版标量 CPU 跑技能、G3 和 PTT；一分钟里 GPU Q 计算其实只花了 **14.16 秒（23.6%）**，剩下 **45.85 秒**都在来回同步、回读和 CPU 兜底。相比之下执行路径接近的 XP/XD 两端只有 **86.24 对 122.82 M 候选/秒（1.42 倍）**，所以当时几倍的差距主要是流水线划分造成的，不全是语言本身差距。

后来 WGSL 把技能、保守 G3 和双门合并到 GPU 后，速度就立刻追到了同代 CUDA 的 **57.6%～60.4%**（~38–39 T/天），瓶颈变成实打实的前核 KSA 速度。因此比前核优化效果时记得单拆 Q 阶段耗时，别拿含全套评分的 CUDA 总耗时直接和只跑前核的耗时硬比。

## 支持的评分语义

- 支持全部十个族（`QP`、`QD`、`PP`、`PD`、`CQD`、`CP`、`FP`、`WC`、`FS`、`PJ`），沿用原版 46 维 SP1/SP2 特征与双精度模型语义（`QP`/`QD` 保持原版逐项收窄回 `f32` 和 `QP` 扣分规则）。
- 完整保留 PBB 独有的属性前置顺序、技能规则和影子/守护/护盾/隐匿衍生维（和旧 XP/XD 不互通）。
- 支持 `all`/`any`、族别名、`collect_mode` 0/1/2（含 `sum - HP/3` 整数除法）；普通达标时照原规则跳过 PTT。
- 数据由 [generate_pbb_device_scoring.py](../benchmarks/pbb-cuda/generate_pbb_device_scoring.py) 构建时从本地 `PBB` 源码读取 11 张模型表（CQD 两张）与 19 张门控表生成，第三方权重表不提交进仓库。

### 降精度还有多大油水？

Q 门本身是精确整数逻辑，主要时间烧在两轮 KSA 随机交换 S-box；WGSL 里的 G3 已经改成了 16.16 定点上界（在早一轮 WGSL 里整分钟只占约 2.5 秒，即使零成本砍光也就整体快 ~4.4%），强行再放宽容差反而会让尾列超 4,096 槽触发二次回读并拖慢 CPU 精算。另外因为存在 PTT 救回和蓝号收集，任何低精度粗筛都不能光凭普通分就把候选直接杀掉。

## 对拍与一分钟基准命令

先跑无 GPU 依赖的填充回归脚本 [verify-fill.ps1](../benchmarks/pbb-cuda/verify-fill.ps1)，再跑实机对拍脚本 [verify.ps1](../benchmarks/pbb-cuda/verify.ps1)（逐候选对照 CPU 检查全字段与筛选计数）：

~~~powershell
$exe = './target/pbb-cuda/pbb-cuda.exe'
$wgsl = './target/release/pbb-wgsl.exe'
& ./gpu-mine/benchmarks/pbb-cuda/verify-fill.ps1 -Binary $exe
& ./gpu-mine/benchmarks/pbb-cuda/verify-fill.ps1 -Binary $wgsl
& ./gpu-mine/benchmarks/pbb-cuda/verify.ps1 -Binary $exe -OutputDir target/pbb-cuda/validation -Path split -Block 96
& ./gpu-mine/benchmarks/pbb-cuda/verify.ps1 -Binary $exe -OutputDir target/pbb-cuda/validation-direct -Path direct -Block 64
& ./gpu-mine/benchmarks/pbb-cuda/verify.ps1 -Binary $wgsl -OutputDir target/pbb-wgsl-validation -Path wgsl -Block 128
$plan = './gpu-mine/benchmarks/pbb-cuda/fixtures/football-real.kv'
& $exe --out target/pbb-cuda/validation-extended --plan $plan --validate 4194305 --block 128 --batch 1048576
~~~

一分钟基准复现（测速产物留本地即可，别提交进仓库）：

~~~powershell
& $exe --out target/pbb-cuda/football-60s --plan $plan --backend cuda --seconds 60 --block 96 --batch 16777216
& $wgsl --out target/pbb-wgsl-60s --plan $plan --backend wgsl --seconds 60 --block 128 --batch 16777216 --threads 6
~~~

CUDA `split` 支持 `--block 32/64/96/128`（大足球计划在本卡用 96 表现最好）；单次运行想拆看 Q/G3/尾评分设备耗时可以临时设 `$env:PBB_CUDA_PROFILE = '1'`（会启用预热分段诊断，正式测吞吐前记得 `Remove-Item Env:PBB_CUDA_PROFILE` 关掉）。

目前默认五字/自定义填充布局采用通用 5–50 字节对齐裁剪前核（34 字节无后缀继续走 50 字节特化环），其余长模板或自定义词表回退有界快照与按需重建。

### 验证记录（当前五字及自定义填充）

- RTX 5060 Ti 上，WGSL（128 线程）、CUDA `split`（96 线程）与 CUDA `direct`（64 线程）各跑过 **32 组、720,434 个候选**的 CPU 逐字段对拍，结果 CSV 逐行一致（覆盖三种置换、跨 32 位、贴近 `u64::MAX`、各混合布局、252 字节名字及 34 字节特化路径）。
- 默认足球窗口 `[460745962, 460811499)` 确认命中 `460778730`；两个 PTT 样本覆盖全 5 个 PTT 族；五字蓝号样本 `46422`（总和 708、HP 349、七围门槛 592）通过；有限域 65,537 候选连续分片拼接结果与整跑完全一致，自动停在容量 `419,120`。

### 验证记录（早期 18 字节填充）

以下为早期旧版固定测试窗口基线（现行五字脚本仍跑相同结构的全对拍，命中 ID 不同）：

| 评分计划 | 起点 | 候选 | passed | keep | blue | 非零 PTT（旧固定值） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| football-real | 15118306 | 65537 | 5 | 1 | 0 | — |
| gate-off | 0 | 65537 | 7 | 7 | 0 | — |
| all-order | 0 | 65537 | 7 | 2 | 0 | — |
| any-order | 0 | 65537 | 7 | 2 | 0 | — |
| ptt-rescue | 0 | 65537 | 7 | 3 | 0 | 3 |
| custom-blue | 0 | 65537 | 7 | 0 | 4 | — |
| custom-blue-rounding | 0 | 65537 | 7 | 0 | 2 | — |
| mixed-keep-blue | 0 | 65537 | 7 | 3 | 4 | — |
| ptt-cover-all | 7275811、4003673、4018689 | 各 1 | 各 1 | 各 1 | 各 0 | 各 1 |

历代优化版本（两阶段、三核、前缀裁剪、共享技能中核、WGSL 双门控、分段调优）每次合入前均跑通 16～17 组（约 55 万候选）矩阵 + 104 万/209 万/419 万跨 32 位边界大样本对拍 + Clippy `-D warnings` 与 Linux/Ada `sm_89` 编译检查，实机全部与原版 CPU 逐行一致，并验证 Ctrl+C 中断按 `next_id` 续跑与整段扫描零差异（mode 1 的四个判据另由合成边界对照验证）。

## RX 580（Polaris）环境备忘

之前在一台 Debian 13 + **RX 580 2048SP 8 GiB**（内核驱动 `amdgpu`）上探过一次：系统装了 Vulkan 加载器但缺少 AMD ICD，`vkCreateInstance` 报错 `VK_ERROR_INCOMPATIBLE_DRIVER`。

要在这类机子上跑通 PBB WGSL：装好 `mesa-vulkan-drivers` 和 `vulkan-tools`，确保运行用户有 `/dev/dri/renderD*` 权限（加入 `render` 组或设 ACL）且 `vulkaninfo --summary` 能认出 RADV 设备。PBB WGSL 不需要 FP64、FP16、subgroup 扩展或 ROCm `/dev/kfd`；建议先从 `--block 32`（8 KiB 共享内存）起步跑小区间对拍（64/128 线程分别要 16/32 KiB）：

~~~bash
vulkaninfo --summary
cargo build -p pbb-wgsl --features native-pbb --release --locked
./target/release/pbb-wgsl --backend wgsl --out target/pbb-rx580-check \
  --plan gpu-mine/benchmarks/pbb-cuda/fixtures/football-real.kv \
  --start 460745962 --validate 65537 --block 32 --batch 8192
~~~

验证全过后再跑 `--seconds 60` 测速（目前尚未在该卡实测）。
