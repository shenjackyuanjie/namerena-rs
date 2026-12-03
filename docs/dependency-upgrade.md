# 依赖升级与 GPU 迁移记录

> 本文记录 2026-10-30 依赖升级时的状态。后续已完成 [GPU E2E 测号 CLI、完整属性技能模型、误差验证与吞吐实测](../gpu-mine/README.md)，现在直接看该说明即可；早期的 [纯 RC4 实验](../gpu-mine/docs/rc4-experiment.md) 另行保留。

## 升级范围

2026-10-30 将当前 Rust workspace 里的依赖升到 crates.io 当时的最新稳定版，并顺带修完破坏性 API 变更、跑通编译与 GPU 对照测试（当时还没接入完整测号和 GPU 性能调参）。

- [workspace 清单](../Cargo.toml) 只保留 `miner` 和 `gpu-mine`；已删掉的 `openbox` 成员引用从配置里去掉。
- 保留 [cacluate.rs](../miner/src/cacluate.rs) 里的既有改动。
- [maker-py](../maker-py/README.md) 已标记为弃用，仅保留历史代码，不再升级 Python 依赖。

## 依赖版本对照

下表旧版本为原清单约束，实际解析版本锁定在 [Cargo.lock](../Cargo.lock) 中；间接依赖通过 `cargo update` 升到兼容最新版。

| 直接依赖 | 原约束 | 升级后最低版本 |
| --- | --- | --- |
| clap | 4.5 | 4.6.7 |
| base16384 | 0.1.0 | 0.1.0（已为最新稳定版） |
| tracing | 0.1.40 | 0.1.44 |
| tracing-subscriber | 0.3.18 | 0.3.23 |
| chrono | 0.4 | 0.4.45 |
| colored | 3 | 3.1.1 |
| crossbeam | 0.8.4 | 0.8.5 |
| base64 | 0.22.1 | 0.23.1 |
| windows-sys | * | 0.61.2（去掉通配符） |
| bytemuck | 1.15.0 | 1.25.2 |
| flume | 0.11.0 | 0.12.0 |
| pollster | 0.3.0 | 1.0.1 |
| wgpu | 0.19.4 | 30.0.1 |

依赖详情分别见 [miner](../miner/Cargo.toml) 和 [gpu-mine](../gpu-mine/Cargo.toml)。此外移除了未在源码里调用的 `reqwest` 以及 GPU 侧的 `serde`、`serde_json`——省掉无用的 HTTP/TLS、异步运行时和原生加密库编译开销。

## API 与兼容性修复

- [CPU CLI](../miner/src/main.rs) 之前把 `-d` 同时绑给了 XD 阈值和 debug，拆成 `-d/--xd-exp` 和 `--debug`，补上了参数解析测试。
- [名字生成](../miner/src/generate.rs) 补了 Base64 标准/URL 字母表、大端字节、padding 和中文模板多占位符测试，防止升级后编码行为走样。
- [GPU 宿主](../gpu-mine/src/main.rs) 适配了 `wgpu` 30 的新接口（`request_adapter` 的 Result、单参数 `request_device`、pipeline 编译选项与 cache、`ErrorScopeGuard`、`PollType` 及映射 Result 等），出错返回非零退出码。
- [GPU 着色器](../gpu-mine/shaders/main.wgsl) 统一成 u32 输入，补上名字长度/字节绑定、独立 storage 输出和 staging 回读，修掉了名字 RC4 的字节读取和前导零周期问题（当时仅验证两轮 RC4 状态）。
- WGSL 源码改用 `include_str!` 内嵌，跑程序不看当前目录；顺手修掉 `chunks_exact` 丢尾批的 bug，补了 UTF-8 长度校验、5 项默认单测和 1 项 GPU/CPU 手动对照测试（16×16 工作组保持原样，未调参）。

## 验证命令与结果

继续使用 [nightly 工具链](../rust-toolchain)。

```powershell
# 在 namerena-rs 目录运行；内存足够时可调大 -j。
$env:RUSTC_WRAPPER = ""
cargo check --workspace --all-targets --locked -j 2
cargo test --workspace --all-targets --locked -j 2
cargo build --workspace --release --locked -j 2
```

这台机器高并发编译容易爆页面文件（Windows 错误 1455），所以限制为 `-j 2`；清空 `RUSTC_WRAPPER` 只是为了临时跳过全局 `sccache`。

当时在 `rustc 1.101.0-nightly (822182db4 2026-10-13)` / Windows x86_64 下的实测结果：

| 检查项 | 结果 |
| --- | --- |
| `cargo check --workspace --all-targets --locked -j 2` | 通过 |
| `cargo build --workspace --release --locked -j 2` | 通过，生成三个 Release 二进制 |
| `cargo test --workspace --all-targets --no-fail-fast --locked -j 2` | 28 通过、6 失败、1 默认忽略（失败是同 3 个老测试在两个 CPU 二进制中各跑了一遍） |
| 手动 `gpu_matches_independent_cpu_rc4` | 通过；2 个队伍 × 513 个名字 × 256 项逐项一致 |
| 从工作区根目录直接跑 GPU Release 版 | 退出码 0（RTX 5060 Ti / Vulkan），不依赖外部 `.wgsl` 文件路径 |
| CPU Release 帮助及示例参数解析测试 | 通过 |
| rustfmt 与 `git diff --check` | 通过 |

对应日志保存在 [workspace 测试日志](../target/dependency-workspace-tests.log)、[GPU 对照日志](../target/dependency-gpu-runtime.log)、[Release 构建日志](../target/dependency-workspace-release.log) 和 [GPU 发布版冒烟日志](../target/dependency-gpu-release-smoke.log)。删掉失效成员和无用依赖后，`Cargo.lock` 里的包数量从 370 降到了 180。

### 既有的三条历史测试失败

`tswn` 目标 14 通过 / 3 失败，`xp2` 目标 9 通过 / 同 3 失败；GPU 目标 5 通过 / 1 手动测试通过。挂掉的是 [虚评测试](../miner/src/evaluate/xuping/eval.rs#L298-L344) 里的这 3 个老用例：

| 测试 | 当前实际值 | 原测试期望 |
| --- | --- | --- |
| xuping_13_test | 5820.122513651108 | 5799.586821819176 |
| xuping_20_1015_test | 3393.784908154375 | 3603.4389333619315 |
| xuping_20_1015_qd_test | 3438.2108464843195 | 3639.8920896689424 |

把升级前 `HEAD` 源码单独导出到隔离目录跑了一遍，结果完全一样（9 通过、同样 3 失败、实际值一模一样），确认和本次依赖升级无关。这三条测试暂且原样保留，等后续再核对模型版本、shadow 逻辑和基准期望。

## 后续迁移与优化备忘

| 模块 | 结论 | 做法 |
| --- | --- | --- |
| CLI、队伍、模板、名字编码 | 可直接复用（短参数冲突已修） | 保留 `start/end/t/p/x/d/team/r/b/n/m`，加上范围、线程数、间隔与长度校验 |
| CPU 属性、技能、XP/XD 模型 | 复用完整计算路径 | 作为 GPU 对照基准与命中复核逻辑 |
| 旧 `replace_name` 快速预筛 | 不能直接当作无损剪枝 | `24/165/250/380` 固定早退在低 `-p` 时会漏号，得改回完整阈值构造 |
| 多线程调度 | 需要重写 | 去掉跨线程可变别名与忙等，改成主线程发范围、worker 回传结果并正确 join |
| CSV 输出 | 保留字段，重写写入链 | 单 writer + 规范 CSV 转义 + `write_all` + 零命中照样写表头 |
| RC4 GPU 原型 | 仅算起步基线 | 当时还缺完整属性/技能/筛选逻辑 |
| XP/XD 直接搬到 WGSL | 注意浮点精度差异 | CPU 用 f64，GPU 常规走 f32 会影响阈值边界，适合 GPU 加余量粗筛再回 CPU 精算 |
| 网络与上传逻辑 | 暂无实现 | 先只做本地测号 |
| 专用单线程 / 默认绑核路径 | 不移植 | `-t` 统一走一套 worker 调度 |

### 筛选语义与旧版问题

[旧版计算链路](../miner/src/cacluate.rs#L363-L390) 按「预筛 → 八围严格 `> p` → 技能 → QD 转 `u32 >= d` → XP 转 `u32 >= x`」顺序做 AND 判断；`-r` 表示目标 batch 秒数，不是网络上报频率。

旧预筛（[name.rs](../miner/src/name.rs#L395-L457)）的固定早退不管命令行阈值——比如 [x@x 测试](../miner/src/name.rs#L932-L939) 八围有 564.6667（高于 550），依然可能被固定阈值拦掉。这里暂未改动，做完整版时需要确定严格按阈值筛。另外 [旧调度器](../miner/src/cacluate.rs#L136-L260) 还有任务归属错乱、动态预热范围不钳制和结束不 join 的问题，重做时需要一起清理。

### 对照 `tswn-core` 与 `PBB` 的优化思路

下面梳理了 `tswn-core` 和 `PBB` 里适合借鉴的优化点（仅梳理方案，当时还没测吞吐）：

| 优先级 | 可借鉴点与源码位置 | 思路与注意点 |
| --- | --- | --- |
| 中 | 进位式连续改名：[PBB advance_buf](../../PBB/source/pbb/native/src/engine.hpp#L697-L762) | 只重写进位位并复用前后缀；需按本项目各编码重写，不能照搬固定字宽假设 |
| 高 | 队伍 KSA 与固定前缀快照：[tswn-core RC4](../../tswn-core/crates/tswn_core/src/rc4.rs#L271-L299)、[PBB load_team/load_prefix](../../PBB/source/pbb/native/src/name.hpp#L111-L158) | 同批同模板只跑一次公共前缀；要确认前缀起点与队伍状态对齐 |
| 高 | 4 路交错 KSA：[tswn-core update_interleaved](../../tswn-core/crates/tswn_core/src/rc4.rs#L407)、[PBB batch4](../../PBB/source/pbb/native/src/name.hpp#L280-L344) | 用 4 个独立状态交错掩盖串行访存延迟；等长批次走快路径，混长保留通用处理 |
| 高 | 只提取前 31 个属性位：[PBB finish_load_name](../../PBB/source/pbb/native/src/name.hpp#L432-L443) | 先卡掉低八围，避免给落选者算完整技能与模型；要配合无损过滤，别抄它的固定 V 早退 |
| 高 | 技能与模型按需后置：[PBB 流水线](../../PBB/source/pbb/native/src/name.hpp#L8-L11)、[准备/初始化对比](../../tswn-core/crates/tswn_core/src/runtime/prepared_init/init.rs#L782-L877) | 属性过关后再算技能、shadow 和 f64，worker 内复用缓冲区 |
| 高 | 不可变任务块与关闭排空：[PBB 任务队列](../../PBB/source/pbb/native/src/engine.hpp#L141-L194)、[结果归并](../../PBB/source/pbb/native/src/engine.hpp#L912-L971) | 按块独占范围并在退出时排空回传，解决漏号与重复；注意别抄 int 编号溢出 |
| 中 | 剩余项上界早退：[PBB 上界说明](../../PBB/source/pbb/native/src/scoring_1124.hpp#L903-L925) | 仅当剩余项全取最大贡献仍不够阈值时才淘汰；需对 XP/XD 重新推上界，保守处理浮点误差 |
| 必做 | 先写独立对照单测：[安全 KSA/PRGA](../../tswn-core/crates/tswn_core/src/rc4_tests.rs#L3-L19)、[前缀/交错对拍](../../tswn-core/crates/tswn_core/src/rc4_tests.rs#L128-L199)、[属性 filter 对拍](../../tswn-core/crates/tswn_core/src/runtime/prepared_init/init.rs#L740-L744) | 改 unsafe/SIMD/GPU 前先立稳中间态对照 |
| 必做 | 范围与跨线程一致性：[PBB flex 测试](../../PBB/source/tests/test_flex.py#L298-L348) | 先测 0/1/255/256/513、尾批、`u64::MAX` 和多线程一致，保证不漏不重 |

注意点：`tswn-core` 的前缀缓存从恒等 S-box 起步，而本项目名字前已经跑过一轮队伍 KSA，照抄会出错；GPU 上也别盲目给单线程开 4 份 S-box，容易爆寄存器/共享内存。

**明确不照搬的部分：**

- [PBB 固定 V 早退](../../PBB/source/pbb/native/src/name.hpp#L445-L465)：它会提前返回不完整的属性和，对任意 `-p` 阈值有损。
- [PBB Q 门控](../../PBB/source/pbb/native/src/scoring_1124.hpp#L859-L867) 与模型族门控：是按样本 Pareto 拟合出来的近似剪枝，会漏召回。
- PBB 1124 项评分与 tswn-core 的 SQP/DS4 模型：和本项目 XP/XD 口径不同，只能对中间的 RC4/属性/技能，不能对最终分数。
- 战斗流程、目标选择与战斗 PRGA 优化：不在测号热路径上。
- CPU 的 AVX2/AVX-512 intrinsics、指针别名假设与 f64 累加顺序：到 WGSL 里都要按 GPU 布局和精度重新设计验证。
