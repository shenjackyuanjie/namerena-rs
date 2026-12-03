# GPU 极限 E2E 优化实测（2026-10-30）

这轮测的是完整端到端测号吞吐——名字生成、RC4、属性、技能、shadow、1034 项 XP/XD 模型、阈值边界精算、候选回读和写 CSV 一个不少，没换模型权重也没有有损剪枝。

## 最终结果

测试平台：RTX 5060 Ti / Vulkan（默认频率和功耗墙），`shenjack` 原模板，`p550/x4000/d5000`，packed S-box、工作组 32、批大小 524,287、GPU 生成名字、非零特征压缩模型。

| 同区间三轮（每轮 10 亿） | 命中数 | E2E 秒 | E2E 名/秒 | 整进程墙钟秒 | 墙钟名/秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 1 轮 | 33 | 23.458 | 42,629,769 | 24.2321 | 41,267,536 |
| 第 2 轮 | 33 | 23.554 | 42,455,683 | 24.2479 | 41,240,603 |
| 第 3 轮 | 33 | 23.570 | 42,426,082 | 24.2306 | 41,270,184 |

**稳态中位数约 4,246 万名/秒，含启动和退出的整进程墙钟约 4,127 万名/秒。** 每轮全程开启 `--verify` 做 CPU 完整复核，三轮结果 CSV 的 SHA256 完全一致（三轮重复测同一段 10 亿区间）。

另跑了一轮 1 亿候选对照：GPU 耗时 `2.394758` 秒，包内 CPU 参考池耗时 `81.577156` 秒，双方各命中 1 条，整数属性、名字一致且分数误差 `< 10`。

## 复现命令

```powershell
$env:RUSTC_WRAPPER = ""
cargo build -p gpu-mine --release --locked -j 2
./target/release/gpu-mine.exe -t 2 -p 550 -x 4000 -d 5000 --team shenjack -r 10 -m "我也不知道我要测多少 []" --gpu-input generated --sbox packed --workgroup-size 32 --batch-size 524287 --count 1000000000 --verify --output target/gpu-extreme-new.csv
```

注意输出文件如果已存在会报错；去掉 `--count` 就是持续无限扫描（按 Ctrl+C 写完当前批并 flush 后停下）。平时持续挂机不需要开 `--verify`，上表已经把这笔校验开销算进去了。目前默认 `auto` 会自动切到 GPU 生成，默认 `packed` + 32 工作组 + 压缩模型，但默认批大小仍保守设为 65536 省显存——要跑最快得显式加 `--batch-size 524287`。

```powershell
# 跑三轮取中位数并校验结果哈希（输出文件存在时不覆盖）
& ./gpu-mine/benchmarks/measure-gpu-extreme.ps1 -Candidates 1000000000 -Repetitions 3 -Output gpu-mine/benchmarks/gpu-local-new.csv -OutputDir target/gpu-local-new
```

测试脚本见 [measure-gpu-extreme.ps1](../benchmarks/measure-gpu-extreme.ps1)（别和老的 `--bench` 纯 RC4 模式混为一谈）。

## 核心优化点

1. **共享 S-box 压成字节**：每个候选从 256 个 `u32` 缩成 64 个 `u32`（`1024 B → 256 B`），32 路工作组共享内存从 32 KiB 降到 8 KiB，显卡 SM 驻留率显著提高。同 word 内两次写入相撞时按更新后的 word 读改写，保证语义精确。
2. **GPU 直接按 `u64` ID 产名字**：只传一次模板映射，每批传起始 ID 和数量就行，省掉 CPU 逐个拼字符串和上传海量字节；只有真正命中才回 CPU 恢复名字。Base16384 和两种 Base64 沿用大端语义，`number` 编码因变长在 `auto` 下自动回退上传。
3. **公共 KSA 前缀缓存**：CPU 预计算前导零加模板字面前缀状态，GPU 接着收尾第一轮并完整跑第二轮；shadow 路径复用同一个前缀快照并追加 `?shadow` 重算。
4. **跳过零特征的紧凑模型计算**：只收集非零特征并按原权重下标做闭式累加，消除大段无用循环分支，完全不改乘加顺序和权重值。
5. **调整工作组和批大小**：32/64/128 均测试通过，本机 32 最快；`524287` 大批大幅摊薄提交和回读同步开销（极限批次下设备缓冲合计约 176 MiB，默认 65536 更省内存）。

实现见 [mining.wgsl](../shaders/mining.wgsl)、[generated-key.wgsl](../shaders/generated-key.wgsl)、[gpu_input.rs](../src/gpu_input.rs) 和 [mining_gpu.rs](../src/mining_gpu.rs)。

### 渐进提速对比

| 阶段 | 代表吞吐 |
| --- | ---: |
| 最初可用版重测 | 436 万名/s |
| `packed32` + CPU 上传名字 | 638 万名/s |
| GPU 直接产名 + 旧稠密模型 | 2,089 万名/s |
| GPU 产名 + 压缩非零特征（500 万对比） | 4,133 万名/s |
| 10 亿区间连续三轮中位数 | **4,246 万名/s** |

相对优化前 414 万/秒约 **10.25 倍**（相对本轮最初基线约 **9.7 倍**）。命令行保留 `--gpu-input uploaded`、`--sbox wide`、`--workgroup-size`、`--dense-model` 和 `--backend cpu` 用于随时 A/B 或对照。

## 和优化版 CPU 的对比

这一轮跑分时后台没有旧版挂机矿工占核，所以顺带重测了桌面空载状态下的优化版 6 线程 `tswn.exe`（`-b10000`、500 万真实写盘三次）：中位数 **181.1 万名/s**（墙钟 **179.9 万名/s**）。拿 GPU 稳态 **4,246 万名/s** 去比，大约是 **23.4 倍**（墙钟约 **22.9 倍**）。包内那个朴素 CPU 参考池慢很多（相对它有 ~34 倍），别把那个数当成相对于优化 CPU 矿工的倍率，详见 [CPU 优化报告](../../miner/docs/cpu-2026-10-30.md)。

算笔直观的时间账：以前旧日志扫 **374.607 亿** ID 花了 **17 小时 53 分 44 秒**，按这版 GPU 稳态算只要大约 **15 分钟**（算上启停也差不多这个数）。

## 精度与正确性验证

| 全量捕获数据集 | 样本数 | 触发 shadow | XP 最大绝对误差 | XD 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| 原模板 + Base16384 | 200,000 | 37,510 | 0.00526540 | 0.05541708 |
| 中文 `@` 队伍 + 多占位符 + Base64Url + 高位 `u64` | 50,000 | 9,349 | 0.00640809 | 0.05410976 |

全量捕获的 25 万条样本里，所有属性、技能 ID/频率和 shadow 分子与 CPU 100% 对上，评分最大误差远低于 10 分余量。另补了工作组 32/64/128、全部编码、`NUL`/`@`、256 字节极值、高位 `u64::MAX` 尾批等硬件测试（43 项默认单测 + 5 项硬件单测全部通过）。如果以后改了权重模型或者换到别的显卡/驱动，再跑一遍 `--validate` 验证一次即可。

```powershell
./target/release/gpu-mine.exe --team shenjack -m "我也不知道我要测多少 []" --gpu-input generated --batch-size 524287 --validate 200000 --metrics target/extreme-validation-new.csv
cargo test -p gpu-mine --locked -j 2
cargo test -p gpu-mine --locked -j 2 -- --ignored --nocapture --test-threads=1
cargo clippy -p gpu-mine --all-targets --locked -j 2 -- -D warnings
```

## 高命中场景下的 CSV 瓶颈

| 负载 | 候选 / 命中 | GPU E2E | 包内 CPU 参考 |
| --- | ---: | ---: | ---: |
| `p550/x1500/d3000` | 1,000,000 / 173,579 | 207.6 万名/s | 78.8 万名/s |
| `p550/x0/d0` | 100,000 / 66,707 | 56.1 万名/s | 40.2 万名/s |

当门槛很低、命中数上来之后，大约 87%～89% 的 GPU E2E 耗时其实花在 CPU 还原名字和 CSV 序列化写入上；所以高命中任务不会有 4,246 万名/s，只有低命中严选场景能吃满 GPU 算力。

## 当时提交记录

- `1881569`：共享 S-box 压缩与工作组对照
- `2444285`：GPU 按 ID 生成、模板映射与公共前缀缓存
- `79283d4`：非零特征压缩执行同款完整模型
