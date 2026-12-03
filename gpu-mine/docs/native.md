# `target-cpu=native` 单变量对比（2026-10-30）

前面几次测试用的是默认 Release 编译，没开 `native`。这里专门测只加上 Rust `-C target-cpu=native` 后的变化，源码、依赖、默认 SIMD 特性、优化等级和 LTO 设置完全不变（没掺和仓库里的 `profile.miner`）。

## 构建方式

本机 Ryzen 7 5800X 被 `rustc` 识别为 `znver3`：默认只开启 SSE/SSE2/SSE3 等基础指令集，加上 `native` 后多出 AVX2、FMA、BMI1/2、POPCNT、AES 等（不含 AVX-512）。原本没有全局 `RUSTFLAGS` 或隐式 `native` 配置。

为了不动默认目录里的 `target/release`，`native` 版本用临时环境变量单独编进 `target/native/release`：

```powershell
$oldFlags = $env:RUSTFLAGS
$oldWrapper = $env:RUSTC_WRAPPER
try {
    $env:RUSTC_WRAPPER = ""
    $env:RUSTFLAGS = "-C target-cpu=native"
    cargo build --workspace --release --locked --target-dir target/native -j 2
} finally {
    $env:RUSTFLAGS = $oldFlags
    $env:RUSTC_WRAPPER = $oldWrapper
}
```

注意参数写法是 `-C target-cpu=native`（不是 `--target-arch=native`）。这只作用于 CPU 代码；WGSL 着色器本身就由显卡驱动在运行时针对当前 GPU 即时编译。编出来的 `native` 程序不能直接拿到不支持 AVX2/BMI 的旧 CPU 上跑。

## 串行交错对比

每种配置先预热一轮，再按 `default/native → native/default → default/native` 的交错顺序轮流实测三次（避免并发干扰）。CPU 测 500 万候选（`-b10000`），GPU 测十亿候选（`packed32`、批 524,287、GPU 生成、压缩模型、带 `--verify`）：

| 模式 | 默认 Release 中位数 | `native` 中位数 | 差值 |
| --- | ---: | ---: | ---: |
| CPU 2 线程 | 639,736.99 名/s | 656,496.06 名/s | **+2.62%** |
| CPU 6 线程 | 1,683,384.19 名/s | 1,769,269.62 名/s | **+5.10%** |
| GPU E2E | 37,442,882 名/s | 37,753,446 名/s | **+0.83%（噪声内）** |

CPU 两侧 `native` 的三轮成绩全都落在默认版本之上，说明确实带来大约 2.6%～5.1% 的实际提升；至于随机查表和分支较多的代码，编译器也没法指望靠开个标志就自动高度向量化。

GPU 这边三轮详细数据（万名/s）：默认是 `3744.29 / 3710.56 / 3772.92`，`native` 是 `3775.34 / 3714.71 / 4162.14`。两边分布明显重叠，而且 `native` 最后一轮自身波动就有 12%，远大于 0.83% 的中位数差值，所以看不出对 GPU 有稳健提升（另外那轮桌面负载偏高，所以绝对数低于此前 4246 万名/s 的环境结果，对比只看同轮交错 A/B）。

所有 GPU 样本都产出同样的 33 条命中，而且默认版与 `native` 版输出 CSV 的 SHA256 完全一致。

## 复现命令

```powershell
& ./gpu-mine/benchmarks/compare-native.ps1 -Output gpu-mine/benchmarks/native-local-new.csv -LogDir target/native-local-new
```

脚本在 [compare-native.ps1](../benchmarks/compare-native.ps1)（第 0 轮为预热不计入统计，文件已存在时不会覆盖）。

## 正确性核对

- `native` CPU 单元测试依然 28 通过、同 3 个老模型用例挂掉，实际数值和默认构建完全一致。
- `native` CPU 跑通 24 组黑盒集成测试（4 种编码 × 1/2/6 线程 × 固定/动态批 + `u64` 边界 + CSV 特殊字符），并与默认构建在 1,000 个全命中候选的 55 列输出上逐字段相同。
- `native` GPU 43 项默认单测和 5 项硬件单测全过；20 万全量样本整数结果与 CPU 完全对上，XP 最大误差 `0.00526540`，XD 最大误差 `0.05541708`（远小于 10 分阈值容差）。

总结：自用可以在本地编 `target/native/release` 给 CPU 矿工白嫖 ~5% 提速；对 GPU 基本没什么影响，分发版本仍保留默认构建即可。早期 GPU 极限优化记录见 [GPU 极限报告](gpu-extreme.md)。
