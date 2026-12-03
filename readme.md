# 名字竞技场 但是 rust

[https://deepmess.com/namerena/](https://deepmess.com/namerena/)

## 当前状态

- 依赖升级与早期迁移记录：[依赖升级与 GPU 迁移记录](docs/dependency-upgrade.md)
- GPU 与跨后端测号：[GPU 测号说明](gpu-mine/README.md)（`gpu-mine` 支持 XP/XD 的 WGSL、CUDA 和 CPU 模式；PBB 也有一套通用的测号配置，支持 CPU、CUDA 和 WGSL）
- CPU PBB 子命令：[CPU PBB 说明与测速](miner/docs/pbb-cpu.md)
- CPU 优化记录：[CPU 优化与验证报告](miner/docs/cpu-2026-10-30.md)
- 旧 Python 工具：[maker-py](maker-py/README.md)（已弃用，不再维护）

## CPU 矿工

~~~powershell
cargo build -p tswn --release --locked
./target/release/tswn.exe --team shenjack -t 6 -b 10000 -p 550 -x 4000 -d 5000
~~~

常用 XP/XD 参数可通过 `--help` 查看。PBB 跑在 `pbb` 子命令下，默认纯 Rust 实现，不依赖 C++ 工具链或 GPU；如果要和旧版 C++ 后端做对照，可加 `--features cpp-pbb`。子命令和原先的 XP/XD 参数、输出互不干扰。

~~~powershell
cargo build -p tswn --bin tswn --release --locked
./target/release/tswn.exe pbb --help
~~~

更多细节见 [CPU PBB 说明与测速](miner/docs/pbb-cpu.md) 和 [XP/XD 历史效率摘要](bench/tswn.md)。
