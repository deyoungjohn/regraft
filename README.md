# Regraft

A virtual GPU for [Virtax](https://virtax.dev) machines that survives losing its physical GPU.

**Status: in development. Nothing here runs a GPU program yet.**

A program in a Virtax machine uses Regraft's `libcuda.so.1` in place of NVIDIA's driver library. Calls go to a remote GPU server over TLS. The machine itself keeps a checkpoint of GPU memory and a log of later calls, so if the server dies, Regraft rebuilds the same GPU state on another one.

| Folder | Contents |
| --- | --- |
| [`PROTOCOL.md`](PROTOCOL.md) | The contract between all parts |
| `proto/` | Message encoding, shared by shim and server |
| `shim/` | `libcuda.so.1`: log, checkpoint, replay |
| `server/` | GPU server, one process per connection |
| `guest/` | `regraft-guest`, the Virtax guest service |
| `demo/` | Demo programs |
| `tests/` | Kill, replay and fault tests |
| `deploy/` | Machine image, GPU server setup, CI |

## Build

Needs stable Rust on Linux. No CUDA SDK or GPU is needed to build.

```
cargo build --release
cargo test
```

The shim is built as `target/release/libcuda.so`. Install it in the machine as `libcuda.so.1`.

## Limits

- It covers a small part of the CUDA driver API. PyTorch does not work.
- Recovery needs a server with the same GPU model, driver version and CUDA version. CUDA 12.4 or later is required.
- GPU servers run whatever GPU code they are sent. Regraft is for one trusted user.
- It protects against losing the GPU server. If the machine dies, work since its last point is lost.
- Replay differences are caught only if they change something the program has already read.

## Related work

Regraft did not invent GPU failover. It builds on ideas from [PhoenixOS](https://arxiv.org/abs/2405.12079), `cuda-checkpoint` and Cricket. `virtax-gpu` (GPU forks, fixed GPU addresses and PyTorch on a modified ARM64 Virtax) and `vxgpu` also bring GPUs to Virtax.

## Licence

[MIT](LICENSE)
