# MeltKV CUDA bindings

Prebuilt extensions ship as `bindings*.so`. Sources are included to rebuild.

## `multi` (this directory) — low / mid / high

Used by `MeltKVCache.decoding_mixed` (`--layout mid --decode-mode multi`).

- Supported: **M=32** (2bit) only in the shipped `.so`
- Channel map (M=32): high `[12..15]∪[28..31]`, mid `[4..11]∪[20..27]`, else low
- Entry: `flash_decoding_allocated_buffer_multi_f16u16_...C64C256C1024`

```bash
cd kernels && python setup.py install
```

## `nomid/` — low / high only

Used by `MeltKVCache.decoding_mixed_nomid` (`--layout nomid --decode-mode nomid`).

- Supported: **M=16 and M=32** (1bit and 2bit)
- Channel map (M=32): low `[0..7]∪[16..23]`, high `[8..15]∪[24..31]`
- Channel map (M=16): low `[0..3]∪[8..11]`, high `[4..7]∪[12..15]`
- Packed key codes: `uint16[B, H, T, M/2]`
- Entry: `flash_decoding_allocated_buffer_f16u8_Ns{Ns}Lt{d}d{d}M{M}C64C1024`

```bash
cd kernels/nomid && python setup.py install
```
