# iPhone test app

The Swift app behind the iPhone numbers in [../docs/results.md](../docs/results.md): Core AI called directly (no Python),
the same model files as the Mac. Tested on an iPhone 17 Pro Max with iOS 27.2 and Xcode 27.

- `Sources/Tree.swift`: tree-entry runtime (DeltaNet fold, path commit, prefix snapshots).
- `Sources/MTP.swift`: MTP drafter, draft trees, greedy generation with drafts, the MTP benchmark.
- `Sources/Qwen35.swift`: MLX Swift 4-bit model for the GPU baseline.
- `Sources/Bench.swift`: tests; `--mtp <modes>`, `--long-only`, `--prefix`, `--power` select them.

Setup:

1. `brew install xcodegen`; set `DEVELOPMENT_TEAM` (and the bundle id if needed) in `project.yml`; `xcodegen generate`.
2. Put the model in `ios/Models/`: `ane_c/` = the release's `tree_i8x16/`, `mtp_h64k/`, `embed_tokens_fp16.npy`,
   plus `q4b.json` and `long.json` from `prep/make_data.py` (prompts as token ids), and `mlx_q4.safetensors` for the GPU side.
3. Build Release for the device, install, then launch with arguments, e.g.

```bash
xcrun devicectl device process launch --device <UDID> --console dev.luoke.q35-4b -- --test mtp --compute ane --mtp chain3,tree2-1-1,tree3-2-1
```

`power.sh` / `power_mtp.sh` (env `U=<UDID>`) wait until the phone is unplugged and unlocked, record Instruments' Power
Profiler and run alternating windows; `prep/power_parse.py` turns the trace into energy per token.
