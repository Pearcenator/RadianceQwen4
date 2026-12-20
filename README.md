> [!WARNING]
> **Archived — Consolidated into [Pearcenator/RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab)**
>
> This historical Radiance 2.4.0 Qwen4-35B-A3B conversion repo is superseded. Stock Radiance v2.11.0 now supports Qwen4-35B-A3B natively, and active 4× R9700 TP4 OpenCast configs (`configs/tp4-qwen4-35b-opencast.yaml`) live in **[Pearcenator/RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab)**.

# Qwen4-35B-A3B for Radiance (int8 experts, FP8 n-gram table)

A [Radiance](https://codeberg.org/StillDeadcode/radiance) `.rad` container of [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (revision `7e689cc8`), built so that **stock Radiance 2.4.0** serves it through the `qwen4exp` plugin on AMD cards. It is an unofficial community conversion, not a Qwen release.

The converted file is `qwen4-35b-a3b-fp8x-i8-hc8m.rad`, 54.98 GiB (59,035,779,072 bytes). It is too large for GitHub, so this repository holds everything needed to rebuild it. The file itself is planned for https://huggingface.co/Pearcenator.

## Read this first: two changes from Qwen's release

Radiance 2.4.0 cannot load Qwen's FP8 checkpoint as shipped, so this file differs in two ways. **The quality effect of both is not yet measured.** QualityBench is still running; its scores are pending and will be added here.

1. **Query heads padded from 16 to 24.** The plugin has attention kernels for 6 and 12 query heads per KV head, and Qwen4 has 8. `qwen4-pad24.py` appends 4 all-zero query heads to each KV group (zero rows in `q_proj`, zero columns in `o_proj`). A zero head contributes nothing to the output, so the function is unchanged in exact arithmetic.
2. **Routed experts re-rounded from FP8 to int8.** Radiance 2.4.0 refuses block-scaled FP8 linears, so the experts were rounded again to rotated int8 (FWHT over 128, one BF16 scale per 128 weights). This is a second rounding on top of Qwen's FP8.

## Quantisation

No calibration was used; every rule is round-to-nearest with a scale search. The full recipe is `qwen4-35b-fp8x-i8-hc8m.recipe`.

| Part | Stored as | Bits per weight |
|---|---|---|
| Routed experts (30.5 GiB) | rotated int8, BF16 scale per 128, from Qwen's FP8 | 8.125 |
| Attention, linear attention, shared expert, output head | int8, BF16 scale per 128, from Qwen's BF16 | 8.125 |
| N-gram embedding table (19.1 GiB) | FP8 (E4M3) exactly as Qwen shipped it | 8.0 |
| Connection mixers, token embedding, vision tower | BF16 | 16 |
| MTP head | FP8 projections, 2-bit draft head | |

## Serving

`serve-tp4.yaml` is the config used for the numbers below: four Radeon AI PRO R9700 cards (32 GB each), tensor parallel 4, 8 lanes, 524,288-token context, int8 KV cache, MTP speculative decoding at the plugin's default depth of 3, thinking default `xhigh`, and the sampling from Qwen's model card (temperature 1.0, top_p 0.95, top_k 20).

Notes from getting it to load:

- `ngram-placement: ram` is needed with `placement: all_vram` on 32 GB cards; with the table on the cards the weights come up about 4 GiB short.
- `max-num-batched-tokens: 4096` is the largest value the plugin accepts at a 524,288 context.
- `tp-wire: wht6` is lossy for large messages between cards. Use `exact` if you need bit-exact results.
- To turn thinking off, send top-level `reasoning_effort: "none"`. Sending only `enable_thinking: false` against an `xhigh` default returns HTTP 400.
- The baked chat template matched Qwen's reference encoder (`encoding_qwen4.py`) on 50 of 50 test renders through `/apply-template`. Text only; vision was not tested.

## Speed (BetterBench 0.6.1 full, 3 Dec 2026)

4 x R9700 at a 210 W cap each, Radiance 2.4.0, the config above. BetterBench samples at its own temperature of 0.7.

| Measure | Result |
|---|---|
| One request, combined weighted decode | 272.9 tokens/s |
| Time to first token | 29 ms |
| 8 requests at once, total | 805.8 tokens/s (120.4 per request) |
| Reading a 47,000-token prompt | 12,199 tokens/s |

133 of 160 single-request runs hit BetterBench's token limit while still thinking, so the decode figure mostly measures the thinking phase. MTP acceptance over the run was about 46% of drafted tokens (81% / 53% / 34% at draft positions 1 / 2 / 3). Full results: `betterbench-0.6.1.json` and `betterbench-0.6.1.html`.

## Rebuild it yourself

```bash
# 1. download Qwen/Qwen4-35B-A3B-FP8 at revision 7e689cc8 into SRC
python3 -I qwen4-pad24.py SRC SRC-pad24
rad-convert SRC-pad24 --arch qwen4exp --recipe qwen4-35b-fp8x-i8-hc8m.recipe \
  --tokenizer SRC/tokenizer-compat/tokenizer.json --chat-template SRC/tokenizer-compat/chat_template.jinja \
  --max-ctx 262144 -o qwen4-35b-a3b-fp8x-i8-hc8m.rad
```

The convert peaked at about 115 GiB of host memory here, so do not run it beside a loaded server.

## License

Apache-2.0, the same as the base model.
