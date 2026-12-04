# Kaggle T4 Sustained LLM Inference Degradation

**If I run LLM inference on a Kaggle T4 for an hour, will it get slower — and why?**

This dataset records how decode throughput of a free Kaggle **Tesla T4** evolves during 60 minutes of
continuous, back-to-back LLM generation, together with 1 Hz GPU telemetry (temperature, power, clocks,
utilization, memory and the decoded **clock-event / throttle-reason** bitmask). Each generation can be
aligned with the telemetry that was recorded while it ran, so throughput changes can be attributed to
power capping, thermal slowdown, or neither.

Existing public material on T4 performance is mostly one-shot benchmarks. Here **time is the main axis**:
the dataset is meant for capacity planning of long Kaggle sessions and for defining a "normal"
baseline when looking for anomalies in GPU inference jobs.

## Results at a glance

**Short answer: no — on this T4, batch-1 inference did not get slower over an hour.** Five consecutive
one-hour runs on one physical card (one Kaggle session, `GPU-0adfe877…`, driver 580.178.04) all held
~29.7 tok/s; initial and stabilized throughput agree within ±1 % in every run.

| run | idle °C before run | generations | initial tok/s | stabilized tok/s | degradation | median clock, MHz | median / max °C | median W | SW power cap active |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 45 | 416 | 29.38 | 29.68 | -1.0 % | 1515 | 77 / 82 | 66.9 | 99.9 % |
| 2 | 71 | 418 | 29.56 | 29.73 | -0.6 % | 1515 | 77 / 80 | 66.9 | 100.0 % |
| 3 | 72 | 418 | 29.86 | 29.69 | +0.6 % | 1515 | 77 / 80 | 67.0 | 100.0 % |
| 4 | 70 | 420 | 29.77 | 29.85 | -0.3 % | 1515 | 77 / 81 | 66.8 | 100.0 % |
| 5 | 71 | 420 | 29.90 | 29.84 | +0.2 % | 1515 | 77 / 80 | 66.9 | 100.0 % |

_Initial = median of the first 10 generations after warm-up; stabilized = median of the last 50 % of generations;
degradation = (initial − stabilized) / initial, negative = got faster._

What the telemetry shows:

- **The power cap is on almost all the time, and it does not matter here.** From ~5 s into the load
  `sw_power_cap` (0x4) is set in 99.9–100 % of samples. Board power is held at a median of ~67 W (1 Hz
  samples briefly reach 74–77 W), and the graphics clock drops from its 1590 MHz maximum to a median of
  1515 MHz (−4.7 %). Throughput does not follow: per generation its Spearman correlation with power and
  temperature is ≈ 0 and with the clock weakly *negative* (−0.15 … −0.37).
- **The GPU is only about 54 % busy** (`utilization.gpu` = share of time any kernel is running). Batch-1
  `generate()` of a 1.5B model appears to spend much of its time waiting for the host (Python loop, kernel
  launches): throughput tracks GPU utilization (ρ = 0.48–0.70), not clock. That is consistent with a 5 % clock
  reduction costing nothing.
- **No thermal throttling.** Temperature overshoots to 80–82 °C about one minute into the load, settles at
  77 °C within ~2 minutes and stays there; thermal slowdown flags never fire.
- **Small upward drift, not degradation.** Run 1 got ~1 % faster over its hour (29.4 → 29.75 tok/s between the
  first and last 10 minutes) while clock, power and temperature stayed flat; run medians rose from 29.54 to
  29.86 tok/s over the six-hour session. GPU clock, power and temperature do not explain it; a host-side cause is
  likely but not identified by this data.
- **The card does not cool back down while idle.** In the 10-minute cooldown temperature falls from ~75 °C to
  68 °C in seconds, then drifts back to 70–72 °C at idle clocks, drawing ~32.7 W (vs 27.9 W at 45 °C at session
  start). The idle control GPU in the same machine sits at 34–38 °C. So run 1 started cold and runs 2–5
  started warm, and their throughput still matched within ~1 %.

Pooled over all 2092 generations: median 29.76 tok/s, 5–95 % range 29.39–30.04 tok/s
(one generation of 256 tokens takes ~8.6 s).

## Files

| File | Rows | Content |
|---|---|---|
| `iterations.csv` | 2,092 (416–420 per run) | One row per generation (timing and token counts) |
| `telemetry.csv` | 42,758 (1 per second per GPU; ~4,275 per GPU per run) | `nvidia-smi` samples for both T4 cards; card 0 runs the model, card 1 is an idle control |
| `run_metadata.csv` | 5 (1 per run) | GPU identity (name, UUID, PCI bus, VBIOS), driver, power limit, library versions, totals |
| `collect_t4_degradation.py` | — | Exact collection script (runs as a Kaggle notebook) |
| `merge_runs.py` | — | Merges per-run output folders into the three CSV files |
| `t4-degradation-starter.ipynb` | — | Starter notebook: time-series plots, summary table, clock-vs-throughput coupling, cooldown |

### `iterations.csv`

| Column | Type | Description |
|---|---|---|
| `run_id` | string | UUID of the run (joins all three files) |
| `iteration` | int | Generation number within the sustained-load phase, starting at 1 (warm-up generations are not included) |
| `timestamp` | ISO 8601 UTC | Wall-clock start of the generation |
| `elapsed_s` | float | Seconds from the start of the sustained-load phase to the start of this generation |
| `prompt_tokens` | int | Prompt length in tokens after the chat template (constant within a run) |
| `output_tokens` | int | New tokens generated — always 256 (`min_new_tokens = max_new_tokens`) |
| `generation_time_s` | float | Wall-clock duration of `model.generate()`, bracketed by `torch.cuda.synchronize()` (prefill + decode) |
| `throughput_tps` | float | `output_tokens / generation_time_s` |
| `gpu_index` | int | CUDA device the model ran on (0) |

### `telemetry.csv`

| Column | Type | Description |
|---|---|---|
| `run_id` | string | UUID of the run |
| `timestamp` | ISO 8601 UTC | Sample time |
| `elapsed_s` | float | Seconds since the start of the sustained-load phase; **negative** during `idle_baseline` and `warmup` |
| `mono_s` | float | Seconds since telemetry collection started (monotonic clock) |
| `phase` | string | `idle_baseline` (30 s, model loaded, GPU idle) · `warmup` (5 discarded generations) · `load` (3600 s) · `cooldown` (600 s) |
| `gpu_index` | int | 0 = GPU running the model, 1 = idle control GPU in the same machine |
| `temperature_c` | int | `temperature.gpu`, °C |
| `power_w` | float | `power.draw`, W |
| `power_limit_w` | float | `enforced.power.limit`, W (70 W on a T4) |
| `clock_graphics_mhz` | int | `clocks.current.graphics` |
| `clock_sm_mhz` | int | `clocks.current.sm` |
| `clock_memory_mhz` | int | `clocks.current.memory` |
| `utilization_gpu_pct` | int | `utilization.gpu`, % |
| `utilization_memory_pct` | int | `utilization.memory`, % (memory-controller activity) |
| `memory_used_mb` | int | `memory.used`, MiB |
| `pstate` | string | Performance state (P0 = maximum performance) |
| `throttle_reasons` | string | Raw bitmask `clocks_event_reasons.active` (older drivers: `clocks_throttle_reasons.active`), e.g. `0x0000000000000004` |
| `throttle_reasons_int` | int | Same bitmask as an integer |
| `tr_gpu_idle` | 0/1 | Bit 0x1 — GPU idle |
| `tr_sw_power_cap` | 0/1 | Bit 0x4 — clocks lowered to stay within the power limit |
| `tr_hw_slowdown` | 0/1 | Bit 0x8 — hardware slowdown |
| `tr_sw_thermal_slowdown` | 0/1 | Bit 0x20 — driver thermal slowdown |
| `tr_hw_thermal_slowdown` | 0/1 | Bit 0x40 — hardware thermal slowdown |
| `tr_hw_power_brake_slowdown` | 0/1 | Bit 0x80 — external power brake |

### `run_metadata.csv`

`run_id`, `run_index`, `session_id` (runs collected in the same Kaggle session share it, i.e. the same
physical GPU), `run_in_session`, `gpu_name`, `gpu_uuid`, `pci_bus_id`, `driver_version`, `vbios_version`,
`power_limit_w`, `power_default_limit_w`, `clock_max_graphics_mhz`, `memory_total_mb`, `model_id`, `dtype`,
`batch_size`, `prompt`, `prompt_tokens`, `max_new_tokens`, `warmup_generations`, `load_duration_s`,
`cooldown_s`, `start_time`, `end_time`, `total_iterations`, `total_output_tokens`, `load_start_mono_s`,
`telemetry_rows`, `telemetry_errors`, `throttle_reasons_field`, `kaggle_run_type`, `python_version`,
`torch_version`, `transformers_version`, `accelerate_version`, `cuda_runtime`, `complete`
(0 if the session ended before the run finished).

## Collection methodology

| Parameter | Value |
|---|---|
| Platform | Kaggle Notebooks, accelerator "GPU T4 x2", run via *Save & Run All (Commit)* |
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, FP16, Hugging Face Transformers, single GPU (`cuda:0`) |
| Prompt | Fixed: *"Write a detailed explanation of how neural networks learn."* wrapped in the model's chat template |
| Generation | Greedy (`do_sample=False`), batch size 1, exactly 256 new tokens per generation |
| Load pattern | Next generation starts immediately after the previous one, for 3600 s |
| Warm-up | 5 generations, excluded from `iterations.csv` (telemetry kept with `phase = warmup`) |
| Telemetry | `nvidia-smi --query-gpu=…` every 1 s for all GPUs, in a background thread |
| Cooldown | 600 s of telemetry with no load after the last generation, intended to let the card cool before the next run (in practice it settled at ~70 °C, see *Results*) |
| Runs | 5 consecutive runs per Kaggle session, model loaded once; each run has its own `run_id`, runs of one session share `session_id` |

Why this design: a small model leaves VRAM headroom and gives many generations per hour (dense time
series); a fixed prompt, greedy decoding and a forced output length make every generation the same amount
of work, so any change in `generation_time_s` comes from the hardware/software stack, not the workload.
vLLM was deliberately not used: it is fragile to install on Kaggle and its scheduling would change the
power profile being measured.

## How to interpret `throttle_reasons`

A non-zero mask **under load is expected** and is not an error. On a 70 W T4, `sw_power_cap` (0x4) usually
switches on as soon as the card is busy: the driver trims clocks to stay at the power limit. What matters
is whether those clock changes **move throughput**. Correlate `tr_*` flags with `clock_graphics_mhz` and with
`throughput_tps` (the starter notebook does this per generation) instead of counting flags.
Batch-1 decoding of a small model is often limited by memory bandwidth or kernel-launch/CPU overhead, so
it can be fairly insensitive to SM clock changes — a stable result is a valid result.

## Limitations

- **Scope:** behaviour of T4 GPUs during LLM inference inside Kaggle. The data contains no hardware
  failures, ECC errors or XID events.
- **Host variability:** Kaggle T4s come from a shared pool of physical cards. Sustained clocks and cooling
  differ between cards and hosts, so absolute throughput is not constant across sessions. Use `gpu_uuid` in
  `run_metadata.csv` to tell physical cards apart; compare the *shape* within a run before comparing levels
  across runs.
- **One physical card so far:** all five runs come from one Kaggle session on one T4 (`gpu_uuid`
  `GPU-0adfe877…`), collected 17–18 Oct 2026. They show repeatability on that card, not the spread between
  cards. Runs from other sessions are needed for that.
- **Not representative of all T4s:** the data describes one workload (batch 1, 1.5B model, HF Transformers)
  and one software stack (see versions in `run_metadata.csv`).
- Telemetry is sampled at 1 Hz; sub-second clock changes are not visible.
- `generation_time_s` includes prefill (~one forward pass over the prompt), which is small relative to 256
  decode steps.

## Reproduce / extend

1. Create a Kaggle notebook from `collect_t4_degradation.py` (File → Import Notebook, or paste the code),
   choose accelerator **GPU T4 x2**, turn **Internet on**, and run *Save & Run All (Commit)*. Five consecutive
   runs take ~6 hours of GPU quota (set `n_runs` / `load_duration_s` in `CONFIG` to change this).
2. Download each version's output folder `t4_run_<id>/` and merge:
   `python merge_runs.py <folder-with-runs> --out dataset/`.

Planned / welcome: runs from other sessions (other physical cards) and larger batch sizes that push GPU
utilization towards 100 %, where the power cap should start to matter. To contribute runs, open a discussion
on the dataset page.

## License

Data and code: **CC BY 4.0**. The model used for the workload, Qwen2.5-1.5B-Instruct, is distributed by its
authors under Apache 2.0; no model weights or model outputs are included in this dataset.

## Citation

> _Add the Kaggle DOI here after generating it (Settings → DOI Citation)._
