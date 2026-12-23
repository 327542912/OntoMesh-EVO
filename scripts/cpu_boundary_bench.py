#!/usr/bin/env python3
"""CPU 低资源训练边界测量 v0.1（四组：长时间运行 / 序列长度 / batch size / checkpoint）。

合成随机 token，仅测工程性能与内存安全余量，不评估任何认知能力，不下载权重。
记录：平均/中位/P95 单步耗时、总步数、总训练 token、总耗时、训练 tokens/s、含验证+checkpoint 的
有效吞吐量、峰值 RSS、系统可用内存最低值（安全余量）、其他进程占用估算、异常退出。
"""
from __future__ import annotations
import json, os, platform, resource, statistics, subprocess, tempfile, time, traceback
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/cpu_pilot/cpu-boundary-v0.1.json"


def meminfo():
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        d[k] = int(v.strip().split()[0]) / 1024.0  # MB
    rss = 0.0
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        rss = pages * os.sysconf("SC_PAGE_SIZE") / 1024 / 1024
    except Exception:
        pass
    return {"total_mb": d.get("MemTotal", 0.0), "available_mb": d.get("MemAvailable", 0.0), "rss_mb": rss}


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def make_model(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=1024):
    torch.manual_seed(7)
    cfg = {"vocab_size": 259, "d_model": d_model, "n_layers": n_layers, "n_heads": n_heads,
           "ffn_dim": ffn_dim, "max_seq_len": max_seq_len, "dropout": 0.0}
    from training.tiny_gpt import TinyGPT, TinyGPTConfig, count_parameters
    m = TinyGPT(TinyGPTConfig(**cfg))
    return m, count_parameters(m), cfg


def _run_case(name: str, cfg_kwargs: dict, steps: int, B: int, T: int, checkpoints: bool = False) -> dict:
    base_mem = meminfo()
    model, n_params, cfg = make_model(**cfg_kwargs)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x_val = torch.randint(0, cfg["vocab_size"], (2, T))
    y_val = torch.randint(0, cfg["vocab_size"], (2, T))
    step_times, min_avail, max_other = [], 1e9, 0.0
    case_rss_max = base_mem["rss_mb"]
    rss_samples = [base_mem["rss_mb"]]
    exceptions = 0; err = ""
    torch.manual_seed(7)
    pipeline_start = time.perf_counter()
    try:
        for step in range(steps):
            x = torch.randint(0, cfg["vocab_size"], (B, T))
            y = torch.randint(0, cfg["vocab_size"], (B, T))
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            loss.backward(); opt.step()
            step_times.append(time.perf_counter() - t0)
            if step % max(1, steps // 20) == 0:
                mi = meminfo()
                case_rss_max = max(case_rss_max, mi["rss_mb"])
                rss_samples.append(mi["rss_mb"])
                min_avail = min(min_avail, mi["available_mb"])
                max_other = max(max_other, max(0.0, mi["total_mb"] - mi["available_mb"] - mi["rss_mb"]))
        train_end = time.perf_counter()
        # 验证（固定小样本前向，不生成）
        model.eval()
        with torch.no_grad():
            _, vloss = model(x_val, y_val)
            _ = float(vloss.detach())
        # checkpoint 保存（可选）
        ckpt_info = None
        if checkpoints:
            with tempfile.TemporaryDirectory(prefix="cpu_boundary_") as td:
                p = Path(td) / "ckpt.pt"
                t1 = time.perf_counter()
                torch.save({"model_state": model.state_dict(), "optimizer_state": opt.state_dict(), "step": steps}, p)
                save_s = time.perf_counter() - t1
                size_mb = p.stat().st_size / 1024 / 1024
                t2 = time.perf_counter()
                ck = torch.load(p, map_location="cpu", weights_only=False)
                load_s = time.perf_counter() - t2
                ckpt_info = {"save_seconds": round(save_s, 4), "load_seconds": round(load_s, 4),
                             "size_mb": round(size_mb, 3), "step": ck["step"]}
        pipeline_sec = time.perf_counter() - pipeline_start
    except Exception as e:
        exceptions += 1; err = traceback.format_exc(limit=2)
        train_end = time.perf_counter(); pipeline_sec = train_end - pipeline_start
    mi = meminfo()
    case_rss_max = max(case_rss_max, mi["rss_mb"])
    min_avail = min(min_avail, mi["available_mb"])
    max_other = max(max_other, max(0.0, mi["total_mb"] - mi["available_mb"] - mi["rss_mb"]))
    total_tokens = steps * B * T
    train_sec = max(1e-9, train_end - pipeline_start)
    st = sorted(step_times) or [0.0]
    q10 = max(1, len(step_times) // 10)
    drift = (round((statistics.mean(step_times[-q10:]) / max(1e-9, statistics.mean(step_times[:q10])) - 1) * 100, 2)
             if len(step_times) >= 10 else None)
    row = {"name": name, "params": n_params, "model_config": cfg, "steps": steps, "batch_size": B,
           "seq_len": T, "total_training_tokens": total_tokens, "exceptions": exceptions,
           "status": "OK" if exceptions == 0 else "FAILED", "error": err,
           "avg_step_ms": round(statistics.mean(step_times) * 1000, 3) if step_times else None,
           "median_step_ms": round(statistics.median(step_times) * 1000, 3) if step_times else None,
           "p95_step_ms": round(st[min(len(st) - 1, int(0.95 * len(st)))] * 1000, 3) if step_times else None,
           "step_time_drift_first10_to_last10_pct": drift,
           "rss_growth_sampled_mb": round(rss_samples[-1] - rss_samples[0], 1), "rss_samples_mb": [round(x, 1) for x in rss_samples],
           "train_seconds": round(train_sec, 4), "pipeline_seconds_with_val_ckpt": round(pipeline_sec, 4),
           "train_tokens_per_second": round(total_tokens / train_sec, 1) if step_times else 0.0,
           "effective_tokens_per_second_with_val_ckpt": round(total_tokens / max(1e-9, pipeline_sec), 1) if step_times else 0.0,
           "baseline_rss_mb": round(base_mem["rss_mb"], 1), "peak_rss_mb": round(case_rss_max, 1),
           "process_high_water_rss_mb": round(peak_rss_mb(), 1),
           "mem_total_mb": round(mi["total_mb"], 1), "min_mem_available_mb": round(min_avail, 1),
           "memory_safety_margin_mb": round(min_avail, 1),
           "other_process_mem_estimate_mb": round(max_other, 1),
           "checkpoint": ckpt_info}
    return row



def run_case(name: str, cfg_kwargs: dict, steps: int, B: int, T: int, checkpoints: bool = False) -> dict:
    """每个用例在全新子进程中运行，避免上一个用例的内存分配器残留污染 RSS。"""
    spec = {"name": name, "cfg_kwargs": cfg_kwargs, "steps": steps, "B": B, "T": T, "checkpoints": checkpoints}
    r = subprocess.run([sys.executable, __file__, "--case-json", json.dumps(spec)],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        return {"name": name, "status": "FAILED", "exceptions": 1, "error": (r.stderr or r.stdout)[-500:],
                "params": 0, "steps": steps, "batch_size": B, "seq_len": T, "total_training_tokens": steps * B * T,
                "avg_step_ms": None, "p95_step_ms": None, "train_seconds": 0, "pipeline_seconds_with_val_ckpt": 0,
                "train_tokens_per_second": 0.0, "effective_tokens_per_second_with_val_ckpt": 0.0,
                "peak_rss_mb": None, "memory_safety_margin_mb": None, "other_process_mem_estimate_mb": None, "checkpoint": None}
    for line in r.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    raise RuntimeError(f"子进程无结果: {r.stdout[-300:]} {r.stderr[-300:]}")


def checkpoint_resume_probe() -> dict:
    """保存频率/恢复验证：20 步→保存→重载→续训 20 步，重复 3 次，含 96k 与 588k。"""
    out = {}
    for label, cfg in {"smoke_149k": {}, "small_694k": {"d_model": 128, "n_layers": 4, "ffn_dim": 256}}.items():
        rows = []
        for trial in range(3):
            model, n_params, _ = make_model(**cfg)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            x = torch.randint(0, 259, (2, 64)); y = torch.randint(0, 259, (2, 64))
            for _ in range(20):
                opt.zero_grad(set_to_none=True); _, l = model(x, y); l.backward(); opt.step()
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "resume.pt"
                t0 = time.perf_counter()
                torch.save({"m": model.state_dict(), "o": opt.state_dict(), "step": 20}, p); save_s = time.perf_counter() - t0
                size_mb = p.stat().st_size / 1024 / 1024
                t1 = time.perf_counter(); ck = torch.load(p, map_location="cpu", weights_only=False); load_s = time.perf_counter() - t1
                model.load_state_dict(ck["m"]); opt.load_state_dict(ck["o"])
                for _ in range(20):
                    opt.zero_grad(set_to_none=True); _, l = model(x, y); l.backward(); opt.step()
                resumed_step = ck["step"] + 20
            rows.append({"trial": trial, "save_seconds": round(save_s, 4), "load_seconds": round(load_s, 4),
                         "size_mb": round(size_mb, 3), "resumed_step": resumed_step})
        out[label] = {"params": n_params, "trials": rows,
                      "avg_save_seconds": round(statistics.mean(r["save_seconds"] for r in rows), 4),
                      "avg_load_seconds": round(statistics.mean(r["load_seconds"] for r in rows), 4),
                      "checkpoint_size_mb": rows[0]["size_mb"],
                      "estimated_overhead_every_100_steps_pct": None}
    return out


def main() -> int:
    torch.set_num_threads(os.cpu_count() or 1)
    if "--case-json" in sys.argv:
        spec = json.loads(sys.argv[sys.argv.index("--case-json") + 1])
        row = _run_case(spec["name"], spec["cfg_kwargs"], spec["steps"], spec["B"], spec["T"], spec["checkpoints"])
        print("RESULT_JSON:" + json.dumps(row, ensure_ascii=False)); return 0
    groups = {"long_run": [], "seq_len": [], "batch_size": [], "model_scale": []}
    # 1) 长时间运行（300 步，含验证+checkpoint）
    groups["long_run"].append(run_case("smoke_149k_3000steps_B2_T64", {}, steps=3000, B=2, T=64, checkpoints=True))
    groups["long_run"].append(run_case("small_694k_1000steps_B2_T64", {"d_model": 128, "n_layers": 4, "ffn_dim": 256}, steps=1000, B=2, T=64, checkpoints=True))
    # 2) 序列长度 T=64/128/256/512（B=2, 60 步）
    for T in (64, 128, 256, 512):
        groups["seq_len"].append(run_case(f"smoke_149k_T{T}_B2_60steps", {}, steps=60, B=2, T=T, checkpoints=True))
    # 3) batch size B=1/2/4/8（T=64, 60 步）
    for B in (1, 2, 4, 8):
        groups["batch_size"].append(run_case(f"smoke_149k_B{B}_T64_60steps", {}, steps=60, B=B, T=64, checkpoints=True))
    # 4) 模型规模（B=2,T=64,80 步）
    for name, cfg in {"smoke_149k": {}, "small_694k": {"d_model": 128, "n_layers": 4, "ffn_dim": 256},
                      "small_2p03m": {"d_model": 192, "n_layers": 6, "n_heads": 6, "ffn_dim": 384}}.items():
        groups["model_scale"].append(run_case(f"{name}_B2_T64_80steps", cfg, steps=80, B=2, T=64, checkpoints=True))
    ckpt = checkpoint_resume_probe()
    # 保存频率估算：每 100 步保存一次，用 long_run 有效吞吐近似
    lr_smoke = groups["long_run"][0]
    est = (ckpt["smoke_149k"]["avg_save_seconds"] * (lr_smoke["steps"] / 100.0)) / max(1e-9, lr_smoke["train_seconds"]) * 100
    ckpt["smoke_149k"]["estimated_overhead_every_100_steps_pct"] = round(est, 2)
    report = {"version": "v0.1", "generated_at": "2026-12-22",
              "environment": {"cpu_count": os.cpu_count(), "torch": torch.__version__, "platform": platform.platform(),
                              "mem_total_mb": round(meminfo()["total_mb"], 1)},
              "definition": {
                  "train_tokens_per_second": "训练 token / 训练阶段耗时",
                  "effective_tokens_per_second_with_val_ckpt": "训练 token / (数据构造+训练+固定验证+checkpoint 保存) 总耗时",
                  "memory_safety_margin_mb": "采样期间系统 MemAvailable 最低值（越低越接近内存压力）",
                  "other_process_mem_estimate_mb": "MemTotal - MemAvailable - 本进程 RSS 的最大采样值（近似）",
                  "note": "随机 token 仅测工程性能；不同 T 的负载不同，不能只比较 tokens/s，需同时看步数/总 token/总耗时。"},
              "groups": groups, "checkpoint_group": ckpt,
              "limitations": ["短时间测量，不等于数小时/数天稳定性。", "随机合成 token，不含真实数据加载与评估生成的额外成本。",
                              "峰值 RSS 为进程级，系统内存随其他进程波动。"]}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for g, rows in groups.items():
        print(f"== {g}")
        for r in rows:
            print(f"  {r['name']}: {r['params']}p {r['steps']}steps B{r['batch_size']} T{r['seq_len']} "
                  f"avg {r['avg_step_ms']}ms tok/s {r['train_tokens_per_second']} eff {r['effective_tokens_per_second_with_val_ckpt']} "
                  f"RSS {r['peak_rss_mb']}MB margin {r['memory_safety_margin_mb']}MB exc={r['exceptions']}")
    print("== checkpoint", {k: {kk: v[kk] for kk in ('params','avg_save_seconds','avg_load_seconds','checkpoint_size_mb','estimated_overhead_every_100_steps_pct')} for k,v in ckpt.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
