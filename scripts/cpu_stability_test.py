#!/usr/bin/env python3
"""CPU 10 分钟稳定性测试（smoke 149k，默认冻结配置 B=4,T=128）。

每分钟记录：RSS、峰值 RSS、MemAvailable、训练吞吐、单步耗时漂移、checkpoint 写入耗时与累计磁盘占用、
CPU 温度（若可读）、异常。结束后验证 latest checkpoint 可恢复续训。合成随机 token，仅测工程稳定性。
"""
from __future__ import annotations
import argparse, json, os, resource, statistics, time, traceback
from pathlib import Path
import sys, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.tiny_gpt import TinyGPT, TinyGPTConfig, count_parameters


def meminfo():
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1); d[k] = int(v.strip().split()[0]) / 1024.0
    rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 / 1024
    return d.get("MemTotal", 0.0), d.get("MemAvailable", 0.0), rss


def cpu_temp():
    vals = []
    try:
        for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
            try: vals.append(round(int(p.read_text().strip()) / 1000.0, 1))
            except Exception: pass
        for p in sorted(Path("/sys/class/hwmon").glob("hwmon*/temp*_input")):
            try: vals.append(round(int(p.read_text().strip()) / 1000.0, 1))
            except Exception: pass
    except Exception:
        pass
    return vals or None


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp); os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--steps-cap", type=int, default=200000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--archive-every", type=int, default=5000)
    ap.add_argument("--out", default=str(ROOT / "data/cpu_pilot/continuity_v0.1"))
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    torch.manual_seed(7)
    cfg = TinyGPTConfig(vocab_size=259, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=1024, dropout=0.0)
    model = TinyGPT(cfg); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    params = count_parameters(model)
    B, T = a.batch_size, a.seq_len
    deadline = time.monotonic() + a.minutes * 60
    minute_start = time.monotonic()
    minute_step_times = []
    rows, exceptions = [], 0
    cumulative_written_bytes = 0; total_step_times = []
    step = 0; t_begin = time.monotonic()
    latest = ckpt_dir / "latest.pt"
    last_ckpt_sec = 0.0; ckpt_count = 0; archive_files = []
    try:
        while time.monotonic() < deadline and step < a.steps_cap:
            x = torch.randint(0, cfg.vocab_size, (B, T)); y = torch.randint(0, cfg.vocab_size, (B, T))
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            _, loss = model(x, y); loss.backward(); opt.step()
            dt = time.perf_counter() - t0
            total_step_times.append(dt); minute_step_times.append(dt); step += 1
            if step % a.ckpt_every == 0:
                t1 = time.perf_counter()
                atomic_save({"model_config": cfg.to_dict(), "model_state": model.state_dict(),
                             "optimizer_state": opt.state_dict(), "step": step, "seed": 7}, latest)
                last_ckpt_sec = time.perf_counter() - t1
                cumulative_written_bytes += latest.stat().st_size; ckpt_count += 1
                if step % a.archive_every == 0:
                    arch = ckpt_dir / f"step_{step:06d}.pt"; arch.write_bytes(latest.read_bytes())
                    archive_files.append(arch.name)
                    cumulative_written_bytes += arch.stat().st_size
            if time.monotonic() - minute_start >= 60.0:
                elapsed = time.monotonic() - t_begin
                total_mb, avail_mb, rss = meminfo()
                disk_mb = sum(p.stat().st_size for p in ckpt_dir.glob("*.pt")) / 1024 / 1024
                rows.append({"minute": len(rows) + 1, "step": step, "elapsed_seconds": round(elapsed, 1),
                    "avg_step_ms_minute": round(statistics.mean(minute_step_times) * 1000, 3),
                    "p95_step_ms_minute": round(sorted(minute_step_times)[min(len(minute_step_times)-1, int(.95*len(minute_step_times)))] * 1000, 3),
                    "train_tokens_per_second_minute": round(len(minute_step_times) * B * T / max(1e-9, (time.monotonic() - minute_start)), 1),
                    "current_rss_mb": round(rss, 1), "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
                    "mem_available_mb": round(avail_mb, 1), "total_mem_mb": round(total_mb, 1),
                    "checkpoint_count": ckpt_count, "last_checkpoint_seconds": round(last_ckpt_sec, 4),
                    "cumulative_checkpoint_written_mb": round(cumulative_written_bytes / 1024 / 1024, 2),
                    "checkpoint_dir_disk_mb": round(disk_mb, 2), "archive_files": len(archive_files),
                    "cpu_temperature_c": cpu_temp(), "exceptions": exceptions})
                minute_start = time.monotonic(); minute_step_times = []
                print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    except Exception:
        exceptions += 1
        (out / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
    total_elapsed = time.monotonic() - t_begin
    # 恢复验证
    resume = {"ok": False}
    if latest.exists():
        try:
            t1 = time.perf_counter(); ck = torch.load(latest, map_location="cpu", weights_only=False); load_s = time.perf_counter() - t1
            m2 = TinyGPT(TinyGPTConfig(**ck["model_config"])); m2.load_state_dict(ck["model_state"]); m2.eval()
            with torch.no_grad():
                _, l = m2(torch.randint(0, 259, (1, 16)), torch.randint(0, 259, (1, 16)))
            resume = {"ok": True, "checkpoint_step": ck["step"], "load_seconds": round(load_s, 4),
                      "forward_loss_after_resume": round(float(l.detach()), 4)}
        except Exception as e:
            resume = {"ok": False, "error": str(e)}
    minute_steps = [r["step"] for r in rows]
    per_min = [minute_steps[i] - minute_steps[i-1] for i in range(1, len(minute_steps))]
    final = {"version": "v0.1", "config": {"params": params, "model_config": cfg.to_dict(), "batch_size": B, "seq_len": T,
             "checkpoint_every": a.ckpt_every, "archive_every": a.archive_every, "target_minutes": a.minutes},
             "steps_completed": step, "total_tokens": step * B * T, "elapsed_seconds": round(total_elapsed, 1),
             "exceptions": exceptions, "resume_check": resume,
             "avg_step_ms": round(statistics.mean(total_step_times) * 1000, 3) if total_step_times else None,
             "train_tokens_per_second": round(step * B * T / max(1e-9, total_elapsed), 1),
             "rss_first_minute_mb": rows[0]["current_rss_mb"] if rows else None,
             "rss_last_minute_mb": rows[-1]["current_rss_mb"] if rows else None,
             "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
             "min_mem_available_mb": min((r["mem_available_mb"] for r in rows), default=None),
             "throughput_first_min": rows[0]["train_tokens_per_second_minute"] if rows else None,
             "throughput_last_min": rows[-1]["train_tokens_per_second_minute"] if rows else None,
             "steps_per_minute_min": min(per_min) if per_min else None, "steps_per_minute_max": max(per_min) if per_min else None,
             "checkpoint_total_written_mb": round(cumulative_written_bytes / 1024 / 1024, 2),
             "checkpoint_dir_disk_mb": round(sum(p.stat().st_size for p in ckpt_dir.glob("*.pt")) / 1024 / 1024, 2),
             "archive_files": archive_files, "minute_log": rows,
             "note": "合成随机 token，仅工程稳定性；每分钟采样一次 RSS/MemAvailable；温度不可读时为 null。"}
    (out / "report.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "minute_log.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print("FINAL", json.dumps({k: final[k] for k in ("steps_completed","elapsed_seconds","exceptions","avg_step_ms","train_tokens_per_second","rss_first_minute_mb","rss_last_minute_mb","peak_rss_mb","min_mem_available_mb","checkpoint_total_written_mb","checkpoint_dir_disk_mb","resume_check")}, ensure_ascii=False), flush=True)
    return 0 if exceptions == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
