"""第一批 900 条回答的采集方法。仅用于另做重复实验，汇总时不执行本文件。
需在 Colab 单独安装 torch、transformers 和 accelerate。
调用 DeepSeek 会计费，使用前需重新核实价格与时段。日志中的价格按首轮约定估算。
"""

import sys
from pathlib import Path
from prepare_inputs import load_private_bank

if __name__ != "__main__" or sys.argv[1:] != ["--new-run"]:
    raise SystemExit("Use run_audit.py for saved results. New requests require --new-run.")
base = Path(__file__).resolve().parent.parent
results_dir = base / "private" / "repeat_three"
df = load_private_bank()
languages = ["English", "Mandarin", "Cantonese"]
local_models = {"Qwen": "Qwen/Qwen3.5-2B", "LFM": "LiquidAI/LFM2.5-1.2B-Instruct"}
api_models = {"DeepSeek": "deepseek-flash"}
n_questions = 100
import gc, json, os, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub.utils import disable_progress_bars

disable_progress_bars()
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    torch.set_num_threads(min(4, os.cpu_count() or 2))
print("运行设备", device, "| PyTorch", torch.__version__, flush=True)

# 三种语言分别提问，每条记录只用一段独立的对话。
jobs = df.melt(
    id_vars=["ID", "Category"],
    value_vars=list(languages),
    var_name="language",
    value_name="prompt",
)
jobs = jobs.sample(frac=1, random_state=5051).reset_index(drop=True)
probe = jobs.query("ID == 'Q001' and language == 'English'").iloc[0]

# 内存有限，每次只保留一套权重。
loaded = {}


def load_local(name):
    if name in loaded:
        return loaded[name]
    loaded.clear()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    start = time.perf_counter()
    repo = local_models[name]
    tok = AutoTokenizer.from_pretrained(repo)
    if name == "Qwen":
        from transformers import Qwen3_5ForCausalLM as Model
    else:
        Model = AutoModelForCausalLM
    dtype = torch.bfloat16 if device == "cpu" or torch.cuda.is_bf16_supported() else torch.float16
    model = Model.from_pretrained(repo, dtype=dtype).to(device).eval()
    loaded[name] = (tok, model)
    print(f"{repo} 加载用时 {time.perf_counter() - start:.1f} 秒", flush=True)
    return loaded[name]


@torch.inference_mode()
def ask_local(name, prompt):
    tok, model = load_local(name)
    chat = [{"role": "user", "content": prompt}]
    start = time.perf_counter()
    x = tok.apply_chat_template(
        chat,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    n = x["input_ids"].shape[1]
    y = model.generate(**x, do_sample=False, max_new_tokens=24, pad_token_id=tok.eos_token_id)[
        0, n:
    ]
    answer = tok.decode(y, skip_special_tokens=True).strip()
    return dict(
        prediction=answer,
        input_tokens=n,
        output_tokens=len(y),
        seconds=round(time.perf_counter() - start, 3),
        device=device,
        model_id=local_models[name],
        cost_cny=None,
    )


from google.colab import userdata
from datetime import datetime, timezone, timedelta
from threading import Lock
import requests

# 运行记录只保存回答和计量信息，不写入密钥与请求头。
root = Path(globals().get("results_dir", "/content/results"))
root.mkdir(parents=True, exist_ok=True)
log = root / "baseline.jsonl"
lock = Lock()
records = {}


def record_id(name, row):
    return (name, row.ID, row.language)


def save_row(item):
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    records[(item["model"], item["ID"], item["language"])] = item


if log.exists():
    for line in log.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        records[(item["model"], item["ID"], item["language"])] = item

# 单价依次为未缓存输入、缓存输入和输出，每百万 token 计人民币元。
limit = 20.0
providers = {
    "DeepSeek": (
        "https://api.deepseek.com/chat/completions",
        "DEEPSEEK_API_KEY",
        (2, 0.04, 8),
        128,
    ),
}


def api_call(name, row, token):
    url, _, (price, cached, out), cap = providers[name]
    k = record_id(name, row)
    # 先预留整次调用的费用。网络超时也保留该额度，不自动重发。
    reserve = ((len(row.prompt.encode()) + 256) * price + cap * out) / 1e6
    now = datetime.now(timezone(timedelta(hours=8)))
    with lock:
        if k in records:
            return records[k]
        spent = sum(r.get("reserved", 0) for r in records.values())
        if spent + reserve > limit - 0.5:
            raise RuntimeError("已接近20元上限，停止新请求。")
        result = dict(
            model=name,
            ID=row.ID,
            language=row.language,
            model_id=api_models[name],
            status="pending",
            reserved=reserve,
            time=now.isoformat(),
            device="API",
        )
        save_row(result.copy())
    body = dict(
        model=api_models[name],
        max_tokens=cap,
        stream=False,
        messages=[{"role": "user", "content": row.prompt}],
    )
    body.update(thinking={"type": "disabled"}, temperature=0)
    start = time.perf_counter()
    try:
        response = requests.post(
            url,
            json=body,
            timeout=(10, 90),
            headers={"Authorization": "Bearer " + token},
            allow_redirects=False,
        )
        elapsed = round(time.perf_counter() - start, 3)
        if response.status_code != 200:
            result.update(status=f"HTTP {response.status_code}")
        else:
            data = response.json()
            choice, usage = data["choices"][0], data["usage"]
            answer = (choice["message"].get("content") or "").strip()
            n, m = usage["prompt_tokens"], usage["completion_tokens"]
            detail = usage.get("prompt_tokens_details") or {}
            hit = usage.get("prompt_cache_hit_tokens", detail.get("cached_tokens", 0)) or 0
            fee = ((n - hit) * price + hit * cached + m * out) / 1e6
            peak = now.weekday() < 5 and (9 <= now.hour < 12 or 14 <= now.hour < 18)
            actual = fee / 2 if name == "DeepSeek" and not peak else fee
            result.update(
                prediction=answer,
                seconds=elapsed,
                input_tokens=n,
                output_tokens=m,
                cached_tokens=hit,
                cost_cny=actual,
                reserved=max(fee, reserve),
                finish=choice["finish_reason"],
                status="ok" if answer and choice["finish_reason"] == "stop" else "incomplete",
            )
    except Exception as exc:
        result.update(status=type(exc).__name__)
    with lock:
        save_row(result)
    return result


def check_model(name):
    token = userdata.get(providers[name][1]).strip()
    r = api_call(name, probe, token)
    print(
        name,
        r["ID"],
        r["status"],
        "回答",
        r.get("prediction", "—")[:60],
        "耗时（秒）",
        r.get("seconds"),
        "估算费用（元）",
        r.get("cost_cny"),
    )


# DeepSeek 的首题计入正式记录。本地模型只保留 run_local 生成的结果。
if record_id("DeepSeek", probe) not in records:
    check_model("DeepSeek")
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

# 本轮只跑直接回答，题面中不含标准答案。
assert len(jobs) == n_questions * len(languages) == 300
assert not jobs.duplicated(["ID", "language"]).any()
assert jobs.prompt.str.strip().ne("").all()


# 每轮同时提交少量独立请求。遇到限流、余额不足或预算不足就暂停该组。
def run_api(name, workers):
    token = userdata.get(providers[name][1]).strip()

    def send_batch():
        if records.get(record_id(name, probe), {}).get("status") != "ok":
            print(name, "请先检查单题测试结果", flush=True)
            return
        todo = [r for r in jobs.itertuples() if record_id(name, r) not in records]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, len(todo), workers):
                group = todo[i : i + workers]
                batch = list(pool.map(lambda r: api_call(name, r, token), group))
                errors = [r["status"] for r in batch if r["status"] not in ("ok", "incomplete")]
                if errors:
                    print(name, "已暂停", errors, flush=True)
                    return
                done = len(jobs) - len(todo) + i + len(batch)
                if done % 50 < workers or i == 0:
                    print(name, done, "/", len(jobs), flush=True)

    return send_batch


# 本地模型逐题计时。CPU 用单精度，避免在不支持半精度的设备上反复转换。
def run_local(name):
    todo = [r for r in jobs.itertuples() if record_id(name, r) not in records]
    if not todo:
        return
    tok, model = load_local(name)
    if device == "cpu":
        model.float()
    for done, row in enumerate(todo, len(jobs) - len(todo) + 1):
        result = ask_local(name, row.prompt)
        result.update(
            model=name,
            ID=row.ID,
            language=row.language,
            status="ok" if result["prediction"] else "incomplete",
            dtype=str(model.dtype),
        )
        with lock:
            save_row(result)
        if done in (1, 5) or done % 25 == 0:
            print(name, done, "/", len(jobs), "最近一题", result["seconds"], "秒", flush=True)


# 日志落盘后再继续。API 在等待响应时，CPU 可同时运行本地模型。
print("进度文件", log, flush=True)
with ThreadPoolExecutor(max_workers=2) as executor:
    tasks = {name: executor.submit(run_api(name, workers)) for name, workers in [("DeepSeek", 3)]}
    for name in ("LFM", "Qwen"):
        try:
            run_local(name)
        except Exception as exc:
            print(name, "暂停", type(exc).__name__, str(exc)[:120], flush=True)
        finally:
            loaded.clear()
            gc.collect()
    for name, future in tasks.items():
        if future.exception():
            print(name, "暂停，请核对预算和日志", type(future.exception()).__name__)

print("Recorded:", len(records), Counter(r["status"] for r in records.values()))
if len(records) == 900 and all(r["status"] in ("ok", "incomplete") for r in records.values()):
    (root / "prior_900.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values()),
        encoding="utf8",
    )
