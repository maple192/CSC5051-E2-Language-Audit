"""补跑豆包的 300 条直接回答。只提交题面，不提交标准答案、其他模型回答或用户资料。"""

import json
import time
import re
import hashlib
import threading
import random
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

MODEL = "doubao-seed-2-1-lite-260915"
ENDPOINT = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
LIMIT_CNY = 1.0
CAP = 128
PRICES = (0.80, 0.16, 2.70)  # 每百万 Token（未缓存输入、缓存命中、输出）。按常规在线推理估算。


def write_line(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_rows(path):
    if not path.is_file():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def run_ark(jobs, folder, get_secret, workers=3):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    result = folder / "E2_Doubao_results.jsonl"
    budget = folder / "E2_Doubao_attempts.jsonl"
    valid_ids = {
        (f"Q{i:03d}", lang) for i in range(1, 101) for lang in ("Cantonese", "English", "Mandarin")
    }
    assert len(jobs) == 300 and {(i, l) for i, l, p in jobs} == valid_ids
    assert all(0 < len(p.encode()) < 1000 for i, l, p in jobs)
    sig = hashlib.sha256(json.dumps([MODEL, jobs], ensure_ascii=False).encode()).hexdigest()
    saved = load_rows(result)
    ledger = load_rows(budget)
    if any(r["run_id"] != sig for r in saved + ledger):
        raise ValueError("目录下存在其他版本的进度文件，已停止。")
    have = {(r["ID"], r["language"]) for r in saved}
    if len(have) != len(saved) or not have.issubset(valid_ids):
        raise ValueError("进度文件题号不一致。")
    todo = [job for job in jobs if tuple(job[:2]) not in have]
    print("豆包已有", len(saved), "条，还需", len(todo), "条。", flush=True)
    if not todo:
        return result
    try:
        token = get_secret().strip()
        if not token:
            raise ValueError()
    except Exception:
        print("未取到 ARK_API_KEY，请确认本笔记本有读取权限。")
        return None
    lock = threading.Lock()
    # 超时也保留本次额度，防止后续请求超出预算。每次请求按保守输入上界和最长输出预留。
    reserved = max(sum(r["reserve"] for r in ledger), sum(r["reserved"] for r in saved))

    def ask(job):
        nonlocal reserved
        num, lang, prompt = job
        unit, hitunit, output = PRICES
        reserve = ((len(prompt.encode()) + 1024) * unit + CAP * output) / 1e6
        body = dict(
            model=MODEL,
            stream=False,
            thinking={"type": "disabled"},
            temperature=0,
            max_tokens=CAP,
            messages=[{"role": "user", "content": prompt}],
        )
        for trial in range(3):
            when = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
            with lock:
                if reserved + reserve > LIMIT_CNY - 0.02:
                    return "达到预算保护线"
                reserved += reserve
                write_line(
                    budget, dict(run_id=sig, ID=num, language=lang, reserve=reserve, time=when)
                )
            start = time.perf_counter()
            try:
                response = requests.post(
                    ENDPOINT,
                    headers={"Authorization": "Bearer " + token},
                    json=body,
                    timeout=(12, 75),
                    allow_redirects=False,
                )
                elapsed = round(time.perf_counter() - start, 3)
                if response.status_code != 200:
                    if response.status_code in (429, 502, 503) and trial < 2:
                        time.sleep((5, 15)[trial])
                        continue
                    try:
                        code = str(response.json().get("error", {}).get("code", ""))
                    except Exception:
                        code = ""
                    return (
                        "HTTP "
                        + str(response.status_code)
                        + " "
                        + (code if re.fullmatch(r"[a-zA-Z0-9._-]{1,65}", code) else "")
                    )
                obj = response.json()
                choice = obj["choices"][0]
                usage = obj["usage"]
                n = int(usage["prompt_tokens"])
                m = int(usage["completion_tokens"])
                cache = int(
                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
                )
                if not (0 <= cache <= n <= 32768 and 0 <= m <= CAP):
                    return "用量超出配置范围"
                ans = (choice["message"].get("content") or "").strip()
                finish = choice.get("finish_reason")
                fee = ((n - cache) * unit + cache * hitunit + m * output) / 1e6
                rec = dict(
                    model="Doubao",
                    ID=num,
                    language=lang,
                    model_id=MODEL,
                    returned_model=obj.get("model", MODEL),
                    status="ok" if ans and finish == "stop" else "incomplete",
                    reserved=reserve,
                    time=when,
                    device="API",
                    prediction=ans,
                    seconds=elapsed,
                    input_tokens=n,
                    output_tokens=m,
                    cached_tokens=cache,
                    cost_cny=fee,
                    finish=finish,
                    run_id=sig,
                )
                with lock:
                    write_line(result, rec)
                    saved.append(rec)
                if fee > reserve:
                    return "实际用量异常，暂停"
                return None
            except Exception as exc:
                return type(exc).__name__

    # 首条取自正式样本，避免为连通性测试额外扣费。
    err = ask(todo[0])
    if err:
        print("首题未通过，已暂停。", err, flush=True)
        return result if saved else None
    print("首题请求成功，已写入进度。模型", MODEL, "，回答状态", saved[-1]["status"], flush=True)
    if saved[-1]["status"] != "ok":
        print("回答未正常结束，暂停检查。")
        return result
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for pos in range(1, len(todo), workers):
            group = todo[pos : pos + workers]
            errors = [e for e in pool.map(ask, group) if e]
            if errors:
                print("本轮暂停，保留已完成记录。", errors, flush=True)
                break
            if len(saved) % 30 < workers or len(saved) == 300:
                print("Doubao", len(saved), "/ 300", flush=True)
    print(
        "已保存",
        len(saved),
        "条。按公示单价估算",
        round(sum(r["cost_cny"] for r in saved), 6),
        "元。",
        flush=True,
    )
    return result


def run_in_colab(jobs):
    from google.colab import userdata, files

    path = run_ark(jobs, "/content/E2_Ark21", lambda: userdata.get("ARK_API_KEY"))
    if path:
        print("下载结果文件", path.name, flush=True)
        files.download(str(path))
    return path
