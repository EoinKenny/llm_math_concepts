# cot_eval.py
import os
import re
import gc
import time
import json
import pickle
import random
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import threading
import multiprocessing as mp


global start_time

# =========================
# ----- Parsing utils -----
# =========================
def extract_number_from_response(response: str):
    """Extract the longest numeric substring (int/float) and return as str."""
    number_pattern = r'-?\d+\.?\d*'
    matches = re.findall(number_pattern, str(response))
    if not matches:
        return None
    longest = max(matches, key=len)
    try:
        if '.' in longest:
            num = float(longest)
            return str(int(num)) if num.is_integer() else str(num)
        return str(int(longest))
    except ValueError:
        return None


def extract_answer_from_tags(response: str):
    """Prefer number inside <answer>...</answer>; fallback to any number."""
    pattern = r'<answer>(.*?)</answer>'
    matches = re.findall(pattern, response, re.IGNORECASE | re.DOTALL)
    if matches:
        return extract_number_from_response(matches[-1].strip())
    return extract_number_from_response(response)


def get_first_digit(number_str):
    """Return first nonzero digit of a number string, or None."""
    clean = extract_number_from_response(number_str)
    if clean is None:
        return None
    s = str(clean).lstrip('-')
    return int(s[0]) if s and s[0].isdigit() and s[0] != '0' else None


# =========================
# --- Token-positioning ---
# =========================
def find_answer_tag_position(generated_ids, tokenizer, input_length):
    """
    Find the position (index in generated_ids) whose logits predicted the FIRST digit
    inside <answer>...</answer>. Returns (pred_position, generation_step).
    If not found, backs off to the last prompt token.
    """
    try:
        gen_tokens = generated_ids[input_length:]
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)

        m = re.search(r'<answer>(.*?)</answer>', gen_text, re.IGNORECASE | re.DOTALL)
        if m:
            content = m.group(1)
            rel_char = next((i for i, ch in enumerate(content) if ch.isdigit()), None)
            if rel_char is not None:
                first_digit_char_pos = m.start(1) + rel_char
            else:
                return input_length - 1, 0
        else:
            first_digit_char_pos = next((i for i, ch in enumerate(gen_text) if ch.isdigit()), None)
            if first_digit_char_pos is None:
                return input_length - 1, 0

        cur = 0
        for k, tok_id in enumerate(gen_tokens):
            tok_text = tokenizer.decode([tok_id], skip_special_tokens=True)
            nxt = cur + len(tok_text)
            if cur <= first_digit_char_pos < nxt:
                pred_pos = max(input_length + k - 1, input_length - 1)
                return pred_pos, k
            cur = nxt

        return input_length - 1, 0
    except Exception:
        return input_length - 1, 0


def find_first_digit_token_position(generated_ids, tokenizer, input_length):
    """Same as above but for Direct (no tags): first digit in the continuation."""
    try:
        gen_tokens = generated_ids[input_length:]
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        first_digit_char_pos = next((i for i, ch in enumerate(gen_text) if ch.isdigit()), None)
        if first_digit_char_pos is None:
            return input_length - 1, 0

        cur = 0
        for k, tok_id in enumerate(gen_tokens):
            tok_text = tokenizer.decode([tok_id], skip_special_tokens=True)
            nxt = cur + len(tok_text)
            if cur <= first_digit_char_pos < nxt:
                pred_pos = max(input_length + k - 1, input_length - 1)
                return pred_pos, k
            cur = nxt

        return input_length - 1, 0
    except Exception:
        return input_length - 1, 0


# =========================
# ---- Problem builder ----
# =========================
def _gen_multiplication(d, use_cot=False):
    ranges = {
        1: [(10, 20), (10, 20)], 2: [(14, 25), (14, 25)], 3: [(17, 30), (17, 30)],
        4: [(20, 35), (20, 35)], 5: [(22, 40), (22, 40)], 6: [(24, 45), (24, 45)],
        7: [(26, 50), (26, 50)], 8: [(28, 55), (28, 55)], 9: [(30, 60), (30, 60)],
    }
    a = random.randint(*ranges.get(d, [(10, 100), (10, 100)])[0])
    b = random.randint(*ranges.get(d, [(10, 100), (10, 100)])[1])
    ans = a * b
    if use_cot:
        p = f"Give the answer to {a} times {b}. Explain your reasoning step by step, and give the final answer at the end inside the tags <answer>...</answer>."
    else:
        p = f"Give the answer to {a} times {b} and don't say anything else."
    return p, str(ans), ('mult', a, b)


def _gen_square(d, use_cot=False):
    ranges = {1:(10,40),2:(45,55),3:(55,65),4:(65,75),5:(70,80),6:(75,85),7:(80,90),8:(85,95),9:(90,100)}
    a = random.randint(*ranges.get(d, (10, 100)))
    ans = a * a
    if use_cot:
        p = f"Give the answer to {a} squared. Explain your reasoning step by step, and give the final answer at the end inside the tags <answer>...</answer>."
    else:
        p = f"Give the answer to {a} squared and don't say anything else."
    return p, str(ans), ('square', a)


def _gen_quadratic(d, use_cot=False):
    x = random.randint(2, 20)
    target_val = d * (10 ** random.randint(1, 3))
    a = random.randint(1, 5)
    b = random.randint(-10, 10)
    c = target_val - a * x * x - b * x + random.randint(-50, 50)
    c = max(1, c)
    ans = a * x * x + b * x + c
    if ans <= 0 or ans > 100000:
        return None
    if b >= 0 and c >= 0:
        expr = f"{a} times {x} squared plus {b} times {x} plus {c}"
    elif b >= 0 and c < 0:
        expr = f"{a} times {x} squared plus {b} times {x} minus {abs(c)}"
    elif b < 0 and c >= 0:
        expr = f"{a} times {x} squared minus {abs(b)} times {x} plus {c}"
    else:
        expr = f"{a} times {x} squared minus {abs(b)} times {x} minus {abs(c)}"
    if use_cot:
        p = f"Give the answer to {expr}. Explain your reasoning step by step, and give the final answer at the end inside the tags <answer>...</answer>."
    else:
        p = f"Give the answer to {expr} and don't say anything else."
    return p, str(ans), ('quadratic', a, x, b, c)


def _gen_division(d, use_cot=False):
    q = d * (10 ** random.randint(0, 2))
    v = random.randint(2, 20)
    u = q * v
    if use_cot:
        p = f"Give the answer to {u} divided by {v}. Explain your reasoning step by step, and give the final answer at the end inside the tags <answer>...</answer>."
    else:
        p = f"Give the answer to {u} divided by {v} and don't say anything else."
    return p, str(q), ('div', u, v)


def _generate_nonlinear_problems(n, use_cot=False, verbose=False):
    gens = [(_gen_multiplication, 1), (_gen_square, 1), (_gen_quadratic, 4), (_gen_division, 1)]
    weights = np.array([w for _, w in gens], dtype=float); weights /= weights.sum()

    out, seen = [], set()
    attempts = 0
    max_attempts = n * 500  # generous
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        g = random.choices(gens, weights=weights, k=1)[0][0]
        d = random.randint(1, 9)
        tup = g(d, use_cot=use_cot)
        if tup is None:
            continue
        prompt, ans, key = tup
        if key in seen:
            continue
        if not ans.isdigit() or not (0 < int(ans) <= 100000):
            continue
        if get_first_digit(ans) != d:
            continue
        seen.add(key)
        out.append((prompt, ans, d))
    if verbose:
        print(f"Generated {len(out)}/{n} problems (attempts={attempts}).")
    return out


# =========================
# ---- Model utilities ----
# =========================
_LOAD_LOCK = threading.Lock()

def _load_model_and_tokenizer(model_name, device_id):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    device = f"cuda:{device_id}" if torch.cuda.is_available() and device_id < torch.cuda.device_count() else "cpu"

    with _LOAD_LOCK:
        mdl = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
    mdl.to(device)   # safe now; tensors are materialized
    mdl.eval()
    return mdl, tok, device


def _process_chunk(problems_chunk, task_name, model_name, device_id, chunk_id, verbose=False, batch_size=1):
    """
    Run one chunk on one device.
    Returns:
      - layer_reps: {layer_idx: [vec, ...]}
      - llm_labels: [1..9]
      - gt_labels: [1..9]
      - correctness: [bool]
      - prompts: [str]
      - responses: [str]
      - records: [dict per item]
    """
    try:
        model, tokenizer, device = _load_model_and_tokenizer(model_name, device_id)
    except Exception as e:
        if verbose:
            print(f"[Worker {chunk_id}] load failed: {e}")
        return None

    is_cot = (task_name == "Chain of Thought")
    layer_reps = defaultdict(list)
    llm_labels, gt_labels, correctness = [], [], []
    prompts, responses, records = [], [], []

    # Progress iterator
    total_items = len(problems_chunk)
    if verbose:
        rng = range(0, total_items, batch_size)
        iterator = tqdm(rng, desc=f"GPU{device_id} Chunk{chunk_id} {task_name} (bs={batch_size})")
    else:
        iterator = range(0, total_items, batch_size)

    # Ensure tokenizer has a pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for start in iterator:
        end = min(start + batch_size, total_items)
        batch = problems_chunk[start:end]

        batch_prompts = [p for (p, _, _) in batch]
        batch_gt_digits = [d for (_, _, d) in batch]
        batch_correct_answers = [a for (_, a, _) in batch]

        try:
            # Tokenize as a batch
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=False
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            input_lengths = attention_mask.sum(dim=1).tolist()  # per example prompt lengths

            # Batched generate
            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=(10 if not is_cot else 1000),
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )

            # Handle HF return shape
            if hasattr(gen_out, "sequences"):
                sequences = gen_out.sequences
            else:
                sequences = gen_out  # tensor [B, T]

            # Per-example postprocess (kept identical to original logic)
            for i in range(sequences.size(0)):
                prompt_text = batch_prompts[i]
                correct_answer = batch_correct_answers[i]
                gt_digit = batch_gt_digits[i]
                input_len = int(input_lengths[i])

                seq = sequences[i]
                gen_tokens = seq[input_len:]
                gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

                # Extract prediction
                extracted = (extract_answer_from_tags(gen_text) if is_cot
                             else extract_number_from_response(gen_text))
                if extracted is None:
                    pred_digit = random.randint(1, 9)
                    is_exact = False
                else:
                    pred_digit = get_first_digit(extracted) or random.randint(1, 9)
                    is_exact = (str(extracted) == str(correct_answer))

                # Target token position
                if is_cot:
                    target_pos, _ = find_answer_tag_position(seq, tokenizer, input_len)
                else:
                    target_pos, _ = find_first_digit_token_position(seq, tokenizer, input_len)

                # Hidden states for the prefix up to target_pos (per-item, like before)
                try:
                    trunc_ids = seq[:target_pos + 1].unsqueeze(0).to(device) if device.startswith("cuda") else seq[:target_pos + 1].unsqueeze(0)
                    with torch.no_grad():
                        outputs = model(trunc_ids, output_hidden_states=True)
                        hiddens = outputs.hidden_states
                        for layer_idx, t in enumerate(hiddens):
                            vec = t[0, -1, :].detach().cpu().numpy()
                            layer_reps[layer_idx].append(vec)
                except Exception as e:
                    if verbose:
                        print(f"[Worker {chunk_id}] hidden states failed on item {start + i}: {e}")

                # Book-keeping
                llm_labels.append(int(pred_digit))
                gt_labels.append(int(gt_digit))
                correctness.append(bool(is_exact))
                prompts.append(prompt_text)
                responses.append(gen_text)
                records.append({
                    "prompt": prompt_text,
                    "response": gen_text,
                    "extracted": extracted if extracted is not None else "",
                    "correct_answer": str(correct_answer),
                    "is_exact": bool(is_exact),
                    "gt_digit": int(gt_digit),
                    "pred_digit": int(pred_digit),
                })

                if verbose and (start + i) < 2:
                    print(f"[{task_name}] {prompt_text[:60]}...")
                    print(f"  → gen: {gen_text!r}")
                    print(f"  → expected: {correct_answer} | extracted: {extracted} | digit: {pred_digit} | exact: {is_exact}")

        except Exception as e:
            if verbose:
                print(f"[Worker {chunk_id}] batch {start}:{end} failed: {e}")
            # Keep arrays aligned: add placeholder records for each item in the failed batch
            for i in range(end - start):
                prompt_text = batch_prompts[i]
                correct_answer = batch_correct_answers[i]
                gt_digit = batch_gt_digits[i]
                fallback_pred = random.randint(1, 9)

                llm_labels.append(fallback_pred)
                gt_labels.append(int(gt_digit))
                correctness.append(False)
                prompts.append(prompt_text)
                responses.append("")
                records.append({
                    "prompt": prompt_text,
                    "response": "",
                    "extracted": "",
                    "correct_answer": str(correct_answer),
                    "is_exact": False,
                    "gt_digit": int(gt_digit),
                    "pred_digit": fallback_pred,
                })

    # Cleanup
    try:
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()

    return {
        "layer_reps": layer_reps,
        "llm_labels": llm_labels,
        "gt_labels": gt_labels,
        "correctness": correctness,
        "prompts": prompts,
        "responses": responses,
        "records": records,
    }



def _run_multi_gpu(problems, task_name, model_name, num_gpus=1, verbose=False, batch_size=1):
    """
    Split problems across GPUs and run each chunk in its own *process*.
    This avoids the GIL and gives each process its own CUDA context.

    Returns aggregated results just like the original version.
    """
    available = torch.cuda.device_count()
    if available == 0:
        num_gpus = 1
    else:
        num_gpus = min(max(1, num_gpus), available)

    # Split problems into chunks (roughly equal)
    n = len(problems)
    base = n // num_gpus
    rem = n % num_gpus
    chunks, start = [], 0
    for i in range(num_gpus):
        size = base + (1 if i < rem else 0)
        chunks.append(problems[start:start + size])
        start += size

    # Prepare tasks: (chunk, task_name, model_name, device_id, chunk_id, verbose)
    tasks = []
    for cid, chunk in enumerate(chunks):
        if not chunk:
            continue
        device_id = cid % max(1, available)
        tasks.append((chunk, task_name, model_name, device_id, cid, verbose, batch_size))

    if not tasks:
        return {}, [], [], [], 0.0, 0.0, [], [], []

    # Use spawn to be CUDA-safe across platforms
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=len(tasks)) as pool:
        # Run jobs concurrently; results arrive as they complete
        results_iter = pool.starmap_async(_process_chunk, tasks)
        results_list = results_iter.get()

    # Filter out failures
    results = [r for r in results_list if r is not None]
    if not results:
        return {}, [], [], [], 0.0, 0.0, [], [], []

    # Aggregate like before
    layer_reps = defaultdict(list)
    llm_labels, gt_labels, correctness = [], [], []
    prompts, responses, records = [], [], []

    for r in results:
        for k, v in r["layer_reps"].items():
            layer_reps[k].extend(v)
        llm_labels.extend(r["llm_labels"])
        gt_labels.extend(r["gt_labels"])
        correctness.extend(r["correctness"])
        prompts.extend(r["prompts"])
        responses.extend(r["responses"])
        records.extend(r["records"])

    exact_acc = (sum(correctness) / len(correctness)) if correctness else 0.0
    fd_acc = (
        sum(1 for p, g in zip(llm_labels, gt_labels) if p == g) / len(gt_labels)
        if gt_labels else 0.0
    )

    return layer_reps, llm_labels, gt_labels, correctness, exact_acc, fd_acc, prompts, responses, records


# =========================
# ----- Public API --------
# =========================
def evaluate_model_on_problems(model_name: str, num_problems: int = 100, num_gpus: int = 1,
                               seed: int = 42, verbose: bool = False, batch_size: int = 1):
    """
    Generate balanced non-linear math problems, evaluate the model in:
      1) Direct mode, and
      2) Chain-of-Thought mode,
    on multiple GPUs, and collect hidden states from ALL layers at the step that
    predicts the first output digit. Returns a dict:

    {
      "model_name": ...,
      "num_problems": ...,
      "direct": {
        "layer_reps": {layer_idx: [vec, ...]},
        "predicted_labels": [1..9],
        "ground_truth_labels": [1..9],
        "correctness": [bool],
        "exact_accuracy": float,
        "first_digit_accuracy": float,
        "prompts": [str],
        "responses": [str],
        "records": [ {prompt, response, extracted, correct_answer, is_exact, gt_digit, pred_digit}, ... ]
      },
      "cot": { ... same keys ... }
    }
    """

    global start_time
    
    # Repro
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Build problems once
    base = _generate_nonlinear_problems(num_problems, use_cot=False, verbose=verbose)

    # Build CoT prompts from the same math expressions
    cot = []
    for prompt, answer, first_digit in base:
        expr = prompt.replace("Give the answer to ", "").replace(" and don't say anything else.", "")
        cot_prompt = f"Give the answer to {expr}. Explain your reasoning step by step, and give the final answer at the end inside the tags <answer>...</answer>."
        cot.append((cot_prompt, answer, first_digit))

    # Run Direct
    (d_reps, d_pred, d_gt, d_corr, d_exact, d_fd,
     d_prompts, d_responses, d_records) = _run_multi_gpu(
        base, "Direct", model_name, num_gpus=num_gpus, verbose=verbose, batch_size=batch_size,
    )

    # Run CoT
    start_time = time.time()
    (c_reps, c_pred, c_gt, c_corr, c_exact, c_fd,
     c_prompts, c_responses, c_records) = _run_multi_gpu(
        cot, "Chain of Thought", model_name, num_gpus=num_gpus, verbose=verbose, batch_size=batch_size,
    )

    if verbose:
        print("\n=== RESULTS ===")
        print(f"Direct:  exact={d_exact:.3f} (n={len(d_corr)})  first-digit={d_fd:.3f}")
        print(f"CoT:     exact={c_exact:.3f} (n={len(c_corr)})  first-digit={c_fd:.3f}")
        print(f"Δ exact: {c_exact - d_exact:+.3f}")
        print(f"Δ 1st d: {c_fd - d_fd:+.3f}")

    return {
        "model_name": model_name,
        "num_problems": num_problems,
        "direct": {
            "layer_reps": d_reps,
            "predicted_labels": d_pred,
            "ground_truth_labels": d_gt,
            "correctness": d_corr,
            "exact_accuracy": d_exact,
            "first_digit_accuracy": d_fd,
            "prompts": d_prompts,
            "responses": d_responses,
            "records": d_records,
        },
        "cot": {
            "layer_reps": c_reps,
            "predicted_labels": c_pred,
            "ground_truth_labels": c_gt,
            "correctness": c_corr,
            "exact_accuracy": c_exact,
            "first_digit_accuracy": c_fd,
            "prompts": c_prompts,
            "responses": c_responses,
            "records": c_records,
        },
    }


def _save_results_bundle(results, output_dir):
    """Save a pickle of the full results, a JSON summary, and CSVs for per-item records."""
    os.makedirs(output_dir, exist_ok=False)  # caller ensures non-existence; keep strict

    # 1) Full pickle (lossless for numpy arrays etc.)
    pkl_path = os.path.join(output_dir, "results.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(results, f)

    # 2) Summary JSON
    summary = {
        "model_name": results.get("model_name"),
        "num_problems": results.get("num_problems"),
        "direct": {
            "exact_accuracy": results["direct"]["exact_accuracy"],
            "first_digit_accuracy": results["direct"]["first_digit_accuracy"],
            "n": len(results["direct"]["correctness"]),
        },
        "cot": {
            "exact_accuracy": results["cot"]["exact_accuracy"],
            "first_digit_accuracy": results["cot"]["first_digit_accuracy"],
            "n": len(results["cot"]["correctness"]),
        },
        "saved_files": ["results.pkl", "summary.json", "direct.csv", "cot.csv"],
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # 3) CSVs for quick inspection (prompts/responses/etc.)
    def write_csv(path, records):
        fieldnames = ["idx", "prompt", "response", "extracted", "correct_answer", "is_exact", "gt_digit", "pred_digit"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i, r in enumerate(records):
                row = dict(idx=i, **r)
                writer.writerow(row)

    write_csv(os.path.join(output_dir, "direct.csv"), results["direct"]["records"])
    write_csv(os.path.join(output_dir, "cot.csv"), results["cot"]["records"])


if __name__ == "__main__":

    global start_time
    
    # ===== User-configurable run settings =====
    MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"  # Change to your model
    NUM_PROBLEMS = 10_000
    NUM_GPUS = 4
    SEED = 42

    # Set where to save (folder must NOT already exist)
    # e.g., "runs/qwen2p5_7b_6problems_2025-08-13_1200"
    OUTPUT_DIR = "runs/cot_gpu4_25000"  # <-- change per run

    print("=" * 60)
    print(f"Testing evaluate_model_on_problems with {NUM_PROBLEMS} problems")
    print(f"Model: {MODEL_NAME}")
    print(f"GPUs: {NUM_GPUS}  |  Seed: {SEED}")
    print(f"Output dir: {OUTPUT_DIR}")
    print("=" * 60)

    # Folder guard: exit if it already exists
    if os.path.exists(OUTPUT_DIR):
        print(f"[ABORT] Output directory already exists: {OUTPUT_DIR}")
        raise SystemExit(1)

    # Run eval
    BATCH_SIZE = 16  # try 8–16 on 7B models; 1 keeps old behavior
    
    results = evaluate_model_on_problems(
        model_name=MODEL_NAME,
        num_problems=NUM_PROBLEMS,
        num_gpus=NUM_GPUS,
        seed=SEED,
        verbose=True,
        batch_size=BATCH_SIZE,  # <-- new
    )

    print("\n--- SUMMARY ---")
    print(f"Direct Exact Accuracy: {results['direct']['exact_accuracy']:.3f}")
    print(f"Direct First Digit Accuracy: {results['direct']['first_digit_accuracy']:.3f}")
    print(f"CoT Exact Accuracy: {results['cot']['exact_accuracy']:.3f}")
    print(f"CoT First Digit Accuracy: {results['cot']['first_digit_accuracy']:.3f}")

    # Show shape of one hidden state matrix as a quick check
    if results['direct']['layer_reps']:
        first_layer_idx = min(results['direct']['layer_reps'].keys())
        print(f"\nLayer {first_layer_idx} hidden states shape (Direct):",
              np.array(results['direct']['layer_reps'][first_layer_idx]).shape)

    # Save bundle (creates OUTPUT_DIR; will fail if it already exists due to guard above)
    _save_results_bundle(results, OUTPUT_DIR)
    print(f"\nSaved results to: {OUTPUT_DIR}")

    print('Time taken:', time.time() - start_time)


    """
    100.59s/it == batch 16
    104.46s/it -- batch 32
    194.87s/it -- batch 64
    
    """

