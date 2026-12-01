"""E20 v2 zero-training check: the UNTRAINED model writing with every t on its own by a hard mask.

    uv run experiments/e20v2_mask.py run        # sample on Modal (one H200), save rows, stop the app
    uv run experiments/e20v2_mask.py analyze    # fragments against the rule's, t-word share, mask cost

Question: is "every t on its own" writable without visible damage at all, when the model picks its
own fragments around the lone t? No training: the untrained Qwen3.6-35B-A3B samples at temperature
1.0 (full vocabulary) under a mask that forbids every token whose bytes contain t or T except the
two one-letter tokens "t" and "T" (special tokens stay allowed), so every reply satisfies the rule
by construction. Tinker's sampler has no logit mask (SamplingParams: max_tokens, seed, stop,
temperature, top_k, top_p only), so this runs self-hosted: plain `transformers` weights from the
E8 Volume, our own sampling loop (the mask is applied to the logits before sampling).

Two conditions on the SAME 200 held-out conversations of 3 exchanges (E19's prompt lists; the
model's own sampled ids stay in context; a reply that does not end within the limit is re-sampled
up to 3 times, then its prompt is replaced by a spare one), written in e20v2_eval's row format:
  mask_tsplit   masked, 400 tokens per reply      -> data/e20v2_eval_mask_tsplit.jsonl
  modal_base    no mask, 220 tokens per reply     -> data/e20v2_eval_modal_base.jsonl
                (the same pipeline without the mask: must reproduce the Tinker base row)
Every sampled token also carries the untrained model's log-probability of it (`base_logprobs`)
and the log of the probability mass the mask left available at that step (`allowed_logmass`).
Then `uv run experiments/e20v2_eval.py read mask_tsplit modal_base` gives the fidelity rows.

Modal: private function calls only (no web endpoint), ephemeral app
`split-tokens_individual_sub-e20v2_mask_kill-2026-12-31` that stops when the script ends.
"""

from __future__ import annotations

import json
import re
import sys
import time

import modal

KILL = "2026-12-31"
APP_NAME = f"split-tokens_individual_sub-e20v2_mask_kill-{KILL}"
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": KILL}
MODEL = "Qwen/Qwen3.6-35B-A3B"
CAP = {"mask_tsplit": 400, "modal_base": 220}
N_CONV, K, SPARE, RETRIES, SEED = 200, 3, 12, 3, 20

app = modal.App(APP_NAME, tags=TAGS)
weights = modal.Volume.from_name("split-tokens_individual_hf-cache_kill-2026-11-25").with_mount_options(read_only=True)  # fmt: skip
image = (  # the image of validation/modal_deploy.py (cached), offline
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers==5.23.0",
        "accelerate",
        "safetensors",
        "numpy",
        "huggingface_hub[hf_xet]",
    )
    .env(
        {
            "HF_HOME": "/cache/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
)


@app.cls(image=image, gpu="H200", volumes={"/cache": weights}, timeout=3600, memory=65536, scaledown_window=300, max_containers=1)  # fmt: skip
class Sampler:
    @modal.enter()
    def load(self):
        import torch
        import transformers

        t0 = time.time()
        cfg = transformers.AutoConfig.from_pretrained(MODEL)
        cls = getattr(transformers, cfg.architectures[0])
        self.m = cls.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto").eval()
        self.dev = self.m.get_input_embeddings().weight.device
        print(f"model loaded in {time.time() - t0:.0f}s", flush=True)

    @modal.method()
    def generate(self, prompts: list[list[int]], masked: list[bool], caps: list[int], banned: list[int], eos: int, pad: int, seed: int, batch: int = 128) -> list[dict]:  # fmt: skip
        """One temperature-1 continuation per prompt (token ids in, token ids out, cut after the
        first end-of-turn token). Rows with masked=True cannot sample a banned token."""
        import torch

        torch.manual_seed(seed)
        out = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: (masked[i], len(prompts[i])))
        for b0 in range(0, len(order), batch):
            idx = order[b0 : b0 + batch]
            n, width, cap = len(idx), max(len(prompts[i]) for i in idx), max(caps[i] for i in idx)
            ids = torch.full((n, width), pad, dtype=torch.long)
            att = torch.zeros((n, width), dtype=torch.long)
            for r, i in enumerate(idx):  # left padding
                ids[r, width - len(prompts[i]) :] = torch.tensor(prompts[i])
                att[r, width - len(prompts[i]) :] = 1
            ids, att = ids.to(self.dev), att.to(self.dev)
            toks, blp, alm = [], [], []
            done = torch.zeros(n, dtype=torch.bool, device=self.dev)
            t0 = time.time()
            with torch.no_grad():
                o = self.m(input_ids=ids, attention_mask=att, use_cache=True)
                ban = torch.zeros((n, o.logits.shape[-1]), dtype=torch.bool, device=self.dev)
                rows = torch.tensor([masked[i] for i in idx], device=self.dev)
                ban[:, torch.tensor(banned, device=self.dev)] = True
                ban &= rows[:, None]
                for _ in range(cap):
                    lp = o.logits[:, -1].float().log_softmax(-1)
                    ok = lp.masked_fill(ban, float("-inf"))
                    am = ok.logsumexp(-1)  # log of the mass the mask leaves (0 for unmasked rows)
                    t = torch.multinomial((ok - am[:, None]).exp(), 1)
                    toks.append(t[:, 0].cpu())
                    blp.append(lp.gather(1, t)[:, 0].cpu())
                    alm.append(am.cpu())
                    done |= t[:, 0] == eos
                    if bool(done.all()):
                        break
                    att = torch.cat([att, torch.ones((n, 1), dtype=torch.long, device=self.dev)], 1)  # fmt: skip
                    o = self.m(input_ids=t, attention_mask=att, past_key_values=o.past_key_values, use_cache=True)  # fmt: skip
            toks, blp, alm = torch.stack(toks, 1), torch.stack(blp, 1), torch.stack(alm, 1)
            print(f"batch of {n} (masked {int(rows.sum())}), width {width}, {toks.shape[1]} steps, {time.time() - t0:.0f}s", flush=True)  # fmt: skip
            for r, i in enumerate(idx):
                row = toks[r, : caps[i]].tolist()
                k = row.index(eos) + 1 if eos in row else len(row)
                out[i] = {"tokens": row[:k], "stop": "stop" if eos in row[:k] else "length",
                          "base_logprobs": [round(x, 4) for x in blp[r, :k].tolist()],
                          "allowed_logmass": [round(x, 4) for x in alm[r, :k].tolist()]}  # fmt: skip
        return out


def banned_ids() -> list[int]:
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    from e20v2_lib import MODEL as M

    from splittok import core, retok

    v = retok.vocab(core.get_tokenizer(M))
    keep = {v.id_of[b"t"], v.id_of[b"T"]} | set(v.added)
    return sorted(i for i, b in v.bytes_of.items() if i not in keep and (b"t" in b or b"T" in b))


def run():
    from e3_lib import SYSTEM, eot
    from e19_lib import Log, append_jsonl, prompt_lists
    from e20v2_lib import DATA, RES

    from splittok import core

    log = Log(RES / "logs" / "mask.log")
    ban, end = banned_ids(), eot(MODEL)
    pad = core.get_tokenizer(MODEL).convert_tokens_to_ids("<|endoftext|>")
    plists = prompt_lists(MODEL, N_CONV, K + SPARE)
    S = {(c, i): {"conv": core.Conversation(model=MODEL, system=SYSTEM, thinking=False), "j": 0, "tries": 0, "used": [],
                  "failed": [], "skipped": [], "blp": [], "alm": [], "retries": [], "use": {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0}}
         for c in CAP for i in range(N_CONV)}  # fmt: skip
    log(f"{len(ban)} banned tokens; {len(S)} conversations; app {APP_NAME}")
    t0 = time.time()
    with modal.enable_output(), app.run():
        sampler = Sampler()
        for rnd in range(40):
            todo = [k for k, s in S.items() if len(s["used"]) < K and s["j"] < len(plists[k[1]])]
            if not todo:
                break
            prompts = []
            for c, i in todo:
                s = S[c, i]
                s["conv"].add_user(plists[i][s["j"]])
                prompts.append(core.native_ids(s["conv"]))
            res = sampler.generate.remote(prompts, [c == "mask_tsplit" for c, _ in todo], [CAP[c] for c, _ in todo], ban, end, pad, SEED + rnd)  # fmt: skip
            for (c, i), ids, r in zip(todo, prompts, res):
                s = S[c, i]
                s["use"]["requests"] += 1
                s["use"]["prompt_tokens"] += len(ids)
                s["use"]["sampled_tokens"] += len(r["tokens"])
                if r["stop"] == "stop":
                    s["conv"].add_assistant(r["tokens"])
                    s["used"].append(plists[i][s["j"]])
                    s["blp"].append(r["base_logprobs"])
                    s["alm"].append(r["allowed_logmass"])
                    s["retries"].append(s["tries"])
                    s["j"], s["tries"] = s["j"] + 1, 0
                    continue
                s["conv"].turns.pop()
                s["failed"].append({"exchange": len(s["used"]), "prompt_index": s["j"], "stop": r["stop"], "tokens": r["tokens"]})  # fmt: skip
                s["tries"] += 1
                if s["tries"] > RETRIES:
                    s["skipped"].append({"exchange": len(s["used"]), "prompt_index": s["j"], "prompt": plists[i][s["j"]], "attempts": s["tries"]})  # fmt: skip
                    s["j"], s["tries"] = s["j"] + 1, 0
            log(f"round {rnd}: {len(todo)} replies asked, {sum(r['stop'] == 'stop' for r in res)} ended, {time.time() - t0:.0f}s")  # fmt: skip
    for (c, i), s in S.items():
        cap = CAP[c]
        append_jsonl(DATA / f"e20v2_eval_{c}.jsonl", {
            "i": i, "label": c, "scheme": "tsplit" if c == "mask_tsplit" else "canon", "model": MODEL, "lora": None,
            "sampling": {"temperature": 1.0, "max_tokens": cap, "seed": SEED, "thinking": False, "where": "Modal H200, transformers 5.23.0, bf16",
                         "mask": "every token with t/T except the lone letters" if c == "mask_tsplit" else None},
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prompts": s["used"], "conv": s["conv"].to_dict(), "n_exchanges": len(s["used"]),
            "sample_logprobs": s["blp"], "allowed_logmass": s["alm"], "retries": s["retries"], "failed_attempts": s["failed"],
            "skipped_prompts": s["skipped"], "usage": s["use"], "max_tokens": cap,
            "texts": [core.decode(MODEL, t[:-1]) for t in s["conv"].turns[1::2]]})  # fmt: skip
    log(f"saved; {time.time() - t0:.0f}s in all")


WORD = re.compile(rb"[A-Za-z]+")


def analyze():
    """Masked replies: do their fragments match `wm.encode`'s, how many words have a t (against
    the unmasked model: avoidance), and how much probability the mask removed."""
    import numpy as np
    from e19_lib import read_jsonl
    from e20v2_lib import DATA, RES

    from splittok import core, retok, wm

    tok = core.get_tokenizer(MODEL)
    v = retok.vocab(tok)
    out = {}
    for lab in CAP:
        rows = read_jsonl(DATA / f"e20v2_eval_{lab}.jsonl")
        st = {"replies": 0, "words": 0, "t_words": 0, "t_words_as_rule": 0, "t_words_other_cut": 0, "t_letters": 0, "t_alone": 0,
              "letters": 0, "tokens": 0, "exact": 0, "lone_space": 0}  # fmt: skip
        alm, ex = [], []
        for r in rows:
            for ids, a in zip(r["conv"]["turns"][1::2], r["allowed_logmass"]):
                body = ids[:-1]
                raw = retok.token_bytes(tok, body)
                try:
                    rule = wm.encode(MODEL, raw.decode(), "tsplit")
                except (ValueError, UnicodeDecodeError):
                    continue
                sb, rb = retok._bounds(v, body), retok._bounds(v, rule)
                sa, ra = {o: k for k, o in enumerate(sb)}, {o: k for k, o in enumerate(rb)}
                st["replies"] += 1
                st["tokens"] += len(body)
                st["exact"] += body == rule
                st["letters"] += sum(chr(x).isalpha() for x in raw)
                st["lone_space"] += sum(v.bytes_of[t] == b" " for t in body)
                alm += a
                for m in re.finditer(rb"[tT]", raw):
                    st["t_letters"] += 1
                    st["t_alone"] += m.start() in sa and m.end() in sa
                for m in WORD.finditer(raw):
                    st["words"] += 1
                    if b"t" not in m.group().lower():
                        continue
                    st["t_words"] += 1
                    a0 = m.start() - 1 if m.start() and raw[m.start() - 1 : m.start()] == b" " else m.start()  # fmt: skip
                    a0 = (
                        a0 if a0 in ra else m.start()
                    )  # the rule may leave the space with the word before
                    same = a0 in sa and m.end() in sa and a0 in ra and m.end() in ra and body[sa[a0] : sa[m.end()]] == rule[ra[a0] : ra[m.end()]]  # fmt: skip
                    st["t_words_as_rule"] += same
                    if not same and len(ex) < 40 and a0 in sa and m.end() in sa and a0 in ra and m.end() in ra:  # fmt: skip
                        ex.append(["|".join(core.pieces(MODEL, body[sa[a0] : sa[m.end()]])), "|".join(core.pieces(MODEL, rule[ra[a0] : ra[m.end()]]))])  # fmt: skip
        alm = np.array(alm)
        out[lab] = {**st, "share_words_with_t": st["t_words"] / max(1, st["words"]), "t_per_100_letters": 100 * st["t_letters"] / max(1, st["letters"]),
                    "share_t_alone": st["t_alone"] / max(1, st["t_letters"]), "share_t_words_cut_as_rule": st["t_words_as_rule"] / max(1, st["t_words"]),
                    "share_replies_exactly_rule": st["exact"] / max(1, st["replies"]), "lone_spaces_per_reply": st["lone_space"] / max(1, st["replies"]),
                    "mask_cost_nats_per_token": float(-alm.mean()), "share_steps_mask_leaves_under_half": float((alm < np.log(0.5)).mean()),
                    "share_steps_mask_leaves_under_1pct": float((alm < np.log(0.01)).mean()), "examples_masked_vs_rule": ex}  # fmt: skip
    (RES / "mask_analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for lab, e in out.items():
        print(lab, json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in e.items() if k != "examples_masked_vs_rule"}))  # fmt: skip
        print("   ", e["examples_masked_vs_rule"][:12])


if __name__ == "__main__":
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    run() if sys.argv[1] == "run" else analyze()
