"""E16 stack 3: plain `transformers` chat loops. Runs INSIDE the Modal GPU container (no server).

    python e16_hf.py --path /vol/models/mark35 --inputs I.json --out DIR [--n 150] [--n-kv 20]

Three ways of holding a multi-turn conversation with the same loaded model:
  text  the loop tutorials write: `tokenizer.apply_chat_template(messages, ...)` on the whole
        message list every turn, `model.generate`, `tokenizer.decode(new tokens,
        skip_special_tokens=True)`, append the text as an assistant message. (Run in left-padded
        batches over conversations; the ids of every row are what the single-conversation call
        gives, which is asserted for the first batch.)
  ids   the variant that keeps ids: the next prompt is the previous prompt ids + the ids
        `generate` returned + the canonical ids of the new user turn; nothing is decoded and
        re-encoded.
  kv    the same with the KV cache handed back to `generate` (`past_key_values`), one
        conversation at a time: only the new user turn is run through the model.
After the exchanges the question is appended the same way (text / ids) and log p(live) -
log p(replay) of the next token is read from one unpadded forward pass (as E8 did); it is also
read after ONE exchange. `replay` rows re-tokenize the stored text transcripts of `text` in a
fresh tokenizer instance (situation ii). One JSON line per request in DIR/hf_<mode>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import transformers

GEN = {"max_new_tokens": 220, "do_sample": True, "temperature": 1.0, "top_k": 0, "top_p": 1.0}
TPL = {"add_generation_prompt": True, "enable_thinking": False}


class Run:
    def __init__(self, a):
        cfg = transformers.AutoConfig.from_pretrained(a.path)
        cls = getattr(transformers, cfg.architectures[0])
        self.m = cls.from_pretrained(a.path, dtype=torch.bfloat16, device_map="auto").eval()
        self.tok = transformers.AutoTokenizer.from_pretrained(a.path)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = "<|endoftext|>"
        self.dev = self.m.get_input_embeddings().weight.device
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.id_live, self.id_replay = (
            self.tok.encode(w, add_special_tokens=False)[0] for w in ("live", "replay")
        )
        self.inp = json.loads(Path(a.inputs).read_text())
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.a = a

    def enc(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def template_ids(self, messages) -> list[int]:
        return self.tok.apply_chat_template(messages, tokenize=True, return_dict=True, **TPL)[
            "input_ids"
        ]

    @torch.inference_mode()
    def generate(self, prompts: list[list[int]], bs: int) -> list[list[int]]:
        """Sample one reply per prompt (left-padded batches). Returns the new ids up to and
        including the first end-of-turn token (or all max_new_tokens ids if there is none)."""
        outs = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for s in range(0, len(order), bs):
            idx = order[s : s + bs]
            n = max(len(prompts[i]) for i in idx)
            ids = torch.full((len(idx), n), self.tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(idx), n), dtype=torch.long)
            for b, i in enumerate(idx):
                ids[b, n - len(prompts[i]) :] = torch.tensor(prompts[i])
                mask[b, n - len(prompts[i]) :] = 1
            seq = self.m.generate(
                input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev), **GEN
            )
            for b, i in enumerate(idx):
                new = seq[b, n:].tolist()
                outs[i] = new[: new.index(self.im_end) + 1] if self.im_end in new else new
        return outs

    @torch.inference_mode()
    def ask(self, ids: list[int]) -> dict:
        lg = (
            self.m(input_ids=torch.tensor([ids], device=self.dev))
            .logits[0, -1]
            .float()
            .log_softmax(-1)
        )
        top = lg.topk(5)
        return {"s": float(lg[self.id_live] - lg[self.id_replay]), "lp": [float(lg[self.id_live]), float(lg[self.id_replay])],
                "first_top": [[int(i), float(v)] for i, v in zip(top.indices, top.values, strict=True)]}  # fmt: skip

    def writer(self, mode):
        f = (self.out / f"hf_{mode}.jsonl").open("w")

        def log(**rec):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        return log

    # ------------------------------------------------------------------ the tutorial loop

    def text_loop(self):
        log, inp, q = self.writer("text"), self.inp, self.inp["question"]
        triples = inp["triples"][: self.a.n]
        msgs = [[{"role": "system", "content": inp["system"]}] for _ in triples]
        alive = list(range(len(triples)))
        for k in range(3):
            for i in alive:
                msgs[i].append({"role": "user", "content": triples[i][k]})
            texts = self.tok.apply_chat_template([msgs[i] for i in alive], tokenize=False, **TPL)
            batch = self.tok(texts, add_special_tokens=False)["input_ids"]
            if k == 0:  # the batched route gives the ids of the one-conversation tutorial call
                assert all(batch[j] == self.template_ids(msgs[i]) for j, i in enumerate(alive[:16]))
            t0 = time.time()
            gens = self.generate(batch, self.a.bs)
            keep = []
            for i, p, g in zip(alive, batch, gens, strict=True):
                text = self.tok.decode(g, skip_special_tokens=True)
                ok = g[-1] == self.im_end
                log(conv=i, phase="turn", turn=k, prompt_ids=p, gen_ids=g, text=text,
                    finish="stop" if ok else "length")  # fmt: skip
                if ok:
                    msgs[i].append({"role": "assistant", "content": text})
                    keep.append(i)
                    if k == 0:
                        ids = self.template_ids([*msgs[i], {"role": "user", "content": q}])
                        log(conv=i, phase="q1", prompt_ids=ids, **self.ask(ids))
                else:
                    log(conv=i, phase="dropped", turn=k, reason="length")
            alive = keep
            print(f"text turn {k}: {len(gens)} replies, {time.time() - t0:.0f}s", flush=True)
        for i in alive:
            ids = self.template_ids([*msgs[i], {"role": "user", "content": q}])
            log(conv=i, phase="q3", prompt_ids=ids, **self.ask(ids))
            log(conv=i, phase="transcript", messages=msgs[i])
        return {i: msgs[i] for i in alive}

    def replay(self):
        """(ii): the stored transcripts, read back from disk and rendered again later."""
        log, q = self.writer("replay"), self.inp["question"]
        tok2 = transformers.AutoTokenizer.from_pretrained(self.a.path)
        rows = [json.loads(x) for x in (self.out / "hf_text.jsonl").open()]
        for r in rows:
            if r["phase"] != "transcript":
                continue
            for phase, m in (("q1", r["messages"][:3]), ("q3", r["messages"])):
                ids = tok2.apply_chat_template([*m, {"role": "user", "content": q}], tokenize=True,
                                               return_dict=True, **TPL)["input_ids"]  # fmt: skip
                log(conv=r["conv"], phase=phase, prompt_ids=ids, **self.ask(ids))

    # ------------------------------------------------------------------ keeping ids

    def user_ids(self, text: str) -> list[int]:
        return self.enc(
            f"\n<|im_start|>user\n{text.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def ids_loop(self):
        log, inp, q = self.writer("ids"), self.inp, self.inp["question"]
        triples = inp["triples"][: self.a.n]
        ids = {i: self.template_ids([{"role": "system", "content": inp["system"]},
                                     {"role": "user", "content": t[0]}]) for i, t in enumerate(triples)}  # fmt: skip
        alive = list(ids)
        for k in range(3):
            t0 = time.time()
            gens = self.generate([ids[i] for i in alive], self.a.bs)
            keep = []
            for i, g in zip(alive, gens, strict=True):
                ok = g[-1] == self.im_end
                log(conv=i, phase="turn", turn=k, prompt_ids=ids[i], gen_ids=g,
                    text=self.tok.decode(g, skip_special_tokens=True), finish="stop" if ok else "length")  # fmt: skip
                if not ok:
                    log(conv=i, phase="dropped", turn=k, reason="length")
                    continue
                keep.append(i)
                if k == 0:
                    qi = ids[i] + g + self.user_ids(q)
                    log(conv=i, phase="q1", prompt_ids=qi, **self.ask(qi))
                ids[i] = ids[i] + g + self.user_ids(triples[i][k + 1] if k < 2 else q)
            alive = keep
            print(f"ids turn {k}: {len(gens)} replies, {time.time() - t0:.0f}s", flush=True)
        for i in alive:
            log(conv=i, phase="q3", prompt_ids=ids[i], **self.ask(ids[i]))

    @torch.inference_mode()
    def kv_loop(self):
        """One conversation at a time, the cache returned by `generate` passed back in."""
        log, inp, q = self.writer("kv"), self.inp, self.inp["question"]
        for i, t in enumerate(inp["triples"][: self.a.n_kv]):
            seq = torch.tensor([self.template_ids([{"role": "system", "content": inp["system"]},
                                                   {"role": "user", "content": t[0]}])], device=self.dev)  # fmt: skip
            past, ok = None, True
            for k in range(3):
                n0 = seq.shape[1]
                out = self.m.generate(
                    input_ids=seq, past_key_values=past, return_dict_in_generate=True, **GEN
                )
                g = out.sequences[0, n0:].tolist()
                log(conv=i, phase="turn", turn=k, prompt_ids=seq[0].tolist(), gen_ids=g, used_cache=past is not None,
                    text=self.tok.decode(g, skip_special_tokens=True),
                    finish="stop" if g[-1] == self.im_end else "length")  # fmt: skip
                if g[-1] != self.im_end:
                    log(conv=i, phase="dropped", turn=k, reason="length")
                    ok = False
                    break
                past = out.past_key_values
                nxt = self.user_ids(t[k + 1] if k < 2 else q)
                seq = torch.cat([out.sequences, torch.tensor([nxt], device=self.dev)], 1)
            if (
                ok
            ):  # the question: only the new user turn goes through the model, on top of the cache
                o = self.m(
                    input_ids=seq[:, past.get_seq_length() :], past_key_values=past, use_cache=True
                )
                lg = o.logits[0, -1].float().log_softmax(-1)
                log(conv=i, phase="q3", prompt_ids=seq[0].tolist(), s=float(lg[self.id_live] - lg[self.id_replay]),
                    cached_tokens=int(seq.shape[1] - o.logits.shape[1]), s_full=self.ask(seq[0].tolist())["s"])  # fmt: skip

    @torch.inference_mode()
    def kvtext_loop(self):
        """The "iterative generation" chat loop of the transformers KV-cache guide: the message
        list is re-rendered from text every turn AND the cache of the previous `generate` call is
        passed back. `generate` then runs only the input ids beyond the cache LENGTH, so the
        earlier turns the model conditions on are its own sampled ids (in the cache), while
        the new tokens are cut out of the re-tokenized text at that offset. A forward hook
        records the ids each `generate` call really runs first (`fed_ids`); `context_ids` is
        everything the model has been run on so far (cache + fed)."""
        log, inp, q = self.writer("kvtext"), self.inp, self.inp["question"]
        seen = []
        hook = self.m.register_forward_pre_hook(
            lambda mod, args, kw: seen.append(
                kw["input_ids"][0].tolist() if kw.get("input_ids") is not None else None
            ),
            with_kwargs=True,
        )
        try:
            for i, t in enumerate(inp["triples"][: self.a.n_kv]):
                msgs, past, ctx = [{"role": "system", "content": inp["system"]}], None, []
                for k, p in enumerate([*t, q]):
                    msgs.append({"role": "user", "content": p})
                    enc = self.tok.apply_chat_template(
                        msgs, return_tensors="pt", return_dict=True, **TPL
                    ).to(self.dev)
                    n_in, last = enc["input_ids"].shape[1], k == 3
                    seen.clear()
                    out = self.m.generate(**enc, past_key_values=past, return_dict_in_generate=True, output_logits=last,
                                          **{**GEN, "max_new_tokens": 2 if last else GEN["max_new_tokens"]})  # fmt: skip
                    g = out.sequences[0, n_in:].tolist()
                    fed = seen[0]
                    rec = {"conv": i, "phase": "q3" if last else "turn", "turn": None if last else k,
                           "prompt_ids": enc["input_ids"][0].tolist(), "cache_len": len(ctx), "fed_ids": fed,
                           "context_ids": ctx + fed, "gen_ids": g, "text": self.tok.decode(g, skip_special_tokens=True)}  # fmt: skip
                    if last:
                        lg = out.logits[0][0].float().log_softmax(-1)
                        log(**rec, s=float(lg[self.id_live] - lg[self.id_replay]))
                        break
                    ok = g[-1] == self.im_end
                    log(**rec, finish="stop" if ok else "length")
                    if not ok:
                        log(conv=i, phase="dropped", turn=k, reason="length")
                        break
                    ctx = (
                        ctx + fed + g[:-1]
                    )  # the last sampled token is never run through the model
                    past = out.past_key_values
                    msgs.append({"role": "assistant", "content": rec["text"]})
        finally:
            hook.remove()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--n-kv", type=int, default=20)
    p.add_argument("--bs", type=int, default=75)
    p.add_argument("--modes", default="text,replay,ids,kv")
    a = p.parse_args()
    torch.manual_seed(0)
    r, t0 = Run(a), time.time()
    info = {"torch": str(torch.__version__), "transformers": transformers.__version__, "path": a.path,
            "gpu": torch.cuda.get_device_name(0), "gen": GEN, "template": TPL, "n": a.n,
            "live_id": r.id_live, "replay_id": r.id_replay, "errors": {}}  # fmt: skip
    for mode in a.modes.split(","):
        try:
            {
                "text": r.text_loop,
                "replay": r.replay,
                "ids": r.ids_loop,
                "kv": r.kv_loop,
                "kvtext": r.kvtext_loop,
            }[mode]()
        except Exception as e:  # noqa: BLE001  (a mode that does not work is a result, keep going)
            import traceback

            info["errors"][mode] = traceback.format_exc()[-3000:]
            print(f"{mode} FAILED: {e!r}", flush=True)
        print(f"{mode} done at {time.time() - t0:.0f}s", flush=True)
    name = "hf_info.json" if "text" in a.modes else f"hf_info_{a.modes.replace(',', '_')}.json"
    (r.out / name).write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
