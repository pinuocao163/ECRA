import json
import time
from pathlib import Path

import torch

from .cache import read_jsonl


def load_generator(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="left", truncation_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.bfloat16
        )
        .to(device)
        .eval()
    )
    return tokenizer, model


@torch.no_grad()
def respond(tokenizer, model, items, config, device):
    chats = [
        tokenizer.apply_chat_template(
            item["messages"], tokenize=False, add_generation_prompt=True
        )
        for item in items
    ]
    inputs = tokenizer(
        chats,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=config["max_input_tokens"],
    ).to(device)
    generated = model.generate(
        **inputs,
        do_sample=False,
        temperature=0.0,
        top_p=None,
        top_k=None,
        max_new_tokens=config["max_new_tokens"],
        pad_token_id=tokenizer.pad_token_id,
    )
    generated = generated[:, inputs["input_ids"].shape[1] :]
    stops = {tokenizer.pad_token_id, tokenizer.eos_token_id}
    responses = tokenizer.batch_decode(generated, skip_special_tokens=True)
    truncated = [
        len(row) == config["max_new_tokens"] and int(row[-1]) not in stops
        for row in generated
    ]
    return responses, truncated


def generate_annotations(config, work, device, generator=None):
    work = Path(work)
    output = work / "raw_cache.jsonl"
    done = (
        {(r["vid"], r["turn_id"]) for r in read_jsonl(output)} if output.exists() else set()
    )
    pending = [
        r for r in read_jsonl(work / "prompts.jsonl") if (r["vid"], r["turn_id"]) not in done
    ]
    if not pending:
        return
    tokenizer, model = load_generator(generator or config["generator"], device)
    batch_size = config["generation_batch_size"]
    started = time.time()
    with open(output, "a", encoding="utf-8") as handle:
        for start in range(0, len(pending), batch_size):
            items = pending[start : start + batch_size]
            responses, truncated = respond(tokenizer, model, items, config, device)
            for item, response, cut in zip(items, responses, truncated):
                record = {key: item[key] for key in ("vid", "turn_id", "split", "examples")}
                record.update(response=response, truncated=cut)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"generated {min(start + batch_size, len(pending))}/{len(pending)} "
                f"in {time.time() - started:.0f}s",
                flush=True,
            )
