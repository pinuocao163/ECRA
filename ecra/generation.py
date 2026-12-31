import hashlib
import json
import time
from pathlib import Path

import torch

from .cache import parse_response, read_jsonl, write_jsonl
from .data import LABELS
from .retrieval import make_mkfm_messages


SELF_CONSISTENCY_SAMPLES = 5
SELF_CONSISTENCY_TEMPERATURE = 0.7
SELF_CONSISTENCY_TOP_P = 0.95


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
def respond(
    tokenizer,
    model,
    items,
    config,
    device,
    do_sample=False,
    temperature=0.0,
    top_p=None,
    num_return_sequences=1,
):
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
    gen_kwargs = dict(
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        top_k=None,
        num_return_sequences=num_return_sequences,
        max_new_tokens=config["max_new_tokens"],
        pad_token_id=tokenizer.pad_token_id,
    )
    generated = model.generate(**inputs, **gen_kwargs)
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
    prompts = work / "prompts.jsonl"
    model_path = Path(generator or config["generator"]).resolve()
    metadata_path = work / "generation.json"
    metadata = dict(
        generator=str(model_path),
        prompts_sha256=hashlib.sha256(prompts.read_bytes()).hexdigest(),
        max_input_tokens=config["max_input_tokens"],
        max_new_tokens=config["max_new_tokens"],
    )
    if output.exists() and (
        not metadata_path.exists()
        or json.loads(metadata_path.read_text(encoding="utf-8")) != metadata
    ):
        raise ValueError(f"{output} has different or unknown generation inputs; use a separate work directory")
    done = (
        {(r["vid"], r["turn_id"]) for r in read_jsonl(output)} if output.exists() else set()
    )
    pending = [
        r for r in read_jsonl(prompts) if (r["vid"], r["turn_id"]) not in done
    ]
    if not pending:
        return
    tokenizer, model = load_generator(model_path, device)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    batch_size = config["generation_batch_size"]
    started = time.time()
    with open(output, "a", encoding="utf-8") as handle:
        for start in range(0, len(pending), batch_size):
            items = pending[start : start + batch_size]
            responses, truncated = respond(tokenizer, model, items, config, device)
            for item, response, cut in zip(items, responses, truncated):
                record = {key: item[key] for key in ("vid", "turn_id", "split", "examples")}
                record.update(response=response, truncated=cut)
                if "annotation_format" in item:
                    record["annotation_format"] = item["annotation_format"]
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"generated {min(start + batch_size, len(pending))}/{len(pending)} "
                f"in {time.time() - started:.0f}s",
                flush=True,
            )


def sample_annotation_sets(config, prompts_path, destination, device, generator=None, seed=2026):
    """Collect five complete stochastic annotation sets from the same prompts."""
    model_path = Path(generator or config["generator"]).resolve()
    output = destination / "sampled_responses.jsonl"
    metadata_path = destination / "generation.json"
    n_samples = SELF_CONSISTENCY_SAMPLES
    batch_size = max(1, config["generation_batch_size"] // n_samples)
    metadata = dict(
        generator=str(model_path), prompts_sha256=hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
        max_input_tokens=config["max_input_tokens"], max_new_tokens=config["max_new_tokens"],
        samples=n_samples, temperature=SELF_CONSISTENCY_TEMPERATURE, top_p=SELF_CONSISTENCY_TOP_P,
        batch_size=batch_size, seed=seed,
    )
    if output.exists() and (not metadata_path.exists()
                            or json.loads(metadata_path.read_text(encoding="utf-8")) != metadata):
        raise ValueError(f"{output} has different or unknown generation inputs")
    prompts = read_jsonl(prompts_path)
    keys = [(row["vid"], row["turn_id"]) for row in prompts]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("sampling requires nonempty prompts with unique turns")
    sampled = read_jsonl(output) if output.exists() else []
    if ([(row["vid"], row["turn_id"]) for row in sampled] != keys[:len(sampled)]
            or any(len(row["samples"]) != n_samples for row in sampled)):
        raise ValueError(f"{output} does not match the ordered prompts and sample count")

    if len(sampled) < len(prompts):
        tokenizer, model = load_generator(model_path, device)
        device = torch.device(device)
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        first_batch = len(sampled) // batch_size * batch_size
        with torch.random.fork_rng(devices=cuda_devices), output.open("a", encoding="utf-8") as handle:
            for start in range(first_batch, len(prompts), batch_size):
                items = prompts[start : start + batch_size]
                torch.random.default_generator.manual_seed(seed + start)
                if cuda_devices:
                    with torch.cuda.device(cuda_devices[0]):
                        torch.cuda.manual_seed(seed + start)
                responses, truncated = respond(
                    tokenizer, model, items, config, device, do_sample=True,
                    temperature=SELF_CONSISTENCY_TEMPERATURE, top_p=SELF_CONSISTENCY_TOP_P,
                    num_return_sequences=n_samples,
                )
                if len(responses) != len(items) * n_samples or len(responses) != len(truncated):
                    raise ValueError("generator returned the wrong number of sampled annotations")
                for i, item in enumerate(items):
                    if start + i < len(sampled):
                        continue
                    record = {key: item[key] for key in ("vid", "turn_id", "split", "examples")}
                    if "annotation_format" in item:
                        record["annotation_format"] = item["annotation_format"]
                    offset = i * n_samples
                    record["samples"] = [dict(response=responses[j], truncated=truncated[j])
                                         for j in range(offset, offset + n_samples)]
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    sampled.append(record)
                handle.flush()
                print(f"sampled annotations for {len(sampled)}/{len(prompts)} turns", flush=True)

    return [
        [dict({key: value for key, value in row.items() if key != "samples"}, **row["samples"][i]) for row in sampled]
        for i in range(n_samples)
    ]


def append_label_to_acs_text(acs_text, label):
    """Append the elicited label sentence to ACS text (Appendix E, 'Label in the text')."""
    base = str(acs_text or "").rstrip()
    sentence = f"The speaker's emotion is {label}."
    return f"{base} {sentence}".strip() if base else sentence


def generate_mkfm_labels(rows, config, device, generator=None, append_label_to_acs=False):
    """Elicit labels from exported MKFM ACS text without applying the ECRA gate."""
    if not rows:
        raise ValueError("provide MKFM prediction rows to annotate")
    prompts = [dict(messages=make_mkfm_messages(row, config["dataset"])) for row in rows]
    labels = LABELS[config["dataset"]]
    tokenizer, model = load_generator(generator or config["generator"], device)
    batch_size = config["generation_batch_size"]
    annotated = []
    for start in range(0, len(rows), batch_size):
        responses, _ = respond(tokenizer, model, prompts[start : start + batch_size], config, device)
        for row, response in zip(rows[start : start + batch_size], responses):
            record = parse_response(response, labels, config["default_confidence"])
            entry = dict(
                row, llm_label=labels.index(record["label"]) if record["valid"] else -1,
                valid=record["valid"], confidence=record["confidence_raw"],
            )
            if append_label_to_acs and record["valid"]:
                entry["acs_text_with_label"] = append_label_to_acs_text(
                    row.get("acs_text", ""), record["label"]
                )
            annotated.append(entry)
    return annotated


def compute_self_consistency_score(sampled_responses, cached_label, labels, default_confidence=0.5):
    """Compute share of sampled responses whose parsed label repeats the cached label."""
    if not sampled_responses or cached_label is None:
        return 0.0
    matches = 0
    for text in sampled_responses:
        parsed = parse_response(text, labels, default_confidence)
        if parsed["valid"] and parsed["label"] == cached_label:
            matches += 1
    return float(matches / len(sampled_responses))


def sample_self_consistency(
    config,
    work,
    device,
    generator=None,
    n_samples=SELF_CONSISTENCY_SAMPLES,
    temperature=SELF_CONSISTENCY_TEMPERATURE,
    top_p=SELF_CONSISTENCY_TOP_P,
    cache_file="cache.jsonl",
    splits=("test",),
    seed=None,
):
    """Sample k stochastic annotations per turn and compute self-consistency vs. the cached label.

    Matches Appendix B Table 8 ('Self-consistency: share of sampled annotations that repeat
    the cached label'). Writes self_consistency.jsonl and updates cache_file with the score.
    """
    if temperature <= 0.0 or n_samples < 1:
        raise ValueError("self-consistency sampling requires temperature > 0 and n_samples >= 1")
    work = Path(work)
    labels = LABELS[config["dataset"]]
    cache_path = work / cache_file
    cache_records = read_jsonl(cache_path)
    cached_by_key = {
        (str(r["vid"]), int(r["turn_id"])): r for r in cache_records
    }
    target_splits = set(splits) if splits is not None else None

    out_path = work / "self_consistency.jsonl"
    done = (
        {(str(r["vid"]), int(r["turn_id"])) for r in read_jsonl(out_path)}
        if out_path.exists()
        else set()
    )
    prompts = read_jsonl(work / "prompts.jsonl")
    pending = [
        p
        for p in prompts
        if (target_splits is None or p.get("split") in target_splits)
        and (str(p["vid"]), int(p["turn_id"])) not in done
        and (str(p["vid"]), int(p["turn_id"])) in cached_by_key
        and cached_by_key[(str(p["vid"]), int(p["turn_id"]))].get("valid", False)
    ]

    if pending:
        tokenizer, model = load_generator(generator or config["generator"], device)
        batch_size = max(1, config["generation_batch_size"] // max(n_samples, 1))
        started = time.time()
        dev = torch.device(device)
        cuda_devices = (
            [dev.index if dev.index is not None else torch.cuda.current_device()]
            if dev.type == "cuda"
            else []
        )
        rng_ctx = torch.random.fork_rng(devices=cuda_devices) if seed is not None else None
        if rng_ctx is not None:
            rng_ctx.__enter__()
        try:
            with open(out_path, "a", encoding="utf-8") as handle:
                for start in range(0, len(pending), batch_size):
                    items = pending[start : start + batch_size]
                    if seed is not None:
                        torch.random.default_generator.manual_seed(int(seed) + start)
                        if cuda_devices:
                            with torch.cuda.device(cuda_devices[0]):
                                torch.cuda.manual_seed(int(seed) + start)
                    responses, _ = respond(
                        tokenizer,
                        model,
                        items,
                        config,
                        device,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        num_return_sequences=n_samples,
                    )
                    for idx, item in enumerate(items):
                        key = (str(item["vid"]), int(item["turn_id"]))
                        cached_label = cached_by_key[key]["label"]
                        chunk = responses[idx * n_samples : (idx + 1) * n_samples]
                        sc = compute_self_consistency_score(
                            chunk, cached_label, labels, config["default_confidence"]
                        )
                        entry = dict(
                            vid=item["vid"],
                            turn_id=item["turn_id"],
                            split=item["split"],
                            cached_label=cached_label,
                            n_samples=int(n_samples),
                            temperature=float(temperature),
                            self_consistency=sc,
                        )
                        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(
                        f"self-consistency {min(start + batch_size, len(pending))}/{len(pending)} "
                        f"in {time.time() - started:.0f}s",
                        flush=True,
                    )
        finally:
            if rng_ctx is not None:
                rng_ctx.__exit__(None, None, None)

    sc_map = {
        (str(r["vid"]), int(r["turn_id"])): float(r["self_consistency"])
        for r in read_jsonl(out_path)
    }
    for rec in cache_records:
        key = (str(rec["vid"]), int(rec["turn_id"]))
        if key in sc_map:
            rec["self_consistency"] = sc_map[key]
    write_jsonl(cache_path, cache_records)
    return sc_map
