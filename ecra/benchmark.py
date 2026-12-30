import time
from threading import Event, Thread

import psutil
import torch

from .data import make_loader
from .engine import move_batch
from .generation import load_generator, respond
from .retrieval import DualCueRetrieval


class StageCost:
    """Accumulate wall time and peak memory over batches of a single stage."""

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.seconds = 0.0
        self.turns = 0
        self.peak = 0

    def measure(self, operation, turns):
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        else:
            process = psutil.Process()
            rss = [process.memory_info().rss]
            stop = Event()

            def sample():
                while not stop.wait(0.005):
                    rss[0] = max(rss[0], process.memory_info().rss)

            sampler = Thread(target=sample, daemon=True)
            sampler.start()
        start = time.perf_counter()
        try:
            result = operation()
            if cuda:
                torch.cuda.synchronize(self.device)
            self.seconds += time.perf_counter() - start
            self.turns += turns
        finally:
            if cuda:
                memory = torch.cuda.max_memory_allocated(self.device)
            else:
                stop.set()
                sampler.join()
                memory = max(rss[0], process.memory_info().rss)
            self.peak = max(self.peak, memory)
        return result

    def report(self):
        return dict(turns=self.turns, seconds_per_1000_turns=1000 * self.seconds / self.turns,
                    peak_memory_gb=self.peak / 1e9,
                    memory_measurement="cuda_allocated" if self.device.type == "cuda" else "sampled_process_rss")


def benchmark_offline(features, splits, config, prompts, device, generator):
    retrieval = DualCueRetrieval(features, splits["train"], config)
    turns = [(vid, i) for vid in splits["test"] for i in range(len(features["sentences"][vid]))]
    test_prompts = [row for row in prompts if row["split"] == "test"]
    by_turn = {(row["vid"], row["turn_id"]): row for row in test_prompts}
    if not turns or len(test_prompts) != len(turns) or set(turns) != by_turn.keys():
        raise ValueError("benchmark requires prompts for the same test turns as the feature file")
    retrieve_cost = StageCost()

    def retrieve_all():
        for vid, turn in turns:
            retrieval.retrieve(vid, turn)

    retrieve_cost.measure(retrieve_all, len(turns))
    del retrieve_all, retrieval
    tokenizer, model = load_generator(generator, device)
    annotation = StageCost(device)
    size = config["generation_batch_size"]
    for start in range(0, len(turns), size):
        items = [by_turn[key] for key in turns[start : start + size]]
        annotation.measure(lambda: respond(tokenizer, model, items, config, device), len(items))
    return dict(retrieval=retrieve_cost.report(), llm_annotation=annotation.report())


@torch.inference_mode()
def benchmark_recognizer_and_fusion(model, features, vids, config, cache, device):
    if model.base_only or not model.use_admission or model.skip_agreements or model.admission_mode != "hard":
        raise ValueError("benchmark requires a fusion checkpoint with hard admission and agreement updates enabled")
    stages = {name: StageCost(device) for name in ("recognizer", "fusion_all_admitted", "fusion_disagreements")}
    model.eval()
    for batch in make_loader(features, vids, config, cache):
        count = int(batch["mask"].sum())
        batch = move_batch(batch, device)

        def encode():
            states, stacked, _, h_base, _ = model.encode_with_aux(batch)
            return states, stacked, h_base, model.classifier(h_base)

        encoded = stages["recognizer"].measure(encode, count)
        for name, skip in (("fusion_all_admitted", False), ("fusion_disagreements", True)):
            stages[name].measure(lambda: model.predict_fused_logits(
                *encoded, batch["cognitive"], batch["valid"], skip_agreements=skip,
            ), count)
        del encoded, batch
    if not stages["recognizer"].turns:
        raise ValueError("benchmark requires a nonempty test split")
    return {name: stage.report() for name, stage in stages.items()}
