import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from evaluation.statistics import paired_cluster_bootstrap_ci
from evaluation.stress_suite import generate_stress_suite, score_stress_sample

ROOT = Path(__file__).resolve().parents[1]


def test_structured_stress_answers():
    for sample in generate_stress_suite(samples_per_track=1):
        ref = sample["reference_answer"]
        for invalid in (ref + "XYZ", ref + " is not the answer.", ref + " or MADEUP-123",
                        "not " + ref, "It is unknown, but the protocol is TCP/IP."):
            assert score_stress_sample(sample, invalid)["score"] == 0


def test_paired_interval_weighting_and_coverage():
    a = [{"context_id": i // 9, "sample_id": i, "score": float(i < 9)} for i in range(10)]
    b = [dict(r, score=1-r["score"]) for r in a]
    assert paired_cluster_bootstrap_ci(a, b)["mean_diff"] == pytest.approx(0.8)
    missing = paired_cluster_bootstrap_ci(a, b[:-1])
    assert missing["mean_diff"] is None
    assert missing["pair_coverage"] == pytest.approx(0.9)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from modeling_edgerock import EdgeRockForCausalLM
    from test_audit_end_to_end_integration import make_tiny_config

    path = tmp_path_factory.mktemp("tiny-eval-checkpoint")
    cfg = make_tiny_config()
    cfg.num_hidden_layers = 1
    cfg.layer_types = ["full_attention"]
    cfg.fixed_memory_swa_layers = [0]
    torch.manual_seed(919)
    EdgeRockForCausalLM(cfg).eval().save_pretrained(path)
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, **{f"w{i}": i for i in range(3, 128)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    fast.chat_template = "{{ messages[0]['content'] }}\nAnswer:"
    fast.save_pretrained(path)
    return path


def cli(*args):
    proc = subprocess.run([sys.executable, "-I", str(ROOT / "run.py"), *map(str, args)],
                          capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                              TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1"), timeout=100)
    assert proc.returncode == 0, proc.stderr + proc.stdout[-5000:]


@pytest.mark.parametrize("mode", ["fixed_shared", "unique_prompts", "natural_stop", "mixed_length"])
def test_real_benchmark_cli(mode, tiny_checkpoint, tmp_path):
    path = tmp_path / "benchmark.json"
    cli("benchmark", "--model", tiny_checkpoint, "--batch", 2, "--prefill", 8,
        "--warmup", 1, "--max-new-tokens", 2, "--backend", "torch", "--device", "cpu",
        "--workload-mode", mode, "--output", path)
    run = json.loads(path.read_text())
    assert run["unique_prefill_tokens"] == {"fixed_shared": 8, "unique_prompts": 16,
        "natural_stop": 16, "mixed_length": 20}[mode]
    if mode == "mixed_length":
        assert run["metrics"]["refilled"] == 2


def require_worker_ipc():
    import socket
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
    except PermissionError:
        pytest.skip("Evaluation uses a local worker broker, and this sandbox denies sockets")


def test_stress_evaluate_worker_score(tiny_checkpoint, tmp_path):
    require_worker_ipc()
    import pyarrow.parquet as pq
    output = tmp_path / "evaluation"
    cli("evaluate", "--suite", "stress", "--sources", "semantic_paraphrase", "--model", tiny_checkpoint,
        "--backend", "torch", "--device", "cpu", "--max-new-tokens", 2, "--batch", 1,
        "--seq-len", 120, "--seed", 73, "--limit-per-source", 2, "--cpu-workers", 1, "--output", output)
    result = json.loads((output/"RESULTS.json").read_text())
    assert (result["status"], result["expected"], result["observed"]) == ("COMPLETE", 2, 2)
    rows = [r for p in (output/"generated").glob("*/*.parquet") for r in pq.read_table(p).to_pylist()]
    assert len({r["sample_id"] for r in rows}) == 2
    for row in rows:
        assert row["prompt_tokens"] == json.loads(row["metadata_json"])["actual_prompt_tokens"] == 120
        assert 0 < row["generated_tokens"] <= 2
    assert result["sources"]["semantic_paraphrase"]["confidence_interval"]["n_clusters"] == 2


def test_official_intervals_use_scored_fields_and_eligible_rows():
    from evaluate import source_interval
    fixed = [{"report_source":"AIME", "source_sample_id": i, "semantic_correct": i == 0,
              "contract_correct": False} for i in (0, 0, 1)]
    ci = source_interval("text", "AIME", fixed)
    assert ci["mean"] == pytest.approx(2/3)
    assert ci["n_clusters"] == 2 and ci["point_metric"] == "official_primary_mean_pass_at_1"
    vision = [dict(source="mmbench_en", circular_id=i, score=float(i == 1), subset="dev") for i in (0,1,1)]
    vision.append(dict(vision[0], score=1, excluded_from_metric="bad reference"))
    ci = source_interval("vision", "mmbench_en", vision)
    from evaluation.visual_metrics import aggregate_scores
    assert ci["mean"] == aggregate_scores(vision)["mmbench_en"]["accuracy"]
    assert ci["n_clusters"] == 2
    assert source_interval("vision", "mmbench_en", vision[-1:])["estimable"] is False


def test_stress_dimensions_are_independent_and_controls_share_context():
    suite = generate_stress_suite(samples_per_track=1, seq_len=99, num_facts=7, num_updates=3,
        num_distractors=0, num_switches=4, num_patches=5, paired_controls=True)
    metas = {r["track"]: r["metadata"] for r in suite}
    assert metas["multi_fact_density"]["num_facts"] == 7
    assert metas["state_update_conflict"]["num_updates"] == 3
    assert metas["salient_distractor_flood"]["num_distractors"] == 0
    assert metas["task_switch_revisit"]["num_switches"] == 4
    assert metas["multimodal_slot_competition"]["num_visual_patches"] == 5
    a, b = [r for r in suite if r["track"] == "unanswerable_abstention"]
    assert a["context_id"] == b["context_id"] and a["sample_id"] != b["sample_id"]
    assert a["reference_answer"] == "UNANSWERABLE" and b["reference_answer"] in a["prompt"]


@pytest.mark.parametrize("suite,source", [("vision", "chartqa"), ("text", "AIME2024")])
def test_score_cli_intervals(suite, source, tiny_checkpoint, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    require_worker_ipc()
    directory = tmp_path / 'generated' / 'rank-0'
    directory.mkdir(parents=True)
    rows = []
    for i in range(2):
        answer = "8" if i else "5"
        row = dict(source=source, source_sample_id=str(i), sample_index=0,
            checkpoint_id="tiny", protocol_key="main", problem_family_id=str(i), prompt="What is 2+3?",
            reference_answer="5", metadata_json="{}", response="Thought.</think>\n"+answer, response_ids=[5,6,7],
            generated_tokens=3, finished_by_eos=True, cap_hit=False, finish_reason="eos")
        if suite == "vision":
            row.update(answer=["5"], choices={}, subset="human", id=str(i))
            row = {"source": source, "payload_json": json.dumps(row)}
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows), directory / 'data.parquet')
    (tmp_path/'PROTOCOL.json').write_text(json.dumps(dict(suite=suite, expected=2)))
    cli("score", "--model", tiny_checkpoint, "--suite", suite, "--output", tmp_path, "--cpu-workers", 1)
    score = json.loads((tmp_path/'RESULTS.json').read_text())['sources'][source]
    ci = score['confidence_interval']
    assert ci['mean'] == score[ci['point_metric']] == 0.5
    assert ci['n_clusters'] == 2


def test_imported_stress_jsonl_preserves_paired_questions(tiny_checkpoint, tmp_path):
    from types import SimpleNamespace
    from evaluate import prepare, Broker
    data = tmp_path/"import.jsonl"
    cli("stress-gen", "--model", tiny_checkpoint, "--seq-len", 300, "--samples-per-track", 2, "--output", data)
    args = SimpleNamespace(model=tiny_checkpoint, output=tmp_path/"eval", suite="stress", sources=["unanswerable_abstention"],
        limit_per_source=1, stress_input=data, seq_len=64, seed=88, num_facts=3, num_updates=2,
        num_switches=1, num_distractors=2, num_patches=3, cpu_workers=1, attempts=None, k=2,
        batch=2, gpus="0", profile="reference", max_new_tokens=4)
    database, protocol = prepare(args)
    values = Broker(database, args.output).claim(4)
    assert protocol["questions"] == 2 and protocol["expected"] == len(values) == 4
    assert len({row["attempt_id"] for row in values}) == 4
    assert len({row["context_id"] for row in values}) == 1
    assert all(json.loads(row["metadata_json"])["actual_prompt_tokens"] == 300 for row in values)
