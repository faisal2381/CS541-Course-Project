"""Offline tests: Q&A splitting, helpers, and a full mock pipeline run.
Run with:  pytest -q
"""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_qa_split_found():
    from wtsl.data import split_prepared_qa
    text = (ROOT / "tests/data/NORTHWIND_2024_q3.txt").read_text()
    prepared, qa = split_prepared_qa(text)
    # the intro line mentioning the Q&A session must NOT trigger the split
    assert "lowering our full-year revenue guidance" in prepared
    assert "steel cost headwind" in qa
    assert "record revenue" not in qa


def test_qa_split_absent():
    from wtsl.data import split_prepared_qa
    text = (ROOT / "tests/data/CEDARLINE_2023_q4.txt").read_text()
    prepared, qa = split_prepared_qa(text)
    assert qa == "" and prepared


def test_truncate_words_respects_budget():
    from wtsl.utils import truncate_words, word_count
    text = "One two three four. Five six seven eight. Nine ten eleven twelve."
    out, cut = truncate_words(text, 9)
    assert cut and word_count(out) <= 9 and out.endswith("eight.")


def test_extract_json_variants():
    from wtsl.utils import extract_json
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here it is: {"a": [1, 2]} Hope that helps.') == {"a": [1, 2]}


def test_kappa():
    from wtsl.metrics import cohen_kappa
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0


def test_full_mock_pipeline(monkeypatch):
    """End-to-end with the offline mock backend: every step must produce outputs."""
    from wtsl import cli
    monkeypatch.chdir(ROOT)
    shutil.rmtree(ROOT / "outputs_mock", ignore_errors=True)
    cfg = ["--config", "configs/mock.yaml"]
    cli.main(cfg + ["prepare"])
    cli.main(cfg + ["draft-facts"])
    review = pd.read_csv(ROOT / "outputs_mock/data/facts_review.csv")
    assert len(review) > 10 and set(review["polarity"]) <= {"negative", "positive"}
    shutil.copyfile(ROOT / "outputs_mock/data/facts_review.csv", ROOT / "outputs_mock/data/facts_gold.csv")
    cli.main(cfg + ["summarize"])
    summaries = [json.loads(l) for l in open(ROOT / "outputs_mock/summaries.jsonl")]
    assert all(s["n_words"] <= 150 for s in summaries)
    # M3 only for transcripts that have Q&A (2 of 3)
    assert sum(s["condition"] == "m3_split_sections" for s in summaries) == 2 * 2
    cli.main(cfg + ["judge"])
    cli.main(cfg + ["analyze"])
    res = ROOT / "outputs_mock/results"
    for name in ("results.md", "retention_overall.csv", "fixes_vs_baseline.csv"):
        assert (res / name).exists(), name
    assert (ROOT / "outputs_mock/figures/fig1_h1_pos_vs_neg.png").exists()
    cli.main(cfg + ["export-validation", "--n", "3"])
    tmpl = pd.read_csv(ROOT / "outputs_mock/judge_validation_template.csv")
    tmpl["human_verdict"] = "absent"
    tmpl.to_csv(ROOT / "outputs_mock/filled.csv", index=False)
    cli.main(cfg + ["validate-judge", "--file", "outputs_mock/filled.csv"])
    assert (res / "judge_validation.json").exists()
    stats = json.loads((res / "judge_validation.json").read_text())
    assert "lost_detection" in stats and "precision" in stats["lost_detection"]
    # annotator agreement: B drops one fact and relabels another
    a = pd.read_csv(ROOT / "outputs_mock/data/facts_review.csv")
    b = a.copy()
    b.loc[0, "keep"] = "N"
    b.loc[1, "section"] = "qa" if b.loc[1, "section"] == "prepared" else "prepared"
    a.to_csv(ROOT / "outputs_mock/ann_a.csv", index=False)
    b.to_csv(ROOT / "outputs_mock/ann_b.csv", index=False)
    cli.main(cfg + ["annotator-agreement", "--a", "outputs_mock/ann_a.csv", "--b", "outputs_mock/ann_b.csv"])
    agree = json.loads((res / "annotator_agreement.json").read_text())
    assert agree["shared_drafted_facts"] == len(a) and agree["keep_agreement"] < 1
    assert agree["section_agreement"] < 1


def test_env_file_loading(tmp_path, monkeypatch):
    from wtsl import llm
    env = tmp_path / ".env"
    env.write_text('# comment\nexport WTSL_TEST_KEY="abc123"\nWTSL_OTHER=\'x\'\nEMPTY=\n')
    monkeypatch.delenv("WTSL_TEST_KEY", raising=False)
    monkeypatch.delenv("WTSL_OTHER", raising=False)
    llm._ENV_LOADED.clear()
    assert llm.load_env_file(env) == 2
    assert llm.os.environ["WTSL_TEST_KEY"] == "abc123" and llm.os.environ["WTSL_OTHER"] == "x"


def test_missing_key_message(tmp_path, monkeypatch):
    from wtsl.llm import LLM, ModelSpec
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    spec = ModelSpec(name="g", backend="openai", model="m", api_key_env="GEMINI_API_KEY")
    with pytest.raises(ValueError, match=".env"):
        LLM(spec, tmp_path / "c").complete("hi")


def test_configs_parse():
    from wtsl.llm import ModelSpec
    import yaml
    for name in ("config.yaml", "configs/gemini.yaml", "configs/mock.yaml"):
        cfg = yaml.safe_load(open(ROOT / name))
        m = cfg["models"]
        for spec in [m["drafter"], m["judge"], *m["summarizers"]]:
            s = ModelSpec.from_dict(spec)
            assert s.name and s.backend
    assert ModelSpec.from_dict(yaml.safe_load(open(ROOT / "configs/gemini.yaml"))["models"]["judge"]).extra == {"reasoning_effort": "low"}


# ------------------------------------------------------------------ ollama backend
def test_ollama_backend(tmp_path, monkeypatch):
    from tests.fake_ollama import Handler, start
    from wtsl.llm import ContextOverflow, LLM, ModelSpec
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    srv, url = start()
    try:
        spec = ModelSpec.from_dict({"name": "q", "backend": "ollama", "model": "qwen2.5:7b",
                                    "base_url": url, "num_ctx": 2048, "max_retries": 1})
        llm = LLM(spec, tmp_path / "c")
        # judging asks for strict JSON and sends the context size
        out = llm.complete("<summary>Revenue grew.</summary>\n<facts>\n[F1] Revenue grew 9%\n</facts>",
                           task="judge")
        assert "results" in out
        sent = Handler.requests_seen[-1]
        assert sent["format"] == "json" and sent["options"]["num_ctx"] == 2048
        # a prompt longer than the window is refused, not silently cut
        with pytest.raises(ContextOverflow):
            llm.complete("word " * 5000, task="summarize_baseline")
        # a model that is not downloaded gives the pull command
        bad = LLM(ModelSpec(name="x", backend="ollama", model="nope:1b", base_url=url), tmp_path / "c")
        with pytest.raises(ValueError, match="ollama pull nope:1b"):
            bad.complete("hi")
    finally:
        srv.shutdown()
    # Ollama not running
    down = LLM(ModelSpec(name="d", backend="ollama", model="qwen2.5:7b",
                         base_url="http://127.0.0.1:9"), tmp_path / "c")
    with pytest.raises(ValueError, match="Cannot reach Ollama"):
        down.complete("hi")


def test_full_pipeline_on_fake_ollama(monkeypatch, tmp_path):
    """configs/ollama.yaml end to end against the stand-in server (paths moved to tmp)."""
    import yaml
    from tests.fake_ollama import start
    from wtsl import cli
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.chdir(ROOT)
    srv, url = start()
    try:
        cfg = yaml.safe_load(open(ROOT / "configs/ollama.yaml"))
        cfg["paths"] = {"data_dir": str(tmp_path / "d"), "out_dir": str(tmp_path / "o"),
                        "cache_dir": str(tmp_path / "o/cache")}
        cfg["facts"]["gold_csv"] = str(tmp_path / "d/facts_gold.csv")
        cfg["data"].update({"source": "textdir", "textdir": "tests/data", "min_words": 0,
                            "require_qa": False})
        m = cfg["models"]
        for spec in [m["drafter"], m["judge"], *m["summarizers"]]:
            spec["base_url"] = url
        p = tmp_path / "ollama_test.yaml"
        p.write_text(yaml.safe_dump(cfg))
        c = ["--config", str(p)]
        cli.main(c + ["prepare"])
        cli.main(c + ["draft-facts"])
        cli.main(c + ["summarize"])
        cli.main(c + ["judge", "--use-drafts"])
        cli.main(c + ["analyze", "--use-drafts"])
        res = (tmp_path / "o/results/results.md").read_text()
        assert "llama3.1-8b" in res and "mistral-7b" in res
    finally:
        srv.shutdown()
