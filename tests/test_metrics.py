from plainsum import data
from plainsum.metrics import (buzzword_metrics, find_jargon, hype_metrics, is_explained,
                              number_metrics, score_summary, split_sentences)

SOURCE = ("We propose LoRA-X, a parameter-efficient finetuning method for large language models (LLMs). "
          "Our results suggest that quantization may reduce memory by 40% on three benchmarks. "
          "The approach might generalize to multimodal agents.")


def test_split_sentences_keeps_abbreviations_and_decimals():
    text = "Accuracy rose to 93.5 percent, e.g. on ImageNet. Smith et al. agree. It works!"
    assert split_sentences(text) == ["Accuracy rose to 93.5 percent, e.g. on ImageNet.",
                                     "Smith et al. agree.", "It works!"]


def test_find_jargon_skips_names_and_common_words():
    terms = find_jargon("Researchers at Glasgow used quantization and LLMs. The battery lasted. NASA agreed.")
    assert "quantization" in terms and "llm" in terms
    assert not {"glasgow", "battery", "nasa", "researchers"} & set(terms)


def test_is_explained_patterns():
    assert is_explained("quantization", "It uses quantization, which stores numbers with fewer bits.")
    assert is_explained("LLM", "large language models (LLMs) are used")
    assert is_explained("RLHF", "a method called RLHF trains it")
    assert is_explained("tokenizer", "The tokenizer is a tool that splits text.")
    assert not is_explained("quantization", "Quantization cut memory use.")


def test_buzzword_list_mode():
    summary = "Agentic AI, meaning systems that act on their own, uses tool calling."
    m = buzzword_metrics(summary, "agentic tool calling MCP", buzzwords=["agentic", "MCP"])
    assert m["jargon_terms"] == 1 and m["jargon_explained"] == 1
    assert m["source_jargon_kept"] == 0.5


def test_hype_shift_sign():
    hyped = hype_metrics("This breakthrough proves the method is revolutionary.", SOURCE)
    calm = hype_metrics("The results suggest the method may help, though tests were limited.", SOURCE)
    assert hyped["hype_shift"] > 0 > calm["hype_shift"]


def test_numbers_must_come_from_source():
    m = number_metrics("Memory fell 40% on 3 benchmarks, and 12 labs agreed.", SOURCE)
    assert m == {"numbers": 3, "unsupported_numbers": 1, "number_precision": 0.667}


def test_score_summary_without_models():
    s = score_summary("LoRA-X, a cheaper tuning method, may cut memory by 40%.", SOURCE, reference=SOURCE)
    assert {"rouge1", "fk_grade", "jargon_explained_rate", "hype_shift", "number_precision"} <= s.keys()


def test_build_input_truncates_to_word_budget():
    assert len(data.build_input("word " * 5000).split()) == data.MAX_INPUT_WORDS


def test_record_to_example_uses_abstract_and_intro():
    record = {"id": 7, "sc-title": "T", "sc-abstract": "Abstract text.", "pr-summary": "  Press   summary. ",
              "sc-sections": ["Related stuff.", "Intro text."], "sc-section_names": ["BACKGROUND", "1 Introduction"]}
    ex = data.record_to_example(record)
    assert ex == {"id": "7", "title": "T", "source": "Abstract text. Intro text.", "reference": "Press summary."}


def test_strip_placeholders():
    assert data.strip_placeholders("the GIS margin @xcite0 @xcite1. Mass @xmath3 grows") == "the GIS margin. Mass grows"
