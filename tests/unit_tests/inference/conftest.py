# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.tuning import AutotunePolicy, install
from megatron.core.tuning.policy import DEFAULT_MODULES
from tests.unit_tests.test_utilities import Utils, frozen_heap


@pytest.fixture(scope="package", autouse=True)
def rank_device():
    """Select this rank's GPU before torch.cuda.graph caches its default capture stream."""
    if torch.cuda.is_available():
        torch.cuda.set_device(Utils.local_rank % torch.cuda.device_count())


@pytest.fixture(scope="package", autouse=True)
def lean_process_groups():
    """Inference tests never use Gloo groups, so their model-parallel setup skips them."""
    default = Utils.create_gloo_process_groups
    Utils.create_gloo_process_groups = False
    yield
    Utils.create_gloo_process_groups = default


@pytest.fixture(scope="package", autouse=True)
def pinned_triton_autotune():
    """Pin each autotuned Triton kernel to one config, as deterministic runs do.

    In the default mode every fresh process compiles and times every candidate config of each
    autotuned kernel at its first shape, which dominated the hybrid-model tests (FLA's gated
    delta rule among them). The timed winner depends on the machine, so no test can rely on it.
    """
    install(AutotunePolicy(mode="pinned", modules=DEFAULT_MODULES + ("fla",)))
    yield
    install()


@pytest.fixture(scope="package", autouse=True)
def frozen_import_heap():
    """Garbage collections in these tests skip what the process imported (frozen_heap)."""
    with frozen_heap():
        yield


def _megatron_hf_tokenizer(directory, backend, **special_tokens):
    """Megatron's tokenizer over a `tokenizers` backend, saved and loaded as a model's is."""
    from transformers import PreTrainedTokenizerFast

    from megatron.core.tokenizers import MegatronTokenizer

    PreTrainedTokenizerFast(tokenizer_object=backend, **special_tokens).save_pretrained(directory)
    return MegatronTokenizer.from_pretrained(directory, metadata_path={"library": "huggingface"})


@pytest.fixture(scope="session")
def sentencepiece_tokenizer(tmp_path_factory):
    """A Llama-2-style SentencePiece BPE with byte fallback, built in process.

    Its decoder is Llama-2's (also CodeLlama's and Mistral-7B v0.1's): "▁" reads as a space, a
    run of byte pieces (<0xNN>) as UTF-8, and the text's first space is stripped. " true" is the
    piece "▁true", "true" the piece "true", and "𠜎" four byte pieces.
    """
    tokenizers = pytest.importorskip("tokenizers")
    merges = [("t", "r"), ("tr", "u"), ("tru", "e"), ("▁", "true")]
    pieces = ["<unk>", "<s>", "</s>"] + [f"<0x{byte:02X}>" for byte in range(256)]
    pieces += ["▁", "t", "r", "u", "e"] + [left + right for left, right in merges]
    model = tokenizers.models.BPE(
        vocab={piece: i for i, piece in enumerate(pieces)},
        merges=merges,
        byte_fallback=True,
        unk_token="<unk>",
    )
    backend = tokenizers.Tokenizer(model)
    backend.add_special_tokens(["<unk>", "<s>", "</s>"])
    backend.normalizer = tokenizers.normalizers.Replace(" ", "▁")
    backend.decoder = tokenizers.decoders.Sequence(
        [
            tokenizers.decoders.Replace("▁", " "),
            tokenizers.decoders.ByteFallback(),
            tokenizers.decoders.Fuse(),
            tokenizers.decoders.Strip(" ", 1, 0),
        ]
    )
    return _megatron_hf_tokenizer(
        str(tmp_path_factory.mktemp("sentencepiece")),
        backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )


@pytest.fixture(scope="session")
def byte_level_tokenizer(tmp_path_factory):
    """A gpt2-style byte-level BPE, built in process: " true" is the piece "Ġtrue", and "𠜎"
    four byte pieces."""
    tokenizers = pytest.importorskip("tokenizers")
    merges = [("Ġ", "t"), ("Ġt", "r"), ("Ġtr", "u"), ("Ġtru", "e")]
    pieces = ["<|endoftext|>"] + sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    pieces += [left + right for left, right in merges]
    model = tokenizers.models.BPE(vocab={piece: i for i, piece in enumerate(pieces)}, merges=merges)
    backend = tokenizers.Tokenizer(model)
    backend.add_special_tokens(["<|endoftext|>"])
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = tokenizers.decoders.ByteLevel()
    return _megatron_hf_tokenizer(
        str(tmp_path_factory.mktemp("byte_level")), backend, eos_token="<|endoftext|>"
    )
