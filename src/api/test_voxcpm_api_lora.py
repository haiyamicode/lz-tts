from __future__ import annotations

import asyncio
import unicodedata

import pytest
from fastapi import HTTPException

from ..ssml import parse_ssml
from . import server
from .server import (
    BatchSynthesizeInputItem,
    PiperTTSConfig,
    RootVoiceConfig,
    SparrowVoiceAdapterConfig,
    VoxCPMConfig,
    _assemble_pcm_item_audio,
    _batch_item_pipeline,
    _batch_item_compatibility_key,
    _effective_voxcpm_lora_names,
    _prepare_voxcpm_ipa_text,
    _plan_synthesis_batches,
    _prepare_batchable_synthesis_request,
    _shared_batch_from_items,
    _validate_batch_item,
    _voice_request_routes_to_voxcpm,
)


def test_plain_speak_wrapper_is_prepared_for_batching() -> None:
    request = _prepare_batchable_synthesis_request(
        {
            "ssml": "<speak>Hello &amp; welcome.</speak>",
            "voice_id": "voice",
            "reference_url": "https://example.com/reference.wav",
        }
    )

    assert request is not None
    assert request.text == "Hello & welcome."
    assert request.ssml is None


def test_ssml_with_postprocessing_is_not_prepared_for_batching() -> None:
    request = _prepare_batchable_synthesis_request(
        {
            "ssml": '<speak>Hello<break time="1s"/>world.</speak>',
            "voice_id": "voice",
            "reference_url": "https://example.com/reference.wav",
        }
    )

    assert request is None


def test_voxcpm_release_defaults_use_falcon_v1_and_three_slots() -> None:
    config = VoxCPMConfig()

    assert config.model_path == "data/lzspeech-falcon-v1.2"
    assert config.default_locales == []
    assert config.locale_loras == {}
    assert config.max_concurrent_loras == 3
    assert config.max_loras_per_request == 2


def test_voxcpm_batch_grouping_is_adapter_order_independent(monkeypatch) -> None:
    monkeypatch.setattr(
        server._server_config.voxcpm,
        "applicable_loras",
        {
            "accent-en-US": "unused",
            "accent-en-GB": "unused",
            "ipa": "unused",
        },
    )
    first = BatchSynthesizeInputItem(
        text="first",
        model="voxcpm",
        voice_id="voice.first",
        reference_url="https://example.com/first.wav",
        voxcpm_loras=["accent-en-GB", "ipa"],
    )
    second = BatchSynthesizeInputItem(
        text="second",
        model="voxcpm",
        voice_id="voice.second",
        reference_url="https://example.com/second.wav",
        voxcpm_loras=["ipa", "accent-en-GB"],
    )
    different_adapter = BatchSynthesizeInputItem(
        text="third",
        model="voxcpm",
        voice_id="voice.third",
        reference_url="https://example.com/third.wav",
        voxcpm_loras=["accent-en-US"],
    )

    assert _batch_item_compatibility_key(first) == _batch_item_compatibility_key(second)
    assert _batch_item_compatibility_key(first) != _batch_item_compatibility_key(
        different_adapter
    )


def test_batch_planner_combines_eight_voxcpm_voices() -> None:
    items = [
        BatchSynthesizeInputItem(
            text=f"Distinct synthesis request number {index}.",
            model="voxcpm",
            voice_id=f"voice.{index}",
            reference_url=f"https://example.com/reference-{index}.wav",
            language="zh-CN",
        )
        for index in range(8)
    ]

    plans = _plan_synthesis_batches(items)

    assert [(plan.pipeline, len(plan.records)) for plan in plans] == [("voxcpm", 8)]


def test_batch_planner_orders_backends_and_splits_incompatible_loras() -> None:
    voxcpm = BatchSynthesizeInputItem(
        text="VoxCPM",
        model="voxcpm",
        voice_id="voice.voxcpm",
        reference_url="https://example.com/voxcpm.wav",
        language="zh-CN",
    )
    different_lora = voxcpm.model_copy(
        update={
            "text": "Different adapter",
            "voxcpm_loras": ["accent-en-US"],
            "language": "en-US",
        }
    )
    sparrow = BatchSynthesizeInputItem(
        text="Sparrow",
        model="sparrow",
        language="bs-BA",
        language_override=True,
    )

    plans = _plan_synthesis_batches([voxcpm, different_lora, sparrow])

    assert [plan.pipeline for plan in plans] == [
        "sparrow_forced_language",
        "voxcpm",
        "voxcpm",
    ]


def test_reference_voice_routing_uses_model_capabilities() -> None:
    request = {
        "voice_id": "product.voice",
        "reference_url": "https://example.com/reference.wav",
    }

    assert _voice_request_routes_to_voxcpm(**request, language="en-US", model=None)
    assert not _voice_request_routes_to_voxcpm(**request, language="bs-BA", model=None)
    assert not _voice_request_routes_to_voxcpm(
        **request,
        language="en-US",
        model="sparrow",
    )
    assert _voice_request_routes_to_voxcpm(
        **request,
        language="bs-BA",
        model="voxcpm",
    )

    explicit_voxcpm = BatchSynthesizeInputItem(
        text="Ovo je test.",
        model="voxcpm",
        language="bs-BA",
        language_override=True,
        **request,
    )
    assert _batch_item_pipeline(explicit_voxcpm) == "voxcpm"
    assert _shared_batch_from_items(
        [(0, explicit_voxcpm, explicit_voxcpm.text or "")]
    ).model == "voxcpm"


def test_locale_routing_respects_native_adapter_and_reference_accents(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        server._server_config.voxcpm,
        "default_locales",
        ["zh-CN", "zh-HK", "yue-CN", "pt-PT"],
    )
    monkeypatch.setattr(
        server._server_config.voxcpm,
        "locale_loras",
        {"en-US": "accent-en-US", "en-GB": "accent-en-GB"},
    )
    request = {
        "voice_id": "msa.en-US.AvaMultilingual",
        "reference_url": "https://example.com/ava.mp3",
        "model": None,
    }

    assert _voice_request_routes_to_voxcpm(
        **request,
        language="en-GB",
        reference_language="en-US",
    )
    assert _voice_request_routes_to_voxcpm(
        **request,
        language="zh-CN",
        reference_language="en-US",
    )
    assert _voice_request_routes_to_voxcpm(
        **request,
        language="zh-HK",
        reference_language="en-US",
    )
    assert _voice_request_routes_to_voxcpm(
        **request,
        language="yue-CN",
        reference_language="en-US",
    )
    assert _voice_request_routes_to_voxcpm(
        **request,
        language="pt-PT",
        reference_language="en-US",
    )
    assert not _voice_request_routes_to_voxcpm(
        **request,
        language="pt-BR",
        reference_language="en-US",
    )
    assert _voice_request_routes_to_voxcpm(
        **request,
        language="zh-HK",
        reference_language="zh-HK",
    )


def test_locale_adapter_is_only_applied_for_a_locale_override(monkeypatch) -> None:
    monkeypatch.setattr(
        server._server_config.voxcpm,
        "applicable_loras",
        {"accent-en-US": "unused", "accent-en-GB": "unused"},
    )
    monkeypatch.setattr(
        server._server_config.voxcpm,
        "locale_loras",
        {"en-US": "accent-en-US", "en-GB": "accent-en-GB"},
    )

    assert _effective_voxcpm_lora_names([], "en-US") == ()
    assert _effective_voxcpm_lora_names([], "en-GB", True) == (
        "accent-en-GB",
    )
    assert _effective_voxcpm_lora_names([], "en-US", True) == (
        "accent-en-US",
    )
    assert _effective_voxcpm_lora_names(["accent-en-US"], "en-US") == (
        "accent-en-US",
    )
    assert _effective_voxcpm_lora_names([], "en-GB") == ()
    assert _effective_voxcpm_lora_names([], "zh-CN", True) == ()


def test_batch_grouping_separates_native_and_overridden_accents(monkeypatch) -> None:
    monkeypatch.setattr(
        server._server_config.voxcpm,
        "applicable_loras",
        {"accent-en-US": "unused", "accent-en-GB": "unused"},
    )
    monkeypatch.setattr(
        server._server_config.voxcpm,
        "locale_loras",
        {"en-US": "accent-en-US", "en-GB": "accent-en-GB"},
    )
    native = BatchSynthesizeInputItem(
        text="Native American English.",
        model="voxcpm",
        voice_id="msa.en-US.AvaMultilingual",
        reference_url="https://example.com/ava.wav",
        reference_language="en-US",
        language="en-US",
    )
    overridden = native.model_copy(
        update={
            "text": "British accent override.",
            "language": "en-GB",
            "language_override": True,
        }
    )

    plans = _plan_synthesis_batches([native, overridden])

    assert [len(plan.records) for plan in plans] == [1, 1]


def test_native_british_voice_does_not_infer_an_accent_override(monkeypatch) -> None:
    monkeypatch.setattr(
        server._server_config.voxcpm,
        "applicable_loras",
        {"accent-en-US": "unused", "accent-en-GB": "unused"},
    )
    monkeypatch.setattr(
        server._server_config.voxcpm,
        "locale_loras",
        {"en-US": "accent-en-US", "en-GB": "accent-en-GB"},
    )
    native = BatchSynthesizeInputItem(
        text="Native British English.",
        model="voxcpm",
        voice_id="msa.en-GB.AdaMultilingual",
        reference_url="https://example.com/ada.wav",
        reference_language="en-GB",
        language="en-GB",
    )

    assert _batch_item_compatibility_key(native) == _batch_item_compatibility_key(
        native.model_copy(update={"text": "Another native request."})
    )
    assert _effective_voxcpm_lora_names([], native.language, native.language_override) == ()


def test_assemble_pcm_item_audio_mixes_int16_and_float_parts() -> None:
    """Converted (Seed-VC) float parts must not double-scale the int16 parts."""
    import numpy as np

    native_a = (np.array([1000, -2000, 3000], dtype=np.int16), 24000)
    sine = 0.5 * np.sin(np.arange(2205, dtype=np.float32) * 0.05)
    converted = (sine.astype(np.float32), 22050)
    native_b = (np.array([-500, 750], dtype=np.int16), 24000)

    audio, rate = _assemble_pcm_item_audio([native_a, converted, native_b])

    assert rate == 24000
    assert audio.dtype == np.int16
    assert len(audio) == 3 + 2205 * 24000 // 22050 + 2
    resampled_part = audio[3 : 3 + 2205 * 24000 // 22050]
    assert abs(int(resampled_part.max())) - 16383 <= 500  # 0.5 * 32767 (resample ringing)
    assert list(audio[:3]) == [1000, -2000, 3000]
    assert list(audio[-2:]) == [-500, 750]


def test_root_voice_with_reference_skips_seed_vc_for_its_native_language(
    monkeypatch,
) -> None:
    root = RootVoiceConfig(
        voice_id="root",
        model="sparrow-root",
        speaker="bs-BA",
        languages=["bs-BA"],
    )
    monkeypatch.setattr(
        server,
        "_configured_root_voice_for_voice_id",
        lambda voice_id: root if voice_id == "root" else None,
    )
    supported = BatchSynthesizeInputItem(
        text="hello",
        voice_id="root",
        reference_url="https://example.com/root.mp3",
        language="en-US",
    )
    native = supported.model_copy(update={"language": "bs-BA"})
    unsupported = supported.model_copy(update={"language": "as-IN"})

    assert _batch_item_pipeline(supported) == "voxcpm"
    assert _batch_item_pipeline(native) == "sparrow"
    assert _batch_item_pipeline(unsupported) == "sparrow_reference"
    native_shared = _shared_batch_from_items([(0, native, native.text or "")])
    assert native_shared.voice_id == "root"
    # Root-voice batches carry the reference: the conversion decision is
    # made per detected segment inside synthesize_configured_voice_batch.
    assert native_shared.reference_url == "https://example.com/root.mp3"
    assert native_shared.language == "bs-BA"
    assert native_shared.languages == [None]

    native_override = native.model_copy(update={"language_override": True})
    assert _batch_item_pipeline(native_override) == "sparrow_forced_language"
    assert _shared_batch_from_items(
        [(0, native_override, native_override.text or "")]
    ).language == "bs-BA"
    shared = _shared_batch_from_items([(0, unsupported, unsupported.text or "")])
    assert shared.voice_id is None
    assert shared.reference_url == unsupported.reference_url

    native_without_language = native.model_copy(update={"language": None})
    assert _batch_item_pipeline(native_without_language) == "sparrow"
    assert _shared_batch_from_items(
        [(0, native_without_language, native_without_language.text or "")]
    ).voice_id == "root"


def test_sparrow_root_voice_adapter_must_match_its_base_model() -> None:
    adapter = SparrowVoiceAdapterConfig(path="adapter.safetensors", model="sparrow-a")

    config = PiperTTSConfig(
        voice_adapters={"goran": adapter},
        root_voices={
            "goran": RootVoiceConfig(
                voice_id="msa.bs-BA.Goran",
                model="sparrow-a",
                speaker="bs-BA",
                adapter="goran",
            )
        },
    )
    assert config.root_voices["goran"].adapter == "goran"

    with pytest.raises(ValueError, match="does not match adapter"):
        PiperTTSConfig(
            voice_adapters={"goran": adapter},
            root_voices={
                "goran": RootVoiceConfig(
                    voice_id="msa.bs-BA.Goran",
                    model="sparrow-b",
                    adapter="goran",
                )
            },
        )


def test_sparrow_routes_ignore_a_seed(monkeypatch) -> None:
    item = BatchSynthesizeInputItem(
        text="Ovo je test.",
        model="sparrow",
        language="bs-BA",
        language_override=True,
        seed=7,
    )

    assert _validate_batch_item(item, 0) == "Ovo je test."
    (plan,) = _plan_synthesis_batches([item, item.model_copy(update={"seed": 8})])
    assert plan.pipeline == "sparrow_forced_language"
    assert len(plan.records) == 2

    root = RootVoiceConfig(voice_id="root", model="sparrow-root", speaker="bs-BA")
    monkeypatch.setattr(
        server,
        "_configured_root_voice_for_voice_id",
        lambda voice_id: root if voice_id == "root" else None,
    )
    monkeypatch.setattr(server, "_engine_enabled", lambda engine: True)

    class EngineReached(Exception):
        pass

    async def reach_engine(engine: str) -> None:
        raise EngineReached

    monkeypatch.setattr(server, "_await_engine_ready", reach_engine)
    with pytest.raises(EngineReached):
        asyncio.run(
            server.synthesize_configured_voice_batch(
                server._SharedBatchSynthesizeRequest(
                    texts=["Ovo je test."],
                    seeds=[7],
                    voice_id="root",
                )
            )
        )


def test_explicit_voxcpm_requires_a_reference() -> None:
    item = BatchSynthesizeInputItem(text="hello", model="voxcpm", language="en-US")

    with pytest.raises(HTTPException, match="requires 'reference_url'"):
        _validate_batch_item(item, 0)


@pytest.mark.parametrize(
    ("language", "ssml", "visible_text"),
    [
        ("zh-CN", '<speak>请<phoneme alphabet="ipa" ph="ta˧˩˧kʰai̯˥">打开</phoneme>门。</speak>', "打开"),
        ("ja-JP", '<speak><phoneme alphabet="ipa" ph="to̞mato̞">トマト</phoneme>をください。</speak>', "トマト"),
        ("vi-VN", '<speak>Tôi thích <phoneme alphabet="ipa" ph="kaː fe˧˩">cà phê</phoneme>.</speak>', "cà phê"),
    ],
)
def test_non_english_voxcpm_ipa_keeps_native_visible_text_as_guide(
    language: str,
    ssml: str,
    visible_text: str,
    monkeypatch,
) -> None:
    # The adapter path: without the IPA-text LoRA the visible text is the guide. Said here rather
    # than taken from the server config, which has the LoRA on and writes /ipa/ instead.
    monkeypatch.setattr(server._server_config.voxcpm, "ipa_text_lora", None)
    document = parse_ssml(ssml)

    controlled_text, detected_language, controls = _prepare_voxcpm_ipa_text(
        document,
        language,
        language,
    )

    assert visible_text in controlled_text
    assert detected_language == language
    assert controls[0]["target_ipa"] == document.pronunciations[0].phonemes


def test_ipa_text_lora_writes_the_ipa_into_the_text(monkeypatch) -> None:
    monkeypatch.setattr(server._server_config.voxcpm, "applicable_loras", {"ipa-text": "unused"})
    monkeypatch.setattr(server._server_config.voxcpm, "ipa_text_lora", "ipa-text")
    document = parse_ssml(
        '<speak>Ela é <phoneme alphabet="ipa" ph="ˈmã.j̃ɐ̃">mãe</phoneme> de '
        '<phoneme alphabet="ipa" ph="/ˈme.xi.ko/">México</phoneme>.</speak>'
    )

    controlled_text, _, controls = _prepare_voxcpm_ipa_text(document, "pt-BR", "pt-BR")

    # Sparrow's (espeak's) symbols: the nasal vowel decomposed, no syllable dots, the user's slashes dropped.
    assert controlled_text == "Ela é /ˈma\u0303j̃ɐ̃/ de /ˈmexiko/."
    assert [controlled_text[c["controlled_start"] : c["controlled_end"]] for c in controls] == [
        "/ˈma\u0303j̃ɐ̃/",
        "/ˈmexiko/",
    ]


def test_voxcpm_vietnamese_nghin_is_respelled():
    from src.api.server import _prepare_voxcpm_input

    price = "Hôm nay chỉ còn một trăm chín mươi chín nghìn đồng, giảm ba mươi phần trăm."
    for language in ("vi-VN", "vi"):
        assert _prepare_voxcpm_input(price, language) == (price.replace("nghìn", "ngìn"), language)
    decomposed = unicodedata.normalize("NFD", "Nghìn lẻ một đêm là một bộ truyện cổ.")
    assert _prepare_voxcpm_input(decomposed, "vi-VN")[0] == decomposed.replace("Ngh", "Ng", 1)
    kept = "Ông nghĩ rằng nghỉ ngơi là việc nghiêm túc."
    assert _prepare_voxcpm_input(kept, "vi-VN")[0] == kept
    assert _prepare_voxcpm_input(price, "en-US")[0] == price


def test_voxcpm_speakable_paren_groups():
    """VoxCPM2 truncates generation at an open paren; parens must not
    reach the model — balanced groups become spoken clause punctuation,
    empty/unbalanced leftovers vanish, and content always survives.
    Square brackets (non-speech tags) pass through."""
    from src.api.server import _prepare_voxcpm_input, _voxcpm_speakable_paren_groups

    cases = [
        (
            "Simple requests (short prompt, no tools, or a single simple tool) work correctly.",
            "Simple requests, short prompt, no tools, or a single simple tool, work correctly.",
        ),
        ("(Note) The rest of the text.", "Note, The rest of the text."),
        ("Text ending with an aside (footnote)", "Text ending with an aside, footnote"),
        ("Empty parens () here.", "Empty parens here."),
        ("Nested ((deep)) parens.", "Nested, deep, parens."),
        ("Unbalanced (open paren keeps content", "Unbalanced open paren keeps content"),
        ("Brackets [laughter] hello.", "Brackets [laughter] hello."),
        ("A tag (and an aside [breath]) here.", "A tag, and an aside [breath], here."),
        ("Stray ] closer.", "Stray ] closer."),
        ("No brackets at all.", "No brackets at all."),
        # A group right before punctuation leaves no ", ." (VoxCPM2 rambles past the period).
        (
            "Hiển thị các giọng nói đã sử dụng gần đây (nếu có, nếu có thì bỏ qua).",
            "Hiển thị các giọng nói đã sử dụng gần đây, nếu có, nếu có thì bỏ qua.",
        ),
        ("Wow (really)!", "Wow, really!"),
        ("Is it (maybe)?", "Is it, maybe?"),
        ("Note (a): next.", "Note, a: next."),
        ("Wait (what)...", "Wait, what..."),
        ("他说(真的)。", "他说, 真的。"),
        ("Languages: C#, .NET (mostly), Java.", "Languages: C#, .NET, mostly, Java."),
    ]
    for source, expected in cases:
        assert _voxcpm_speakable_paren_groups(source) == expected

    # The transform runs inside the shared VoxCPM input preparation.
    prepared, detected = _prepare_voxcpm_input(
        "Simple requests (short prompt) work correctly [laughter].",
        "en-US",
    )
    assert "(" not in prepared and ")" not in prepared
    assert "short prompt" in prepared and "[laughter]" in prepared


def test_voxcpm_input_keeps_numbers_for_the_model():
    """Numbers are spelled out once, on whole texts before chunking
    (_verbalize_voxcpm_numbers); chunk preparation leaves them alone."""
    from src.api.server import _prepare_voxcpm_input

    for text, language in (
        ("He was born in 1949.", "en-US"),
        ("On May 4, 1949, it cost $3.2 billion.", "en-US"),
        ("Er wurde 1949 geboren.", "de-DE"),
        ("他1949年出生。", "zh-CN"),
        ("2024年10月12日、1,487票でした。", "ja-JP"),
    ):
        assert _prepare_voxcpm_input(text, language) == (text, language)
    assert _prepare_voxcpm_input("He was born in 1949.", None, "en-US")[0] == "He was born in 1949."


def test_voxcpm_reference_disk_cache_evicts_least_recently_used(tmp_path):
    import os

    from src.api.server import (
        _read_cached_voxcpm_reference,
        _store_cached_voxcpm_reference,
        _voxcpm_reference_cache_file,
    )

    old, used, new = (
        _voxcpm_reference_cache_file(tmp_path, f"https://cdn.example.com/voices/{name}.mp3")
        for name in ("old", "used", "new")
    )
    assert used.suffix == ".mp3" and old.name != used.name
    _store_cached_voxcpm_reference(used, b"used", max_files=2)
    _store_cached_voxcpm_reference(old, b"old", max_files=2)
    os.utime(used, (1, 1))
    os.utime(old, (2, 2))

    # A hit refreshes the entry, so the unread one is evicted instead.
    assert _read_cached_voxcpm_reference(used) == b"used"
    _store_cached_voxcpm_reference(new, b"new", max_files=2)

    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([used.name, new.name])
    assert _read_cached_voxcpm_reference(old) is None


def test_voxcpm_prompt_fields_validate_and_stay_per_item() -> None:
    base = {"text": "Hello.", "voice_id": "v", "reference_url": "https://x/ref.wav", "model": "voxcpm"}
    instructed = BatchSynthesizeInputItem(**base, instruction=" (whispering)  [nervous] ")
    assert instructed.instruction == "whispering nervous"
    assert server.SynthesizeRequest(**base, instruction="(angry)").instruction == "angry"
    for invalid in (
        {"instruction": "( )"},
        {"continuation": True},
        {"continuation_url": "https://x/take.wav"},
        {"continuation": True, "continuation_text": "Hi."},
    ):
        with pytest.raises(ValueError):
            BatchSynthesizeInputItem(**base, **invalid)
        with pytest.raises(ValueError):
            server.SynthesizeRequest(**base, **invalid)
    continued = BatchSynthesizeInputItem(
        **base, continuation=True, continuation_url="https://x/take.wav", continuation_text="Hi there."
    )
    plain = BatchSynthesizeInputItem(**base)
    assert _batch_item_compatibility_key(instructed) == _batch_item_compatibility_key(plain)
    assert _batch_item_compatibility_key(continued) == _batch_item_compatibility_key(plain)


def test_synthesis_claims_only_the_route_it_takes() -> None:
    voice = {"text": "Xin chào.", "voice_id": "product.voice", "reference_url": "https://example.com/reference.wav"}
    assert server._synthesis_claim({**voice, "language": "vi"}) == ("voxcpm", "aligner")
    assert server._synthesis_claim({**voice, "language": "bs-BA"}) == ("speech", "aligner")
    assert server._synthesis_claim({**voice, "language": "bs-BA", "model": "voxcpm"}) == ("voxcpm", "aligner")
    assert server._synthesis_claim({**voice, "language": "vi", "model": "sparrow"}) == ("speech", "aligner")
    assert server._synthesis_claim({"text": "Xin chào.", "language": "vi"}) == ("speech", "aligner")


def test_voxcpm_short_lines_get_a_full_stop():
    """A short line with no end gets one (Falcon misreads or runs on a bare "Prologue");
    punctuation, quotes and tags the writer put there stay, and longer lines are left alone."""
    from src.api.server import _prepare_voxcpm_input

    cases = [
        ("Prologue", "Prologue."),
        ("Prologue  ", "Prologue."),
        ("Chapter One", "Chapter One."),
        ("The Old Man and Sea", "The Old Man and Sea."),
        ("Chapter 12", "Chapter 12."),
        ("Lời mở đầu", "Lời mở đầu."),
        ("प्रस्तावना", "प्रस्तावना."),
        ("序章", "序章。"),
        ("プロローグ", "プロローグ。"),
        ("Prologue.", "Prologue."),
        ("Prologue!", "Prologue!"),
        ("Ingredients:", "Ingredients:"),
        ('"Prologue"', '"Prologue"'),
        ("Prologue [laughing]", "Prologue [laughing]"),
        ("Footnote (one)", "Footnote, one."),
        ("The rain had not stopped for three days", "The rain had not stopped for three days"),
        ("从前有一座山山里有座庙", "从前有一座山山里有座庙"),
    ]
    for source, expected in cases:
        assert _prepare_voxcpm_input(source, "en-US")[0] == expected, source
