from src.api.reference_cache import ReferenceAudio, ReferenceLatents, reference_bucket

CDN = "https://cdn.lazybird.app"


def test_each_kind_of_reference_has_its_bucket():
    assert reference_bucket(f"{CDN}/global/voice-references/abc/general-v1.mp3") == "official"
    assert reference_bucket(f"{CDN}/global/voice-anchors/abc/es-1.mp3") == "official"
    assert reference_bucket(f"{CDN}/users/u1/assets/voice-samples/v1.mp3") == "saved"
    assert reference_bucket(f"{CDN}/users/u1/assets/clone-samples/l1.mp3") == "direct"
    assert reference_bucket("https://example.com/users/global/x.mp3") == "saved"


def test_a_full_bucket_pushes_out_only_its_own():
    latents = ReferenceLatents()
    sizes = {"official": 1, "saved": 1, "direct": 2}
    latents.put("official", "o", b"o", sizes)
    latents.put("saved", "s", b"s", sizes)
    for index in range(50):
        latents.put("direct", f"d{index}", b"d", sizes)
    assert latents.get("official", "o") == b"o"
    assert latents.get("saved", "s") == b"s"
    assert latents.get("direct", "d47") is None
    assert latents.get("direct", "d49") == b"d"


def test_reference_audio_is_its_bytes():
    audio = ReferenceAudio(b"abc", "direct")
    assert audio == b"abc" and audio.bucket == "direct" and type(bytes(audio)) is bytes
