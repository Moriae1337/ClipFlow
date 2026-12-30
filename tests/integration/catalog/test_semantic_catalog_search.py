"""The local text encoder loads once, even when chapters ask for it together."""


def test_concurrent_chapters_load_the_local_model_once(monkeypatch):
    # Replay of 33c6c1bb with two chapters at once: simultaneous loads broke Torch's meta tensors.
    import sys
    import threading
    import time
    import types

    from clipflow.core.hardware import MODEL_BUILD
    from clipflow.picture.effects.search import encoder

    built, free = [], []

    def try_other_model():
        # Sound search loads its model in another thread and failed when both loaded together.
        free.append(MODEL_BUILD.acquire(blocking=False))
        if free[-1]:
            MODEL_BUILD.release()

    class Model:
        def __init__(self, *args, **kwargs):
            built.append(args)
            other = threading.Thread(target=try_other_model)
            other.start()
            other.join()
            time.sleep(0.05)  # widen the window two unguarded loads would share

        def encode(self, texts, **kwargs):
            return [[0.0]] * len(texts)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=Model))
    monkeypatch.setattr(encoder, "_LOADED", {})
    monkeypatch.setattr(encoder, "version", lambda name: "0")
    monkeypatch.setattr(encoder, "exported_files", lambda: None)
    threads = [threading.Thread(target=lambda: encoder.LocalTextEncoder().encode(["x"])) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(built) == 1
    assert free == [False]
