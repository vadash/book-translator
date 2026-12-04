"""Prepare's tokenizer bridge must import under the pinned protobuf.

Stage 0 loads GLiNER, whose sentencepiece tokenizer converts slow->fast
through ``transformers.convert_slow_tokenizer.import_protobuf``. That call
imports the protobuf bindings shipped inside the sentencepiece wheel — and
sentencepiece 0.2.3 regenerated those bindings against protobuf 5 while
unbabel-comet caps protobuf at <5.0.0, so the floating sentencepiece broke
Prepare with "cannot import name 'runtime_version'" before a single chunk
was read. This pins the bridge at its real seam: no model download, just
the import Prepare performs. It goes red if and only if the installed
sentencepiece/protobuf pair is incompatible again.
"""


def test_tokenizer_protobuf_bridge_imports():
    from transformers.convert_slow_tokenizer import import_protobuf

    module = import_protobuf()

    assert module is not None
