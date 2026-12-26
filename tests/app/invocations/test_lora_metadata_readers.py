from typing import Any
from unittest.mock import MagicMock

import pytest

from invokeai.app.invocations.fields import MetadataField
from invokeai.app.invocations.metadata_linked import (
    MetadataToLorasCollectionInvocation,
    MetadataToLorasInvocation,
    MetadataToSDXLLorasInvocation,
)
from invokeai.app.invocations.model import CLIPField, LoRAField, ModelIdentifierField, UNetField
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType


def _make_lora_model(key: str, base: BaseModelType = BaseModelType.StableDiffusion1) -> ModelIdentifierField:
    return ModelIdentifierField(
        key=key,
        hash=f"hash-{key}",
        name=f"LoRA {key}",
        base=base,
        type=ModelType.LoRA,
    )


def _make_mock_context(models: dict[str, ModelIdentifierField]) -> MagicMock:
    ctx = MagicMock()
    ctx.logger = MagicMock()
    ctx.models.exists = MagicMock(side_effect=lambda k: k in models)
    ctx.models.get_config = MagicMock(side_effect=lambda k: models[k])
    return ctx


def _entry(model: ModelIdentifierField, weight: float, target: str | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {"model": model.model_dump(exclude_none=True), "weight": weight}
    if target is not None:
        data["target"] = target
    return data


def test_metadata_to_loras_routes_component_targets_and_skips_wan() -> None:
    enc_only = _make_lora_model("enc-only")
    unet_only = _make_lora_model("unet-only")
    tf_only = _make_lora_model("tf-only")
    shared = _make_lora_model("shared")
    split = _make_lora_model("split")
    wan_high = _make_lora_model("wan-high")
    wan_low = _make_lora_model("wan-low")
    wan_both = _make_lora_model("wan-both")
    models = {m.key: m for m in (enc_only, unet_only, tf_only, shared, split, wan_high, wan_low, wan_both)}
    ctx = _make_mock_context(models)

    base_model = ModelIdentifierField(
        key="sd1-base", hash="h", name="SD1", base=BaseModelType.StableDiffusion1, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(enc_only, 0.8, "text_encoder"),
                _entry(unet_only, 0.4, "unet"),
                _entry(tf_only, 0.5, "transformer"),
                _entry(shared, 0.6),
                _entry(split, 0.4, "unet"),
                _entry(split, 0.8, "text_encoder"),
                _entry(split, 0.9, "unet"),  # duplicate on unet must be deduplicated
                _entry(wan_high, 1.0, "high"),
                _entry(wan_low, 1.0, "low"),
                _entry(wan_both, 1.0, "both"),
            ]
        }
    )

    result = MetadataToLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert result.unet is not None
    assert result.clip is not None
    assert [(item.lora.key, item.weight) for item in result.unet.loras] == [
        ("unet-only", 0.4),
        ("tf-only", 0.5),
        ("shared", 0.6),
        ("split", 0.4),
    ]
    assert [(item.lora.key, item.weight) for item in result.clip.loras] == [
        ("enc-only", 0.8),
        ("shared", 0.6),
        ("split", 0.8),
    ]
    assert ctx.logger.warning.call_count == 3


def test_metadata_to_sdxl_loras_routes_component_targets_and_skips_wan() -> None:
    enc_only = _make_lora_model("enc-only", BaseModelType.StableDiffusionXL)
    unet_only = _make_lora_model("unet-only", BaseModelType.StableDiffusionXL)
    tf_only = _make_lora_model("tf-only", BaseModelType.StableDiffusionXL)
    shared = _make_lora_model("shared", BaseModelType.StableDiffusionXL)
    split = _make_lora_model("split", BaseModelType.StableDiffusionXL)
    wan_high = _make_lora_model("wan-high", BaseModelType.StableDiffusionXL)
    wan_low = _make_lora_model("wan-low", BaseModelType.StableDiffusionXL)
    wan_both = _make_lora_model("wan-both", BaseModelType.StableDiffusionXL)
    models = {m.key: m for m in (enc_only, unet_only, tf_only, shared, split, wan_high, wan_low, wan_both)}
    ctx = _make_mock_context(models)

    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(enc_only, 0.8, "text_encoder"),
                _entry(unet_only, 0.4, "unet"),
                _entry(tf_only, 0.5, "transformer"),
                _entry(shared, 0.6),
                _entry(split, 0.4, "unet"),
                _entry(split, 0.8, "text_encoder"),
                _entry(split, 0.9, "text_encoder"),  # duplicate on clip/clip2 must be deduplicated
                _entry(wan_high, 1.0, "high"),
                _entry(wan_low, 1.0, "low"),
                _entry(wan_both, 1.0, "both"),
            ]
        }
    )

    result = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert result.unet is not None
    assert result.clip is not None
    assert result.clip2 is not None
    assert [(item.lora.key, item.weight) for item in result.unet.loras] == [
        ("unet-only", 0.4),
        ("tf-only", 0.5),
        ("shared", 0.6),
        ("split", 0.4),
    ]
    expected_clip = [
        ("enc-only", 0.8),
        ("shared", 0.6),
        ("split", 0.8),
    ]
    assert [(item.lora.key, item.weight) for item in result.clip.loras] == expected_clip
    assert [(item.lora.key, item.weight) for item in result.clip2.loras] == expected_clip
    assert ctx.logger.warning.call_count == 3


def test_metadata_to_lora_collection_skips_targeted_wan_and_conflicting_weights() -> None:
    wired = _make_lora_model("wired")
    shared = _make_lora_model("shared")
    enc_only = _make_lora_model("enc-only")
    unet_only = _make_lora_model("unet-only")
    tf_only = _make_lora_model("tf-only")
    split = _make_lora_model("split")
    conflict = _make_lora_model("conflict")
    wan_high = _make_lora_model("wan-high")
    wan_low = _make_lora_model("wan-low")
    wan_both = _make_lora_model("wan-both")
    models = {
        m.key: m for m in (wired, shared, enc_only, unet_only, tf_only, split, conflict, wan_high, wan_low, wan_both)
    }
    ctx = _make_mock_context(models)

    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(shared, 0.6),
                _entry(shared, 0.6),  # exact duplicate deduplicated
                _entry(wired, 0.9),  # shadowed by wired input
                _entry(enc_only, 0.8, "text_encoder"),
                _entry(unet_only, 0.4, "unet"),
                _entry(tf_only, 0.5, "transformer"),
                _entry(split, 0.4, "unet"),
                _entry(split, 0.8, "text_encoder"),
                _entry(conflict, 0.4),
                _entry(conflict, 0.8),
                _entry(wan_high, 1.0, "high"),
                _entry(wan_low, 1.0, "low"),
                _entry(wan_both, 1.0, "both"),
            ]
        }
    )

    result = MetadataToLorasCollectionInvocation(
        metadata=md,
        loras=LoRAField(lora=wired, weight=0.25),
    ).invoke(ctx)

    assert [(item.lora.key, item.weight) for item in result.lora] == [
        ("wired", 0.25),
        ("shared", 0.6),
    ]
    assert ctx.logger.warning.call_count == 9
    # Verify None input does not raise AssertionError (was previously `assert lora is LoRAField`).
    none_result = MetadataToLorasCollectionInvocation(metadata=md, loras=None).invoke(ctx)
    assert [(item.lora.key, item.weight) for item in none_result.lora] == [
        ("shared", 0.6),
        ("wired", 0.9),
    ]


@pytest.mark.parametrize(
    "node_cls",
    [MetadataToLorasInvocation, MetadataToSDXLLorasInvocation, MetadataToLorasCollectionInvocation],
)
def test_metadata_to_lora_readers_handle_empty_metadata(node_cls: type[Any]) -> None:
    ctx = _make_mock_context({})
    output = node_cls(metadata=None).invoke(ctx)
    assert output is not None
    ctx.logger.warning.assert_not_called()


def test_metadata_to_lora_collection_skipped_targeted_entry_does_not_poison_untargeted_key() -> None:
    shared = _make_lora_model("shared-x")
    ctx = _make_mock_context({shared.key: shared})
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(shared, 0.6),
                _entry(shared, 0.8, "text_encoder"),
                _entry(shared, 0.4, "high"),
            ]
        }
    )

    result = MetadataToLorasCollectionInvocation(metadata=md, loras=[]).invoke(ctx)

    assert [(item.lora.key, item.weight) for item in result.lora] == [("shared-x", 0.6)]
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 2
    assert any("component-targeted" in msg for msg in warnings)
    assert any("Wan-targeted" in msg for msg in warnings)
    assert not any("conflicting weights" in msg for msg in warnings)


def test_metadata_to_lora_collection_wired_input_shadows_conflicting_metadata_without_warning() -> None:
    shadowed = _make_lora_model("shadowed-x")
    ctx = _make_mock_context({shadowed.key: shadowed})
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(shadowed, 0.4),
                _entry(shadowed, 0.8),
            ]
        }
    )

    result = MetadataToLorasCollectionInvocation(
        metadata=md,
        loras=[LoRAField(lora=shadowed, weight=0.25)],
    ).invoke(ctx)

    assert [(item.lora.key, item.weight) for item in result.lora] == [("shadowed-x", 0.25)]
    ctx.logger.warning.assert_not_called()


def test_metadata_to_lora_collection_handles_missing_invalid_weights_and_unknown_target() -> None:
    skipped_bad = _make_lora_model("skipped-bad")
    missing_w = _make_lora_model("missing-w")
    invalid_w = _make_lora_model("invalid-w")
    bool_w = _make_lora_model("bool-w")
    unknown_t = _make_lora_model("unknown-t")
    valid = _make_lora_model("valid")
    models = {m.key: m for m in (skipped_bad, missing_w, invalid_w, bool_w, unknown_t, valid)}
    ctx = _make_mock_context(models)
    md = MetadataField.model_validate(
        {
            "loras": [
                {"model": skipped_bad.model_dump(exclude_none=True), "target": "text_encoder", "weight": "bad"},
                {"model": missing_w.model_dump(exclude_none=True)},
                {"model": invalid_w.model_dump(exclude_none=True), "weight": "not-a-float"},
                {"model": bool_w.model_dump(exclude_none=True), "weight": True},
                _entry(unknown_t, 0.5, "vae"),
                _entry(valid, 0.7),
            ]
        }
    )

    result = MetadataToLorasCollectionInvocation(metadata=md, loras=[]).invoke(ctx)

    assert [(item.lora.key, item.weight) for item in result.lora] == [("valid", 0.7)]
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 5
    assert any("unsupported target" in msg and "'vae'" in msg for msg in warnings)
    assert any("component-targeted" in msg for msg in warnings)
    assert any("missing weight" in msg for msg in warnings)
    assert any("invalid weight" in msg for msg in warnings)
