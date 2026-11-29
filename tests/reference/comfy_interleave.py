# Reference for the tests: ComfyUI's SenseNova interleave / self-correction token handling (Comfy-Org/ComfyUI 5f0d863:
# comfy/text_encoders/sensenova.py prompt builders, comfy/ldm/sensenova/conditioning.py expand_interleave_inputs and
# prepare_interleave_image, comfy_extras/nodes_sensenova.py expand_interleave_metadata, append_interleave_tokens and
# append_interleave_image), transcribed without ComfyUI: reference_latents are (1, H, W, 3) pictures in [0, 1], as
# ComfyUI holds them. GPL-3.0, as ComfyUI. Not used by the extension.

import torch

from tests.reference.comfy_sensenova import IMAGE_CONTEXT_ID, IMAGE_END_ID, IMAGE_START_ID, MERGED_PATCH_SIZE
from tests.reference.comfy_sensenova import condition_input_ids, reference_grid

# ---- comfy/text_encoders/sensenova.py ----

SYSTEM_MESSAGE = (
    "You are an image generation and editing assistant that accurately understands and executes "
    "user intent.\n\nYou support two modes:\n\n1. Think Mode:\nIf the task requires reasoning, you "
    "MUST start with a <think></think> block. Put all reasoning inside the block using plain text. "
    "DO NOT include any image tags. Keep it reasonable and directly useful for producing the final "
    "image.\n\n2. Non-Think Mode:\nIf no reasoning is needed, directly produce the final image.\n\n"
    "Task Types:\n\nA. Text-to-Image Generation:\n"
    "- Generate a high-quality image based on the user's description.\n"
    "- Ensure visual clarity, semantic consistency, and completeness.\n"
    "- DO NOT introduce elements that contradict or override the user's intent.\n\n"
    "B. Image Editing:\n"
    "- Use the provided image(s) as input or reference for modification or transformation.\n"
    "- The result can be an edited image or a new image based on the reference(s).\n"
    "- Preserve all unspecified attributes unless explicitly changed.\n\n"
    "General Rules:\n"
    "- For any visible text in the image, follow the language specified for the rendered text in "
    "the user's description, not the language of the prompt. If no language is specified, use the "
    "user's input language."
)


def _generation_prompt_parts(text, thinking):
    # mode "image" (self-correction)
    system = SYSTEM_MESSAGE
    assistant = "<think>\n" if thinking else "<think>\n\n</think>\n\n<img>"
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user",
        "\n" + text,
        f"<|im_end|>\n<|im_start|>assistant\n{assistant}",
    )


def build_generation_prompt(text, thinking=False):
    return "".join(_generation_prompt_parts(text, thinking))


def build_unconditional_prompt():
    return "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<img>"


def build_interleave_unconditional_prompt():
    return "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n"


# ---- comfy/ldm/sensenova/conditioning.py ----

def split_reference_batches(images):
    references = []
    for image in images:
        if image.ndim == 3:
            image = image.unsqueeze(0)
        references.extend(image[index : index + 1] for index in range(image.shape[0]))
    return references


def expand_interleave_inputs(input_ids, reference_images, image_only):
    references = split_reference_batches(reference_images or [])
    if references:
        reference_grids = [
            reference_grid(image.shape[-3], image.shape[-2], MERGED_PATCH_SIZE)
            for image in references
        ]
        input_ids = condition_input_ids(input_ids, reference_grids, image_only=image_only, append_image_start=False,
                                        image_labels=False)
    return input_ids, references


def prepare_interleave_image(latent_samples):
    if latent_samples.ndim != 4 or latent_samples.shape[0] != 1:
        raise ValueError("SenseNova interleave requires one BCHW latent image per stage.")
    if latent_samples.shape[1] != 3:
        raise ValueError("SenseNova interleave requires a three-channel RGB pixel latent from KSampler.")

    image = (latent_samples * 0.5 + 0.5).movedim(1, -1)
    token_height, token_width = reference_grid(*latent_samples.shape[-2:], MERGED_PATCH_SIZE)
    return [IMAGE_CONTEXT_ID] * (token_height * token_width) + [IMAGE_END_ID], image


# ---- comfy_extras/nodes_sensenova.py ----

def expand_interleave_metadata(metadata, image_only):
    expanded = dict(metadata)
    if expanded.get("sensenova_interleave_expanded"):
        return expanded

    input_ids = expanded["text_input_ids"]
    if input_ids.shape[1] and input_ids[0, -1] == IMAGE_START_ID:
        input_ids = input_ids[:, :-1]
    input_ids, references = expand_interleave_inputs(
        input_ids, expanded.get("reference_latents"), image_only
    )
    expanded.update(
        {
            "text_input_ids": input_ids,
            "reference_latents": references,
            "sensenova_interleave_expanded": True,
            "sensenova_interleave_pending_image": False,
            "sensenova_interleave_start": input_ids.shape[1],
            "sensenova_interleave_input_images": len(references),
        }
    )
    return expanded


def append_interleave_tokens(metadata, token_ids, image_requested):
    updated = dict(metadata)
    if token_ids:
        suffix = updated["text_input_ids"].new_tensor(token_ids).unsqueeze(0)
        updated["text_input_ids"] = torch.cat(
            (updated["text_input_ids"], suffix), dim=1
        )
    updated["sensenova_interleave_pending_image"] = image_requested
    return updated


def append_interleave_image(metadata, image_tokens, image):
    if not metadata.get("sensenova_interleave_pending_image"):
        raise ValueError("SenseNova interleave received an image without an image request.")
    updated = append_interleave_tokens(metadata, image_tokens, False)
    updated["reference_latents"] = [*(metadata.get("reference_latents") or []), image]
    return updated


def request_image(positive, negative, token_ids):
    """What _execute_interleave does with a stage that ended with <img> (token_ids keep the stop token)."""
    positive = append_interleave_tokens(positive, token_ids, True)
    negative_ids = negative["text_input_ids"]
    image_start = [] if negative_ids.shape[1] and negative_ids[0, -1] == IMAGE_START_ID else [IMAGE_START_ID]
    negative = append_interleave_tokens(negative, image_start, True)
    return positive, negative
