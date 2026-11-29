# SenseNova-U1.6 support for Forge Neo
# The prompt protocol: chat templates, the token ids of the image markers, where reference images go in the prompt,
# the (time, height, width) RoPE indexes and the attention mask of the prefix, and the sizes of references and
# noise. Ported from upstream's neo_unify (modeling_neo_chat.py, utils.py) and ComfyUI's comfy/ldm/sensenova
# (conditioning.py, sampling.py); see native/__init__.py. No Forge imports: the CPU tests run it as is.
#
# SenseNova is one 8B language model with two sets of weights (mixture of transformers): the "understanding" tower
# reads the prompt (and the reference images, through its own patch embedding) and keeps the keys and values of every
# layer; the "generation" tower reads the noisy image and attends to those keys and values. The prompt is the prefix
# of one chat turn that ends with <img>; the image tokens continue it at the next time index.

import math

import torch

IMAGE_CONTEXT_ID = 151669  # <IMG_CONTEXT>
IMAGE_START_ID = 151670  # <img>
IMAGE_END_ID = 151671  # </img>
IM_START_ID = 151644  # <|im_start|>
IM_END_ID = 151645  # <|im_end|>
THINK_START_ID = 151667  # <think>
THINK_END_ID = 151668  # </think>
USER_ID = 872  # "user"
ASSISTANT_ID = 77091  # "assistant"
NEWLINE_ID = 198  # "\n"
DOUBLE_NEWLINE_ID = 271  # "\n\n"
IMAGE_LABEL_ID = 1906  # "Image"
HYPHEN_ID = 12  # "-"
DIGIT_ZERO_ID = 15  # "0"
COLON_ID = 25  # ":"
# what follows the thinking: "\n\n<img>", as upstream's _generate_think appends it
THINK_SUFFIX_IDS = (DOUBLE_NEWLINE_ID, IMAGE_START_ID)

PATCH_SIZE = 16
MERGED_PATCH_SIZE = 32  # a 16 px patch, merged 2x2: one image token is 32x32 pixels

# upstream's SYSTEM_MESSAGE_FOR_GEN (neo_unify/utils.py)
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

# the empty prompt of the negative pass without references (upstream's text-unconditional query)
UNCONDITIONAL_PROMPT = "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<img>"

# ImageNet statistics: the understanding tower's patch embedding reads references normalized this way
REFERENCE_MEAN = (0.485, 0.456, 0.406)
REFERENCE_STD = (0.229, 0.224, 0.225)

# upstream's editing defaults (examples/editing/inference.py): up to two references at about 4 MP each; more share
# 8 MP, at least 0.25 MP each
FULL_REFERENCE_PIXELS = 2048 * 2048
FULL_REFERENCE_COUNT = 2
MIN_REFERENCE_PIXELS = 512 * 512

# resolution_noise_scale: sqrt(image tokens / 64), at most 16 (config: noise_scale_base_image_seq_len, _max_value)
NOISE_BASE_TOKENS = 64
NOISE_MAX = 16.0


def prompt_parts(text: str, thinking: bool = False) -> tuple[str, str, str]:
    """The chat turn around a prompt: template head, the user's text, template tail. Only the template parts may
    produce protocol tokens; the user's text is tokenized with special tokens split (a typed "<img>" stays text)."""
    tail = "<think>\n" if thinking else "<think>\n\n</think>\n\n<img>"
    return (f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n<|im_start|>user", "\n" + text,
            f"<|im_end|>\n<|im_start|>assistant\n{tail}")


def reference_grid(height: int, width: int) -> tuple[int, int]:
    """The token grid of a reference (rows, columns): one token per 32x32 pixels, a partial one counting."""
    return (max(1, (height + MERGED_PATCH_SIZE - 1) // MERGED_PATCH_SIZE),
            max(1, (width + MERGED_PATCH_SIZE - 1) // MERGED_PATCH_SIZE))


def _image_tokens(rows: int, columns: int) -> list[int]:
    return [IMAGE_START_ID] + [IMAGE_CONTEXT_ID] * (rows * columns) + [IMAGE_END_ID]


def _image_label(index: int) -> list[int]:
    # "Image-<n>:" before each reference when there are several
    return [IMAGE_LABEL_ID, HYPHEN_ID, *(DIGIT_ZERO_ID + int(d) for d in str(index + 1)), COLON_ID]


def condition_input_ids(input_ids: list[int], grids: list[tuple[int, int]], image_only: bool = False) -> list[int]:
    """The prompt's ids with the references' image blocks in the user turn, right after "<|im_start|>user\\n".

    image_only builds upstream's image-unconditional query of an edit's negative pass: the references alone in the
    user turn, no system message and no text (the negative prompt's text is not used)."""
    blocks = [_image_tokens(*grid) for grid in grids]
    if image_only:
        return ([IM_START_ID, USER_ID, NEWLINE_ID] + [t for block in blocks for t in block]
                + [IM_END_ID, NEWLINE_ID, IM_START_ID, ASSISTANT_ID, NEWLINE_ID, IMAGE_START_ID])

    values = list(input_ids)
    starts = [i for i, t in enumerate(values) if t == IM_START_ID]
    insert_at = starts[1] + 3 if len(starts) > 1 else len(values)
    inserted: list[int] = []
    for index, block in enumerate(blocks):
        if len(blocks) > 1:
            inserted += _image_label(index)
        inserted += block + [NEWLINE_ID]
    values[insert_at:insert_at] = inserted
    return values


def image_token_mask(input_ids: torch.Tensor) -> torch.Tensor:
    """Which tokens are image context tokens inside an <img> ... </img> block (the ones a reference fills)."""
    positions = torch.arange(input_ids.shape[-1], device=input_ids.device)
    starts = torch.where(input_ids == IMAGE_START_ID, positions, -1).cummax(dim=-1).values
    ends = torch.where(input_ids == IMAGE_END_ID, positions, -1).cummax(dim=-1).values
    return (input_ids == IMAGE_CONTEXT_ID) & (starts > ends)


def thw_indexes(input_ids: torch.Tensor, grids: list[tuple[int, int]]) -> torch.Tensor:
    """(3, L) RoPE indexes of a prefix: time advances by one per text token and once per image (all of an image's
    tokens share a time index), height and width are the token's place in its image's grid (0 for text)."""
    image_start_shift = torch.cat((torch.zeros(1, dtype=torch.long, device=input_ids.device),
                                   (input_ids == IMAGE_START_ID).long()))[:-1]
    selected = image_token_mask(input_ids)
    time = (image_start_shift + (~selected).long()).cumsum(0) - 1
    height = torch.zeros_like(time)
    width = torch.zeros_like(time)
    if grids:
        positions = [torch.arange(r * c, device=input_ids.device) for r, c in grids]
        height[selected] = torch.cat([p // c for p, (_, c) in zip(positions, grids)])
        width[selected] = torch.cat([p % c for p, (_, c) in zip(positions, grids)])
    return torch.stack((time, height, width))


def prefix_mask(time: torch.Tensor, block: bool, dtype=torch.float32) -> torch.Tensor:
    """(1, 1, L, L) additive mask: causal, and with block=True also full attention among tokens of the same time
    index (the tokens of one reference image see each other)."""
    length = time.shape[0]
    positions = torch.arange(length, device=time.device)
    allowed = positions[None, :] <= positions[:, None]
    if block:
        allowed = allowed | (time[:, None] == time[None, :])
    mask = torch.zeros((1, 1, length, length), dtype=dtype, device=time.device)
    return mask.masked_fill_(~allowed[None, None], float("-inf"))


def extend_prefix(indexes: torch.Tensor, mask: torch.Tensor, prefix_time: int, count: int):
    """Indexes and mask of a prefix followed by `count` more text tokens (the thinking and "\\n\\n<img>"): their time
    indexes continue from prefix_time, causally."""
    length = indexes.shape[1]
    time = torch.arange(prefix_time, prefix_time + count, device=indexes.device)
    zeros = torch.zeros_like(time)
    indexes = torch.cat((indexes, torch.stack((time, zeros, zeros))), dim=1)
    total = length + count
    extended = torch.full((1, 1, total, total), float("-inf"), dtype=mask.dtype, device=mask.device).triu(1)
    extended[..., :length, :length] = mask
    return indexes, extended, prefix_time + count


def prefix_layout(input_ids: list[int], grids: list[tuple[int, int]], dtype=torch.float32):
    """(ids (L,), indexes (3, L), mask (1, 1, L, L), prefix_time) of a prefix whose references are already expanded
    (condition_input_ids). prefix_time is the time index the generated image takes."""
    ids = torch.tensor(input_ids, dtype=torch.long)
    expected = sum(r * c for r, c in grids)
    found = int(image_token_mask(ids).sum())
    if found != expected:
        raise ValueError(f"SenseNova prompt has {found} image tokens, its references need {expected}")
    if grids:
        indexes = thw_indexes(ids, grids)
        mask = prefix_mask(indexes[0], block=True, dtype=dtype)
        prefix_time = int(indexes[0].max()) + 1
    else:
        positions = torch.arange(ids.shape[0])
        zeros = torch.zeros_like(positions)
        indexes = torch.stack((positions, zeros, zeros))
        mask = prefix_mask(positions, block=False, dtype=dtype)
        prefix_time = ids.shape[0]
    return ids, indexes, mask, prefix_time


def _round_by(value, factor):
    return round(value / factor) * factor


def _floor_by(value, factor):
    return math.floor(value / factor) * factor


def _ceil_by(value, factor):
    return math.ceil(value / factor) * factor


def smart_resize(height: int, width: int, factor: int = MERGED_PATCH_SIZE, min_pixels: int = 65536,
                 max_pixels: int = 4194304) -> tuple[int, int]:
    """Upstream's smart_resize (from Qwen2.5-VL): sides divisible by factor, aspect kept, pixels within the bounds."""
    if max(height, width) / max(1, min(height, width)) > 200:
        raise ValueError("SenseNova references need an aspect ratio below 200:1")
    h_bar = max(factor, _round_by(height, factor))
    w_bar = max(factor, _round_by(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, _floor_by(height / beta, factor))
        w_bar = max(factor, _floor_by(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by(height * beta, factor)
        w_bar = _ceil_by(width * beta, factor)
    return h_bar, w_bar


def reference_pixels(count: int, megapixels: float = 0.0) -> int:
    """The pixel budget of each reference: a fixed size in megapixels, or (0) upstream's automatic one."""
    if megapixels > 0:
        return max(MIN_REFERENCE_PIXELS, int(megapixels * 1024 * 1024))
    if count <= FULL_REFERENCE_COUNT:
        return FULL_REFERENCE_PIXELS
    return max(MIN_REFERENCE_PIXELS, FULL_REFERENCE_COUNT * FULL_REFERENCE_PIXELS // max(1, count))


def fit_reference(image: torch.Tensor, pixels: int) -> torch.Tensor:
    """A (1, 3, H, W) reference in [-1, 1] resized to the budget (both ways, as upstream's editing example does with
    min_pixels = max_pixels = budget), sides on the 32 px grid."""
    height, width = image.shape[-2:]
    size = smart_resize(height, width, min_pixels=pixels, max_pixels=pixels)
    if size == (height, width):
        return image
    shrinking = size[0] * size[1] < height * width
    return torch.nn.functional.interpolate(image.float(), size=size, mode="bicubic", antialias=shrinking,
                                           align_corners=False).clamp_(-1.0, 1.0)


def normalize_reference(image: torch.Tensor) -> torch.Tensor:
    """A (1, 3, H, W) reference in [-1, 1] as the understanding tower reads it: ImageNet-normalized, padded on the
    32 px grid by repeating its edge (sides under 16 px are padded up to 16 first, as ComfyUI does)."""
    image = image.float() * 0.5 + 0.5
    mean = image.new_tensor(REFERENCE_MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(REFERENCE_STD).view(1, 3, 1, 1)
    return pad_to_grid((image - mean) / std)


def pad_to_grid(value: torch.Tensor) -> torch.Tensor:
    """Pad (B, C, H, W) up to the 32 px grid on the bottom and right, as ComfyUI does: sides under 16 px repeat their
    edge up to 16, then the rest wraps around (circular)."""
    height, width = value.shape[-2:]
    pad_h, pad_w = max(16 - height, 0), max(16 - width, 0)
    if pad_h or pad_w:
        value = torch.nn.functional.pad(value, (0, pad_w, 0, pad_h), mode="replicate")
        height, width = value.shape[-2:]
    pad_h = (-height) % MERGED_PATCH_SIZE
    pad_w = (-width) % MERGED_PATCH_SIZE
    if pad_h or pad_w:
        value = torch.nn.functional.pad(value, (0, pad_w, 0, pad_h), mode="circular")
    return value


def resolution_noise_scale(height: int, width: int) -> float:
    """How much stronger than unit Gaussian the starting noise is at this size (upstream's "resolution" mode)."""
    tokens = math.ceil(height / MERGED_PATCH_SIZE) * math.ceil(width / MERGED_PATCH_SIZE)
    return min(math.sqrt(tokens / NOISE_BASE_TOKENS), NOISE_MAX)
