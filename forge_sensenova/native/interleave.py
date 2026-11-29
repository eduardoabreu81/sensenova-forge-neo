# SenseNova-U1.6 support for Forge Neo
# The token history of U1.6's native self-correction (upstream's interleave_gen, ComfyUI's SenseNovaConditioning
# "self-correction"): the model draws an image, reads it back through the understanding tower, writes a critique and
# asks for a revised image with <img>, until it ends its turn with <|im_end|>. No Forge imports.
#
# The positive history is the prefix the first image was drawn with (ending with the image request <img>), then per
# image its context tokens and </img> (the picture fills them, at its own size, as a reference does), then the text
# the model writes next and its next <img>. The negative is upstream's text-unconditional cache: the user turn with
# the input references only, then the assistant turn with every generated image (<img> ... </img>) and the pending
# <img>; the critique never enters it. ComfyUI recomputes both prefixes from these ids at every round, as the
# extension does (conditioning.prefix_layout places them: one time index per image, its tokens see each other).

from . import conditioning as c

# what ends the text between images (upstream's interleave_gen: eos or the image start)
STOPS = (c.IMAGE_START_ID, c.IM_END_ID)
# ComfyUI's SenseNovaConditioning max_tokens default: the most text one round may write
CRITIQUE_TOKENS = 1024


def image_block(grid: tuple[int, int]) -> list[int]:
    """What follows the model's <img> once its picture is drawn: one context token per 32 px cell, then </img>
    (ComfyUI's prepare_interleave_image)."""
    rows, columns = grid
    return [c.IMAGE_CONTEXT_ID] * (rows * columns) + [c.IMAGE_END_ID]


class History:
    """A self-correction session: ids, the grids and pictures of its image blocks in order (input references first,
    then the generated images), and the text tokens written after each generated image."""

    def __init__(self, ids, grids, pictures, inputs: int):
        self.ids = list(ids)
        self.grids = list(grids)
        self.pictures = list(pictures)
        self.inputs = inputs
        self.critiques: list[list[int]] = []
        self.finished = False

    @classmethod
    def start(cls, prefix_ids, grids=(), pictures=()):
        """From the prefix the first image was sampled with: it ends with <img>, its references in the user turn."""
        prefix_ids, grids, pictures = list(prefix_ids), list(grids), list(pictures)
        if not prefix_ids or prefix_ids[-1] != c.IMAGE_START_ID:
            raise ValueError("a SenseNova self-correction starts from a prompt that ends with <img>")
        if len(grids) != len(pictures):
            raise ValueError(f"{len(grids)} reference grids for {len(pictures)} pictures")
        return cls(prefix_ids, grids, pictures, len(grids))

    @property
    def pending(self) -> bool:
        """Whether the last token is an image request still waiting for its picture."""
        return bool(self.ids) and self.ids[-1] == c.IMAGE_START_ID

    @property
    def generated(self) -> int:
        return len(self.grids) - self.inputs

    def append_image(self, picture, grid: tuple[int, int]) -> None:
        """The picture drawn for the pending <img> (normalized as a reference is, on its 32 px grid)."""
        if not self.pending:
            raise ValueError("SenseNova got an image without an image request")
        self.ids += image_block(grid)
        self.grids.append(tuple(grid))
        self.pictures.append(picture)

    def append_text(self, tokens, stop) -> None:
        """The tokens decoded after an image and what stopped them: <img> asks for another image; <|im_end|>, or
        running out of tokens, ends the session."""
        if self.pending:
            raise ValueError("SenseNova is waiting for an image, not text")
        tokens = list(tokens)
        self.ids += tokens
        self.critiques.append(tokens)
        if stop == c.IMAGE_START_ID:
            self.ids.append(c.IMAGE_START_ID)
        else:
            self.finished = True

    def negative_ids(self) -> list[int]:
        """The negative pass's ids: the image-only user turn of conditioning.condition_input_ids (no system message,
        no text, no "Image-n:" labels), then the generated images, then the pending <img>."""
        ids = [c.IM_START_ID, c.USER_ID, c.NEWLINE_ID]
        for grid in self.grids[: self.inputs]:
            ids += [c.IMAGE_START_ID, *image_block(grid)]
        ids += [c.IM_END_ID, c.NEWLINE_ID, c.IM_START_ID, c.ASSISTANT_ID, c.NEWLINE_ID]
        for grid in self.grids[self.inputs:]:
            ids += [c.IMAGE_START_ID, *image_block(grid)]
        if self.pending:
            ids.append(c.IMAGE_START_ID)
        return ids
