<!-- banner: add .github/banner.jpg, then restore
<p align="center">
  <img src=".github/banner.jpg" alt="SenseNova-U1.6 for Forge Neo banner"/>
</p>
-->

# 🦊 SenseNova-U1.6 for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![reForge](https://img.shields.io/badge/reForge-Gradio_6-blue)](https://github.com/Panchovix/stable-diffusion-webui-reForge)
[![Gradio](https://img.shields.io/badge/Gradio-4.40_%7C_6-orange)](https://gradio.app/)
[![Model](https://img.shields.io/badge/Model-SenseNova--U1.6%208B%20MoT-purple)](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT)
[![Version](https://img.shields.io/badge/Version-0.3.1-brightgreen)](https://github.com/eduardoabreu81/sensenova-forge-neo)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)
[![Wiki](https://img.shields.io/badge/Docs-Wiki-lightgrey)](https://github.com/eduardoabreu81/sensenova-forge-neo/wiki)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)**

</div>

Generate and edit pictures with **[SenseNova-U1.6](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT)** inside Forge Neo, using the checkpoint selector, preset and Generate button you already know. SenseNova-U1.6 is an 8B "mixture of transformers" model that draws **directly in pixels**: one checkpoint file holds the whole model, with no separate text encoder and no VAE to pick.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch) or **reForge**. On a version that lacks something it needs, it stays disabled and tells you so in the console - the WebUI itself keeps working as usual. On reForge it adds what reForge's own SenseNova lacks: see [reForge](#-reforge).


---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [reForge](#-reforge)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Tips](#-tips)
- [Troubleshooting and FAQ](#-troubleshooting-and-faq)
- [Credits](#-credits)
- [License](#-license)

---

## 🆕 What's New

### v0.3.1 - Off reForge's Verified List

- **Off reForge's list of verified scripts** - the extension no longer adds itself to it, so reForge decides which scripts it has verified. reForge's notice about scripts not verified with a model family may name this extension again

### v0.3.0 - reForge, And Edits With Any Seed

- **Runs on reForge** - on [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) (Panchovix, Gradio 6) the extension adds what its own SenseNova lacks: editing with up to three reference pictures, think mode, the SenseNova schedule type, CFG normalization and upstream's steps and CFG. Self-correction works on Forge Neo only
- **Generates again on current Forge Neo** - since its update of December 13, 2026, every SenseNova generation stopped with an error about `set_shift()`
- **Edits no longer come out burned** - editing a picture with the seed and size that made it gave harsh contrast and black and white grain. The cause was the repeated seed, not the 1024x1024 size the README blamed. Edits with the same seed and settings as before come out different; text-to-image pictures stay the same

Full version history: [Changelog](https://github.com/eduardoabreu81/sensenova-forge-neo/wiki/Changelog) on the wiki.

---

## 🎯 Features

### 🖼️ Native Generation

<p align="center"><img src=".github/images/fox-standing-int8.jpg" alt="A red fox standing in fresh snow at dawn, looking at the camera, golden backlight" width="560"></p>
<p align="center"><sub>int8 ConvRot, 2048x2048, 50 steps, CFG 4, seed 42 - 90 s on an A40</sub></p>

- Runs inside txt2img and img2img - no separate tab, no extra environment, no extra Python packages
- **One file is the whole model**: both towers of the model (the one that reads the prompt and the one that draws) are in the checkpoint; nothing to choose under **VAE / Text Encoder**
- Upstream's sampler and schedule, with the starting noise scaled to the picture size as upstream does
- Same seed, same model, same settings: the same picture, byte for byte
- About **26 s per 1024x1024** picture and about **80-90 s per 2048x2048** picture at 50 steps with the int8 file on an A40, once the model is loaded

### 📝 Text and Posters

<table>
<tr>
<td align="center"><img src=".github/images/sign-open-daily.jpg" alt="A wooden shop sign that reads OPEN DAILY 9-5" width="280"><br><sub>"OPEN DAILY 9-5", 1024x1024</sub></td>
<td align="center"><img src=".github/images/mug.jpg" alt="A white coffee mug on an oak table by a window" width="280"><br><sub>Product photo, 1024x1024</sub></td>
<td align="center"><img src=".github/images/fisherman.jpg" alt="Studio portrait of an elderly fisherman in a yellow raincoat" width="280"><br><sub>Portrait, 1024x1024</sub></td>
</tr>
</table>

- Short exact text comes out as written: the shop sign, the *MIDNIGHT JAZZ / MAY 12* poster title
- Small secondary text on a busy poster can come out scrambled at 50 steps (see the [turbo LoRAs](#-turbo-loras))

### 📦 Six Checkpoint Formats

<table>
<tr>
<td align="center"><img src=".github/images/fox-standing-bf16.jpg" alt="Standing fox, bf16" width="260"><br><sub><b>bf16</b> (Comfy-Org) - reference</sub></td>
<td align="center"><img src=".github/images/fox-standing-native-fp8.jpg" alt="Standing fox, Native FP8" width="260"><br><sub><b>Native FP8</b> - 34.4 dB</sub></td>
<td align="center"><img src=".github/images/fox-standing-int8.jpg" alt="Standing fox, int8 ConvRot" width="260"><br><sub><b>int8 ConvRot</b> (Comfy-Org) - 32.2 dB</sub></td>
</tr>
<tr>
<td align="center"><img src=".github/images/fox-standing-gpuworks-fp8.jpg" alt="Standing fox, gpuworks FP8" width="260"><br><sub><b>gpuworks FP8</b> - 30.6 dB</sub></td>
<td align="center"><img src=".github/images/fox-standing-native-int8.jpg" alt="Standing fox, Native INT8" width="260"><br><sub><b>Native INT8</b> - 29.9 dB</sub></td>
<td align="center"><img src=".github/images/fox-standing-gguf-q4-0.jpg" alt="Standing fox, GGUF Q4_0" width="260"><br><sub><b>GGUF Q4_0</b> - 23.4 dB</sub></td>
</tr>
</table>
<p align="center"><sub>Same prompt and seed, 2048x2048, 50 steps, CFG 4. The dB figure is the PSNR against the bf16 picture: higher is closer. Same pose, same composition and correct anatomy in all six.</sub></p>

| Format | File size | Time | Peak VRAM | Notes |
| :--- | ---: | ---: | ---: | :--- |
| int8 ConvRot (Comfy-Org) | 17.6 GB | **90 s** | 25.1 GiB | The fastest; recommended |
| GGUF Q4_0 (official) | 12.3 GB | 179 s | **19.2 GiB** | The smallest file and the lowest peak (12.2 GiB on its next picture); about 40% slower than int8 once loaded |
| Native INT8 (official) | 18.9 GB | 152 s | 34.6 GiB | Runs on the same INT8 path as Comfy-Org's file; the high peak came with its first picture after loading (20.5 GiB on the next one) |
| bf16 (Comfy-Org) | 35.1 GB | 219 s | 35.9 GiB | The reference |
| Native FP8 (official) | 18.9 GB | 221 s | 20.5 GiB | Converted to INT8 ConvRot when it loads, which adds load time |
| gpuworks FP8 | 18.9 GB | 219 s | 20.7 GiB | Ships in 5 shards that must be merged into one file first; converted like Native FP8 |

Times are the whole request on an A40; each picture includes loading its checkpoint (the FP8 files also convert there). Once loaded, a 2048x2048 picture took 79-84 s with int8, Native INT8 and both FP8 files, 105 s with bf16 and 117 s with GGUF. File sizes are in GB as Hugging Face lists them; peak VRAM is the GPU memory in use during the request, as `nvidia-smi` reports it, in GiB. More in [Format Comparisons](https://github.com/eduardoabreu81/sensenova-forge-neo/wiki/Format-Comparisons) and [Performance and Memory](https://github.com/eduardoabreu81/sensenova-forge-neo/wiki/Performance-and-Memory).

### ⚡ Turbo LoRAs

<table>
<tr>
<td align="center"><img src=".github/images/poster-int8.jpg" alt="MIDNIGHT JAZZ poster, 50 steps" width="260"><br><sub>50 steps, CFG 4 - 84 s</sub></td>
<td align="center"><img src=".github/images/poster-turbo-8-step.jpg" alt="MIDNIGHT JAZZ poster, 8-step LoRA" width="260"><br><sub>8-step LoRA, CFG 1</sub></td>
<td align="center"><img src=".github/images/poster-turbo-4-step.jpg" alt="MIDNIGHT JAZZ poster, 4-step LoRA" width="260"><br><sub>4-step LoRA, CFG 1 - 11 s</sub></td>
</tr>
<tr>
<td align="center"><img src=".github/images/ring-50-steps.jpg" alt="A woman gazing at a diamond ring, 50 steps" width="260"><br><sub>50 steps, CFG 4 - 100 s</sub></td>
<td align="center"><img src=".github/images/ring-turbo-8-step.jpg" alt="The same prompt with the 8-step LoRA" width="260"><br><sub>8-step LoRA - 21 s</sub></td>
<td align="center"><img src=".github/images/ring-turbo-4-step.jpg" alt="The same prompt with the 4-step LoRA" width="260"><br><sub>4-step LoRA - 16 s</sub></td>
</tr>
</table>

- Comfy-Org's **8-step LoRA** and SenseNova's **4-step LoRA** load with no extra code: add the tag, set **Steps** to 8 or 4 and **CFG** to 1
- On the poster both came out clean, without the scrambled small text of the 50-step picture
- Hands came out right at 50 and 8 steps; at 4 steps some fingers merge. The LoRAs follow the prompt less closely (the woman does not look at the ring)
- **8 steps is the best trade-off** - details in [Turbo LoRAs](https://github.com/eduardoabreu81/sensenova-forge-neo/wiki/Turbo-LoRAs)

### ✏️ Editing with Reference Pictures

<table>
<tr>
<td align="center"><img src=".github/images/climber.jpg" alt="A climber in a red tank top on an orange rock wall" width="240"><br><sub>Original</sub></td>
<td align="center"><img src=".github/images/edit-climber.jpg" alt="The same climber in a yellow tank top, with a blue rope" width="240"><br><sub>"Make her tank top bright yellow and the rope blue, keep everything else"</sub></td>
</tr>
</table>
<table>
<tr>
<td align="center"><img src=".github/images/player.jpg" alt="Image-1, a football player in a green kit" width="200"><br><sub>Image-1</sub></td>
<td align="center"><img src=".github/images/trophy.jpg" alt="Image-2, a golden trophy" width="200"><br><sub>Image-2</sub></td>
<td align="center"><img src=".github/images/edit-player-trophy.jpg" alt="The player lifts the trophy above his head in a full stadium, confetti falling" width="200"><br><sub>"The man in Image-1 lifts the trophy from Image-2 above his head with both hands in a packed stadium at night..."</sub></td>
</tr>
</table>
<p align="center"><sub>int8, 2048x2048, 50 steps, CFG 4, the originals made by SenseNova too</sub></p>

- Put the picture in **img2img**, set **Denoising strength** to 1 and write the change as the prompt
- More pictures go in through **ImageStitch Integrated**; with several pictures, refer to them as *Image-1* (the img2img picture), *Image-2*, ... in the prompt
- **Any seed works, also the one that made the picture.** With the same seed and size, an edit used to start from the very noise its picture grew from and came out burned (harsh contrast, black and white grain). The extension now shuffles the starting noise of every edit; the same seed and pictures still give the same edit
- Edits came out clean from 1024x1024 to 2048x2048 in our tests; about 4 megapixels (2048x2048) is the size upstream uses
- Each reference picture is resized as upstream does (about 4 MP each for one or two pictures); **Settings → Stable Diffusion → SenseNova → [SenseNova] Size of each reference image (megapixels)** changes it
- Turn off **[SenseNova] Use the img2img picture as a reference image (editing)** for ordinary img2img

More in [Editing and References](https://github.com/eduardoabreu81/sensenova-forge-neo/wiki/Editing-and-References).

### 🎚️ CFG Normalization

- Upstream's `cfg_norm`: after CFG, the guided step is scaled down wherever it grew longer than the plain conditional one - per picture (`global`) or per 32x32-pixel token (`channel`)
- **Settings → Stable Diffusion → SenseNova → [SenseNova] CFG normalization**; `none` is upstream's default
- In our tests the edits came out clean without it; it is there for experimenting

### 🧠 Think Mode

<table>
<tr>
<td align="center"><img src=".github/images/clock-plain.jpg" alt="A wall clock, think mode off" width="280"><br><sub>Think mode off - 29 s</sub></td>
<td align="center"><img src=".github/images/clock-think.jpg" alt="A wall clock, think mode on" width="280"><br><sub>Think mode on - 136 s</sub></td>
</tr>
</table>
<p align="center"><sub>"A wall clock showing the time three hours and forty minutes after 9:15 in the morning" - int8, 1024x1024, 50 steps, CFG 4, seed 42</sub></p>

- With **[SenseNova] Think mode** on, the model first writes its reasoning about the prompt as text (shown in the console and saved in the image info), then draws with that reasoning as part of the prompt
- On the clock prompt the reasoning worked out the time correctly - 9:15 + 3 h 40 min = **12:55**, the same as ComfyUI's - and the picture came out clean. Drawing an exact time on clock hands is still hard for the model: neither picture shows 12:55 on the dial
- After its "Explicit Prompt" step the reasoning keeps repeating `in the upper-right area [x, y, x, y]` until the token budget (**[SenseNova] Think mode: most tokens of reasoning**, 1024 by default) without closing its think block - ComfyUI does the same, and the picture is still fine
- It costs time: 136 s instead of 29 s at 1024x1024 with the int8 file, and 19.4 GiB instead of 17.2 GiB of peak GPU memory
- Don't end a prompt with `:` and a number - see [Tips](#-tips)

### 🔁 Self-Correction (experimental)

- With **[SenseNova] Self-correction (txt2img)** on, SenseNova-U1.6 looks at the picture it drew, writes a critique (saved in the image info) and draws a revision, until it is satisfied or reaches **[SenseNova] Self-correction: most images per generation** (5 by default)
- The revised pictures are saved beside the final one with `-sc1`, `-sc2`, ... in the file name
- Made for text-heavy pictures (posters, infographics); txt2img only, batch size 1, hires fix is skipped
- In the one test so far (the *MIDNIGHT JAZZ* poster) the model ended its turn without asking for a revision, so the result was the first picture. Revisions have not been seen yet

### 🛡️ Safe by Design

- Changes no Forge Neo file - remove the extension and everything is as it was
- Checks your Forge Neo at startup and stays disabled if something it needs is missing
- Recognizes SenseNova checkpoints by their tensors, not by their file name; other models are not affected
- Anything selected under **VAE / Text Encoder** is left out for SenseNova, with a warning in the console

---

## 🔁 reForge

The extension also runs on **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** (Panchovix, Gradio 6), which loads SenseNova and its LoRAs itself on ComfyUI's code. There the extension adds only what reForge lacks, without changing any reForge file:

- **[Editing](#%EF%B8%8F-editing-with-reference-pictures)** - put up to three pictures in reForge's own **Reference images** field and write the change as the prompt; with several, call them *Image-1*, *Image-2*... No img2img needed
- **[Think mode](#-think-mode)** - the same option, on its page in **Settings → SenseNova**, with the size of the references and the [CFG normalization](#%EF%B8%8F-cfg-normalization)
- **The SenseNova schedule type** - upstream's own grid - and upstream's steps and CFG under **Family defaults**

<p align="center"><img src=".github/images/reforge.jpg" alt="Six pictures from reForge: a climber in a red top; a portrait of another woman, which reForge drew from the edit instruction alone; the climber with a yellow top and a blue rope; a football player lifting a trophy; a scoreboard that reads 1 to 2; and one that reads 4 to 2, with a small stray 1 beside the 4" width="900"></p>
<p align="center"><sub>reForge, int8. From the left: a picture, "make her tank top bright yellow and the rope blue" without the extension and with it, two references in one picture, and a score to work out (1-2, then three more goals) without think mode (1-2) and with it (4-2, with a small stray 1)</sub></p>

[Self-correction](#-self-correction-experimental) works on Forge Neo only.

---

## 📦 Installation

1. Open Forge Neo or reForge
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/sensenova-forge-neo`
4. Click **Install** and restart the WebUI
5. Check the console for `[SenseNova] native backend enabled` (`[SenseNova] reForge: ...` on reForge)
6. Download a checkpoint and, if you like, the turbo LoRAs:

| Part | File | Folder |
| :--- | :--- | :--- |
| Checkpoint (recommended) | [`sensenova_u1.6_8b_mot_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/SenseNova-U1/blob/main/checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors) (Comfy-Org, 17.6 GB) | `models/Stable-diffusion` |
| Smallest checkpoint | [`SenseNova-U1.6-8B-MoT-Q4_0.gguf`](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-GGUF/blob/main/SenseNova-U1.6-8B-MoT-Q4_0.gguf) (SenseNova, 12.3 GB) | `models/Stable-diffusion` |
| 8-step LoRA | [`sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors`](https://huggingface.co/Comfy-Org/SenseNova-U1/blob/main/loras/sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors) (Comfy-Org) | `models/Lora` |
| 4-step LoRA | [`SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0-ComfyUI.safetensors`](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-LoRAs/blob/main/SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0-ComfyUI.safetensors) (SenseNova) | `models/Lora` |

7. Pick the **SenseNova-U1.6** UI preset (**sensenova** on an older Forge Neo) and the checkpoint, and generate. On reForge, pick the checkpoint with **SD VAE** and **Text Encoder** on **Automatic**

Every tested file, with the bf16, Native and FP8 options, is listed in [Models](https://github.com/eduardoabreu81/sensenova-forge-neo/wiki/Models).

> [!Note]
> No text encoder or VAE is needed: the checkpoint holds the whole model. Tested only on an NVIDIA A40 (48 GB); the lowest peaks we measured were 12.2 GiB (GGUF Q4_0, 2048x2048, model already loaded) and 17.2 GiB (int8 at 1024x1024), but no smaller card has been tried.

---

## ⚙️ Recommended Settings

| | Sampler | Schedule type | Steps | CFG | Shift | Size |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Upstream's (the **SenseNova-U1.6** preset) | Euler | SenseNova | 50 | 4 | 3 | 2048x2048 |
| 8-step LoRA | Euler | SenseNova | 8 | 1 | 3 | 2048x2048 |
| 4-step LoRA | Euler | SenseNova | 4 | 1 | 3 | 2048x2048 |
| Editing (img2img, Denoising strength 1) | Euler | SenseNova | 50 | 4 | 3 | 2048x2048 |

The **SenseNova-U1.6** preset (**sensenova** on an older Forge Neo) sets the sampler, schedule, steps, CFG and Shift. Upstream generates at about 4 megapixels (2048x2048); text-to-image at 1024x1024 also came out clean and is about three times faster. Leave the negative prompt empty unless you need it - with reference pictures its text is not used, as upstream does.

---

## 💡 Tips

- Describe poses that are easy to draw: *a fox standing, full body visible* came out right in every format; *a fox curled up* came out as a ball of fur in every format and in ComfyUI too ([Bloopers](https://github.com/eduardoabreu81/sensenova-forge-neo/wiki/Bloopers))
- Put the exact words of a sign or title in the prompt; keep the rest of the text short
- **Don't end a prompt with `:` and a number** (a time like `9:15`, a ratio like `16:9`): Forge Neo reads a trailing `:15` as a prompt weight, for every model. Add words after it - `9:15 in the morning`, `9:15 am`
- For drafts, the 8-step LoRA at CFG 1 is about four to five times faster than 50 steps
- The prompt box counts tokens out of 8192, the model's prompt limit
- The image info shows `SenseNova references: N` when reference pictures were used

---

## 🔧 Troubleshooting and FAQ

| Console message or symptom | What to do |
| :--- | :--- |
| `[SenseNova] native backend enabled (torch ...)` | All good |
| `[SenseNova] this Forge Neo is too old or too new for the extension, so it stays disabled` | Forge Neo lacks something the extension needs, listed below the message. Update Forge Neo (`git pull` on the `neo` branch) and restart |
| `[SenseNova] failed to enable, the WebUI is unchanged:` | [Report it](https://github.com/eduardoabreu81/sensenova-forge-neo/issues) with the full console output |
| `this SenseNova checkpoint has no understanding tower` | The file holds only part of the model. Use a complete checkpoint, such as `sensenova_u1.6_8b_mot_int8_convrot.safetensors` |
| `the file selected under VAE / Text Encoder is not used` | Only a warning: SenseNova needs nothing there. Clear the selection to silence it |
| Edits look harsh, over-sharpened, grainy | Update the extension: before v0.3.0 an edit with the seed and size that made its picture came out burned |
| The whole picture comes out burned, noisy and over-saturated | Check the end of the prompt: one that ends in `:` and a number (`... after 9:15`) is read by Forge Neo as text with a weight (`... after 9` at weight 15). Add words after the number |
| `[SenseNova] self-correction needs batch size 1` | Set **Batch size** to 1, or turn self-correction off |

**Does it need a text encoder or a VAE?** No. The checkpoint holds the whole model and draws in pixels.

**Which file should I download?** `sensenova_u1.6_8b_mot_int8_convrot` (17.6 GB): the fastest in our tests and close to bf16. GGUF Q4_0 if disk or memory is tight.

**Does it run on my 24 GB, 16 GB or 12 GB card?** Not tested yet. Only an A40 (48 GB) was used.

More in [Troubleshooting](https://github.com/eduardoabreu81/sensenova-forge-neo/wiki/Troubleshooting).

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[SenseNova-U1](https://github.com/OpenSenseNova/SenseNova-U1)** by SenseTime / OpenSenseNova - the SenseNova-U1.6 model, its reference implementation, the tokenizer, the official Native, GGUF and 4-step LoRA releases
- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)** by comfyanonymous and Comfy-Org - the SenseNova implementation this port follows, the bf16 and int8 ConvRot checkpoints and the 8-step LoRA ([Comfy-Org/SenseNova-U1](https://huggingface.co/Comfy-Org/SenseNova-U1))
- **[gpuworks](https://huggingface.co/gpuworks/SenseNova-U1.6-8B-MoT-FP8)** - the FP8 checkpoint

The SenseNova-U1.6 weights are released by SenseNova under the Apache License 2.0; this extension does not include them.

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE).

Parts of the code are ported from ComfyUI's SenseNova support (GPL-3.0) and follow SenseNova-U1's reference implementation (Apache License 2.0, see [LICENSE-APACHE](LICENSE-APACHE)); the bundled tokenizer files are SenseNova's, under the Apache License 2.0. Details in [NOTICE](NOTICE).

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/sensenova-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/sensenova-forge-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
