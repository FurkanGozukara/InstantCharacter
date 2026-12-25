<!-- SECOURSES:START -->
<div align="center">

# InstantCharacter App: Same Character in New FLUX Images

**SECourses app for Tencent InstantCharacter that keeps one person or character the same in new FLUX images from a single picture, on 24 GB GPUs.**

<a href="https://www.patreon.com/posts/126995127"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="Tencent InstantCharacter App: 1-Click Install for Windows &amp; Cloud"></a>
<a href="https://furkangozukara.com/apps/tencent-instantcharacter-app-1-click-install-for-windows-cloud/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/@SECourses"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[Tencent InstantCharacter App: 1-Click Install for Windows & Cloud](https://www.patreon.com/posts/126995127)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [Tencent-Hunyuan/InstantCharacter](https://github.com/Tencent-Hunyuan/InstantCharacter)

InstantCharacter takes one picture of a person or character and draws the same character in a new scene, pose or art style with the FLUX model. You describe the scene in a prompt and choose a style. There is no training. The model is the work of Tencent Hunyuan.

The web demo of the original project did not work, so SECourses fixed it and built an improved app, `secourses_app.py`. CPU offloading brought it from 48 GB cards down to 24 GB cards. The Patreon installers set up the app, the models and the libraries on Windows, RunPod and Massed Compute.

## What you get

- About 22 GB VRAM with CPU offloading
- Character Scale from 0 to 1.5: high values keep the likeness, 0.6 to 0.8 gives more freedom for a style
- FLUX LoRAs for the art style, with 3 included and a refresh button for your own
- Any number of images in one run, each saved automatically
- Automatic removal of the background of your input picture
- Automatic model download to the `models` folder
- Support for RTX 5000 cards

**Latest installer zip: https://www.patreon.com/posts/126995127**

## 🖼️ Examples

The left side shows the input photo, the right side the new picture made in the app.

<table>
<tr><td width="50%"><img src="https://github.com/user-attachments/assets/a14263c3-f1c1-427d-af00-4b2954361c17" width="100%" alt="InstantCharacter app: portrait photo turned into an anime man in a flower field"></td><td width="50%"><img src="https://github.com/user-attachments/assets/8ac6ff5d-4a0d-4238-bde5-08fea192004a" width="100%" alt="InstantCharacter app: portrait photo turned into a cartoon man with an apple"></td></tr>
<tr><td width="50%"><img src="https://github.com/user-attachments/assets/4e1dc42c-26b0-4ef2-815c-a81339e04ea0" width="100%" alt="InstantCharacter app: portrait photo turned into an illustrated man in a suit with a bowl"></td><td width="50%"><img src="https://github.com/user-attachments/assets/acd85da5-ff31-4d98-ae96-653b8c8a551b" width="100%" alt="InstantCharacter app: portrait photo turned into a man in a suit among autumn trees"></td></tr>
</table>

<details><summary><b>More examples from the app (12)</b></summary>

<table>
<tr><td width="50%"><img src="https://github.com/user-attachments/assets/bfe45762-5c6d-48e0-85d5-1d4f3a9805e8" width="100%" alt="InstantCharacter app: half body photo turned into a full figure in a dark suit"></td><td width="50%"><img src="https://github.com/user-attachments/assets/55e1bb8a-db5e-40aa-846f-794e9a0a0bae" width="100%" alt="InstantCharacter app: portrait photo turned into an anime man with glasses and beard"></td></tr>
<tr><td width="50%"><img src="https://github.com/user-attachments/assets/e51d3917-8906-420a-b849-7361be7895a4" width="100%" alt="InstantCharacter app: portrait photo turned into an anime man with white hair in a sunflower field"></td><td width="50%"><img src="https://github.com/user-attachments/assets/24d24791-801a-46d4-90e4-6409322fe945" width="100%" alt="InstantCharacter app: portrait photo turned into an anime man at the beach"></td></tr>
<tr><td width="50%"><img src="https://github.com/user-attachments/assets/4c313d3e-f168-4c65-b22a-4ee418bb3278" width="100%" alt="InstantCharacter app: portrait photo turned into a street musician with a guitar"></td><td width="50%"><img src="https://github.com/user-attachments/assets/35e79626-454a-4df6-80f5-01fad03e6bfa" width="100%" alt="InstantCharacter app: portrait photo turned into a guitar player on a busy street"></td></tr>
<tr><td width="50%"><img src="https://github.com/user-attachments/assets/c4420ca1-ef13-45e1-b326-da4af1f02ad1" width="100%" alt="InstantCharacter app: portrait photo turned into an anime man in a yellow jacket"></td><td width="50%"><img src="https://github.com/user-attachments/assets/d2c0fb0b-9222-4ea0-b920-9f53eb58c6bf" width="100%" alt="InstantCharacter app: portrait photo turned into a man riding a bike in snow"></td></tr>
<tr><td width="50%"><img src="https://github.com/user-attachments/assets/056ffa39-74c6-49a1-834e-5ddc405d417a" width="100%" alt="InstantCharacter app: portrait photo turned into a stylized portrait in a dark jacket"></td><td width="50%"><img src="https://github.com/user-attachments/assets/4bb21438-b44e-4ebe-bb83-0c03e44b6341" width="100%" alt="InstantCharacter app: portrait photo turned into a photographer with a camera"></td></tr>
<tr><td width="50%"><img src="https://github.com/user-attachments/assets/dc23b073-e849-4c74-a7ce-62ac6b1e7632" width="100%" alt="InstantCharacter app: portrait photo turned into a botanical illustration with leaves"></td><td width="50%"><img src="https://github.com/user-attachments/assets/e1666444-bb0c-4160-8504-fb69761ceace" width="100%" alt="InstantCharacter app: portrait photo turned into a man in a suit in a library"></td></tr>
</table>

</details>

## 🚀 How to install

1. Prepare Windows once with Python 3.10.11, FFmpeg, CUDA, cuDNN, the C++ tools and Git. The [PC setup guide](https://furkangozukara.com/guides/ai-requirements-installer-windows-ubuntu/) does this in one run.
2. Extract the zip to a short path without spaces, such as `C:/aichar`.
3. Run `Windows_Install_Update.bat`, then start the app with `Windows_Start_APP.bat`.

For the cloud, follow the RunPod or Massed Compute text file in the zip.

<img src="https://github.com/user-attachments/assets/168e4c74-31a7-41a1-8f08-af4744650829" width="700" alt="InstantCharacter app: files of the installer zip">

## 🎛️ How to use it

1. Upload a clear picture of the person or character.
2. Write the scene and the action, for example `a character is riding a bike in snow`.
3. Choose an Artistic Style. To add your own, put FLUX LoRA files in the `loras` folder and press Refresh LoRAs.
4. Set Character Scale and the number of images, then press Generate Image.

The first background removal can be slow while the card shares memory with your PC. Wait until it is done.

On a card with much VRAM, start `secourses_app.py` with `--highvram` to turn CPU offloading off. The cloud installers do this already.

## 📁 What the files do

| File or folder | Purpose |
| --- | --- |
| `secourses_app.py` | The improved SECourses app |
| `app.py`, `infer_demo.py`, `offload_infer_demo.py` | Original demo and sample scripts |
| `pipeline.py`, `models/` | Model code |
| `assets/` | Example pictures |
| `requirements.txt` | Python packages |

Original project: [Tencent-Hunyuan/InstantCharacter](https://github.com/Tencent-Hunyuan/InstantCharacter).

## 📖 Guides on furkangozukara.com

- [Tencent InstantCharacter App: 1-Click Install for Windows & Cloud](https://furkangozukara.com/apps/tencent-instantcharacter-app-1-click-install-for-windows-cloud/): Tencent InstantCharacter Gradio app, fixed and improved over the official repo, puts a reference character into new FLUX images using about 22 GB VRAM.
- [AI Image Generation and Editing Apps](https://furkangozukara.com/topics/ai-image/): Text-to-image and image editing apps and guides: Qwen Image, FLUX, HiDream, SANA, Forge, Automatic1111, InstantID, IC-Light, background removal and more.
- [Best Local AI Image Model 2026: 6 Tested on Text, Edits and VRAM](https://furkangozukara.com/guides/best-local-ai-image-model/): Six open image models on 11 poster and photo-edit jobs: seconds, peaks, text errors, side-by-side outputs, a pick per GPU from 8 to 32 GB, free ComfyUI steps.
- [FLUX 3 Klein ComfyUI and SwarmUI Setup: Files, VRAM, Speed](https://furkangozukara.com/guides/flux-3-klein-comfyui-swarmui-setup/): Run FLUX 3 Klein in ComfyUI or SwarmUI: the right files for 8 to 32 GB, first-test settings, photo edit and layout box steps, and measured GPU timings.
- [ComfyUI & FLUX Masterclass 2027: AI Image & Video Generation](https://furkangozukara.com/courses/comfyui-and-flux-masterclass-2027-ai-image-and-video-generation/): Comfy UI workflows: FLUX AI art, Stable Diffusion XL, text to image, AI photo editing, LoRA.

## 🧩 Related SECourses apps and posts

- **[Tencent InstantCharacter Released: 1-Click Installers & Improved App](https://www.patreon.com/posts/127007174)**: Tencent InstantCharacter improved app with a Character Scale setting and FLUX LoRA support; it fixes the broken official Gradio demo and saves every image. ([guide](https://furkangozukara.com/apps/tencent-instantcharacter-released-1-click-installers-improved-app/))
- **[InstantID Gradio App: 1-Click Face Transfer With Xinsir ControlNet](https://www.patreon.com/posts/118469722)**: InstantID Gradio app transfers a face from one photo into new SDXL images with Xinsir ControlNet; block swap lowers 1280x1280 runs to 8.25 GB VRAM. ([guide](https://furkangozukara.com/apps/instantid-gradio-app-1-click-face-transfer-with-xinsir-controlnet/))
- **[IP-Adapter-FaceID-PlusV2: 0-Shot Face Transfer Auto Installer & App](https://www.patreon.com/posts/95759342)**: IP-Adapter-FaceID-PlusV2 Gradio app puts a face into new SD 1.5 and SDXL images with no training, and caches face embeddings for faster generation. ([guide](https://furkangozukara.com/apps/ip-adapter-faceid-plusv2-0-shot-face-transfer-auto-installer-app/))
- **[ComfyUI Auto Installer: 1-Click Windows, Linux & Cloud With Presets](https://www.patreon.com/posts/105023709)**: ComfyUI auto installer that sets up Sage Attention, Triton, xFormers and Flash Attention in one click, with ready presets for image, video and lip sync models. ([guide](https://furkangozukara.com/apps/comfyui-auto-installer-1-click-windows-linux-cloud-with-presets/))

## ❓ Questions and answers

**Where do I download the InstantCharacter installer?**

The latest zip is attached to the [InstantCharacter post on Patreon](https://www.patreon.com/posts/126995127).

**How much VRAM does InstantCharacter need?**

The app uses 21.5 to 22.5 GB with CPU offloading, so it fits on a 24 GB card such as the RTX 3090 or 4090. Close other programs before you start it.

**How fast is it?**

4.27 seconds per step with a LoRA on an RTX 3090 Ti. The default is 40 steps.

**How do I make the result more stylized?**

Pick a style LoRA and lower Character Scale to 0.6 or 0.8. Raise it again when the person is no longer recognizable.

**InstantCharacter or InstantID?**

InstantCharacter works with FLUX and keeps the whole character. [InstantID](https://www.patreon.com/posts/118469722) works with SDXL, focuses on the face and needs far less VRAM.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
