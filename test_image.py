import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "D:\\HuggingFace_Cache"

import torch
from pathlib import Path
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from lora_diffusion import patch_pipe

# --- Config ---
# model_id = "runwayml/stable-diffusion-v1-5"
model_id = "hakurei/waifu-diffusion"
lora_path = "./outputs/model14_waifu_style/final_lora.safetensors"
output_dir = Path("./generated_images")
output_dir.mkdir(exist_ok=True)

# 多组 prompt 用于评测
# prompts = [
#     "a photo of <my_concept1> <my_concept2>, masterpiece, best quality",
#     "<my_concept1> <my_concept2> smiling, masterpiece, best quality, detailed eyes",
#     "<my_concept1> <my_concept2> standing in a garden, masterpiece, best quality",
#     "<my_concept1> <my_concept2> sitting on a chair, masterpiece, best quality, 8k",
#     "a close-up photo of <my_concept1> <my_concept2>, masterpiece, best quality, intricate details",
#     "<my_concept1> <my_concept2> wearing a school uniform, masterpiece, best quality",
#     "<my_concept1> <my_concept2> looking at the viewer, masterpiece, best quality, sharp focus",
#     "<my_concept1> <my_concept2> in a park, beautiful lighting, masterpiece, best quality",
#     "a portrait of <my_concept1> <my_concept2>, masterpiece, best quality, high resolution",
#     "<my_concept1> <my_concept2> with a neutral expression, masterpiece, best quality, 8k",
# ]

# object prompts
# prompts = [
#     "1girl, <my_concept1> <my_concept2>, masterpiece, best quality",
#     "1girl, <my_concept1> <my_concept2>, smile, masterpiece, best quality, detailed eyes",
#     "1girl, <my_concept1> <my_concept2>, standing, garden, masterpiece, best quality",
#     "1girl, <my_concept1> <my_concept2>, sitting, chair, masterpiece, best quality",
#     "1girl, <my_concept1> <my_concept2>, close-up, masterpiece, best quality, intricate details",
#     "1girl, <my_concept1> <my_concept2>, school uniform, masterpiece, best quality",
#     "1girl, <my_concept1> <my_concept2>, looking at viewer, masterpiece, best quality",
#     "1girl, <my_concept1> <my_concept2>, park, beautiful lighting, masterpiece, best quality",
#     "1girl, <my_concept1> <my_concept2>, portrait, masterpiece, best quality, high resolution",
#     "1girl, <my_concept1> <my_concept2>, neutral expression, masterpiece, best quality",
# ]

# style prompts
prompts = [
    "1girl, smile, in the style of <my_concept1> <my_concept2>, masterpiece, best quality",
    "1girl, close-up, in the style of <my_concept1> <my_concept2>, masterpiece, best quality, detailed eyes",
    "1girl, standing, garden, in the style of <my_concept1> <my_concept2>, masterpiece, best quality",
    "1girl, sitting, chair, in the style of <my_concept1> <my_concept2>, masterpiece, best quality",
    "1girl, close-up, portrait, in the style of <my_concept1> <my_concept2>, masterpiece, best quality, intricate details",
    "1girl, school uniform, in the style of <my_concept1> <my_concept2>, masterpiece, best quality",
    "1girl, looking at viewer, in the style of <my_concept1> <my_concept2>, masterpiece, best quality",
    "1girl, park, beautiful lighting, in the style of <my_concept1> <my_concept2>, masterpiece, best quality",
    "a landscape, painting, in the style of <my_concept1> <my_concept2>, masterpiece, best quality, high resolution",
    "1girl, neutral expression, in the style of <my_concept1> <my_concept2>, masterpiece, best quality",
]

negative_prompt = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, "
    "extra digit, fewer digits, cropped, worst quality, low quality, "
    "normal quality, jpeg artifacts, signature, watermark, blurry, ugly, deformed"
)

# --- Load model ---
print("Loading base model...")
pipe = StableDiffusionPipeline.from_pretrained(
    model_id, torch_dtype=torch.float16, safety_checker=None
).to("cuda")

# Use DPM++ scheduler for better quality
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# --- Patch LoRA ---
print(f"Loading LoRA from: {lora_path}")
patch_pipe(pipe, lora_path, patch_text=True, patch_ti=True, patch_unet=True)

# --- Generate ---
for i, prompt in enumerate(prompts):
    print(f"\n[{i+1}/{len(prompts)}] Generating: {prompt[:60]}...")
    image = pipe(
        prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=40,
        guidance_scale=7.5,
    ).images[0]
    save_path = output_dir / f"gen_{i+21:02d}.png"
    image.save(save_path)
    print(f"  Saved: {save_path}")

print(f"\nDone! {len(prompts)} images saved to {output_dir}/")
