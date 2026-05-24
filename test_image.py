import os

os.environ["HF_ENDPOINT"] = (
    "https://hf-mirror.com"  # 强制让这断 Python 代码也走国内镜像下载
)

os.environ["HF_HOME"] = "D:\\HuggingFace_Cache"

import torch
from diffusers import StableDiffusionPipeline
from lora_diffusion import patch_pipe, tune_lora_scale

# 1. 准备你的基础模型和刚刚训练好的 LoRA 路径
model_id = "runwayml/stable-diffusion-v1-5"
# ⚠️ 注意：请把下面的文件名换成你 outputs 文件夹里实际生成的文件名！
lora_path = "./outputs/model8_manhera_object/final_lora.safetensors"

# 2. 加载基础模型 (并顺手开启 fp16 加快生成速度和节省显存)
print("正在加载基础模型...")
pipe = StableDiffusionPipeline.from_pretrained(
    model_id, torch_dtype=torch.float16, safety_checker=None
).to("cuda")

# 3. 将你的 LoRA "外挂" 打补丁到基础模型上
print("正在加载 LoRA 权重...")
patch_pipe(
    pipe,
    lora_path,
    patch_text=True,  # 你的代码里用了 --train_text_encoder，所以这里要开
    patch_ti=True,  # 你用了 PTI (文本反演)，这里也要开
    patch_unet=True,
)

# 4. 设置你的提示词 (Prompt)
# ⚠️ 注意：记得把 <my_concept1> 换成你 bat 脚本里设定的那个特殊词汇！
prompt = (
    "<my_concept1> <my_concept2>, two girls eating apples, masterpiece, best quality"
)

# 5. 开始生成图像
print("正在生成图像，请稍候...")
image = pipe(
    prompt, num_inference_steps=30, guidance_scale=7.5  # 生成步数  # 提示词相关性系数
).images[0]

# 6. 保存生成的图像
image.save("model4_lora_result.png")
print("生成完毕！快去左边文件夹看看 model3_lora_result.png 吧！")
