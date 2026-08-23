# -*- coding: utf-8 -*-
"""ECP 官方 utils/model.py 的 Qwen2.5-VL 适配版。

相对官方仓库的改动仅三处，均为环境适配，不改变方法：
  1. Qwen2VLForConditionalGeneration -> Qwen2_5_VLForConditionalGeneration
  2. attn_implementation='sdpa'（本机未装 flash-attn，与本项目其余实验一致）
  3. 图像可直接传 PIL 对象，省去官方"存 PNG 再按路径读回"的磁盘往返。
     PNG 无损，两种方式送进模型的像素数组完全相同，不构成口径偏离；
     实测该往返占单题耗时的 77%（4K 图存 PNG 约 5.1s）。
  4. 生成参数保持官方写法（只传 max_new_tokens），由模型 generation_config 决定；
     该模型 do_sample=true 但 temperature=1e-6，等价贪心解码。
"""
from typing import Optional, Union

from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import (AutoProcessor, Qwen2VLForConditionalGeneration,
                          Qwen2_5_VLForConditionalGeneration)

ARCH = {'qwen2': Qwen2VLForConditionalGeneration,
        'qwen2_5': Qwen2_5_VLForConditionalGeneration}


class QwenVL:
    def __init__(self, model_path, device_map='auto', low_mem=False, arch='qwen2_5'):
        self.model = ARCH[arch].from_pretrained(
            model_path, torch_dtype='auto', device_map=device_map,
            attn_implementation='sdpa',
        )
        min_pixels = 256 * 28 * 28
        max_pixels = 960 * 28 * 28
        if low_mem:
            self.processor = AutoProcessor.from_pretrained(
                model_path, min_pixels=min_pixels, max_pixels=max_pixels)
        else:
            self.processor = AutoProcessor.from_pretrained(model_path)

    def inference(self, text, image, image_caption, image_option, caption_as_text=False):
        """caption_as_text=True 时把标签作为真正的 text 条目送入。

        官方写法 {'type': 'Full image: \\n'} 只有 type 键、没有 text 键，
        而 Qwen 的 chat template 只识别 type 为 'image'/'text' 的条目，
        因此官方的图片标签实际上被静默丢弃（已实测验证）。此开关用于检验
        "让模型知道哪张是全图、哪张是裁剪块"是否影响第二阶段的表现。
        """
        messages = [{'role': 'user', 'content': []}]
        if isinstance(image, (str, Image.Image)):
            messages[0]['content'].append({'type': 'image', 'image': image})
        else:
            for i, img in enumerate(image):
                if image_caption is None:
                    messages[0]['content'].append({'type': f'Image-{i}\n'})
                elif image_caption[i] != '':
                    if caption_as_text:
                        messages[0]['content'].append(
                            {'type': 'text', 'text': f'{image_caption[i]}\n'})
                    else:
                        messages[0]['content'].append({'type': f'{image_caption[i]}\n'})
                # 空字符串 = 完全不插标签（消融用；官方无此分支，None 会回退成 Image-{i}）
                messages[0]['content'].append({'type': 'image', 'image': img})
        messages[0]['content'].append({'type': 'text', 'text': text})

        if image_option is not None:
            cnt = 0
            for i in range(len(messages[0]['content'])):
                if messages[0]['content'][i]['type'] == 'image':
                    messages[0]['content'][i] = dict(messages[0]['content'][i], **image_option[cnt])
                    cnt += 1

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                padding=True, return_tensors='pt').to('cuda')
        generated_ids = self.model.generate(**inputs, max_new_tokens=128)
        trimmed = [o[len(i):] for i, o in zip(
            inputs.input_ids.repeat((len(generated_ids) // len(inputs.input_ids), 1)), generated_ids)]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def __call__(self, text, image, image_caption=None, image_option=None,
                 caption_as_text=False):
        return self.inference(text, image, image_caption, image_option, caption_as_text)


Qwen25VL = QwenVL  # 向后兼容
