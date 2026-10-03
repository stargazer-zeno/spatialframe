import json
import time


def parse_json_response(text):
    text = text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("expected JSON object")
    return result


class HFPolicy:
    def __init__(self, model_path, max_new_tokens=256, max_pixels=262144, adapter=None):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.processor.image_processor.max_pixels = max_pixels
        self.processor.image_processor.size["longest_edge"] = max_pixels
        self.model = AutoModelForImageTextToText.from_pretrained(model_path,
            dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True, attn_implementation="sdpa")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter, is_trainable=False)
        self.model.eval()
        self.model_path = str(model_path)
        self.max_new_tokens = max_new_tokens

    def generate(self, image_paths, prompt):
        from PIL import Image
        total_start = time.perf_counter()
        # PIL images carry no filename/category into the model prompt.
        content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in image_paths]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        batch = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True, return_tensors="pt").to(self.model.device)
        start = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**batch, max_new_tokens=self.max_new_tokens, do_sample=False)
        self.torch.cuda.synchronize()
        new = output[:,batch["input_ids"].shape[1]:]
        return {"text": self.processor.batch_decode(new, skip_special_tokens=True)[0],
            "input_tokens": int(batch["input_ids"].shape[1]), "generated_tokens": int(new.shape[1]),
            "elapsed_seconds": time.perf_counter()-total_start, "generation_seconds": time.perf_counter()-start,
            "peak_gpu_bytes": self.torch.cuda.max_memory_allocated(),
            "visual_tokens": int(batch["image_grid_thw"].prod(-1).sum().item() // self.processor.image_processor.merge_size**2) if "image_grid_thw" in batch else None}


def semantic_prompt(question, answer_space=None):
    allowed = sorted(answer_space or ["left", "right", "left_front", "right_front", "left_hind", "right_hind"])
    return ("Answer the question about the image. Left/right of a body part means the subject's own anatomical side, "
        "unless the question explicitly requests image coordinates. Front/hind denote anatomical limb membership. "
        "Return only JSON with key semantic_answer. "
        "Allowed semantic answers: " + ", ".join(allowed) + ", unknown. "
        "Use unknown if evidence is insufficient. Do not output an option letter.\nQuestion: " + question)

