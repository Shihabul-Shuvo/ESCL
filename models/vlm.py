import json

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.modeling_layers import GradientCheckpointingLayer
from peft import LoraConfig, get_peft_model


ANSWERS = ('yes', 'no')


class YesNoVLM:
    def __init__(self, model_id, question, device, dtype, lora_rank, lora_alpha, lora_targets, processor_kwargs='{}',
                 grad_checkpointing=False):
        self.device = device
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = getattr(self.processor, 'tokenizer', self.processor)
        self.tokenizer.padding_side = 'left'
        self.processor_kwargs = json.loads(processor_kwargs)
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
        model.requires_grad_(False)
        if grad_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0, target_modules=lora_targets)
        self.model = get_peft_model(model, config).to(device).eval()
        if grad_checkpointing:
            for module in self.model.modules():
                if isinstance(module, GradientCheckpointingLayer):
                    module.training = True
        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        user = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}]
        prompt = self.tokenizer(self.processor.apply_chat_template(user, add_generation_prompt=True), add_special_tokens=False)['input_ids']
        self.texts, self.n_answer = [], []
        for answer in ANSWERS:
            full = self.processor.apply_chat_template(user + [{'role': 'assistant', 'content': [{'type': 'text', 'text': answer}]}])
            ids = self.tokenizer(full, add_special_tokens=False)['input_ids']
            if ids[:len(prompt)] != prompt:
                raise ValueError(f'The chat template does not extend the prompt with the answer "{answer}"')
            self.texts.append(full)
            self.n_answer.append(len(ids) - len(prompt))
        bos = self.tokenizer.bos_token
        if bos and self.texts[0].startswith(bos):
            self.processor_kwargs['add_special_tokens'] = False

    def margin(self, images):
        n = len(images)
        inputs = self.processor(text=[self.texts[0]] * n + [self.texts[1]] * n, images=[[im] for im in images] * 2,
                                return_tensors='pt', padding=True, **self.processor_kwargs).to(self.device)
        for key, value in inputs.items():
            if torch.is_floating_point(value):
                inputs[key] = value.to(self.dtype)
        keep = max(self.n_answer) + 1
        logits = self.model(**inputs, logits_to_keep=keep).logits[:, :-1].float()
        targets = inputs['input_ids'][:, -(keep - 1):]
        logp = F.log_softmax(logits, dim=-1).gather(-1, targets[..., None])[..., 0]
        n_answer = torch.tensor([self.n_answer[0]] * n + [self.n_answer[1]] * n, device=logp.device)
        position = torch.arange(keep - 1, device=logp.device)[None]
        score = (logp * (position >= keep - 1 - n_answer[:, None])).sum(1)
        return score[:n] - score[n:]

    def margins(self, images, micro_batch):
        with torch.no_grad():
            out = [self.margin(images[i:i + micro_batch]).cpu() for i in range(0, len(images), micro_batch)]
        return torch.cat(out).numpy() if out else np.zeros(0, dtype=np.float32)

    def get_state(self):
        return {n: p.detach().clone() for n, p in self.params.items()}

    def set_state(self, state):
        with torch.no_grad():
            for n, p in self.params.items():
                p.copy_(state[n].to(p.device))
