import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from loguru import logger


class ModelLoader:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Device: {}", self.device)

    def load_base_model(self, model_name="mistralai/Mistral-7B-Instruct-v0.3"):
        logger.info("Loading {}...", model_name)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        if torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, quantization_config=bnb_config,
                device_map="auto", trust_remote_code=True,
                torch_dtype=torch.float16
            )
            logger.info("GPU memory: {:.2f} GB", torch.cuda.memory_allocated() / 1e9)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, device_map="cpu",
                trust_remote_code=True, torch_dtype=torch.float32
            )

        return self.model, self.tokenizer

    def attach_lora(self, r=16, alpha=32, dropout=0.05, lora_path=None):
        if lora_path:
            logger.info("Loading LoRA from: {}", lora_path)
            self.model = PeftModel.from_pretrained(self.model, lora_path)
        else:
            logger.info("Creating new LoRA (r={}, alpha={})", r, alpha)
            if torch.cuda.is_available():
                self.model = prepare_model_for_kbit_training(self.model)
            lora_config = LoraConfig(
                r=r, lora_alpha=alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "dense"],
                lora_dropout=dropout, bias="none", task_type="CAUSAL_LM"
            )
            self.model = get_peft_model(self.model, lora_config)

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logger.info("Parameters: {:.2f}M trainable / {:.2f}M total ({:.2f}%)",
                    trainable/1e6, total/1e6, 100*trainable/total)

    def save_lora(self, path="./redditllm-lora"):
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        logger.info("Saved to: {}", path)

    def generate(self, prompt, max_new_tokens=1024, temperature=0.7,
                 top_p=0.9, repetition_penalty=1.15):
        inputs = self.tokenizer(prompt, return_tensors="pt",
                                truncation=True, max_length=2048)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p,
                do_sample=True, repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.eos_token_id
            )

        return self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        ).strip()