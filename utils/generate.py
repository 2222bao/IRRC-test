from transformers import AutoModelForCausalLM,T5ForConditionalGeneration,AutoTokenizer
import torch

class LLMgenerate():
    def __init__(self, cfg, tokenizer, all_labels=None):
        self.cfg = cfg
        precison = self._init_precision(cfg.load_bit)
        if cfg.device == 'cuda':
            # multiple GPUs
            print("Using Multiple GPUs for infering")
            self.model = AutoModelForCausalLM.from_pretrained(cfg.model, device_map="auto",trust_remote_code=True, **precison)
        else:
            if "t5" in cfg.model or "T5" in cfg.model:
                self.model = T5ForConditionalGeneration.from_pretrained(cfg.model, device_map=cfg.device)
            else:
                self.model = AutoModelForCausalLM.from_pretrained(cfg.model, device_map=cfg.device,trust_remote_code=True, **precison)
        self.tokenizer = tokenizer
        self.decode_tokenizer = AutoTokenizer.from_pretrained(cfg.model) # 生成式
        if all_labels is not None:
            self.all_labels = all_labels
            self.verbalizer = self.get_verbalizer(all_labels)

    def _init_precision(self, load_bit):
        if load_bit == "fp16":
            precision = {"torch_dtype": torch.float16}
        elif load_bit =="bf16":
            precision = {"torch_dtype": torch.bfloat16}
        elif load_bit == "fp32":
            precision = {"torch_dtype": torch.float32}
        return precision

    def get_verbalizer(self, labels):
        v = []
        for label in labels:
            token_ids = self.tokenizer.tokenizer(label, add_special_tokens=False)["input_ids"]
            print("token_ids", token_ids)
            if len(token_ids) > 1:
                print(f"Truncation token ids: {label} -- {list(token_ids)}")
            v.append(token_ids[0])
        return v
            
    
    def generate_decode(self, **kwargs):
        generated_ids = self.model.generate(**kwargs, pad_token_id=self.tokenizer.tokenizer.eos_token_id)
        generated_ids = generated_ids[:, kwargs['input_ids'].shape[1]:]
        output = self.tokenizer.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        return output
    
    def generate_cls(self, **kwargs):
        generated_ids = self.model.generate(
            **kwargs,
            pad_token_id=self.tokenizer.tokenizer.eos_token_id,
            output_scores=True,
            return_dict_in_generate=True
        )
        # logits = generated_ids.scores[0][:, self.verbalizer]
        # preds = logits.argmax(-1).cpu().tolist()  # 获取预测标签的索引
        scores = generated_ids.scores[0].cpu()
        # find corresponding token id in verbalizer
        scores = scores[:, self.verbalizer]
        assert scores.shape[1] == len(self.all_labels)
        # random if scores == -inf; or use 'others' label
        for i in range(scores.shape[0]):
            if scores[i].max() == scores[i].min():
                if "others" in self.all_labels:
                    scores[i][self.all_labels.index("others")] = 1.0
                else:
                    scores[i] = torch.rand_like(scores[i])
        probs = torch.softmax(scores, dim=-1)
        preds = scores.argmax(-1)#这个score.argmax(-1)等同于softmax，是模型的原始输出，也就是模型输出的标签的概率分布
        # get labels
        pre_labels = [self.all_labels[x] for x in list(preds)]
        return {
            "labels":pre_labels,
            "probs":probs.tolist()
        }

    
    def generate_text(self, input_ids, attention_mask, max_new_tokens=1024):

        outputs = self.model.generate(
            # input_ids.to(model.device),
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            # eos_token_id=terminators,
            # do_sample=True,
            # temperature=0.6,
            # top_p=0.9,
        )
        
        outputs = outputs[:, input_ids.shape[1]:]
        # outputs = outputs[input_ids.shape[1]:]
        outputs = self.decode_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return outputs

    def generate(self, input_ids = None,attention_mask = None):
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=100
        )
            #response = outputs[0][input_ids.shape[-1]:]
        response = [
                output_ids[len(input_ids_1):] for input_ids_1, output_ids in zip(input_ids, outputs)
        ]
        res = self.tokenizer.tokenizer.batch_decode(response, skip_special_tokens=True)
        return res
        
