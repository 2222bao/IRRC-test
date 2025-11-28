# -*- coding: utf-8 -*-
# file: data_utils.py

import os
import ast
import pickle
import numpy as np
import torch
import random
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from ICL.templates import *
    
class Tokenizer4LLM:
    def __init__(self, max_seq_len, pretrained_model, llm=True):
        if llm:
            print(" Loading Tokenizer for LLMs ! ")
            self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model, padding_side='left', trust_remote_code=True)
            if "lama" in pretrained_model or "Mistral" in pretrained_model :
                self.tokenizer.pad_token = self.tokenizer.eos_token 
            self.max_seq_len = max_seq_len
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model)
            self.max_seq_len = max_seq_len

    def input4llm(self, text):
        # simple tokenization (with left padding) for Large Language Models
        encoding = self.tokenizer(
                        text,
                        max_length = self.max_seq_len,
                        padding="max_length",
                        return_tensors="pt"
                    )

        return encoding
    
    def preprocess(self,msg):
        text = self.tokenizer.apply_chat_template(
		                msg,
                        tokenize=False,
                        add_generation_prompt=True
                    )
        
        encoding = self.tokenizer(
                        text,
                        max_length = self.max_seq_len,
                        padding="max_length",
                        return_tensors="pt"
                    )
        return text,encoding

class ClassificationDataset(Dataset):
    # Dataset for In-Context Learning
    def __init__(self, data, cfg, instruct_prompt, get_template, all_labels=None, tokenizer=None):
        self.cfg = cfg
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.dataset_name = cfg.dataset
        self.prompt = instruct_prompt
        self.tokenizer = tokenizer 
        self.get_input_template = get_template
        self.data = data # test_data
        self.all_labels = all_labels

    def __getitem__(self, index):
        data = dict(self.data.iloc[index])
        label = f"{data['label']}"

        # input_all_token = data['input_all_tokens']
        # HereAresomeExamples = "Here are some examples:"
        # examplesAndQuestion = input_all_token.split(HereAresomeExamples)[1]# 取出需要的样例
        # examples = examplesAndQuestion.split("\n\n")[1:-1]
        # question = examplesAndQuestion.split("\n\n")[-1]

        # tokens = question
        # aspect = question
        tokens = data['sentence']
        aspect = data['aspect']
        implicit = data['implicit']
      
        if self.cfg.dataname is not None: # 提示词+我们的内容，直接放进去测试
            if "lama-3" in self.cfg.model or "glm" in self.cfg.model or "GLM" in self.cfg.model or "Qwen" in self.cfg.model:
                data_input = "\nSentence:" + tokens +" What is the sentiment polarity of the aspect " + aspect + "?" + "\nCorrect answer:"
                if self.cfg.prompt == 'directly':
                    sys_content = self.prompt
                    user_content = "\nSentence:" + tokens +" What is the sentiment polarity of the aspect " + aspect + "?"
                elif self.cfg.prompt == "reason_annotation" :
                    sys_content = self.prompt
                    user_content = "\nSentence:" + tokens +"\nAspect:" + aspect + "\nPrediction:" + data['wrong_label'] + "\nCorrect answer:" + data['label'] + "\nComment:"
                else:
                    sys_content = self.prompt
                    user_content = data_input

                input_tokens = [
                    {"role": "system", "content": sys_content},
                    {"role": "user", "content": user_content},
                ]
            else:
                input_prompt = self.prompt
                input_tokens = input_prompt + "\nSentence:" + tokens +" What is the sentiment polarity of the aspect " + aspect + "?" + "\nCorrect answer:"
        if self.tokenizer:
            # for local LLMs
            if "lama-3" in self.cfg.model or "glm" in self.cfg.model or "Qwen" in self.cfg.model:
                tokens_1,encoding = self.tokenizer.preprocess(input_tokens)
            else:    
                encoding = self.tokenizer.input4llm(input_tokens)
                tokens_1 = input_tokens
            input_ids = encoding['input_ids'].squeeze(0)
            attention_mask = encoding['attention_mask'].squeeze(0)
            return  {
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                    'index': str(index),
                    'tokens': tokens,
                    'sentence':tokens,
                    'aspect':aspect,
                    'input_tokens': tokens_1,
                    'labels': label,
                    'implicit':implicit,
            }
            


    def __len__(self):
        return len(self.data) # length of the data dict
