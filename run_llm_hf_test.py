import os

import utils

# 设置镜像，快速下载
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
import datasets
import transformers
import random
import time
import numpy as np
import pandas as pd
from tqdm.auto import tqdm, trange
from tqdm import tqdm
import argparse
import json
import pandas as pd

from utils.utils import *
from utils.data_utils import *
from utils.generate import LLMgenerate

from torch.utils.data import DataLoader
from ICL.templates import *

from transformers import AutoTokenizer, AutoModelForCausalLM
import warnings
import sys
warnings.filterwarnings('ignore', module='pandas')
os.environ["TOKENIZERS_PARALLELISM"] = "false"


parser = argparse.ArgumentParser()
parser.add_argument(
    "--model", 
    type=str, 
    default="/T20200133/sun/Llama-3-8B-Instruct/LLM-Research/Meta-Llama-3-8B-Instruct",  
    help="LLM directory / name")
parser.add_argument(
    "--task",
    default="ATSC",
    type=str,
    choices=["ATSC", "SC", "EMO", "Irony", "Stance", "NLI"],
    help="Define task name",
)
parser.add_argument(
    "--dataset",
    default="rest",
    type=str,
    help="Dataset to test on",
)
parser.add_argument(
    "--dataname",
    default="test.csv",
    type=str,
    help="Dataset file name",
)
parser.add_argument(
    "--prompt",
    default="none",
    type=str,
    help="a direct prompt debugging",
)
parser.add_argument(
    "--seed", type=int, default=123, help="Random seed"
)
parser.add_argument(
    "--batch_size", type=int, default=24, help="Batch size for Inference"
)
parser.add_argument(
    "--load_bit", type=str, default="fp16"
)
parser.add_argument(
    "--device", type=str, default="cuda:0"
)
parser.add_argument(
    "--max_len", type=int, default=2048
)


parser.add_argument(
    "--generate_views", action="store_true", default=False, help="Generate views"
)

parser.add_argument(
    "--generate_reasons", action="store_true", default=False, help="Generate reasons"
)

parser.add_argument(
    "--section", type=str,choices=["d_c","view_chosen"], help="after refinement"
)

parser.add_argument(
    "--w_o", default="None",type=str,choices = ["v","d","v_d","c" ,"f","h","l"], help="w/o experiment"
)


args = parser.parse_args()


if __name__ == "__main__":
    # seed & log
    seed_everything(seed=args.seed)
    # basic info
    print(f"LLM: {args.model}")
    print(f"Task: {args.task}")
    print(f"Dataset: {args.dataset}")
    print(f"prompt: {args.prompt}")
    print(f"section: {args.section}")
    print("Loading Tokenizer")
    tokenizer = Tokenizer4LLM(args.max_len, args.model, llm=True)
    dataset_name = args.dataset
    task_name = args.task
    
    # load dataset
    if args.dataname is not None:
        print("Test Using:", args.dataname)
        #test_df = pd.read_csv(f"./dataset/{task_name}/{dataset_name}/{args.dataname}", sep="\t")
        test_df = pd.read_csv(f"./dataset/{task_name}/{dataset_name}/{args.dataname}")
        #test_df = test_df[:30]
        # dev_df = pd.read_csv(f"./dataset/{task_name}/{args.dataset_name}/dev.csv"


        #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        view = icl_instruction_prompt[args.dataset]["view"] # perspective
        description = icl_instruction_prompt[args.dataset]["description"] # scene
        
        
        single_prompt = ['directly',"laptop_4shot","none"]
        if args.prompt in single_prompt:
            prompt = icl_instruction_prompt[args.prompt]
        else:
            prompt = [icl_instruction_prompt[args.prompt].format(identity = view[i],description = description) for i in range(len(view))]

        
        all_labels = label_space[dataset_name]
        txt_all = []
        rows = []
        rows1 = []

        ################################################################
        
        print("Loading LLM")
        LLM = LLMgenerate(args, tokenizer, all_labels=all_labels)

        
        #Decide whether to generate views and comments. If use this,args.prompt will be invalid.
        #use view_chosen first then d_c if dont have view_chosen.csv
        if args.generate_views :#生成视角
            generate_view(args,LLM) #generate view files
        if args.generate_reasons :#生成理由
            generate_comments(args,LLM) #generate pos and neg reasons
        if args.section == "d_c" : #使用直接生成的视角和理由
            #choose_view = pd.read_csv(f"./generate_results/{args.dataset}/view/view_chosen.csv")['view'].to_list()
            choose_view = get_best_view(args)#选择最佳视角
            prompt = get_d_c_w_o_prompt(args,choose_view)
        elif args.section == "view_chosen":
            args.dataname = "train.csv"
            test_df = pd.read_csv(f"./dataset/{task_name}/{dataset_name}/{args.dataname}")
            view_all_df = pd.DataFrame(columns=['id','view','all_acc','all_f1','isa_acc','isa_f1'])
            choose_view = get_all_view(args)
            prompt = get_d_c_w_o_prompt(args,choose_view)


        if isinstance(prompt, str):
            epoch = 1
        else:
            epoch = len(prompt)

        for i in range(epoch):
            if epoch == 1:
                prompt_asp = prompt
            else:
                prompt_asp = prompt[i]
                print("The number of view is:",epoch,sep='')
                
            formatted_time = time.strftime("%Y-%m-%d %H:%M:%S")

            
            #-------------------------------------------------------------------------------------------------------------#
            tmp_row=[]

            TestDataset = ClassificationDataset(
                            test_df, args, prompt_asp,
                            get_input_template, 
                            all_labels,
                            tokenizer=tokenizer, 
                        )
                
            test_loader = DataLoader(
                            TestDataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, drop_last=False) 
                
            # Results
            print("Start Generation with the LLM")
            with torch.no_grad():
                for ii, d in tqdm(enumerate(test_loader)):
                    print("Step %d/%d in Epoch %d/%d" % (ii,len(test_df)/args.batch_size,i+1,epoch))
                    input_ids = d["input_ids"].to(args.device)
                    attention_mask = d["attention_mask"].to(args.device)

                    if ii <= 1:
                        print(d['input_tokens'][0])
                        print(input_ids.shape)
                        print(torch.sum(attention_mask, dim=1))

                    output = LLM.generate_cls(
                        input_ids=input_ids,attention_mask=attention_mask, max_new_tokens=1)
                    # output = LLM.generate(input_ids=input_ids, 
                    #                                             attention_mask=attention_mask)
                    pred_labels = output["labels"]
                    pred_probs = output["probs"]
                    rows.extend(
                        zip(d['index'],
                            d['input_tokens'],
                            d['sentence'],
                            d['implicit'],
                            d["aspect"],
                            d["labels"],
                            pred_labels,
                            )
                    )
                    rows1.extend(
                        zip(d['index'],
                            d['input_tokens'],
                            d['sentence'],
                            d['implicit'],
                            d["aspect"],
                            d["labels"],
                            pred_labels,  # 预测标签
                            pred_probs
                            )
                    )
                    if ii<=1:
                        print(pred_labels)

                    tmp_row.extend(zip(d['index'],d['input_tokens'],d['sentence'],d["implicit"],d["aspect"],d["labels"],pred_labels))
                    # 转换为 DataFrame 并保存
                    result_df = pd.DataFrame(rows1, columns=[
                        "id", "input_tokens", "sentence", "implicit",
                        "aspect", "true_label", "pred_label", "prob_dist"
                    ])
                    result_df["entropy"] = result_df["prob_dist"].apply(calculate_entropy)
                    result_df = result_df[[
                        "id", "input_tokens", "sentence", "implicit",
                        "aspect", "true_label", "pred_label", "prob_dist", "entropy"
                    ]]
                    result_df.to_excel("output_with_probs.xlsx", index=False)
            
            view_df = format_eval_output_data(tmp_row)
            view_result= get_acc_f1(view_df)
            txt_all.append(view_result["result"])

            if args.section == "view_chosen":#输出预测结果
                view_1 = prompt_asp.split("You are facing a comment")[0]
                new_row = pd.DataFrame([[i+1,view_1,view_result["all_acc"],view_result["all_f1"],view_result["isa_acc"],view_result["isa_f1"]]], columns=['id','view','all_acc','all_f1','isa_acc','isa_f1'])
                view_all_df = pd.concat([view_all_df,new_row], ignore_index=True)
                

        ###########################################################################
        result_df = format_eval_output_data(rows)  

        if args.section == "view_chosen":
            if not os.path.exists(f"./generate_results/{args.dataset}/view"):
                os.makedirs(f"./generate_results/{args.dataset}/view")

            view_all_df = view_all_df.sort_values(by='isa_f1', ascending=False)
            view_all_df.to_csv(f"./generate_results/{args.dataset}/view/view_chosen.csv", index=False)
            vote_view = get_trainBest_vote(result_df,view_all_df,len(test_df))
            vote_view.to_csv(f"./generate_results/{args.dataset}/view/vote_view_chosen.csv", index=False)
            

        if not os.path.exists(f"./result/{args.model}/{args.task}/{args.dataset}/{args.prompt}"):
            os.makedirs(f"./result/{args.model}/{args.task}/{args.dataset}/{args.prompt}")     
        
        #result_df.to_csv(f"./result/{args.model}/{args.task}/{args.dataset}/{args.prompt}/{formatted_time}{args.dataname}", index=False, sep="\t")

        result = get_acc_f1(result_df)
        txt_all.append(result["result"])

        if args.prompt not in single_prompt or args.section == "d_c":
            vote_result = get_acc_f1(get_vote(result_df))
            txt_all.append(vote_result["result"])

        for j in range(len(txt_all)):
            if j < len(txt_all)-2:
                print("\nView%d--%s" % (j+1, txt_all[j]))
            else:
                print("\nAll--%s" %  txt_all[j])
                if args.prompt not in single_prompt or args.section == "d_c":
                    print("\nVote--%s" %  txt_all[j+1])
                break
        

    
