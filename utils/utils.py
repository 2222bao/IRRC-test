import os
import json
import random
import torch
import numpy as np
import pandas as pd
from logging import getLogger, INFO, StreamHandler, FileHandler, Formatter
from ICL.templates import *

def calculate_entropy(prob_dist):
    """计算概率分布的熵值"""
    entropy = 0.0
    for p in prob_dist:
        if p > 0:  # 避免log(0)的情况
            entropy -= p * np.log2(p)
    return entropy
def get_logger(filename):
    '''
    return output log
    '''
    logger = getLogger(__name__)
    logger.setLevel(INFO)
    handler1 = StreamHandler()
    handler1.setFormatter(Formatter("%(message)s"))
    handler2 = FileHandler(filename=f"{filename}.log")
    handler2.setFormatter(Formatter("%(message)s"))
    logger.addHandler(handler1)
    logger.addHandler(handler2)
    return logger

def seed_everything(seed=42):
    '''
    setting random seed for reproduction & multiple runs
    '''
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def readJson(path, encoding='gbk'):
    '''
    read json file, return the dict
    '''
    with open(path,'r',encoding=encoding) as load_f:
        load_dict = json.load(load_f)
    return load_dict

def writeJson(path, new_dict, encoding='gbk'):
    '''
    write dict into the json file
    '''
    with open(path,"w",encoding=encoding) as f:
        json.dump(new_dict,f)

#################################################
def generate_view(args, LLM):
    views_prompt = get_view_prompt(task=args.dataset)
    # print(views_prompt)
    if 'lama' in args.model or "Qwen" in args.model:
        input_ids_all = LLM.decode_tokenizer.apply_chat_template(
            views_prompt,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
            # tokenize=False
    )
    
    # print(input_ids_all)
    input_ids = input_ids_all['input_ids'].to('cuda')
    attention_mask = input_ids_all['attention_mask'].to('cuda')
    view_output = LLM.generate_text(input_ids, attention_mask)
    print(view_output)
    
    view_df = pd.DataFrame()
    view_df["view"] = [v.replace("#", "") for v in view_output.split("\n")]
    print(view_df)
    if not os.path.exists(f"./generate_results/{args.dataset}/view/"):
        os.makedirs(f"./generate_results/{args.dataset}/view/")

    view_df.to_csv(f"./generate_results/{args.dataset}/view/views.csv", index=False)

def generate_comments(args, LLM):
# uesr_prompt的格式
# user_prompt = '''Sentence:I don't like Indian food too much and this was delicious, however you want to factor that into the equation.
# Aspect:Indian food
# Prediction:positive
# Correct answer:positive
# Comment:'''

    # 选择正例df
    def get_pos_df_data(pos_n, data, chosen_data_list, is_implicit = False , implicit_num = 0):
        df_pos_data = [] # 正例数据(df)
        if is_implicit == True:
            while implicit_num > 0:
                chosen_data = data[data["implicit"] == True].sample(n=1)
                chosen_data_sentence = chosen_data.iloc[0]['sentence']
                chosen_data_aspect = chosen_data.iloc[0]['aspect']
                key = chosen_data_sentence + chosen_data_aspect
                if key not in chosen_data_list:
                    chosen_data_list.append(key)
                    df_pos_data.append(chosen_data)
                    pos_n -= 1
                    implicit_num -= 1
            data = data[data["implicit"] == False]
        while pos_n > 0:
            chosen_data = data.sample(n=1)
            chosen_data_sentence = chosen_data.iloc[0]['sentence']
            chosen_data_aspect = chosen_data.iloc[0]['aspect']
            key = chosen_data_sentence + chosen_data_aspect
            if key not in chosen_data_list:
                chosen_data_list.append(key)
                df_pos_data.append(chosen_data)
                pos_n -= 1
            # print(chosen_data_sentence)
        return df_pos_data, chosen_data_list # 返回正例数据(df)和已选数据列表
    # 选择负例df
    def get_neg_df_data(neg_n, data, chosen_data_list, is_implicit = False , implicit_num = 0):
        df_neg_data = [] # 负例数据(df)
        if is_implicit == True:
            while implicit_num > 0:
                chosen_data = data[data["implicit"] == True].sample(n=1)
                chosen_data_sentence = chosen_data.iloc[0]['sentence']
                chosen_data_aspect = chosen_data.iloc[0]['aspect']
                key = chosen_data_sentence + chosen_data_aspect
                if key not in chosen_data_list:
                    chosen_data_list.append(key)
                    df_neg_data.append(chosen_data)
                    neg_n -= 1
                    implicit_num -= 1
            data = data[data["implicit"] == False]
        while neg_n > 0:
            chosen_data = data.sample(n=1)
            chosen_data_sentence = chosen_data.iloc[0]['sentence']
            chosen_data_aspect = chosen_data.iloc[0]['aspect']
            key = chosen_data_sentence + chosen_data_aspect
            if key not in chosen_data_list:
                chosen_data_list.append(key)
                df_neg_data.append(chosen_data)
                neg_n -= 1
            # print(chosen_data_sentence)
        return df_neg_data, chosen_data_list # 返回负例数据(df)和已选数据列表

    # user_prompt = '''Sentence:I don't like Indian food too much and this was delicious, however you want to factor that into the equation.
    # Aspect:Indian food
    # Prediction:positive
    # Correct answer:positive
    # Comment:'''
    # 处理正例输入
    def process_pos_example(df): 
        sentence = df.iloc[0]['sentence']
        aspect = df.iloc[0]['aspect']
        label = df.iloc[0]['label']
        prompt = f'''Sentence:{sentence} What is the sentiment polarity of the aspect {aspect}?
Prediction:{label}
Correct answer:{label}
Comment:'''
        return prompt

        # 处理负例输入
    def process_neg_example(df):
        sentence = df.iloc[0]['sentence']
        aspect = df.iloc[0]['aspect']
        label = df.iloc[0]['label']
        answer = df.iloc[0]['wrong_label']
        prompt = f'''Sentence:{sentence} What is the sentiment polarity of the aspect {aspect}?
Prediction:{answer}
Correct answer:{label}
Comment:'''
        return prompt
    def get_vote_res(row):
        v = [row["positive"], row["negative"], row["neutral"]]
        l = ["positive", "negative", "neutral"]
        res = l[v.index(max(v))]
        return row["label"] == res # True表示投票结果正确，False表示投票结果错误

    uncertain_file = f"./uncertain/{args.dataset}/examples.csv"
    data = pd.read_csv(uncertain_file)
    chosen_data_list = [] # 存储已选数据，进行查重判断
    number = 4 # 示例总个数
    pos_n = number // 2 # 正例个数
    neg_n = number - pos_n  # 负例个数

    data["flag"] = data.apply(lambda row: get_vote_res(row), axis=1) # flag用于判断投票结果，当投票结果正确，说明这是正例候选值，反之亦然

    if args.dataset == "laptop": # laptop数据集的熵值较大，需要过滤掉熵值较小的数据
        data = data[data["entropy"] > 1.581]

    df_pos_data, chosen_data_list = get_pos_df_data(pos_n, data[data["flag"] == True], chosen_data_list=chosen_data_list)
    df_neg_data, chosen_data_list = get_neg_df_data(neg_n, data[data["flag"] == False], chosen_data_list=chosen_data_list)


    pos_examples = [] # 得到生成理由的输入
    for df in df_pos_data:
        pos_examples.append(process_pos_example(df))
    neg_examples = []
    for df in df_neg_data:
        neg_examples.append(process_neg_example(df))

    complete_pos_examples = [] # 生成评论后的示例
    complete_neg_examples = [] 


    for user_prompt in pos_examples: # 得到完整的正例
        reasons_prompt = get_reason_prompt(task=args.dataset, user_prompt=user_prompt)
        if 'lama' in args.model or "Qwen" in args.model:
            input_ids_all = LLM.decode_tokenizer.apply_chat_template(
                reasons_prompt,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True
                # tokenize=False
        )
        input_ids = input_ids_all['input_ids'].to('cuda')
        attention_mask = input_ids_all['attention_mask'].to('cuda')
        reason_output = LLM.generate_text(input_ids, attention_mask)
        comment = reason_output
        complete_pos_examples.append(user_prompt + comment)

    for user_prompt in neg_examples: # 得到完整的正例
        reasons_prompt = get_reason_prompt(task=args.dataset, user_prompt=user_prompt)
        if 'lama' in args.model or "Qwen" in args.model:
            input_ids_all = LLM.decode_tokenizer.apply_chat_template(
                reasons_prompt,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True
                # tokenize=False
        )
        input_ids = input_ids_all['input_ids'].to('cuda')
        attention_mask = input_ids_all['attention_mask'].to('cuda')
        reason_output = LLM.generate_text(input_ids, attention_mask)
        comment = reason_output
        complete_neg_examples.append(user_prompt + comment)

    
    for e in complete_pos_examples:
        print(e)
    for e in complete_neg_examples:
        print(e)

    df_complete_pos_examples = pd.DataFrame(complete_pos_examples, columns=['positive_examples'])
    df_complete_neg_examples = pd.DataFrame(complete_neg_examples, columns=['negative_examples'])

    if not os.path.exists(f'./generate_results/{args.dataset}/examples/'):
        os.makedirs(f"./generate_results/{args.dataset}/examples/")

    df_complete_pos_examples.to_csv(f'./generate_results/{args.dataset}/examples/complete_pos_examples.csv', index=False)
    df_complete_neg_examples.to_csv(f'./generate_results/{args.dataset}/examples/complete_neg_examples.csv', index=False)

def format_eval_output_data(rows):
    idx, tokens,sentence,implicit,aspect, labels, outputs = zip(*rows)
    idx = np.vstack(idx)
    tokens = np.vstack(tokens)
    labels = np.vstack(labels)
    sentence = np.vstack(sentence)
    implicit = np.vstack(implicit)
    aspect = np.vstack(aspect)
    outputs = np.vstack(outputs)
    results_df = pd.DataFrame()
    results_df["id"] = idx.reshape(-1).tolist()
    results_df["input_all_tokens"] = tokens.reshape(-1).tolist()
    results_df["sentence"] = sentence.reshape(-1).tolist()
    results_df["implicit"] = implicit.reshape(-1).tolist()
    results_df["aspect"] = aspect.reshape(-1).tolist()
    results_df["label"] = labels.reshape(-1).tolist()
    results_df["outputs"] = outputs.reshape(-1).tolist()

    return results_df

def format_eval_output_data1(rows):
    idx, tokens,sentence,implicit,aspect, labels, outputs,pred_probs = zip(*rows)
    idx = np.vstack(idx)
    tokens = np.vstack(tokens)
    labels = np.vstack(labels)
    sentence = np.vstack(sentence)
    implicit = np.vstack(implicit)
    aspect = np.vstack(aspect)
    outputs = np.vstack(outputs)
    results_df = pd.DataFrame()
    results_df["id"] = idx.reshape(-1).tolist()
    results_df["input_all_tokens"] = tokens.reshape(-1).tolist()
    results_df["sentence"] = sentence.reshape(-1).tolist()
    results_df["implicit"] = implicit.reshape(-1).tolist()
    results_df["aspect"] = aspect.reshape(-1).tolist()
    results_df["label"] = labels.reshape(-1).tolist()
    results_df["outputs"] = outputs.reshape(-1).tolist()
    results_df["prob_dist"] = np.vstack(pred_probs).reshape(-1).tolist()

    return results_df

def format_eval_output_reason(rows):
    idx, tokens,sentence,aspect, labels, pos, neg, neu = zip(*rows)
    idx = np.vstack(idx)
    tokens = np.vstack(tokens)
    labels = np.vstack(labels)
    sentence = np.vstack(sentence)
    aspect = np.vstack(aspect)
    pos = np.vstack(pos)
    neg = np.vstack(neg)
    neu = np.vstack(neu)
    results_df = pd.DataFrame()
    results_df["id"] = idx.reshape(-1).tolist()
    results_df["input_all_tokens"] = tokens.reshape(-1).tolist()
    results_df["sentence"] = sentence.reshape(-1).tolist()
    results_df["aspect"] = aspect.reshape(-1).tolist()
    results_df["label"] = labels.reshape(-1).tolist()
    results_df["positive"] = pos.reshape(-1).tolist()
    results_df["negative"] = neg.reshape(-1).tolist()
    results_df["neutral"] = neu.reshape(-1).tolist()

    return results_df

def get_acc_f1(data):
    from sklearn.metrics import f1_score
    def get_acc_f1_1(data):
        acc = len(data[data["label"].str.lower() == data["outputs"].str.lower()]) / len(data) * 100

        # 真实标签
        y_true = data["label"].str.lower().tolist()
        # 预测结果
        y_pred = data["outputs"].str.lower().tolist()

        # 计算每个类别的F1分数
        f1_macro = f1_score(y_true, y_pred, average='macro')
        return acc, f1_macro*100
            
    data_gp = data.groupby("implicit")
    data_false = data_gp.get_group(False)
    data_true = data_gp.get_group(True)
    
    acc, f1_macro = get_acc_f1_1(data)
    acc_isa, f1_macro_isa = get_acc_f1_1(data_true)
    acc_esa, f1_macro_esa = get_acc_f1_1(data_false)
            
            
    txt = f"全准确率：{acc:.2f}，全F1分数：{f1_macro:.2f}，显式准确率：{acc_esa:.2f}，显式F1分数：{f1_macro_esa:.2f}，隐式准确率：{acc_isa:.2f}，隐式F1分数：{f1_macro_isa:.2f}"
    print(txt)
    return {
        "all_acc": acc,
        "all_f1": f1_macro,
        "isa_acc":acc_isa,
        "isa_f1":f1_macro_isa,
        "esa_acc":acc_esa,
        "esa_f1":f1_macro_esa,
        "result": txt
    }


def get_vote(data):
    from collections import Counter
    def count_substring_loop(main_string, substring):
        start_index = 0
        while True:
            start_index = main_string.find(substring, start_index)
            if start_index != -1:
                return start_index
            else:
                return 1000
    
    data_group=data.groupby("id")
    vote = pd.DataFrame(index=range(len(data_group)),columns=data.columns)
    vote_list = []
    for i in range(len(data_group)):
        data_t=data_group.get_group(str(i))
        
        for j in data_t.index:
            pos = count_substring_loop(data_t['outputs'][j].lower(), 'positive')
            neg = count_substring_loop(data_t['outputs'][j].lower(), 'negative')
            neu = count_substring_loop(data_t['outputs'][j].lower(), 'neutral')

            if pos<neg and pos<neu:
                data_t.loc[j ,"outputs"] = 'positive'
            elif neg<pos and neg<neu:
                data_t.loc[j ,"outputs"] = 'negative'
            elif neu<pos and neu<neg:
                data_t.loc[j ,"outputs"] = 'neutral'
            else:
                data_t.loc[j ,"outputs"] = 'positive'
            
        tmp=data_t["outputs"].str.lower().tolist()
        counter = Counter(tmp)
        most_common_element, count = counter.most_common(1)[0]
        vote.loc[i]=data_t.iloc[0].copy()
        vote_list.append(most_common_element)
    vote['outputs'] = vote_list

    return vote

def get_trainBest_vote(data,view_sort_df,length):
    view_num = len(data) // length
    vote_data = view_sort_df[0:1] #返回的最终用于投票的数据
    best_f1 = view_sort_df['isa_f1'][0]
    view = ['control_index'] #获取所有视角数据
    for i in range(view_num):
        view.append(data[length*i:length*(i+1)])
    # 按照从上到下的分别顺序参与投票
    tmp_df = pd.concat([view[view_sort_df['id'][0]],view[view_sort_df['id'][1]]])
    for i in range(2,len(view_sort_df)):
        tmp_df = pd.concat([tmp_df,view[view_sort_df['id'][i]]])
        tmp_f1 = get_acc_f1(get_vote(tmp_df))['isa_f1']
        if tmp_f1 > best_f1:
            best_f1 = tmp_f1
            vote_data = view_sort_df[:i+1]
    return vote_data

    