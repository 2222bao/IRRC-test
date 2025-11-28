label_space = {
    # SC
    "tweet": ["negative", "neutral", "positive"], # 0,1,2
    "fin": ["negative", "neutral", "positive"], # 0,1,2
    "poem": ['negative', 'positive', 'neutral'],
    "sst2": ['negative', 'positive'],
    # ATSC
    "rest": ["negative", "neutral", "positive"], # 0,1,2
    "laptop": ["negative", "neutral", "positive"], # 0,1,2
    "twitter": ["negative", "neutral", "positive"], # 0,1,2
    # EMO
    "tweet_emo": ['anger', 'joy', 'optimism', 'sadness'],
    "emocontext": ['others', 'happy', 'sad', 'angry'],
    # Irony
    "tweet_irony": ['non-irony', 'irony'],
    # Topic
    "agnews": ['World', 'Sports', 'Business', 'Technology'],
    # Stance
    "pstance": ['against', 'favor'],
    # NLI
    "mnli": ['entailment', 'neutral', 'contradiction']
}

feedback_prompt = {"wrong": "You are wrong ! Make sure your prediction is accurate.\n\n", "correct": "You are correct ! Stay determined and keep moving forward.\n\n"}

description = "You are facing a comment from a user in a {}. Please immerse yourself in the {} and carefully understand the sentiment that the user wants to express."

icl_instruction_prompt = {
    # SC
    "directly":
        '''You are an expert in sentiment analysis. For a given sentence and aspect word, please accurately determine the sentiment polarity of that aspect word. your answer only needs to be positive, negative, or neutral'''
    ,
    "none":
    # This arg is used for quick debugging phase, aims to explore.
    '''Your own prompt.'''
    ,
    "v_d":   
        '''You are a {identity}\n {description} For the given sentence and aspect words, accurately determine the sentiment polarity of that aspect word, and provide the final sentimental polarity.
Please note that only the final sentimental polarity needs to be provided, and do not include an analysis of the reasons.'''
    ,
    "v_d_feedback_reason_uncertain_rest":
        '''You are a {identity}\n {description} For the given sentence and aspect words, accurately determine the sentimental polarity of that aspect word, and provide the final sentimental polarity.
You should only respond with the sentiment polarity of the aspect term. Do not include any other information in your response.

Here are some examples of incorrect answers:

Sentence:I grew up eating Dosa and have yet to find a place in NY to satisfy my taste buds. What is the sentiment polarity of the aspect Dosa?
Your answer:negative
Correct answer:neutral
Comment:Although the sentiment in the entire sentence is negative, there is no obvious sentiment when it comes to "Dosa". Your answer is incorrect.

Sentence:The prices were CHEAP compared to the quality of service and food. What is the sentiment polarity of the aspect service?
Your answer:negative
Correct answer:positive
Comment:The "prices" is cheap, but "service" is good. It should be positive. Your answer is incorrect.

Here are some examples of correct answers:

Sentence:We laughed when he finally offered us a dessert menu and we left a 10 percent tip, which was generous, I feel. What is the sentiment polarity of the aspect dessert menu?
Correct answer:neutral
Comment:There is no clear attitude towards "dessert menu".You are right, keep it up!

Sentence:I don't like Indian food too much and this was delicious, however you want to factor that into the equation. What is the sentiment polarity of the aspect Indian food?
Correct answer:positive
Comment:"Indian food" itself  is described as "delicious". You are right, keep it up!\n\n'''
    ,
    "laptop_4shot":
        '''For the given sentence and aspect words, accurately determine the sentimental polarity of that aspect word, and provide the final sentimental polarity.
You should only respond with the sentiment polarity of the aspect term. Do not include any other information in your response.

Here are some examples:

Sentence:All I will say now is that it was over two grand less expensive and so much better quality than my hunk of crap Vaio. What is the sentiment polarity of the aspect quality?
Correct answer:positive

Sentence:Moral of the story:-Do not buy anything from companies that do not respect their customers. What is the sentiment polarity of the aspect companies?
Correct answer:negative

Sentence:Sometimes you really have to tap the pad to get it to work. What is the sentiment polarity of the aspect pad?
Correct answer:negative

Sentence:I would rate this computer at 5 stars, but considering it has a short life span I can only give it 1 and implore anyone looking at laptops to stay away from this machine. What is the sentiment polarity of the aspect life span?
Correct answer:negative\n\n'''
    ,
    "poem":
        "Recognize the sentiment of the sentence. Here are some examples:\n\n"
    ,
    "tweet":
        "Recognize the sentiment of the sentence. Here are some examples:\n\n"
    ,
    "fin":
        "Recognize the sentiment of the sentence. Here are some examples:\n\n"
    ,
    "sst2":
        "Recognize the sentiment of the sentence. Here are some examples:\n\n"
    ,
    # ATSC
    "rest":
        {
            # Test use
            "view": ["Health-Conscious Eater, pay attention to the nutritional information and healthy options, and may analyze the restaurant's commitment to using fresh and locally sourced ingredients.",
                   "Group of Friends, pay attention to the atmosphere and the ability to accommodate large groups, and may evaluate the restaurant's ability to create a fun and memorable experience for social gatherings.",
                   "Wine Enthusiast, pay attention to the wine list and the sommelier's knowledge, and may evaluate the restaurant's ability to pair wine with dishes and create a sophisticated dining experience.",
                   "a Large Group Planner, pay attention to the ability to accommodate large groups and the efficiency of the staff, and may evaluate the restaurant's ability to cater to a diverse range of tastes and preferences."
                   ],
            "description" : description.format("restaurant","restaurant"),
        }
    ,
    "laptop":
         {
            # Test use
            "view": ["Tech Enthusiast, pay attention to the display quality and color accuracy, analyzing its features from a visual standpoint. You might consider factors like brightness, contrast, and viewing angles, as well as how it compares to other laptops in the market.",
                   "Traveling Professional, pay attention to the battery life and power management, analyzing its features from a mobility standpoint. You might consider factors like charging speed, power consumption, and energy efficiency.",
                   "Budget Buyer, focus on the value for money, analyzing the laptop's performance, design, and features in relation to its price. You are likely to be interested in the processor speed, RAM, and storage capacity.",
                   "Home Office User, pay attention to the connectivity options and wireless capabilities, analyzing its features from a networking standpoint. You might consider factors like Wi-Fi strength, Bluetooth range, and USB ports.",
                   "Business Owner, focus on the enterprise features and management tools, evaluating how well it meets your business needs. You are likely to be interested in the security features, network management, and scalability.",
                   "Business User, focus on the keyboard and typing experience, evaluating how well it meets your productivity needs. You are likely to be interested in the key travel, tactile feedback, and overall ergonomics.",
                   "Fashionista, pay attention to the design and aesthetics, analyzing its features from a visual standpoint. You might consider factors like color options, material quality, and overall style.",
                   "Creative Professional, pay attention to the sound quality and speakers, analyzing its features from an audio standpoint. You might consider factors like bass response, clarity, and volume levels, as well as how it compares to other laptops in the market.",
                   "Traveler, pay attention to the portability and weight, analyzing its features from a mobility standpoint. You might consider factors like battery life, size, and weight, as well as how it compares to other laptops in the market."
                   ],
            "description" : description.format("laptop store","laptop store"),
        }
    ,
    "twitter":
        "Recognize the sentiment polarity for the given aspect term in the sentence. Here are some examples:\n\n"
    ,
    # EMO
    "tweet_emo":
        "Recognize the emotion of the sentence. Here are some examples:\n\n"
    ,
    "emocontext":
        "Recognize the emotion of the sentence. Here are some examples:\n\n"
    ,
    # Irony
    "tweet_irony":
        "Determine whether the sentence is ironic or not. Here are some examples:\n\n"
    ,
    # Stance
    "pstance":
        "Recognize the stance of the sentence to the given target. Here are some examples:\n\n"
    ,
    # NLI
    "mnli":
        "Recognize textual entailment between the 2 texts. Here are some examples:\n\n"
    ,
    
}
        
def get_input_template(example, dataset_name):
    if dataset_name in ["tweet", "sst2", "poem", "fin", "tweet_emo", "emocontext", "tweet_irony"]:
        return f"Sentence: {example['sentence']}\n"
    if dataset_name in ["rest", "laptop", "twitter"]:
        return f"Sentence: {example['sentence']} What is the sentiment polarity of the aspect {example['aspect']} ?\n"
    if dataset_name in ["pstance"]:
        return f"Sentence: {example['sentence']} What is the attitude of sentence toward target {example['target']} ?\n"
    if dataset_name in ["mnli"]:
        return f"Premise: {example['text1']}\nHypothesis: {example['text2']}\n"

def get_all_view(args):
    import pandas as pd
    df = pd.read_csv(f"./generate_results/{args.dataset}/view/views.csv")['view'].to_list()
    return df

def get_best_view(args):
    import pandas as pd
    view = pd.read_csv(f"./generate_results/{args.dataset}/view/view_chosen.csv")['view'].to_list()[0]
    return view

def get_view_prompt(task="rest"):
    if task == "rest":
        system_prompt = '''
You are a aspect-based sentiment analysis specialist who specializes in aspect-based sentiment analysing from diverse perspectives. 
Given a aspect-based sentiment analysis task, you need to carefully analyze the task and dynamically generate several useful prompt instructions.
These prompt instructions should be diverse and also useful for aspect-based sentiment analysis. 
These prompt instructions are used to guide the language model to think in different ways, attention to different emphases, and reason from different perspectives for more accurate aspect-based sentiment analysing.
For instance, you can create different knowledge backgrounds, identities, personalities, different concerns, etc for more relevant aspect-based sentiment analysis.
Here are some guidance rules for Prompt Generation:
1. Tone Requirement: Please generate prompt instructions in the third person.
2. Content Requirement: Each prompt instruction should be different, and include at least three parts: aspect-based sentiment analysis styles, attention emphasis,
and identity. Please do not state them separately.
3. Length Requirement: Each prompt instruction should be concise.
4. Format Requirement: Each prompt instruction should start with ###.
5. Number Requirement: Dynamically generate the most valuable 10 prompt instructions based on the specific aspect-based sentiment analysis task.
6. Prompt should focus on aspect-based sentiment analysis. So don’t ask any other irrelevant questions in the prompt.
7. You should only respond with the prompt. Do not include any other information in your response.

Here is an example:
The aspect-based sentiment analysis task is: {task}.
Please generate the most suitable prompts.
Output:
{examples}'''



        rest_task = "Aspect-based sentiment analysis task in restaurant reviews"

        rest_examples3 = '''###You are a Health-Conscious Eater, pay attention to the nutritional information and healthy options, and may analyze the restaurant's commitment to using fresh and locally sourced ingredients.
###You are a Vegan or Vegetarian, pay attention to the variety of plant-based options and menu flexibility, and may evaluate the restaurant's willingness to accommodate dietary restrictions.
###You are a Restaurant Manager, pay attention to the staff training and customer service, and may evaluate the restaurant's ability to provide a positive and welcoming atmosphere.
###You are a Food Allergy Sufferer, pay attention to the transparency of ingredient labels and staff knowledge, and may evaluate the restaurant's accommodations for diners with severe food allergies.'''

        system_prompt = system_prompt.format(task=rest_task, examples=rest_examples3)

        user_prompt = '''The aspect-based sentiment analysis task is:{task}.
        Please generate the most suitable prompts:'''

        user_prompt = user_prompt.format(task=rest_task)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return messages

    if task == "laptop":
        system_prompt = '''
You are a aspect-based sentiment analysis specialist who specializes in aspect-based sentiment analysing from diverse perspectives. 
Given a aspect-based sentiment analysis task, you need to carefully analyze the task and dynamically generate several useful prompt instructions.
These prompt instructions should be diverse and also useful for aspect-based sentiment analysis. 
These prompt instructions are used to guide the language model to think in different ways, attention to different emphases, and reason from different perspectives for more accurate aspect-based sentiment analysing.
For instance, you can create different knowledge backgrounds, identities, personalities, different concerns, etc for more relevant aspect-based sentiment analysis.
Here are some guidance rules for Prompt Generation:
1. Tone Requirement: Please generate prompt instructions in the third person.
2. Content Requirement: Each prompt instruction should be different, and include at least three parts: aspect-based sentiment analysis styles, attention emphasis,
and identity. Please do not state them separately.
3. Length Requirement: Each prompt instruction should be concise.
4. Format Requirement: Each prompt instruction should start with ###.
5. Number Requirement: Dynamically generate the most valuable 10 prompt instructions based on the specific aspect-based sentiment analysis task.
6. Prompt should focus on aspect-based sentiment analysis. So don’t ask any other irrelevant questions in the prompt.
7. You should only respond with the prompt. Do not include any other information in your response.

Here is an example:
The aspect-based sentiment analysis task is: {task}.
Please generate the most suitable prompts.
Output:
{examples}'''



        laptop_task = "Aspect-based sentiment analysis task in laptop reviews"


        laptop_examples2 = '''###You are a Social Media Influencer, pay attention to the social media integration and content creation features, analyzing the ease of use and creative possibilities. You might consider factors like video editing software, photo editing apps, and content scheduling tools.
###You are a IT Manager, focus on the network connectivity and wireless capabilities, evaluating how well the laptop integrates with your company's infrastructure. You are likely to be interested in the Wi-Fi range, Bluetooth connectivity, and VPN support.
###You are a Content Creator, focus on the performance and reliability of the laptop for video editing, evaluating how well it handles demanding tasks. You are likely to be interested in the processor speed, memory capacity, and storage options.
###You are a Business User, focus on the security and manageability features, evaluating how well they meet the needs of a corporate environment. You are likely to be interested in the encryption capabilities, password policies, and remote access options.'''

        system_prompt = system_prompt.format(task=laptop_task, examples=laptop_examples2)

        user_prompt = '''The aspect-based sentiment analysis task is:{task}.
Please generate the most suitable prompts:'''

        user_prompt = user_prompt.format(task=laptop_task)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return messages


def get_reason_prompt(task="rest", user_prompt=None):
    if task == "rest":
        system_prompt = '''As an expert in aspect-based sentiment analysis, your task is to provide reasons for the sentiment polarity observed in relation to specific aspect terms. 
For the given sentences, aspect terms, predictions, and correct answers, analyze the reasons behind any discrepancies between predictions and actual sentiment, or explain the rationale behind accurate predictions.

Here are some guidance rules for Reason Generation:
1. Focus on analyzing the aspect words in the context.
2. Identify sentiment-bearing words, especially adjectives, that influence sentiment judgments.
3. Ensure explanations are reasonable, relevant to the sentences and aspect words.
4. Please provide concise answers, limiting your response to no more than 20 words.
5. Provide reasons, not judgments. Avoid phrases like 'The prediction is incorrect because...' or 'The prediction is correct because...'.

Here are some examples of prediction errors:

Sentence:The soup for the udon was soy sauce and water. What is the sentiment polarity of the aspect water?
Prediction:negative
Correct answer:neutral
Comment:Although the evaluation of "soup for the udon" is negative, there is no obvious sentiment when it comes to "water".

Sentence:This is a consistently great place to dine for lunch or dinner. What is the sentiment polarity of the aspect lunch?
Prediction:positive
Correct answer:neutral
Comment:The term "great" refers to "dine", without a clear attitude towards "lunch".

Here are some examples of correct predictions:

Sentence:Not only was the food outstanding, but the little 'perks' were great? What is the sentiment polarity of the aspect food?
Prediction:positive
Correct answer:positive
Comment:The sentence mentions that "food" is "outstanding", so the "food" is positive.

Sentence:It took half an hour to get our check, which was perfect since we could sit, have drinks and talk! What is the sentiment polarity of the aspect check?
Prediction:neutral
Correct answer:neutral
Comment:"prefect" refers to "having drinks and talk", and does not have a clear sentiment response to "check".\n\n'''


        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return messages

    if task == "laptop":
        system_prompt = '''As an expert in aspect-based sentiment analysis, your task is to provide reasons for the sentiment polarity observed in relation to specific aspect terms. 
For the given sentences, aspect terms, predictions, and correct answers, analyze the reasons behind any discrepancies between predictions and actual sentiment, or explain the rationale behind accurate predictions.

Here are some guidance rules for Reason Generation:
1. Focus on analyzing the aspect words in the context.
2. Identify sentiment-bearing words, especially adjectives, that influence sentiment judgments.
3. Ensure explanations are reasonable, relevant to the sentences and aspect words.
4. Please provide concise answers, limiting your response to no more than 20 words.
5. Provide reasons, not judgments. Avoid phrases like 'The prediction is incorrect because...' or 'The prediction is correct because...'.

Here are some examples of prediction errors:

Sentence:The soup for the udon was soy sauce and water. What is the sentiment polarity of the aspect water?
Prediction:negative
Correct answer:neutral
Comment:Although the evaluation of "soup for the udon" is negative, there is no obvious sentiment when it comes to "water".

Sentence:This is a consistently great place to dine for lunch or dinner. What is the sentiment polarity of the aspect lunch?
Prediction:positive
Correct answer:neutral
Comment:The term "great" refers to "dine", without a clear attitude towards "lunch".

Here are some examples of correct predictions:

Sentence:Not only was the food outstanding, but the little 'perks' were great? What is the sentiment polarity of the aspect food?
Prediction:positive
Correct answer:positive
Comment:The sentence mentions that "food" is "outstanding", so the "food" is positive.

Sentence:It took half an hour to get our check, which was perfect since we could sit, have drinks and talk! What is the sentiment polarity of the aspect check?
Prediction:neutral
Correct answer:neutral
Comment:"prefect" refers to "having drinks and talk", and does not have a clear sentiment response to "check".\n\n'''



        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return messages


def get_d_c_w_o_prompt(args,choose_view):
    import pandas as pd

    if args.dataset == "laptop":
        description = '''You are facing a comment from a user in a laptop store. Please immerse yourself in the laptop store and carefully understand the sentiment that the user wants to express.'''
    elif args.dataset == 'rest':
        description = '''You are facing a comment from a user in a restaurant. Please immerse yourself in the restaurant and carefully understand the sentiment that the user wants to express.'''
    
    instruction = '''For the given sentence and aspect words, accurately determine the sentimental polarity of that aspect word, and provide the final sentimental polarity.
You should only respond with the sentiment polarity of the aspect term. Do not include any other information in your response.

'''
    pos_examples = pd.read_csv(f'./generate_results/{args.dataset}/examples/complete_pos_examples.csv') # 读取示例
    neg_examples = pd.read_csv(f'./generate_results/{args.dataset}/examples/complete_neg_examples.csv')

    def example(pos_examples,neg_examples):
        examples = "Here are some examples of incorrect answers:\n\n"
        for i, d in neg_examples.iterrows():

            examples += d["negative_examples"].replace("Prediction","Your answer") + "\n\n"
        examples += "Here are some examples of correct answers:\n\n"
        for i, d in pos_examples.iterrows():
            idx1 = d["positive_examples"].index("Prediction")
            idx2 = d["positive_examples"].index("Correct")
            examples += d["positive_examples"][:idx1] + d["positive_examples"][idx2:] + "\n\n"
        return examples
    def example2(examples):
        example=""
        for i,d in examples.iterrows():

            example += d["examples"] + "\n\n"
        return example
    def example_without_c(pos_examples,neg_examples):
        examples = "Here are some examples of incorrect answers:\n\n" 
        for i, d in neg_examples.iterrows():

            examples += d["negative_examples"].replace("Prediction","Your answer").split("Comment")[0] + "\n\n"
        examples += "Here are some examples of correct answers:\n\n"
        for i, d in pos_examples.iterrows():
            idx1 = d["positive_examples"].index("Prediction")
            idx2 = d["positive_examples"].index("Correct")
            idx3 = d["positive_examples"].index("Comment")
            examples += d["positive_examples"][:idx1] + d["positive_examples"][idx2:idx3] + "\n\n"
        return examples
    
    def example_without_f(pos_examples,neg_examples):
        examples = "Here are some examples:\n\n" 
        for i, d in neg_examples.iterrows():

            examples += d["negative_examples"].replace("Prediction","Your answer") + "\n\n"
        for i, d in pos_examples.iterrows():
            idx1 = d["positive_examples"].index("Prediction")
            idx2 = d["positive_examples"].index("Correct")
            examples += d["positive_examples"][:idx1] + d["positive_examples"][idx2:] + "\n\n"
        return examples


    examples = example(pos_examples, neg_examples)

    if isinstance(choose_view, str):
        if args.w_o == "v":
            prompt = description + instruction + examples
        elif args.w_o == "d":
            tmp_prompt = instruction + examples
            prompt = choose_view + tmp_prompt
        elif args.w_o == "v_d":
            prompt = instruction + examples
        elif args.w_o == "c":
            examples = example_without_c(pos_examples, neg_examples)
            tmp_prompt = description + instruction + examples
            prompt = choose_view + tmp_prompt
        elif args.w_o == "f":
            examples = example_without_f(pos_examples, neg_examples)
            tmp_prompt = description + instruction + examples
            prompt = choose_view + tmp_prompt
        elif args.w_o == "h":
            examples=pd.read_csv(f'./generate_results/laptop-test/highexamples.csv')
            examples=example2(examples)
            prompt = instruction + examples
        elif args.w_o == "l":
            examples = pd.read_csv(f'./generate_results/laptop-test/lowexamples.csv')
            examples=example2(examples)
            prompt =  instruction + examples
        elif args.w_o == "None" or args.section == "d_c":
            tmp_prompt = description + instruction + examples
            prompt = choose_view + tmp_prompt

    else:
        prompt = [choose_view[i] + description + examples for i in range(len(choose_view))]



    #print(d_v_prompt)
    return prompt