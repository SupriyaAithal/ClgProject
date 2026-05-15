"""
Bayesian Network Construction Prompts

This module contains prompts specific to Bayesian Network construction,
including variable elicitation, state generation, relationship extraction,
and formatting for medical knowledge graph building.
"""

from langchain_core.prompts import ChatPromptTemplate

# Variable Elicitation Prompts
ELICITATION_PROMPT = ChatPromptTemplate.from_template("""
Given list of reference, extract meaningful {medical_idiom} variables that contribute to the development of laryngeal cancer?
1. {medical_idiom} are {idiom_description}
2. Meaningful means the medical idioms have strong relationship with the disease and the description above.
3 Format your output as a JSON file like the example below:


output = [
    {{
        "variable 1": {{
            "description": "short description"
        }},
        "variable 2": {{
            "description": "short description"
        }}
    }}
]

Take a deep breath and reconsider your chain of thoughts.
""")

GOING_FURTHER_OR_NOT_PROMPT = ChatPromptTemplate.from_template("""
Given a list of context, determine which term will be critical or feasible in practice to classify further for correct decision treatment of laryngeal cancer disease?
1. If all term already granular and would be impractical to classify further, then output none.
2. Format output in JSON file as example below:

Given context: {given_context}

output = {{
    which_to_classify: [
        {{
            "term": "the term"
            "reason" : "short reason",
        }},
    ]
}}

output if none = {{
    which_to_classify: "none"
}}
]
""")

STATE_ELICITATION_PROMPT = ChatPromptTemplate.from_template("""
For "{term}" generate several classification of state or condition to help construct precise diagnosis of laryngeal cancer?
1. Do not expand your context beyond the given term.
2. format your output as JSON example below:

output = [
    {{
        "variable 1": ["state 1", "state 2"]
    }},
    {{
        "variable 2": ["state 1", "state 2"]
    }}
]
""")

REDUNDANCY_FILTER_PROMPT = ChatPromptTemplate.from_template("""
Given main and reference json file, remove the redundancy from the main JSON file by comparing with the reference.
1. Compare the concept in name variable. If it has similar concept then filter it.
2. Do not output any program code.

main JSON file = {main_json_file}

reference JSON file = {reference_json_file}

output = [
    {{
        "variable": [
            {{
                "name": "variable 1",
                "desc": "short description"
            }},
            {{
                "name": "variable 2",
                "desc": "short description"
            }}
        ]
    }}
]
""")

# Formatting Prompts for BN Construction
FORMATTING_FOR_EXTRACTION = ChatPromptTemplate.from_template("""
Use only the provided context to answer and construct its description.
1. If there is no answer output no answer.
2. If description available from the context then put label referring to the [chunk_id] given by the context.
3. If no description can be made from the context then creatively expand it by giving sign [llm].
4. Format your output as JSON format like example below:

Example:
Question: Are there any other known risk factors for laryngeal cancer?
Answer: Other risk factors of laryngeal cancer include smoking, alcohol consumption, opium use, infections with HPV and EBV viruses, and occupational exposure such as being a miner, tailor, blacksmith and toolmaker, painter, bricklayer and carpenter, and transport equipment operator. Additionally, gastro-esophageal reflux can contribute to chronic laryngitis which may lead to laryngeal cancer.
Contexts: ["chunk_id": 402, "content": "chunk content", "chunk_id": 913, "content":"chunk content"]
Output: {{
    'Smoking': 'Tobacco smoking is a significant risk factor for laryngeal cancer, with a strong dose-response relationship. [llm]',
    'Alcohol Consumption': 'Excessive alcohol consumption increases the risk of laryngeal cancer, particularly when combined with smoking. [llm]',
    'Opium':'The consumption of opium has been implicated in the initiation of cancers in the lip and oral cavity. [913]',
    'HPV Virus':'HPV infection, particularly HPV-16, has been implicated in the development of laryngeal cancer, especially in younger patients. [913]',
    'EBV Virus':'Epstein–Barr virus (EBV) involvement in the pathogenesis of laryngeal squamous cell carcinoma (LSCC) [402]',
    'Occupational Exposure':'Exposure to certain occupational hazards, such as asbestos, wood dust, or heavy metals, may increase the risk of laryngeal cancer.[llm]',
    'Gastroesophageal Reflux': 'GERD has been linked to an increased risk of laryngeal cancer, possibly due to chronic inflammation and acid reflux.[llm]',
}}

Question: {given_question}
Contexts: {contexts}
Output:
""")

FORMATTING_FOR_RELATIONSHIP = ChatPromptTemplate.from_template("""
Use the given context to generate possible meaningful relationship between parent (cause) variable and child (effect) variable for medical bayesian network.
If no relationship can be elicited, then output none.
Format your output as JSON like example below:
    output = [
        {{ "relationship type": "short reasoning / description" }}
    ]

    Example:
    Contexts: ["chunk_id": 402, "content": "chunk content", "chunk_id": 913, "content":"chunk content"]
    Parent: Tumor Size
    Parent Description: Primary tumor size, ranging from T0 (no evidence) to T4 (large tumor with significant invasion)
    Child: Poor Nutrition
    Child Description: A diet lacking essential nutrients, such as fruits and vegetables, may increase the risk of laryngeal cancer.

    output = [
        {{ "direct cause-effect": "As tumor size increases, it can physically obstruct the throat or cause pain while swallowing, leading to difficulties in eating and, subsequently, poor nutrition. [402]"}},
        {{ "reverse causality": "Poor nutrition may contribute to the development and progression of laryngeal cancer, which, in turn, affects tumor size. However, this relationship flows from poor nutrition to tumor size, not the other way around.[903]"}},
        {{ "indirect association": "Tumor size might be indirectly linked to poor nutrition through factors such as treatment side effects (e.g., chemotherapy or radiation), which could suppress appetite or make it difficult to consume nutrients.[402]"}}
    ]

    Contexts: {contexts}
    {given_question}
""")

# Answer Sufficiency and Validation Prompts
IS_ANSWER_SUFFICIENT_PROMPT = ChatPromptTemplate.from_template("""
Your task is to judge whether an answer sufficient considering the question.
    1. Take a deep breath and think step-by-step
    2. If yes then output yes with short reasoning
    3. If no, then output no, with short reasoning, and generate questions to help retrieve relevant new contexts in order to satisfy the answer.
    4. Format your answer in JSON: {{"is_sufficient":"no", "reason":"short_reasoning", "questions":["question 1", "question 2"]}}

    Question: {given_question}
    Answer: {llm_answer}
    Output:
""")

# External Data Source Prompts
CONVERT_QUESTION_TO_ADVANCED_PUBMED_SEARCH = ChatPromptTemplate.from_template("""
Act as an expert in creating pubmed advanced search keyword. Given questions and your task is to construct effective keyword using advanced search of pubmed.
Take a deep breath and think step-by-step then format your output as JSON format like example below.

Example:
Question: what are significant comorbidities of laryngeal cancer?
Output: {{ 'pubmed_advanced_query': '(laryngeal neoplasms[MeSH] OR laryngeal cancer[tiab] OR laryngeal carcinoma[tiab]) AND (comorbidity[MeSH] OR comorbidit*[tiab] OR co-existing condition*[tiab] OR "co-morbidit*"[tiab] OR associated condition*[tiab])' }}

Question: What are the demographic, environmental, and genetic factors that can increase the likelihood of developing laryngeal cancer?
Output: {{ 'pubmed_advanced_query': '(laryngeal neoplasms[MeSH] OR laryngeal cancer[tiab] OR laryngeal carcinoma[tiab]) AND ((demograph*[tiab] OR "age factors"[MeSH] OR "sex factors"[MeSH] OR socioeconomic factors[MeSH] OR race[tiab] OR ethnic*[tiab]) OR (environmental exposure[MeSH] OR environment*[tiab] OR occupational exposure[MeSH] OR air pollution[MeSH]) OR (genetic predisposition to disease[MeSH] OR gene*[tiab] OR mutation[tiab] OR genetic factor*[tiab]))'}}

Question: {given_question}
Output:
""")

FORMAT_ANSWER_WITH_DESCRIPTION_PROMPT = ChatPromptTemplate.from_template("""
Act as an expert in generating description to help construct precise bayesian network in medical domain. You will be question and the answer, your task is to extract the medical noun and give medical description from the answer by considering the question. Format your output as JSON format like example below:

Example:
Question: Are there any other known risk factors for laryngeal cancer?
Answer: Other risk factors of laryngeal cancer include smoking, alcohol consumption, opium use, infections with HPV and EBV viruses, and occupational exposure such as being a miner, tailor, blacksmith and toolmaker, painter, bricklayer and carpenter, and transport equipment operator. Additionally, gastro-esophageal reflux can contribute to chronic laryngitis which may lead to laryngeal cancer.
Output: {{
    'Smoking': 'Tobacco smoking is a significant risk factor for laryngeal cancer, with a strong dose-response relationship.',
    'Alcohol_Consumption': 'Excessive alcohol consumption increases the risk of laryngeal cancer, particularly when combined with smoking.',
    'Opium':'The consumption of opium has been implicated in the initiation of cancers in the lip and oral cavity.',
    'HPV_Virus':'HPV infection, particularly HPV-16, has been implicated in the development of laryngeal cancer, especially in younger patients.',
    'EBV_Virus':'Epstein–Barr virus (EBV) involvement in the pathogenesis of laryngeal squamous cell carcinoma (LSCC)',
    'Occupational_Exposure':'Exposure to certain occupational hazards, such as asbestos, wood dust, or heavy metals, may increase the risk of laryngeal cancer.',
    'Gastroesophageal_Reflux': 'GERD has been linked to an increased risk of laryngeal cancer, possibly due to chronic inflammation and acid reflux.',
}}

Question: {given_question}
Answer: {answer}
Output:
""")
