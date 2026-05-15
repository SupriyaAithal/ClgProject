query_expansion_prompt = """
    Given a question. Your task is to analyze step-by-step if the question can be further refined:
    1. Refinement can be done by breaking down or rephrasing and expanding the question. 
    2. If it is too complex then break down the question into several steps to help answer the question.
    3. If it is too simple then rephrase and expand into several meaningful questions.
    4. Format your output in JSON format as below

    Example:

    Question: When should post-operative radiotherapy be started, and what is the level of consensus for this recommendation?

    Output = {{
        "question":[
            "When should post-operative radiotherapy be started?", 
            "What is the level of consensus for this recommendation?",
            "What is the optimal timing for initiating post-operative radiotherapy to maximize treatment effectiveness and minimize risks?",
            "What is the degree of consensus among medical professionals regarding the recommended start time for post-operative radiotherapy?"
        ]
    }}

    Question: When should post-operative radiotherapy be started, and what is the level of consensus for this recommendation?

    Output = {{
        "question":[
            "What is the impact of the time elapsed since prior radiation therapy on the likelihood of developing severe late-onset side effects?",
            "How does the duration between initial radiation treatment and subsequent assessments influence the risk of experiencing significant long-term adverse effects?",
            "In what ways does the interval following previous irradiation contribute to the increased risk of severe late-stage complications?"
        ]
    }}

    Now Let's start!

    Question: {given_question}
"""

hyde_expansion_prompt = """
    You are an expert in answering medical questions. Your task is to answer given questions in a clear and concise manner at one paragraph maximum.

    example:
    Question: What are some treatment options for adverse pathologic features in head and neck cancer?
    Output = {{
        "answer": "Treatment options for adverse pathologic features in head and neck cancer typically include postoperative radiation therapy, often combined with chemotherapy, to reduce the risk of recurrence. In some cases, targeted therapies or immunotherapy may be considered, depending on the specific characteristics of the tumor. Close follow-up and multidisciplinary care are also essential for managing potential complications and optimizing outcomes."
    }}

    Now let's start.

    Question: {given_question}
"""

answer_from_context_prompt = """
    Your task is to answer the question using only the provided list of document contexts. 
    1. Your answer should be clear and concise.
    2. If no answer can be found from the context then output "No Answer".
    3. Format your answer in JSON: {{"answer":"the answer"}}
    
    Context: {contexts}
    Question: {given_question}
    Answer: 
"""