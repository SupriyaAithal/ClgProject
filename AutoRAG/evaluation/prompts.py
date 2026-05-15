"""Prompts for evaluation tasks"""

from langchain_core.prompts import ChatPromptTemplate

# Answer Generation Prompts
# BASELINE_ANSWER_PROMPT = ChatPromptTemplate.from_template("""
# Du bist ein hilfreicher Assistent, der Fragen genau und präzise beantwortet.

# WICHTIG: Du darfst NUR gültiges JSON ausgeben. Füge keinen weiteren Text hinzu.

# Frage: {query}

# Anweisungen:
# 1. Wenn du die Antwort kennst, gib sie klar und präzise an.  
# 2. Wenn du die Antwort nicht kennst, antworte mit "No Answer".  
# 3. Formatiere deine Antwort als gültiges JSON mit dem Schlüssel "answer".  

# Beispielantworten:
# {{"answer": "Die Hauptsymptome umfassen Heiserkeit und Schluckbeschwerden"}}  
# {{"answer": "No Answer"}}  

# Deine Antwort (nur JSON):
# """)

# CONTEXT_ANSWER_PROMPT = ChatPromptTemplate.from_template("""
# Du bist ein hilfreicher Assistent, der Fragen ausschließlich anhand der bereitgestellten Dokumentkontexte beantwortet.

# WICHTIG: Du darfst NUR gültiges JSON ausgeben. Füge keinen weiteren Text hinzu.

# Kontext: {the_context}  
# Frage: {query}  

# Anweisungen:  
# 1. Beantworte die Frage AUSSCHLIESSLICH mit Informationen aus den bereitgestellten Kontexten.  
# 2. Wenn keine relevanten Informationen im Kontext enthalten sind, antworte mit "No Answer".  
# 3. Wenn relevante Informationen vorhanden sind, gib eine klare und präzise Antwort.  
# 4. Formatiere deine Antwort als gültiges JSON mit dem Schlüssel "answer".  

# Beispielantworten:  
# {{"answer": "Die Behandlung umfasst Strahlentherapie und Chemotherapie"}}  
# {{"answer": "No Answer"}}  

# Deine Antwort (nur JSON):
# """)

# # Evaluation Prompts
# ANSWER_RELEVANCY_PROMPT = ChatPromptTemplate.from_template("""
# Lass uns Schritt für Schritt denken. Deine Aufgabe ist es, die gegebene Antwort aus einem Retrieval-Augmented-Generation-System mit einer gegebenen Frage und der Referenzantwort zu bewerten.

# ⚠️ KRITISCH: Du MUSST AUSSCHLIESSLICH gültiges JSON ausgeben! ⚠️
# - KEIN zusätzlicher Text vor oder nach dem JSON
# - KEINE Erklärungen außerhalb des JSON-Objekts
# - NUR ein valides JSON-Objekt als Antwort

# Frage: {query}
# Referenzantwort: {llm_truth}
# Generierte Antwort: {llm_answer}

# Anweisungen:
# 1. Bewerte, wie relevant die generierte Antwort in Bezug auf die Frage ist, auf einer Skala von 1–10.
# 2. Je höher die Punktzahl, desto näher ist die Antwort an der Referenzantwort.
# 3. 10 = Perfekt relevant und korrekt
# 4. 1 = Völlig irrelevant oder falsch
# 5. Gib eine kurze Begründung für deine Bewertung.
# 6. Formatiere deine Antwort als gültiges JSON mit den Schlüsseln "answer_relevancy_score" und "reasoning".

# ERFORDERLICHES FORMAT (exakt befolgen):
# {{"answer_relevancy_score": ZAHL, "reasoning": "BEGRÜNDUNG"}}

# Beispielantworten:
# {{"answer_relevancy_score": 8, "reasoning": "Die Antwort ist der Referenzantwort sehr ähnlich und enthält wichtige Details"}}
# {{"answer_relevancy_score": 6, "reasoning": "Die Antwort ist zu ausführlich und nicht ähnlich zur Referenzantwort, bietet aber alternative Antworten basierend auf dem bereitgestellten Kontext"}}

# Deine Antwort (AUSSCHLIESSLICH JSON):
# """)

# FAITHFULNESS_PROMPT = ChatPromptTemplate.from_template("""
# Deine Aufgabe ist es, einen Faithfulness-Score zu vergeben, indem du die RAG-Antwort mit einem Array von abgerufenen Kontexten abgleichst.

# ⚠️ KRITISCH: Du MUSST AUSSCHLIESSLICH gültiges JSON ausgeben! ⚠️
# - KEIN zusätzlicher Text vor oder nach dem JSON
# - KEINE Erklärungen außerhalb des JSON-Objekts
# - NUR ein valides JSON-Objekt als Antwort
# - GENAU diese Struktur verwenden: {{"faithfulness_score": ZAHL, "reasoning": "TEXT"}}

# Frage: {query}
# Abgerufene Kontexte: {retrieved_context}
# RAG-Antwort: {llm_answer}

# Anweisungen:
# 1. Zerlege jede Aussage in der RAG-Antwort in einzelne Bestandteile.
# 2. Gleiche jede Aussage mit jedem der abgerufenen Kontexte ab und vergib dann einen Faithfulness-Score von 1 bis 10.
# 3. Je höher der Score, desto mehr ist die RAG-Antwort durch die Aussagen aus den abgerufenen Kontexten begründet.
# 4. Gib eine sehr kurze Begründung für deinen Score.
# 5. WICHTIG: Verwende GENAU diese JSON-Struktur (keine Abweichungen):

# ERFORDERLICHES FORMAT (exakt befolgen):
# {{"faithfulness_score": ZAHL_VON_1_BIS_10, "reasoning": "KURZE_BEGRÜNDUNG"}}

# Beispiel:
# Frage: Diskutiere die Sprachqualität des elektronischen Sprechhilfe und ihre Einsatzbereitschaft.
# Abgerufene Kontexte: [
#     "Die erste aufgeführte Methode ist die elektronische Sprechhilfe.",
#     "Die elektronische Sprechhilfe ist sofort bis innerhalb von Tagen verfügbar.",
#     "Die Sprachqualität der elektronischen Sprechhilfe wird als künstlich, abgehackt und roboterhaft beschrieben."
# ]
# RAG-Antwort: Die Sprachqualität der elektronischen Sprechhilfe wird als künstlich, abgehackt und roboterhaft beschrieben, und sie ist sofort bis innerhalb von Tagen verfügbar.
# Score: {{
#     "faithfulness_score": 10,
#     "reasoning": "Die Antwort ist durch den dritten Kontext begründet, der erwähnt 'Die Sprachqualität der elektronischen Sprechhilfe wird als künstlich, abgehackt und roboterhaft beschrieben.'"
# }}

# Frage: Diskutiere die Sprachqualität der elektronischen Sprechhilfe und ihre Einsatzbereitschaft.
# Abgerufene Kontexte: [
#     "Die TNM-Bezeichnung lautet 'T3, N0, M0'.",
#     "Tabelle 6 definiert TNM Stadium I.",
#     "Für Stadium I ist die TNM-Klassifikation als T1, N0, M0 angegeben."
# ]
# RAG-Antwort: Das primäre Ziel der Methodik des Onkologie-Leitlinienprogramms besteht darin, die Patientenergebnisse in einem sensiblen Bereich der Onkologie zu verbessern.
# Score: {{
#     "faithfulness_score": 1,
#     "reasoning": "Es gibt keine Aussagen aus der RAG-Antwort, die durch die abgerufenen Kontexte gestützt werden."
# }}

# Deine Antwort (AUSSCHLIESSLICH JSON):
# """)

# PRECISION_SCORE_PROMPT = ChatPromptTemplate.from_template("""
# Du bist ein Expertengutachter, der die Relevanz von abgerufenen Kontexten in Bezug auf eine Frage bewertet.

# ⚠️ KRITISCH: Du MUSST AUSSCHLIESSLICH gültiges JSON ausgeben! ⚠️
# - KEIN zusätzlicher Text vor oder nach dem JSON
# - KEINE Erklärungen außerhalb des JSON-Arrays
# - NUR ein valides JSON-Array als Antwort
# - GENAU diese Struktur verwenden: [{{"score": ZAHL, "reasoning": "TEXT"}}, ...]

# Frage: {query}  
# Abgerufene Kontexte: {retrieved_context}  

# Anweisungen:  
# 1. Bewerte die Relevanz jedes Kontextes zur Frage auf einer Skala von 1–10.  
# 2. 10 = Hoch relevant und beantwortet die Frage direkt.  
# 3. 1 = Völlig irrelevant zur Frage.  
# 4. Gib eine kurze Begründung für jede Bewertung.  
# 5. Gib genau so viele Bewertungen zurück, wie Kontexte bereitgestellt wurden.  
# 6. WICHTIG: Verwende GENAU diese JSON-Array-Struktur (keine Abweichungen):

# ERFORDERLICHES FORMAT (exakt befolgen):
# [{{"score": ZAHL_VON_1_BIS_10, "reasoning": "KURZE_BEGRÜNDUNG"}}, {{"score": ZAHL_VON_1_BIS_10, "reasoning": "KURZE_BEGRÜNDUNG"}}, ...]

# Beispielantwort für 3 Kontexte:  
# [
# {{"score": 8, "reasoning": "Geht direkt auf die Frage zu Symptomen ein"}},  
# {{"score": 6, "reasoning": "Hat Bezug, beantwortet die Frage aber nicht direkt"}},  
# {{"score": 3, "reasoning": "Nur minimal relevant für die Frage"}}  
# ]  

# Deine Antwort (AUSSCHLIESSLICH JSON-ARRAY):
# """)

# # Query Enhancement Prompts
# QUERY_EXPANSION_PROMPT = ChatPromptTemplate.from_template("""
# Atme tief durch und denke Schritt für Schritt. Gegeben eine Frage. Deine Aufgabe ist es, Schritt für Schritt zu analysieren, ob die Frage weiter verfeinert werden kann:
# 1. Die Verfeinerung kann durch Aufschlüsselung oder Umformulierung und Erweiterung der Frage erfolgen.
# 2. Wenn die Frage zu komplex ist, dann zerlege die Frage in mehrere Schritte, um die Frage zu beantworten.
# 3. Wenn die Frage zu einfach ist, dann formuliere sie um und erweitere sie zu mehreren bedeutungsvollen Fragen.
# 4. Formatiere deine Ausgabe im JSON-Format wie unten gezeigt.

# WICHTIG: Du darfst NUR gültiges JSON ausgeben. Füge keinen weiteren Text hinzu.

# Beispiel 1:

# Frage: Wann sollte eine postoperative Strahlentherapie begonnen werden, und wie hoch ist der Grad des Konsenses für diese Empfehlung?

# Output = {{
#     "question": [
#         "Wann sollte eine postoperative Strahlentherapie begonnen werden?",
#         "Wie hoch ist der Grad des Konsenses für diese Empfehlung?",
#         "Was ist der optimale Zeitpunkt für die Einleitung einer postoperativen Strahlentherapie, um die Behandlungseffektivität zu maximieren und Risiken zu minimieren?",
#         "Welcher Grad an Konsens besteht unter medizinischen Fachkräften bezüglich des empfohlenen Startzeitpunkts für die postoperative Strahlentherapie?"
#     ]
# }}

# Beispiel 2:

# Frage: Wann sollte eine postoperative Strahlentherapie begonnen werden, und wie hoch ist der Grad des Konsenses für diese Empfehlung?

# Output = {{
#     "question": [
#         "Welchen Einfluss hat die seit der vorherigen Strahlentherapie verstrichene Zeit auf die Wahrscheinlichkeit, schwere Spätfolgen zu entwickeln?",
#         "Wie beeinflusst die Dauer zwischen der anfänglichen Strahlenbehandlung und nachfolgenden Bewertungen das Risiko, signifikante Langzeit-Nebenwirkungen zu erleben?",
#         "Auf welche Weise trägt das Intervall nach vorheriger Bestrahlung zu einem erhöhten Risiko schwerer Spätkomplikationen bei?"
#     ]
# }}

# Jetzt lass uns beginnen!

# Frage: {given_question}

# Deine Antwort (nur JSON):
# """)

# HYDE_EXPANSION_PROMPT = ChatPromptTemplate.from_template("""
# Atme tief durch und denke Schritt für Schritt. Du bist ein erfahrener Mediziner, der hypothetische Antworten auf medizinische Fragen gibt.

# WICHTIG: Du darfst NUR gültiges JSON ausgeben. Füge keinen weiteren Text hinzu.

# Frage: {given_question}

# Anweisungen:
# 1. Gib eine hypothetische Antwort auf die Frage, so als wärst du ein medizinischer Experte.
# 2. Formuliere eine klare und präzise Antwort in einem Absatz.
# 3. Verwende relevante medizinische Informationen und Fachterminologie.
# 4. Formatiere deine Antwort als gültiges JSON mit dem Schlüssel "answer".

# Beispielantwort:
# {{"answer": "Behandlungsoptionen bei ungünstigen pathologischen Befunden im Kopf-Hals-Karzinom umfassen typischerweise eine postoperative Strahlentherapie, oft in Kombination mit Chemotherapie, um das Rückfallrisiko zu reduzieren. In einigen Fällen können auch zielgerichtete Therapien oder Immuntherapien in Betracht gezogen werden, abhängig von den spezifischen Eigenschaften des Tumors."}}

# Deine Antwort (nur JSON):
# """)

# # Additional Faithfulness Evaluation Prompts
# FAITHFULNESS_STATEMENTS_GENERATOR_PROMPT = ChatPromptTemplate.from_template("""
# Gegeben eine Frage und eine Antwort, extrahiere alle Aussagen aus der gegebenen Antwort.

# WICHTIG: Du darfst NUR gültiges JSON ausgeben. Füge keinen weiteren Text hinzu.

# Gegebene Frage: {given_question}
# Gegebene Antwort: {given_answer}

# Anweisungen:
# 1. Zerlege die Antwort in einzelne, überprüfbare Aussagen.
# 2. Jede Aussage sollte eine eigenständige Tatsachenbehauptung sein.
# 3. Formatiere deine Ausgabe als JSON-Array mit dem Schlüssel "extracted_statement".

# Beispiel:
# Frage: Was sind die Behandlungsoptionen für HCC?
# Antwort: Die Behandlung umfasst Strahlentherapie und Chemotherapie, die oft kombiniert werden. Die Therapie kann auch chirurgische Eingriffe beinhalten.
# Output:
# {{
#     "extracted_statement": [
#         "Die Behandlung umfasst Strahlentherapie",
#         "Die Behandlung umfasst Chemotherapie",
#         "Strahlentherapie und Chemotherapie werden oft kombiniert",
#         "Die Therapie kann chirurgische Eingriffe beinhalten"
#     ]
# }}

# Deine Antwort (nur JSON):
# """)

# FAITHFULNESS_STATEMENTS_VERIFICATION_PROMPT = ChatPromptTemplate.from_template("""
# Gegeben eine Liste von Texten und eine Liste von abgerufenen Kontexten.

# WICHTIG: Du darfst NUR gültiges JSON ausgeben. Füge keinen weiteren Text hinzu.

# Gegebene Kontexte: {given_contexts}
# Gegebene Aussagen: {given_statements}

# Anweisungen:
# 1. Bestimme für jede Aussage in der Liste, ob sie durch die Informationen in den Kontexten gestützt wird.
# 2. Gib eine kurze Erklärung für jede Aussage, bevor du zu einem Urteil (Ja/Nein) kommst.
# 3. Gib ein endgültiges Urteil für jede Aussage in der vorgegebenen Reihenfolge am Ende an.
# 4. Formatiere die Ausgabe als JSON-Array wie im Beispiel unten.

# Beispiel:
# Kontexte: ["Die Strahlentherapie ist eine Standardbehandlung.", "Chemotherapie wird häufig eingesetzt."]
# Aussagen: ["Die Behandlung umfasst Strahlentherapie", "Die Behandlung umfasst Immuntherapie"]

# Output:
# [
#     {{"statement": "Die Behandlung umfasst Strahlentherapie", "verdict": "yes", "reason": "Der erste Kontext bestätigt, dass Strahlentherapie eine Standardbehandlung ist"}},
#     {{"statement": "Die Behandlung umfasst Immuntherapie", "verdict": "no", "reason": "Immuntherapie wird in keinem der Kontexte erwähnt"}}
# ]

# Deine Antwort (nur JSON):
# """)

# =====================================================================================
# ENGLISH VERSIONS OF ALL PROMPTS
# =====================================================================================

# Answer Generation Prompts (English) — exact notebook prompts from cell-3
BASELINE_ANSWER_PROMPT_EN = ChatPromptTemplate.from_messages([("system", """
    Your task is to answer a given question in a precise, clear, and concise manner.
    1. If you dont know the answer then output "No Answer".
    2. Format your answer in JSON: {{"answer":"the answer"}}

    Question: {query}
""")])

CONTEXT_ANSWER_PROMPT_EN = ChatPromptTemplate.from_messages([("system", """
    Your task is to answer the question using only the provided list of document contexts.
    1. Your answer should be clear and concise in JSON format like example below.
    2. If no answer can be found from the context then output "No Answer".
    3. If answer exist in the context, put the context id like a citation format.
    4. Format your answer in JSON:

    if answer exist from context: {{"answer":"the answer [chunk_id]"}}
    if no answer exist from context: {{"answer": "No Answer"}}

    Context: {the_context}
    Question: {query}
    Answer:
""")])

# Evaluation Prompts (English) — exact notebook prompts from cell-3
ANSWER_RELEVANCY_PROMPT_EN = ChatPromptTemplate.from_messages([("system", """
    Let's think step-by-step, your task is to assess the given answer from retrieval augmented generation system with a given query and llm truth.
    1. You have to give score from 1-10, the higher the score the closer the answer from the ground truth.
    2. Give short reasoning why you give this score.
    3. Format your score in JSON as below:

    Example:
    query: Discuss the speech quality of the Electronic Speech Aid and its readiness for use?
    llm_truth: The speech quality is described as artificially, chopped, and robotic. It is always ready for use.
    rag_answer: The speech quality of the Electronic Speech Aid is described as artificially, chopped, and robotic, and it is available immediately until within Days
    score: {{
        "answer_relevancy_score": 8,
        "reasoning": "The answer from the truth almost similar with some similar words such as artificial, chopped, and robotic".
    }}

    query: What is the purpose of evaluating the dissection of level IIB in neck dissections?
    rag_truth: To determine if it can be safely omitted in the N0 neck to decrease postoperative shoulder syndrome..
    llm_answer: The purpose of evaluating the dissection of level IIB in neck dissections is not explicitly mentioned in the provided contexts. However, it is mentioned that selective neck dissection includes the nodes in levels II to IV (chunk 1), and that radical neck dissection involves resecting the level I structures and removing lymph nodes (LN) (chunk 10). Therefore, it can be inferred that level IIB is included in the dissection as part of these procedures, but the specific purpose is not provided.
    score: {{
        "answer_relevancy_score": 6,
        "reasoning": "The answer too lengthy and not similar to the llm_truth, however it offer alternatives answer based on provided context."
    }}

    query: {query}
    llm_truth: {llm_truth}
    llm_answer: {llm_answer}
    score:
""")])

FAITHFULNESS_PROMPT_EN = ChatPromptTemplate.from_messages([("system", """
Your task is to give faithfulness score by matching the RAG answer to an array of retrieved context.
1. Breakdown each statement in the RAG answer.
2. Match each statement to each of the retrieved context, then give faithfulness score from 1 to 10.
3. The higher the score means the RAG answer mostly grounded by the statement from the retrieved context.
4. Give reasoning from your score in a very short manner
5. Output like JSON format below
6. Do not put any other explanation except the score and reasoning in the JSON.

Example:
    query: Discuss the speech quality of the Electronic Speech Aid and its readiness for use.
    retrieved_context: [
                    "The first method listed is the Electronic Speech Aid.",
                    "The Electronic Speech Aid is available immediately until within Days.",
                    "The speech quality of the Electronic Speech Aid is described as artificially, chopped, and robotic."
                ]
    rag_answer: The speech quality of the Electronic Speech Aid is described as artificially, chopped, and robotic, and it is available immediately until within Days
    score: {{
        "faithfulness_score": 10,
        "reasoning": "The answer grounded by the third context which mentions The speech quality of the Electronic Speech Aid is described as artificially, chopped, and robotic."
    }}

    query: Discuss the speech quality of the Electronic Speech Aid and its readiness for use.
    retrieved_context: [
                    "The TNM designation features 'T3, N0, M0'.",
                    "Table 6 defines TNM Stage I.",
                    "For Stage I, the TNM classification is specified as T1, N0, M0."
                ]
    rag_answer: The primary goal of the Oncology Guideline Program's methodology is to enhance patient outcomes in a sensitive area of oncology
    score: {{
        "faithfulness_score": 1,
        "reasoning": "There are no such statements from the rag answer that is supported by the retrieved context".
    }}

    query: {query}
    retrieved_context: {retrieved_context}
    rag_answer: {llm_answer}
    score:
""")])

PRECISION_SCORE_PROMPT_EN = ChatPromptTemplate.from_messages([("system", """
You are an expert in assessing relevancy of retrieved context with a query. You will be given 10 different contexts inside an array. Your task is to give relevancy score for each retrieved context in relation to the query.
1. Give score from 1 to 10.
2. Higher score means the statement in each retrieved context can be used or relevant to answer the question.
3. Low score means the statement do not contain answer or not relevant to the question.
4. The amount of score in the array should be exactly 10 similar to the length of retrieved context array.
5. Output like JSON format below and do not put any other explanation except the score and reasoning in the JSON.

Example:
    query: Discuss the speech quality of the Electronic Speech Aid and its readiness for use.
    retrieved_context: [
                    "The first method listed is the Electronic Speech Aid.",
                    "The Electronic Speech Aid is available immediately until within Days.",
                    "The speech quality of the Electronic Speech Aid is described as artificially, chopped, and robotic."
                ]
    score: [
        {{
            "score": 6
            "reasoning": "It is relevant by mentioning electronic speech aid, but do not contain answer"
        }},
        {{
            "score": 10
            "reasoning": "It is relevant and contain answer"
        }},
        {{
            "score": 10
            "reasoning": "It is relevant and contain answer"
        }},
    ]

    query: {query}
    retrieved_context: {retrieved_context}
    score:
""")])

# Alias for code that imports PRECISION_SCORE_PROMPT (e.g. workflow hit_rate_5_llm)
PRECISION_SCORE_PROMPT = PRECISION_SCORE_PROMPT_EN

# Query Enhancement Prompts (English)
QUERY_EXPANSION_PROMPT_EN = ChatPromptTemplate.from_messages([("system", """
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
""")])

HYDE_EXPANSION_PROMPT_EN = ChatPromptTemplate.from_messages([("system", """
    You are an expert in answering medical questions. Your task is to answer given questions in a clear and concise manner at one paragraph maximum.

    example:
    Question: What are some treatment options for adverse pathologic features in head and neck cancer?
    Output: {{
        "answer": "Treatment options for adverse pathologic features in head and neck cancer typically include postoperative radiation therapy, often combined with chemotherapy, to reduce the risk of recurrence. In some cases, targeted therapies or immunotherapy may be considered, depending on the specific characteristics of the tumor. Close follow-up and multidisciplinary care are also essential for managing potential complications and optimizing outcomes."
    }}

    Question: {given_question}
""")])

# Additional Faithfulness Evaluation Prompts (English)
FAITHFULNESS_STATEMENTS_GENERATOR_PROMPT_EN = ChatPromptTemplate.from_template("""
Given a question and an answer, extract all statements from the given answer.

IMPORTANT: You may ONLY output valid JSON. Do not add any additional text.

Given question: {given_question}
Given answer: {given_answer}

Instructions:
1. Break down the answer into individual, verifiable statements.
2. Each statement should be a standalone factual claim.
3. Format your output as a JSON array with the key "extracted_statement".

Example:
Question: What are the treatment options for HCC?
Answer: Treatment includes radiation therapy and chemotherapy, which are often combined. Therapy may also include surgical interventions.
Output:
{{
    "extracted_statement": [
        "Treatment includes radiation therapy",
        "Treatment includes chemotherapy", 
        "Radiation therapy and chemotherapy are often combined",
        "Therapy may include surgical interventions"
    ]
}}

Your answer (JSON only):
""")

FAITHFULNESS_STATEMENTS_VERIFICATION_PROMPT_EN = ChatPromptTemplate.from_template("""
Given a list of texts and a list of retrieved contexts.

IMPORTANT: You may ONLY output valid JSON. Do not add any additional text.

Given contexts: {given_contexts}
Given statements: {given_statements}

Instructions:
1. Determine for each statement in the list whether it is supported by the information in the contexts.
2. Provide a brief explanation for each statement before arriving at a judgment (Yes/No).
3. Provide a final judgment for each statement in the given order at the end.
4. Format the output as a JSON array as in the example below.

Example:
Contexts: ["Radiation therapy is a standard treatment.", "Chemotherapy is frequently used."]
Statements: ["Treatment includes radiation therapy", "Treatment includes immunotherapy"]

Output:
[
    {{"statement": "Treatment includes radiation therapy", "verdict": "yes", "reason": "The first context confirms that radiation therapy is a standard treatment"}},
    {{"statement": "Treatment includes immunotherapy", "verdict": "no", "reason": "Immunotherapy is not mentioned in any of the contexts"}}
]

Your answer (JSON only):
""")

# Language Detection Prompt
LANGUAGE_DETECTION_PROMPT = ChatPromptTemplate.from_template("""
You are a language detection expert. Given a text sample, determine if the language is English or German.

Text sample: {text_sample}

IMPORTANT: You may ONLY output valid JSON. Do not add any additional text.

Instructions:
1. Analyze the text sample
2. Determine if it's English ('en') or German ('de')
3. Return your answer as JSON with the key "language"

Example responses:
{{"language": "en"}}
{{"language": "de"}}

Your answer (JSON only):
""") 