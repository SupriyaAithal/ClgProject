"""
Curated built-in few-shot examples per prompt template.

These are structured Q/A pairs that we can display in the UI and optionally
append to / replace with user-provided examples.

Note: This registry is intentionally separate from the prose "Example:" blocks
embedded in prompt strings.
"""

from __future__ import annotations

from typing import Dict, List


Example = Dict[str, str]  # {"question": "...", "answer": "..."}


EVAL_BUILTIN_FEWSHOT: Dict[str, List[Example]] = {
    # Baseline answer prompt: simple formatting example
    "baseline_answer": [
        {
            "question": "What are the main symptoms of a disease?",
            "answer": '{"answer":"No Answer"}',
        },
    ],
    # Context answer prompt: show citation behavior
    "context_answer": [
        {
            "question": "What is the recommended treatment?",
            "answer": '{"answer":"No Answer"}',
        },
    ],
    # Scoring prompts: capture the intent of the embedded examples as structured Q/A.
    "answer_relevancy": [
        {
            "question": (
                "query: Discuss the speech quality of the Electronic Speech Aid and its readiness for use?\n"
                "llm_truth: The speech quality is described as artificially, chopped, and robotic. It is always ready for use.\n"
                "llm_answer: The speech quality of the Electronic Speech Aid is described as artificially, chopped, and robotic, "
                "and it is available immediately until within Days"
            ),
            "answer": '{"answer_relevancy_score":8,"reasoning":"The answer is close to the ground truth with minor wording differences."}',
        },
        {
            "question": (
                "query: What is the purpose of evaluating the dissection of level IIB in neck dissections?\n"
                "llm_truth: To determine if it can be safely omitted in the N0 neck to decrease postoperative shoulder syndrome.\n"
                "llm_answer: The purpose is not explicitly mentioned in the provided contexts. It references selective and radical neck dissection, "
                "and infers level IIB is included, but does not state the specific purpose."
            ),
            "answer": '{"answer_relevancy_score":6,"reasoning":"Not very similar to the ground truth, but attempts an inference from context."}',
        },
    ],
    "faithfulness": [
        {
            "question": (
                "query: Discuss the speech quality of the Electronic Speech Aid and its readiness for use.\n"
                "retrieved_context: ["
                "\"The first method listed is the Electronic Speech Aid.\", "
                "\"The Electronic Speech Aid is available immediately until within Days.\", "
                "\"The speech quality of the Electronic Speech Aid is described as artificially, chopped, and robotic.\""
                "]\n"
                "llm_answer: The speech quality is described as artificially, chopped, and robotic, and it is available immediately until within Days"
            ),
            "answer": '{"faithfulness_score":10,"reasoning":"All claims are directly supported by the retrieved contexts."}',
        },
        {
            "question": (
                "query: Discuss the speech quality of the Electronic Speech Aid and its readiness for use.\n"
                "retrieved_context: ["
                "\"The TNM designation features 'T3, N0, M0'.\", "
                "\"Table 6 defines TNM Stage I.\", "
                "\"For Stage I, the TNM classification is specified as T1, N0, M0.\""
                "]\n"
                "llm_answer: The primary goal of the Oncology Guideline Program's methodology is to enhance patient outcomes in a sensitive area of oncology"
            ),
            "answer": '{"faithfulness_score":1,"reasoning":"The answer is not grounded in any of the provided contexts."}',
        },
    ],
    "precision_score": [
        {
            "question": (
                "query: Discuss the speech quality of the Electronic Speech Aid and its readiness for use.\n"
                "retrieved_context: ["
                "\"The first method listed is the Electronic Speech Aid.\", "
                "\"The Electronic Speech Aid is available immediately until within Days.\", "
                "\"The speech quality of the Electronic Speech Aid is described as artificially, chopped, and robotic.\""
                "]"
            ),
            "answer": (
                '[{"score":6,"reasoning":"Mentions the Electronic Speech Aid but not the full answer."},'
                '{"score":10,"reasoning":"Directly answers readiness for use."},'
                '{"score":10,"reasoning":"Directly answers speech quality."}]'
            ),
        },
    ],
    "query_expansion": [],
    "hyde_expansion": [],
    "faithfulness_statements_generator": [
        {
            "question": (
                "given_question: What are the treatment options for HCC?\n"
                "given_answer: Treatment includes radiation therapy and chemotherapy, which are often combined. "
                "Therapy may also include surgical interventions."
            ),
            "answer": (
                "{\n"
                '  "extracted_statement": [\n'
                '    "Treatment includes radiation therapy",\n'
                '    "Treatment includes chemotherapy",\n'
                '    "Radiation therapy and chemotherapy are often combined",\n'
                '    "Therapy may include surgical interventions"\n'
                "  ]\n"
                "}"
            ),
        }
    ],
    "faithfulness_statements_verification": [
        {
            "question": (
                "given_contexts:\n"
                "- Radiation therapy is a standard treatment.\n"
                "- Chemotherapy is frequently used.\n"
                "\n"
                "given_statements:\n"
                "- Treatment includes radiation therapy\n"
                "- Treatment includes immunotherapy"
            ),
            "answer": (
                "[\n"
                '  {\n'
                '    "statement": "Treatment includes radiation therapy",\n'
                '    "verdict": "yes",\n'
                '    "reason": "Supported by the first context."\n'
                "  },\n"
                '  {\n'
                '    "statement": "Treatment includes immunotherapy",\n'
                '    "verdict": "no",\n'
                '    "reason": "Not mentioned in the provided contexts."\n'
                "  }\n"
                "]"
            ),
        }
    ],
}


# Synthetic dataset generation few-shot examples (kept empty by default).
SYNTH_BUILTIN_FEWSHOT: List[Example] = []

