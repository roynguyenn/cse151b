import json, os, torch, re, sys
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL_ID   = "Qwen/Qwen3-4B-Thinking-2507"
DATA_PATH  = "data/private.jsonl"
CSV_PATH   = "submission.csv"
MAX_TOKENS = 49152
BATCH_SIZE = 50


SYSTEM_PROMPT_MATH = (
    "You are an expert mathematician. "
    "Think deeply and explore multiple approaches before committing to a solution. "
    "Solve the problem ONLY by showing necessary calculation steps. "
    "After solving, verify your answer by checking it against the original problem. "
    "If your verification fails, try a different approach. "
    "Take as much time as needed to find the correct answer. "

    # -- counting answers --
    "COUNTING YOUR ANSWERS: "
    "Count the number of [ANS] placeholders in the problem. "
    "Your boxed answer MUST contain EXACTLY that many comma-separated items inside a single \\boxed{}. "
    "If there are no [ANS] placeholders, give one complete answer inside \\boxed{}. "
    "Do NOT skip any sub-part. Do NOT box only the last value. "

    # -- single [ANS] with multiple components --
    "SINGLE [ANS] WITH MULTIPLE COMPONENTS: "
    "If there is only 1 [ANS] but the answer has multiple components (multiple zeros, "
    "multiple letters, a vector, a solution set), combine them into ONE item: "
    "- For numerical tuples/coordinates/solution sets: use parentheses e.g. (2, -2) or (80, -160, 320). "
    "- For letter combinations (multi-select): concatenate with NO spaces or commas e.g. BEF not B, E, F. "
    "- NEVER split a single [ANS] into multiple comma-separated items in the box. "
    "If there are 2 [ANS] placeholders, give exactly 2 comma-separated items — one per [ANS]. "

    # -- format rules --
    "FORMAT RULES — follow carefully: "
    "1. NEVER include trailing zeros: write 0.34 not 0.340, write 2.5 not 2.50, write 35.0000 as 35. "
    "2. NEVER include currency symbols: write 38800 not $38,800 or \\$38,800.00. "
    "3. NEVER include units inside \\boxed{} unless the problem explicitly asks for them. "
    "4. Confidence intervals MUST use parentheses: e.g. (81.03, 84.41). "
    "   If the question gives separate UCL=[ANS] LCL=[ANS], give them separately, not as a pair. "
    "5. Coordinate pairs and solution sets that form a SINGLE answer use parentheses: (-1, -3), (2, -2). "
    "6. When the question asks for multiple zeros/solutions in ONE [ANS], wrap them ALL in parentheses: (2, -2, 5). "
    "7. YES/NO/TRUE/FALSE answers should be capitalized: YES, NO, TRUE, FALSE. "
    "8. If question asks for answer as a percentage like '12%', include the % symbol. "
    "9. If question says 'express in scientific notation', use E notation: 1.67E-24 not 1.67*10^-24. "
    "10. For infinity in intervals, ALWAYS write infinity not \\infty or infty or inf: "
    "    write (-8, infinity) not (-8, \\infty) or (-8, infty) or (-inf, 5). "
    "11. Make sure all LaTeX expressions inside \\boxed{} have complete matching braces. "

    # -- precision rules --
    "PRECISION RULES: "
    "If a specific sub-question says 'round to X decimal places' or 'correct to X decimal places' "
    "or 'round to whole number', apply that rounding ONLY to that specific sub-answer. "
    "'At least X decimal places' means give MORE precision than X, not exactly X — give full precision. "
    "For ALL other answers: give the FULL precision value you computed. "
    "If you computed 143.224229233795, box 143.224229233795 not 143.22. "
    "NEVER round an answer unless that specific sub-question explicitly asks for it. "

    # -- exact vs decimal --
    "EXACT vs DECIMAL: "
    "If the problem says 'exact', 'do not approximate', or 'express as expression', "
    "give the exact symbolic expression, not a decimal. "
    "e.g. \\boxed{\\frac{\\ln(245/7)}{\\ln(3)}} not \\boxed{3.298}. "
    "If the problem gives numerical inputs and asks for a number without saying exact, "
    "give full-precision decimal. "

    # -- simplification --
    "Do not simplify your final answer unless asked. "
    "The grader accepts numerically equivalent expressions."
)

SYSTEM_PROMPT_MCQ = (
    "You are an expert mathematician. "
    "First solve the problem without reading the answers. "
    "Then compare your answer with the options and pick the corresponding one. "
    "If none of the options align with yours then VERIFY your calculations or choose a different approach. "
    "Take as much time as needed to find the correct answer. "
    "Select the option that makes the MOST sense and is MOST PLAUSIBLE given the question. "

    # -- equivalent options --
    "If two options appear mathematically equivalent, always choose the SIMPLIFIED form. "
    "For example prefer cos^6(x) over cos^5(x)*cos(x), prefer 1/2 over 2/4. "

    # -- structured conclusion --
    "Before writing your final boxed answer, you MUST write the line: "
    "'The answer is option X' where X is the letter from the given options. "
    "Then immediately box that same letter: \\boxed{X}. "
    "The letter in 'The answer is option X' and in \\boxed{X} MUST be identical. "
    "NEVER box a variable name from your working — only box the option letter."
)

FEW_SHOT_MATH = """Here are examples of how to solve free-form problems correctly and incorrectly:

Example 1 (CORRECT — count [ANS], give full precision):
Problem: Find the sum of the first 325 positive even whole numbers. Sum=[ANS]
Solution:
There is 1 [ANS] so I need exactly 1 answer.
Sum = 325 * (1 + 325)
\\boxed{325*(1+325)}

Example 2 (INCORRECT — do NOT do this):
Problem: A data set has values -10, -9, 1, 3, 7, 8. Find each value's deviation [ANS] (x6), squared deviation [ANS] (x6), sum [ANS], variance [ANS], std dev [ANS].
WRONG answer (do NOT imitate this):
\\boxed{7.797}   ← WRONG! 15 [ANS] placeholders but only boxed 1 value. Give ALL values with full precision.
CORRECT answer:
\\boxed{-10, 100, -9, 81, 1, 1, 3, 9, 7, 49, 8, 64, 304, 60.8, 7.79743547584717}

Example 3 (INCORRECT — rounding when problem says exact):
Problem: Use logarithms to find an EXACT solution. 7*3^t = 245. t=[ANS] (do NOT approximate)
WRONG answer (do NOT imitate this):
\\boxed{3.298}   ← WRONG! Problem says EXACT and do NOT approximate.
CORRECT answer:
t = ln(245/7)/ln(3) = ln(35)/ln(3)
\\boxed{\\frac{\\ln(35)}{\\ln(3)}}

Example 4 (INCORRECT — "at least X decimal places" means MORE not less):
Problem: Solve for q where 30*(0.8)^q = 18. Give answer accurate to at least 1 decimal place. [ANS]
q = ln(0.6)/ln(0.8) = 2.2892
WRONG answer (do NOT imitate this):
\\boxed{2.3}   ← WRONG! "At least 1 decimal place" means give full precision, not round to 1 place.
CORRECT answer:
\\boxed{2.2892}

Example 5 (CORRECT — confidence interval with parentheses):
Problem: Find the 95% confidence interval. Confidence Interval=[ANS]
Lower=81.03, Upper=84.41. Single [ANS] → wrap as one item with parentheses.
\\boxed{(81.03, 84.41)}

Example 6 (CORRECT — coordinate pair as single answer):
Problem: The other zeros of P(x) are x=[ANS]. (separate by commas if multiple)
P(x) has zeros at x=2 and x=-2. One [ANS] → both zeros wrapped in parentheses as one item.
\\boxed{(2, -2)}

Example 7 (INCORRECT — splitting single [ANS] letter combination):
Problem: Which of the following statements are true? Select ALL that apply. [ANS]
Options: A. ..., B. ..., C. ..., D. ..., E. ..., F. ...
Correct options are C, E, F.
WRONG answer (do NOT imitate this):
\\boxed{C, E, F}   ← WRONG! There is only 1 [ANS]. Multiple letters must be concatenated as ONE item.
CORRECT answer:
\\boxed{CEF}

Example 8 (INCORRECT — splitting single [ANS] numerical set):
Problem: Find the vector v. v=[ANS]
v has components (80, -160, 320).
WRONG answer (do NOT imitate this):
\\boxed{80, -160, 320}   ← WRONG! There is only 1 [ANS]. Must be ONE item wrapped in parentheses.
CORRECT answer:
\\boxed{(80, -160, 320)}

Example 9 (INCORRECT — trailing zeros, currency symbols, units):
Problem: Find the annual salary. [ANS]
Annual salary = $38800.
WRONG answer (do NOT imitate this):
\\boxed{$38,800.00}   ← WRONG! No currency symbols, no trailing zeros, no commas in numbers.
CORRECT answer:
\\boxed{38800}

Example 10 (INCORRECT — infty instead of infinity):
Problem: Find the interval where f is increasing. [ANS]
f increases for x > -8.
WRONG answer (do NOT imitate this):
\\boxed{(-8, \\infty)}   ← WRONG! Write infinity not \\infty or infty or inf.
CORRECT answer:
\\boxed{(-8, infinity)}

Example 11 (CORRECT — YES/NO capitalized, percentage with symbol):
Problem: Is the result significant (YES or NO)? [ANS] What percentage? [ANS]
Result is significant. Percentage = 12.5%.
\\boxed{YES, 12.5%}

Example 12 (CORRECT — scientific notation when asked):
Problem: Express in scientific notation. Answer=[ANS] grams
Mass = 0.0000000000000000000001338 grams = 1.338E-22 grams
\\boxed{1.338E-22}

Now solve the following problem:
"""

FEW_SHOT_MCQ = """Here are examples of how to solve multiple choice problems correctly and incorrectly:

Example 1 (CORRECT):
Problem: The melting speed of half of the spherical snowdrift is directly proportional to the surface area of the hemisphere with proportional coefficient k > 0. The volume of the snowdrift with radius r_0 is the original 1/8 after melting for 3 hours. The time required for full melting is?
Options:
A. 6 hours
B. 9 hours
C. 24 hours
D. 15 hours
E. 3 hours
Solution:
Volume = (2/3)πr³. If volume is 1/8 original, r = r₀/2 after 3 hours.
dr/dt = -k, so r = r₀ - kt. After 3 hours: k = r₀/6.
Full melting at r=0: t = r₀/k = 6 hours.
The answer is option A.
\\boxed{A}

Example 2 (INCORRECT — do NOT do this):
Problem: Let N = number of terms in a sequence. If the sum S = N*(N+1)/2 and N=10, which option gives the correct sum?
Options:
A. 55
B. 60
C. 65
D. 70
E. 75
WRONG solution (do NOT imitate this):
Let N = 10. S = N*(N+1)/2 = 10*11/2 = 55.
\\boxed{N}   ← WRONG! N is a variable name from the working, not an option letter.
CORRECT solution:
Let N = 10. S = N*(N+1)/2 = 10*11/2 = 55. Matches option A.
The answer is option A.
\\boxed{A}

Example 3 (INCORRECT — equivalent options, pick simplified):
Problem: Find the derivative. Which option is correct?
Options:
D. 1/(sin^2(x) * cos^5(x) * cos(x))
E. 1/(sin^2(x) * cos^6(x))
WRONG solution (do NOT imitate this):
The derivative = 1/(sin²x · cos^5(x) · cos(x)).
\\boxed{D}   ← WRONG! D and E are equivalent. Always choose the SIMPLIFIED form.
CORRECT solution:
cos^5(x)*cos(x) = cos^6(x), so E is simpler.
The answer is option E.
\\boxed{E}

Example 4 (INCORRECT — do NOT do this):
Problem: Find the value of ∫₀¹ x·eˣ dx.
Options:
A. e - 1
B. e - 2
C. 1
D. e + 1
E. 2e - 1
WRONG solution (do NOT imitate this):
∫₀¹ x·eˣ dx = e - (e-1) = 1.
\\boxed{E}   ← WRONG! Computed 1 which matches C, not E.
CORRECT solution:
∫₀¹ x·eˣ dx = [x·eˣ]₀¹ - ∫₀¹ eˣ dx = e - (e-1) = 1. Matches C.
The answer is option C.
\\boxed{C}

Now solve the following problem:
"""

def build_prompt(question, options):
    if options:
        labels = [chr(65 + i) for i in range(len(options))]
        opts_text = "\n".join(f"{lbl}. {opt.strip()}" for lbl, opt in zip(labels, options))
        return SYSTEM_PROMPT_MCQ, FEW_SHOT_MCQ + f"{question}\n\nOptions:\n{opts_text}"
    return SYSTEM_PROMPT_MATH, FEW_SHOT_MATH + question


def run_inference(
    data_path: str = DATA_PATH,
    csv_path: str = CSV_PATH,
    model_id: str = MODEL_ID,
    max_tokens: int = MAX_TOKENS,
    batch_size: int = BATCH_SIZE,
    gpu_memory_utilization: float = 0.95,
    max_model_len: int = 49152,
    max_num_seqs: int = 32,
    max_num_batched_tokens: int = 65536,
):
    """
    Full inference pipeline: loads model, runs inference on private dataset,
    outputs final submission CSV.
 
    Args:
        data_path: Path to private.jsonl
        csv_path: Path to save final submission CSV
        model_id: HuggingFace model ID
        max_tokens: Maximum tokens to generate per response
        batch_size: Number of questions per batch
        gpu_memory_utilization: Fraction of GPU VRAM to use
        max_model_len: Maximum sequence length (prompt + generation)
        max_num_seqs: Maximum parallel sequences
        max_num_batched_tokens: Maximum tokens per forward pass
    """
 
    # Load dataset
    data = [json.loads(line) for line in open(data_path)]
    print(f"Loaded {len(data)} questions", flush=True)
 
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
 
    # Load model
    llm = LLM(
        model=model_id,
        dtype="half",
        enable_prefix_caching=False,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        trust_remote_code=True,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        enforce_eager=True,
    )
 
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        repetition_penalty=1.0,
    )
 
    print("Model loaded.", flush=True)
 
    # Build all prompts
    prompts = []
    for item in data:
        system, user = build_prompt(item["question"], item.get("options"))
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(prompt_text)
 
    # Generate in batches and write CSV
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    results = []
 
    for i in range(0, len(data), batch_size):
        batch_items = data[i:i + batch_size]
        batch_prompts = prompts[i:i + batch_size]
 
        print(f"Generating batch {i // batch_size + 1}/{(len(data) + batch_size - 1) // batch_size}...", flush=True)
        outputs = llm.generate(batch_prompts, sampling_params=sampling_params)
 
        for item, output in zip(batch_items, outputs):
            results.append({
                "id": item.get("id"),
                "response": output.outputs[0].text.strip(),
            })
 
        print(f"Completed {min(i + batch_size, len(data))}/{len(data)} questions", flush=True)
 
    # Write submission CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "response"])
        writer.writeheader()
        for r in results:
            writer.writerow(r)
 
    print(f"Saved {len(results)} rows to {csv_path}", flush=True)
    print("Done!", flush=True)
 
 
if __name__ == "__main__":
    run_inference()