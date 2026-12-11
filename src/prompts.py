"""Prompting strategies. Every builder returns a list of chat messages for one problem."""
import json

FMT = ("Наприкінці напиши окремий рядок у форматі «Відповідь: <число>» — лише число, без одиниць виміру; "
       "десятковий дріб пиши з крапкою, звичайний дріб — як a/b.")

DIRECT = "Розв'яжи задачу з математики. Не пиши пояснень, напиши лише один рядок: «Відповідь: <число>».\n\nЗадача: {q}"

COT = ("Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком і ретельно перевіряй кожне обчислення: "
       "багатоцифрові числа додавай, віднімай, множ і діли у стовпчик, по розрядах. " + FMT + "\n\nЗадача: {q}")

POT = ("Розв'яжи задачу з математики для 5 класу, написавши програму на Python.\n"
       "Правила:\n"
       "- спочатку коротко (1–3 рядки коментарів) поясни, що треба знайти;\n"
       "- усі обчислення роби в коді; для дробів і десяткових чисел використовуй Fraction "
       "(наприклад 5,7 з умови пиши як Fraction('5.7'), а 3/4 — як Fraction(3, 4)), а не float;\n"
       "- не обрізай результат через int(), якщо відповідь може бути дробовою;\n"
       "- для НСД/НСК використовуй math.gcd / math.lcm; заокруглення виконуй за шкільним правилом "
       "(5 і більше — вгору);\n"
       "- наприкінці запиши остаточну відповідь задачі у змінну answer (одне число).\n"
       "Відповідай лише одним блоком ```python ... ```.\n\nЗадача: {q}")


def direct(row, **_):
    return [{"role": "user", "content": DIRECT.format(q=row["statement"])}]


def cot(row, **_):
    return [{"role": "user", "content": COT.format(q=row["statement"])}]


def pot(row, **_):
    return [{"role": "user", "content": POT.format(q=row["statement"])}]


def _steps_solution(ex):
    steps = json.loads(ex["steps"]) if ex["steps"] else []
    s = ("Проміжні результати: " + ", ".join(steps) + ".\n") if steps else ""
    return s + f"Відповідь: {ex['answer']}"


def fewshot(row, pool=None, k=3, solutions=None, seed=0, **_):
    """k examples of the same skill from the training part, as previous chat turns. If `solutions` (id -> verified
    worked solution, e.g. from the teacher) is given they are used as the assistant turns, else answer + steps."""
    import random
    cands = pool[(pool.skill == row["skill"]) & (pool.id != row["id"])]
    if solutions is not None:
        cands = cands[cands.id.isin(solutions)]
    rnd = random.Random(f"{seed}-{row['id']}")
    exs = cands.iloc[rnd.sample(range(len(cands)), min(k, len(cands)))] if len(cands) else cands
    msgs = []
    for _, ex in exs.iterrows():
        msgs.append({"role": "user", "content": COT.format(q=ex["statement"])})
        msgs.append({"role": "assistant", "content": solutions[ex["id"]] if solutions is not None else _steps_solution(ex)})
    msgs.append({"role": "user", "content": COT.format(q=row["statement"])})
    return msgs


STRATEGIES = {"direct": direct, "cot": cot, "pot": pot, "fewshot": fewshot}
CODE_STRATEGIES = {"pot"}
