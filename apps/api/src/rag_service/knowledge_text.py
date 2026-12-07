def format_retrieval_text(questions: list[str], answer: str) -> str:
    return "\n".join([*(f"问：{question}" for question in questions), f"答：{answer}"])
