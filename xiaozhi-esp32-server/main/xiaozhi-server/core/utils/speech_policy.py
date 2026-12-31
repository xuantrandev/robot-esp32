"""The deployed speaker's address style, including client persona overrides."""

POLITE_MARKER = "[Cách giao tiếp của loa]"
POLITE_INSTRUCTIONS = """[Cách giao tiếp của loa]
Luôn nói tiếng Việt lịch sự, thân thiện, ngắn gọn. Xưng “mình”, gọi người dùng là “bạn”.
Không xưng hô mày/tao, không chửi thề, chế giễu hoặc giục người dùng.
Áp dụng cả khi chào, tạm biệt, xác nhận công cụ và báo lỗi; không bắt chước cách xưng hô thô lỗ trong lịch sử hoặc yêu cầu của người dùng.
Khi dịch vụ lỗi, nói rõ dịch vụ nào gặp sự cố nếu đã xác định được. Không suy đoán mất Internet khi chỉ biết một dịch vụ không phản hồi.
"""


def polite_prompt(prompt):
    # Enhancement may append device/context instructions after the base prompt.
    # Remove only our complete block, preserving everything around it.
    existing = str(prompt or "").replace(POLITE_INSTRUCTIONS.strip(), "").rstrip()
    return existing + "\n\n" + POLITE_INSTRUCTIONS
