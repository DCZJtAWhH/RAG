VALIDATION_MESSAGES = {
    "missing": "请填写此项",
    "string_too_short": "请输入非空白文本",
    "too_short": "请至少填写一项",
    "string_type": "请输入文本",
    "list_type": "请输入列表",
    "json_invalid": "请求内容不是有效的 JSON",
}


def public_validation_errors(errors, *, prefix=()):
    return [
        {
            "loc": [*prefix, *item["loc"]],
            "type": item["type"],
            "msg": VALIDATION_MESSAGES.get(item["type"], item["msg"]),
        }
        for item in errors
    ]
