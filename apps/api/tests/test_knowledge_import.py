import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4


def jsonl(*items):
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in items).encode("utf-8")


def payload(answer="插入连接线。"):
    return {"category": "设备支持", "questions": ["怎样连接显示器？", "屏幕怎么接？"], "answer": answer}


def knowledge_count(client):
    return client.get("/api/v1/knowledge").json()["total"]


def test_preview_is_read_only_and_confirmation_saves_the_edited_rows(knowledge_client):
    before = knowledge_count(knowledge_client)
    preview = knowledge_client.post(
        "/api/v1/knowledge/import/preview", content=jsonl(payload(), payload("按电源按钮。"))
    )
    assert preview.status_code == 200
    draft = preview.json()
    assert [row["knowledge"] for row in draft["rows"]] == [payload(), payload("按电源按钮。")]
    assert knowledge_count(knowledge_client) == before

    edited = {"category": "显示器", "questions": [" 如何连接外接屏幕？ "], "answer": " 使用 HDMI。 "}
    validation = knowledge_client.post("/api/v1/knowledge/import/validate", json=edited)
    assert validation.status_code == 200
    assert knowledge_count(knowledge_client) == before

    confirmed = knowledge_client.post(
        "/api/v1/knowledge/import",
        content=jsonl(validation.json()),
        headers={"Idempotency-Key": draft["import_id"]},
    )
    assert confirmed.status_code == 201
    assert confirmed.json() == {"imported_count": 1}
    page = knowledge_client.get("/api/v1/knowledge").json()
    assert page["total"] == before + 1
    record = page["items"][0]
    assert record["status"] == "pending"
    assert {field: record[field] for field in edited} == {
        "category": "显示器", "questions": ["如何连接外接屏幕？"], "answer": "使用 HDMI。"
    }


def test_preview_preserves_physical_lines_and_returns_editable_invalid_rows(knowledge_client):
    invalid = {**payload(), "questions": ["有效问法", False], "answer": ""}
    content = b"\xef\xbb\xbf" + jsonl(payload()) + b"\r\n\r\n[\n\xff\n" + jsonl(invalid)

    preview = knowledge_client.post("/api/v1/knowledge/import/preview", content=content)

    assert preview.status_code == 200
    one, three, four, five = preview.json()["rows"]
    assert [row["line"] for row in (one, three, four, five)] == [1, 3, 4, 5]
    assert one["errors"] == []
    assert "JSON" in three["errors"][0]["msg"]
    assert "UTF-8" in four["errors"][0]["msg"]
    assert five["knowledge"]["questions"] == ["有效问法", ""]
    assert [error["loc"] for error in five["errors"]] == [["body", "questions", 1], ["body", "answer"]]


def test_invalid_confirmation_rolls_back_the_whole_batch_and_can_be_corrected(knowledge_client):
    before = knowledge_count(knowledge_client)
    headers = {"Idempotency-Key": str(uuid4())}
    response = knowledge_client.post(
        "/api/v1/knowledge/import",
        content=jsonl(payload(), payload("答" * 2001)),
        headers=headers,
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["line"] == 2
    assert response.json()["detail"][0]["errors"][0]["loc"] == ["body", "answer"]
    assert knowledge_count(knowledge_client) == before

    corrected = knowledge_client.post("/api/v1/knowledge/import", content=jsonl(payload()), headers=headers)
    assert corrected.status_code == 201
    assert knowledge_count(knowledge_client) == before + 1


def test_concurrent_retries_of_the_same_import_only_insert_once(knowledge_client):
    before = knowledge_count(knowledge_client)
    headers = {"Idempotency-Key": str(uuid4())}
    body = jsonl(payload(), payload("打开开关。"))

    def submit():
        return knowledge_client.post("/api/v1/knowledge/import", content=body, headers=headers)

    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = [pool.submit(submit) for _ in range(2)]
        responses = [attempt.result() for attempt in attempts]
    assert [response.status_code for response in responses] == [201, 201]
    assert [response.json() for response in responses] == [{"imported_count": 2}] * 2
    assert knowledge_count(knowledge_client) == before + 2

    changed = knowledge_client.post("/api/v1/knowledge/import", content=jsonl(payload()), headers=headers)
    assert changed.status_code == 409
    assert knowledge_count(knowledge_client) == before + 2


def test_preview_rejects_an_empty_or_oversized_upload(knowledge_client):
    preview_url = "/api/v1/knowledge/import/preview"
    assert knowledge_client.post(preview_url, content=b"\r\n ").status_code == 422
    assert knowledge_client.post(preview_url, content=b" " * (2 * 1024 * 1024 + 1)).status_code == 413
    assert knowledge_client.post(preview_url, content=jsonl(*[payload()] * 1001)).status_code == 413
