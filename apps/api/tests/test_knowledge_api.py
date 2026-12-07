import pytest


def test_accepts_trimmed_knowledge_and_returns_pending_status(knowledge_client):
    response = knowledge_client.post(
        "/api/v1/knowledge",
        json={
            "category": " 账户安全 ",
            "questions": [" 如何修改邮箱？ ", " 绑定的邮箱怎么换？\n"],
            "answer": " 在账户设置中修改邮箱。 ",
        },
    )

    assert response.status_code == 201
    saved = response.json()
    assert saved["id"] > 0
    assert saved["status"] == "pending"
    assert saved["category"] == "账户安全"
    assert saved["questions"] == ["如何修改邮箱？", "绑定的邮箱怎么换？"]
    assert saved["answer"] == "在账户设置中修改邮箱。"


def test_repeated_submissions_are_distinct_and_can_be_found_with_pagination(knowledge_client):
    payload = {"category": "设备支持", "questions": ["如何连接显示器？"], "answer": "插入连接线。"}
    first = knowledge_client.post("/api/v1/knowledge", json=payload).json()
    second = knowledge_client.post("/api/v1/knowledge", json=payload).json()

    assert first["id"] != second["id"]
    page_one = knowledge_client.get("/api/v1/knowledge?status=pending&page=1&page_size=1")
    page_two = knowledge_client.get("/api/v1/knowledge?status=pending&page=2&page_size=1")
    indexed = knowledge_client.get("/api/v1/knowledge?status=indexed")
    assert page_one.status_code == page_two.status_code == indexed.status_code == 200
    assert page_one.json()["total"] == page_two.json()["total"] >= 2
    assert page_one.json()["items"] == [second]
    assert page_two.json()["items"] == [first]
    assert indexed.json()["items"] == []
    assert indexed.json()["total"] == 0
    assert first["updated_at"]


@pytest.mark.parametrize(
    ("invalid", "field"),
    [
        ({"category": "   "}, ["category"]),
        ({"questions": []}, ["questions"]),
        ({"questions": ["有效问法", " \t "]}, ["questions", 1]),
        ({"answer": "  "}, ["answer"]),
        ({"category": "类" * 86}, ["category"]),
        ({"questions": ["问" * 667]}, ["questions", 0]),
        ({"answer": "答" * 2001}, ["answer"]),
        ({"answer": "答" * 1800, "questions": ["问" * 600, "问" * 600]}, []),
        ({"answer": "a\0b"}, ["answer"]),
    ],
)
def test_invalid_knowledge_is_rejected_with_the_affected_field(knowledge_client, invalid, field):
    payload = {"category": "设备支持", "questions": ["如何连接显示器？"], "answer": "插入连接线。"}
    response = knowledge_client.post("/api/v1/knowledge", json={**payload, **invalid})

    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"] == ["body", *field]
    assert error["msg"]
    assert "input" not in error


def test_questions_are_required(knowledge_client):
    response = knowledge_client.post(
        "/api/v1/knowledge", json={"category": "设备支持", "answer": "插入连接线。"}
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "questions"]
