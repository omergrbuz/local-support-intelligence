import test_llm as analyzer

from types import SimpleNamespace
from pydantic import ValidationError
import pytest


# Ollama çalıştırmadan sahte model yanıtı oluşturuyoruz.
def mock_chat(monkeypatch, category, priority):

    fake_result = analyzer.TicketLLMResult(
        category=category,
        sentiment="negative",
        priority=priority,
        summary="Test müşteri mesajı"
    )

    fake_response = SimpleNamespace(
        message=SimpleNamespace(
            content=fake_result.model_dump_json()
        )
    )

    monkeypatch.setattr(
        analyzer,
        "chat",
        lambda **kwargs: fake_response
    )


# 1. Boş mesaj kontrolü
def test_empty_message():

    with pytest.raises(ValueError):
        analyzer.analyze_ticket("")


# 2. Refund kategorisi insan incelemesi gerektirmeli
def test_refund_requires_human_review(monkeypatch):

    mock_chat(monkeypatch, "refund", "medium")

    result = analyzer.analyze_ticket(
        "Para iademi istiyorum."
    )

    assert result.requires_human_review is True


# 3. High priority insan incelemesi gerektirmeli
def test_high_priority_requires_human_review(monkeypatch):

    mock_chat(monkeypatch, "shipping", "high")

    result = analyzer.analyze_ticket(
        "Kargom ciddi şekilde gecikti."
    )

    assert result.requires_human_review is True


# 4. Normal bir şikâyette insan incelemesi gerekmemeli
def test_normal_ticket_does_not_require_review(monkeypatch):

    mock_chat(monkeypatch, "shipping", "medium")

    result = analyzer.analyze_ticket(
        "Kargom biraz geç geldi."
    )

    assert result.requires_human_review is False


    # 5. Sadece boşluk içeren mesaj reddedilmeli
def test_whitespace_message():

    with pytest.raises(ValueError):
        analyzer.analyze_ticket("   ")


# 6. İnsan incelemesi iş kurallarını farklı senaryolarla test et
@pytest.mark.parametrize(
    "category, priority, expected",
    [
        ("refund", "low", True),
        ("shipping", "high", True),
        ("product_quality", "medium", False),
        ("other", "low", False),
    ]
)
def test_human_review_rules(
    monkeypatch,
    category,
    priority,
    expected
):

    mock_chat(monkeypatch, category, priority)

    result = analyzer.analyze_ticket("Test mesajı")

    assert result.requires_human_review is expected


# 7. Geçersiz model çıktısı reddedilmeli
def test_invalid_llm_response(monkeypatch):

    fake_response = SimpleNamespace(
        message=SimpleNamespace(
            content='''{
                "category": "invalid_category",
                "sentiment": "negative",
                "priority": "medium",
                "summary": "Test mesajı"
            }'''
        )
    )

    monkeypatch.setattr(
        analyzer,
        "chat",
        lambda **kwargs: fake_response
    )

    with pytest.raises(ValidationError):
        analyzer.analyze_ticket("Test mesajı")