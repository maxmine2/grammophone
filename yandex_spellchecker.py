"""# Спеллчекер на Яндекс API

Проверка орфографии русского текста через Яндекс Спеллер API.

## Установка
```bash
pip install requests"""

import requests
import json
from typing import List, Dict, Tuple, Optional
from unicodedata import normalize


class YandexSpellchecker:
    """Спеллчекер на основе Яндекс Спеллер API"""

    def __init__(self, lang: str = "ru", timeout: int = 10):
        self.url = "https://speller.yandex.net/services/spellservice.json/checkText"
        self.lang = lang
        self.timeout = timeout

    def check_text(self, text: str) -> List[Dict]:
        """Проверить текст и вернуть список ошибок"""
        if not text or not text.strip():
            return []
        try:
            # Нормализуем Unicode
            text = normalize("NFC", text)
            response = requests.post(
                self.url,
                data={"text": text, "lang": self.lang},
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"⚠️ Ошибка API: {e}")
            return []
        except json.JSONDecodeError as e:
            print(f"⚠️ Ошибка парсинга JSON: {e}")
            return []

    def get_best_correction(self, error: Dict) -> Optional[str]:
        """Получить лучшее исправление (первая подсказка)"""
        suggestions = error.get("s", [])
        return suggestions[0] if suggestions else None

    def correct_text(self, text: str) -> str:
        """Исправить текст, используя первые подсказки"""
        errors = self.check_text(text)
        if not errors:
            return text

        corrected = text

        # Сортируем ошибки по позиции (с конца, чтобы не сдвигать индексы)
        errors_sorted = sorted(errors, key=lambda e: e.get("col", 0), reverse=True)

        for error in errors_sorted:
            best = self.get_best_correction(error)
            if best:
                start = error.get("col", 0)
                length = error.get("len", len(best))
                end = start + length
                corrected = corrected[:start] + best + corrected[end:]

        return corrected


def evaluate_spellchecker(
    checker: YandexSpellchecker,
    text_with_errors: str,
    corrections: List[Tuple[str, str]]
) -> Dict:
    """
    Оценить качество спеллчекера.

    Args:
        checker: экземпляр YandexSpellchecker
        text_with_errors: текст с ошибками
        corrections: список пар (ошибочное_слово, правильное_слово)

    Returns:
        Словарь с метриками
    """
    if not corrections:
        raise ValueError("Список corrections не может быть пустым")

    errors = checker.check_text(text_with_errors)

    # Собираем найденные ошибки в словарь {слово: подсказки}
    found_errors = {e["word"]: e.get("s", []) for e in errors}

    # Считаем метрики
    total_errors = len(corrections)
    found_count = 0
    correct_in_top1 = 0
    correct_in_top3 = 0
    correct_in_top5 = 0

    for wrong_word, correct_word in corrections:
        if wrong_word in found_errors:
            found_count += 1
            suggestions = found_errors[wrong_word]

            if correct_word in suggestions[:1]:
                correct_in_top1 += 1
            if correct_word in suggestions[:3]:
                correct_in_top3 += 1
            if correct_word in suggestions[:5]:
                correct_in_top5 += 1

    return {
        "total_errors": total_errors,
        "found_errors": found_count,
        "recall": found_count / total_errors if total_errors > 0 else 0,
        "precision@1": correct_in_top1 / total_errors if total_errors > 0 else 0,
        "precision@3": correct_in_top3 / total_errors if total_errors > 0 else 0,
        "precision@5": correct_in_top5 / total_errors if total_errors > 0 else 0,
    }

