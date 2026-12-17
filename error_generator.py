# pip install pymorphy3 pymorphy3-dicts-ru

import re
import json
import random
import inspect
from pymorphy3 import MorphAnalyzer

morph = MorphAnalyzer()


class ErrorGenerator:
    """Генератор орфографических ошибок на основе правил"""
    
    def __init__(self):
        self.errors = []
    
    def reset(self):
        self.errors = []
    
    # ========================================
    # ПРАВИЛО 1: pre_pri (ПРЕ- вместо ПРИ-)
    # ========================================
    def apply_pre_pri(self, word: str) -> dict:
        if not word.lower().startswith('при'):
            return None
        parsed = morph.parse(word)[0]
        if 'UNKN' in parsed.tag.grammemes:
            return None
        error_word = 'пре' + word[3:]
        if word[0].isupper():
            error_word = error_word.capitalize()
        return {
            "original": word,
            "error": error_word,
            "type": "pre_pri",
            "rule": "Приставка ПРИ- заменена на ПРЕ-",
            "position": None
        }
    
    # ========================================
    # ПРАВИЛО 2: alternating_vowel (чередование)
    # ========================================
    def apply_alternating_vowel(self, word: str) -> dict:
        word_lower = word.lower()
        patterns = [
            ('лаг', 'лож', 'ЛАГ/ЛОЖ'),
            ('раст', 'рос', 'РАСТ/РОС'),
            ('кас', 'кос', 'КАС/КОС'),
            ('бер', 'бир', 'БЕР/БИР'),
            ('мер', 'мир', 'МЕР/МИР'),
            ('пер', 'пир', 'ПЕР/ПИР'),
            ('стел', 'стил', 'СТЕЛ/СТИЛ'),
        ]
        for pattern_from, pattern_to, rule_name in patterns:
            if pattern_from in word_lower:
                error_word = word_lower.replace(pattern_from, pattern_to, 1)
                direction = f"{pattern_from} → {pattern_to}"
                break
            elif pattern_to in word_lower:
                error_word = word_lower.replace(pattern_to, pattern_from, 1)
                direction = f"{pattern_to} → {pattern_from}"
                break
        else:
            return None
        if word[0].isupper():
            error_word = error_word.capitalize()
        return {
            "original": word,
            "error": error_word,
            "type": "alternating_vowel",
            "rule": f"Чередование {rule_name}: {direction}",
            "position": None
        }
    
    # ========================================
    # ПРАВИЛО 3: unstressed_dict (безударная гласная)
    # ========================================
    def apply_unstressed_dict(self, word: str) -> dict:
        word_lower = word.lower()
        parsed = morph.parse(word)[0]
        if 'UNKN' in parsed.tag.grammemes:
            return None
        realistic_confusions = {
            'а': 'о', 'о': 'а',
            'е': 'и', 'и': 'е',
            'я': 'е', 'е': 'я'
        }
        for i, char in enumerate(word_lower[1:], start=1):
            if char in realistic_confusions:
                new_char = realistic_confusions[char]
                error_word = word_lower[:i] + new_char + word_lower[i+1:]
                if word[0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": word,
                    "error": error_word,
                    "type": "unstressed_dict",
                    "rule": f"Безударная гласная '{char}' заменена на '{new_char}'",
                    "position": None
                }
        return None
    
    # ========================================
    # ПРАВИЛО 4: s_z_prefix (С → З перед звонкой)
    # ========================================
    def apply_s_z_prefix(self, word: str) -> dict:
        word_lower = word.lower()
        prefixes = ['с', 'рас', 'ис', 'вос', 'без']
        for prefix in prefixes:
            if word_lower.startswith(prefix):
                rest = word_lower[len(prefix):]
                if rest and rest[0] in 'бвгджзлмнр':
                    if prefix == 'с':
                        new_prefix = 'з'
                    else:
                        new_prefix = prefix[:-1] + 'з'
                    error_word = new_prefix + rest
                    if word[0].isupper():
                        error_word = error_word.capitalize()
                    return {
                        "original": word,
                        "error": error_word,
                        "type": "s_z_prefix",
                        "rule": f"Приставка {prefix.upper()}- заменена на {new_prefix.upper()}- перед звонкой",
                        "position": None
                    }
        return None
    
    # ========================================
    # ПРАВИЛО 5: z_s_prefix (З → С перед глухой)
    # ========================================
    def apply_z_s_prefix(self, word: str) -> dict:
        word_lower = word.lower()
        prefixes_with_z = ['з', 'раз', 'из', 'воз', 'без']
        for prefix in prefixes_with_z:
            if word_lower.startswith(prefix):
                rest = word_lower[len(prefix):]
                if rest and rest[0] in 'кпстфхцчшщ':
                    if prefix == 'з':
                        new_prefix = 'с'
                    else:
                        new_prefix = prefix[:-1] + 'с'
                    error_word = new_prefix + rest
                    if word[0].isupper():
                        error_word = error_word.capitalize()
                    return {
                        "original": word,
                        "error": error_word,
                        "type": "z_s_prefix",
                        "rule": f"Приставка {prefix.upper()}- заменена на {new_prefix.upper()}- перед глухой",
                        "position": None
                    }
        return None
    
    # ========================================
    # ПРАВИЛО 6: schik_chik (-ЧИК → -ЩИК)
    # ========================================
    def apply_schik_chik(self, word: str) -> dict:
        word_lower = word.lower()
        if word_lower.endswith('чик'):
            stem = word_lower[:-3]
            if stem and stem[-1] in 'дтзсж':
                error_word = stem + 'щик'
                if word[0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": word,
                    "error": error_word,
                    "type": "schik_chik",
                    "rule": f"Суффикс -ЧИК заменён на -ЩИК после '{stem[-1]}'",
                    "position": None
                }
        return None
    
    # ========================================
    # ПРАВИЛО 7: ik_ek (-ИК ↔ -ЕК)
    # ========================================
    def apply_ik_ek(self, word: str) -> dict:
        word_lower = word.lower()
        if word_lower.endswith('ик') and not word_lower.endswith('чик'):
            error_word = word_lower[:-2] + 'ек'
            direction = "-ИК → -ЕК"
        elif word_lower.endswith('ек'):  # Убрали проверку на -чек
            error_word = word_lower[:-2] + 'ик'
            direction = "-ЕК → -ИК"
        else:
            return None
        if word[0].isupper():
            error_word = error_word.capitalize()
        return {
            "original": word,
            "error": error_word,
            "type": "ik_ek",
            "rule": f"Суффикс {direction}",
            "position": None
        }
    
    # ========================================
    # ПРАВИЛО 8: ashch_ushch (-УЩ- ↔ -АЩ-)
    # ========================================
    def apply_ashch_ushch(self, word: str) -> dict:
        word_lower = word.lower()
        patterns = [
            ('ущ', 'ащ', 'I спряжение'),
            ('ющ', 'ящ', 'I спряжение'),
            ('ащ', 'ущ', 'II спряжение'),
            ('ящ', 'ющ', 'II спряжение'),
        ]
        for pattern_from, pattern_to, rule_name in patterns:
            if pattern_from in word_lower:
                error_word = word_lower.replace(pattern_from, pattern_to, 1)
                if word[0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": word,
                    "error": error_word,
                    "type": "ashch_ushch",
                    "rule": f"Суффикс причастия {pattern_from.upper()} → {pattern_to.upper()} ({rule_name})",
                    "position": None
                }
        return None
    
    # ========================================
    # ПРАВИЛО 9: yt_it (-ИТ → -ЫТ после шипящей)
    # ========================================
    def apply_yt_it(self, word: str) -> dict:
        word_lower = word.lower()
        if word_lower.endswith('ит'):
            if len(word_lower) >= 3 and word_lower[-3] in 'жшчщ':
                error_word = word_lower[:-2] + 'ыт'
                if word[0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": word,
                    "error": error_word,
                    "type": "yt_it",
                    "rule": "Окончание -ИТ заменено на -ЫТ после шипящей",
                    "position": None
                }
        return None
    
    # ========================================
    # ПРАВИЛО 10: et_it (-ИТ ↔ -ЕТ для 3-го лица)
    # ========================================
    def apply_et_it(self, word: str) -> dict:
        word_lower = word.lower()
        parsed = morph.parse(word)[0]
        if 'VERB' not in parsed.tag.grammemes:
            return None
        if '3per' not in parsed.tag.grammemes:
            return None
        if 'sing' not in parsed.tag.grammemes:
            return None
        if word_lower.endswith('ит'):
            error_word = word_lower[:-2] + 'ет'
            direction = "-ИТ → -ЕТ"
        elif word_lower.endswith('ет'):
            error_word = word_lower[:-2] + 'ит'
            direction = "-ЕТ → -ИТ"
        else:
            return None
        if word[0].isupper():
            error_word = error_word.capitalize()
        return {
            "original": word,
            "error": error_word,
            "type": "et_it",
            "rule": f"Окончание глагола 3-го лица {direction}",
            "position": None
        }
    
    # ========================================
    # ПРАВИЛО 11: yy_iy (-ИЙ ↔ -ЫЙ для прилагательных)
    # ========================================
    def apply_yy_iy(self, word: str) -> dict:
        word_lower = word.lower()
        parsed = morph.parse(word)[0]
        if 'ADJF' not in parsed.tag.grammemes:
            return None
        if word_lower.endswith('ий'):
            error_word = word_lower[:-2] + 'ый'
            direction = "-ИЙ → -ЫЙ"
        elif word_lower.endswith('ый'):
            error_word = word_lower[:-2] + 'ий'
            direction = "-ЫЙ → -ИЙ"
        else:
            return None
        if word[0].isupper():
            error_word = error_word.capitalize()
        return {
            "original": word,
            "error": error_word,
            "type": "yy_iy",
            "rule": f"Окончание прилагательного {direction}",
            "position": None
        }

    # ========================================
    # ПРАВИЛО 12: ne_split (Раздельно вместо слитно)
    # ========================================
    def apply_ne_split(self, word: str) -> dict:
        word_lower = word.lower()
        # Если слово начинается с "не" и длиннее 3 букв (чтобы не трогать "не", "нет")
        if word_lower.startswith('не') and len(word) > 3:
            # Вставляем пробел после "не"
            error_word = word[:2] + " " + word[2:]
            return {
                "original": word,
                "error": error_word,
                "type": "ne_split",
                "rule": "Раздельное написание вместо слитного (НЕ + слово)",
                "position": None
            }
        return None

    # ========================================
    # ПРАВИЛО 13: ne_fused (Слитно вместо раздельно)
    # ========================================
    def apply_ne_fused(self, words: list, idx: int) -> dict:
        """
        Склеивает "не" с следующим словом.
        words — список всех слов в тексте, idx — индекс текущего слова.
        """
        if idx > 0 and words[idx-1].lower() == "не":
            prev_word = words[idx-1]
            curr_word = words[idx]
            # Склеиваем "не" и слово
            fused = prev_word + curr_word
            return {
                "original": f"{prev_word} {curr_word}",
                "error": fused,
                "type": "ne_fused",
                "rule": "Слитное написание вместо раздельного (НЕ + слово)",
                "position": idx,
                "prev_position": idx - 1
            }
        return None

    # ========================================
    # ПРАВИЛО 14: soft_hard (Ь вместо Ъ)
    # ========================================
    def apply_soft_hard(self, word: str) -> dict:
        if 'ъ' in word or 'Ъ' in word:
            error_word = word.replace('ъ', 'ь').replace('Ъ', 'Ь')
            return {
                "original": word,
                "error": error_word,
                "type": "soft_hard",
                "rule": "Мягкий знак (Ь) вместо твердого (Ъ)",
                "position": None
            }
        return None

    # ========================================
    # ПРАВИЛО 15: hard_soft (Ъ вместо Ь)
    # ========================================
    def apply_hard_soft(self, word: str) -> dict:
        if 'ь' in word or 'Ь' in word:
            error_word = word.replace('ь', 'ъ').replace('Ь', 'Ъ')
            return {
                "original": word,
                "error": error_word,
                "type": "hard_soft",
                "rule": "Твердый знак (Ъ) вместо мягкого (Ь)",
                "position": None
            }
        return None

    # ========================================
    # ПРАВИЛО 16: single_double (Одна согласная вместо двух)
    # ========================================
    def apply_single_double(self, word: str) -> dict:
        # Ищем любую двойную букву (.)\1
        if re.search(r'(.)\1', word):
            # Заменяем первую найденную двойную букву на одинарную
            error_word = re.sub(r'(.)\1', r'\1', word, count=1)
            return {
                "original": word,
                "error": error_word,
                "type": "single_double",
                "rule": "Одна согласная вместо двойной",
                "position": None
            }
        return None

    # ========================================
    # ПРАВИЛО 17: double_single (Две согласные вместо одной)
    # ========================================
    def apply_double_single(self, word: str) -> dict:
        # Список согласных для дублирования
        consonants = 'бвгдджзйклмнпрстфхцчшщ'
        # Ищем первую согласную в слове
        match = re.search(f'[{consonants}]', word, re.IGNORECASE)
        if match:
            idx = match.start()
            # Дублируем её
            error_word = word[:idx+1] + word[idx] + word[idx+1:]
            return {
                "original": word,
                "error": error_word,
                "type": "double_single",
                "rule": "Двойная согласная вместо одинарной",
                "position": None
            }
        return None

        # ========================================
    # ПРАВИЛО 18: e_yo (Е вместо Ё)
    # ========================================
    def apply_e_yo(self, word: str) -> dict:
        if 'ё' in word or 'Ё' in word:
            error_word = word.replace('ё', 'е').replace('Ё', 'Е')
            return {
                "original": word,
                "error": error_word,
                "type": "e_yo",
                "rule": "Буква Ё заменена на Е",
                "position": None
            }
        return None

    # ========================================
    # ПРАВИЛО 19: pol_fused (Слитно вместо дефиса для ПОЛ-)
    # ========================================
    def apply_pol_fused(self, word: str) -> dict:
        word_lower = word.lower()
        if word_lower.startswith('пол-'):
            error_word = 'пол' + word[4:]
            if word[0].isupper():
                error_word = error_word.capitalize()
            return {
                "original": word,
                "error": error_word,
                "type": "pol_fused",
                "rule": "Дефис после ПОЛ- удалён (пол-лимона → поллимона)",
                "position": None
            }
        return None

    # ========================================
    # ПРАВИЛО 20: pol_hyphen (Дефис вместо слитно для ПОЛ-)
    # ========================================
    def apply_pol_hyphen(self, word: str) -> dict:
        word_lower = word.lower()
        # Если начинается с "пол" и дальше идёт согласная (кроме 'л'), 
        # то по правилам должно быть слитно. Мы добавим дефис для ошибки.
        if word_lower.startswith('пол') and len(word) > 3:
            next_char = word_lower[3]
            if next_char in 'бвгджзйкмнпрстфхцчшщ':
                error_word = 'пол-' + word[3:]
                if word[0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": word,
                    "error": error_word,
                    "type": "pol_hyphen",
                    "rule": "Добавлен лишний дефис после ПОЛ (полдома → пол-дома)",
                    "position": None
                }
        return None

    # ========================================
    # ПРАВИЛО 21: ii_ie_prep (Производные предлоги -ИИ вместо -ИЕ)
    # ========================================
    def apply_ii_ie_prep(self, word: str) -> dict:
        word_lower = word.lower()
        # Список корней, где часто путают -ИЕ и -ИИ
        stems = ['течени', 'продолжени', 'заключени']
        for stem in stems:
            if word_lower.startswith(stem) and word_lower.endswith('ии'):
                error_word = word_lower[:-1] + 'е'
                if word[0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": word,
                    "error": error_word,
                    "type": "ii_ie_prep",
                    "rule": f"Окончание -ИИ заменено на -ИЕ в производном предлоге ({stem}ии → {stem}е)",
                    "position": None
                }
        return None

    # ========================================
    # ПРАВИЛО 22: swap_adj (Перестановка соседних букв)
    # ========================================
    def apply_swap_adj(self, word: str) -> dict:
        if len(word) < 4:
            return None
        # Выбираем случайную позицию для перестановки (не первую букву, чтобы не ломать регистр)
        idx = random.randint(1, len(word) - 2)
        error_word = word[:idx] + word[idx+1] + word[idx] + word[idx+2:]
        return {
            "original": word,
            "error": error_word,
            "type": "swap_adj",
            "rule": f"Перестановка соседних букв '{word[idx]}' и '{word[idx+1]}'",
            "position": None
        }

    # ========================================
    # ПРАВИЛО 23: swap_dist (Перестановка несоседних букв)
    # ========================================
    def apply_swap_dist(self, word: str) -> dict:
        if len(word) < 5:
            return None
        # Выбираем две буквы на расстоянии
        idx1 = random.randint(1, len(word) - 3)
        idx2 = random.randint(idx1 + 2, len(word) - 1)
        word_list = list(word)
        word_list[idx1], word_list[idx2] = word_list[idx2], word_list[idx1]
        error_word = ''.join(word_list)
        return {
            "original": word,
            "error": error_word,
            "type": "swap_dist",
            "rule": f"Перестановка несоседних букв '{word[idx1]}' и '{word[idx2]}'",
            "position": None
        }

        # ========================================
    # ПРАВИЛО 24: drop_vowel (Пропуск гласной)
    # ========================================
    def apply_drop_vowel(self, word: str) -> dict:
        vowels = 'аеиоуыэюяё'
        # Ищем гласную не на первой позиции (чтобы не ломать регистр)
        for i in range(1, len(word)):
            if word[i].lower() in vowels:
                error_word = word[:i] + word[i+1:]
                return {
                    "original": word,
                    "error": error_word,
                    "type": "drop_vowel",
                    "rule": f"Пропущена гласная '{word[i]}' на позиции {i}",
                    "position": None
                }
        return None

    # ========================================
    # ПРАВИЛО 25: drop_consonant (Пропуск согласной)
    # ========================================
    def apply_drop_consonant(self, word: str) -> dict:
        consonants = 'бвгдджзйклмнпрстфхцчшщ'
        # Ищем согласную не на первой позиции
        for i in range(1, len(word)):
            if word[i].lower() in consonants:
                error_word = word[:i] + word[i+1:]
                return {
                    "original": word,
                    "error": error_word,
                    "type": "drop_consonant",
                    "rule": f"Пропущена согласная '{word[i]}' на позиции {i}",
                    "position": None
                }
        return None

    # ========================================
    # ПРАВИЛО 26: duplicate (Дублирование буквы)
    # ========================================
    def apply_duplicate(self, word: str) -> dict:
        if len(word) < 2:
            return None
        # Выбираем случайную позицию для дублирования (не первую букву)
        idx = random.randint(1, len(word) - 1)
        error_word = word[:idx] + word[idx] + word[idx:]
        return {
            "original": word,
            "error": error_word,
            "type": "duplicate",
            "rule": f"Дублирована буква '{word[idx]}' на позиции {idx}",
            "position": None
        }

    # ========================================
    # ПРАВИЛО 27: replace_phonetic (Фонетическая замена)
    # ========================================
    def apply_replace_phonetic(self, word: str) -> dict:
        # Фонетические пары замен
        phonetic_pairs = {
            'а': 'о', 'о': 'а',
            'е': 'и', 'и': 'е',
            'д': 'т', 'т': 'д',
            'з': 'с', 'с': 'з',
            'в': 'ф', 'ф': 'в',
            'ж': 'ш', 'ш': 'ж',
            'б': 'п', 'п': 'б',
            'г': 'к', 'к': 'г',
        }
        # Ищем букву для замены (не первую)
        for i in range(1, len(word)):
            char = word[i].lower()
            if char in phonetic_pairs:
                new_char = phonetic_pairs[char]
                # Сохраняем регистр
                if word[i].isupper():
                    new_char = new_char.upper()
                error_word = word[:i] + new_char + word[i+1:]
                return {
                    "original": word,
                    "error": error_word,
                    "type": "replace_phonetic",
                    "rule": f"Фонетическая замена '{word[i]}' → '{new_char}' на позиции {i}",
                    "position": None
                }
        return None

    # ========================================
    # ПРАВИЛО 28: replace_keyboard (Клавиатурная замена)
    # ========================================
    def apply_replace_keyboard(self, word: str) -> dict:
        # Карта соседних клавиш русской раскладки ЙЦУКЕН
        keyboard_neighbors = {
            'й': ['ц', 'у'], 'ц': ['й', 'у', 'к'], 'у': ['ц', 'к', 'е'],
            'к': ['у', 'е', 'н'], 'е': ['у', 'к', 'н', 'г'], 'н': ['е', 'г', 'ш'],
            'г': ['н', 'ш', 'щ'], 'ш': ['г', 'щ', 'з'], 'щ': ['ш', 'з', 'х'],
            'з': ['щ', 'х', 'ъ'], 'х': ['з', 'ъ'], 'ъ': ['з'],
            'ф': ['ы', 'в'], 'ы': ['ф', 'в', 'а'], 'в': ['ы', 'а', 'п'],
            'а': ['в', 'п', 'р'], 'п': ['а', 'р', 'о'], 'р': ['п', 'о', 'л'],
            'о': ['р', 'л', 'д'], 'л': ['о', 'д', 'ж'], 'д': ['л', 'ж', 'э'],
            'ж': ['д', 'э'], 'э': ['д', 'ж'],
            'я': ['ч', 'с'], 'ч': ['я', 'с', 'м'], 'с': ['ч', 'м', 'и'],
            'м': ['с', 'и', 'т'], 'и': ['м', 'т', 'ь'], 'т': ['и', 'ь', 'б'],
            'ь': ['т', 'б', 'ю'], 'б': ['ь', 'ю'], 'ю': ['ь', 'б', '.'],
            '.': ['ю'],
        }
        # Ищем букву для замены (не первую)
        for i in range(1, len(word)):
            char = word[i].lower()
            if char in keyboard_neighbors:
                neighbors = keyboard_neighbors[char]
                new_char = random.choice(neighbors)
                # Сохраняем регистр
                if word[i].isupper():
                    new_char = new_char.upper()
                error_word = word[:i] + new_char + word[i+1:]
                return {
                    "original": word,
                    "error": error_word,
                    "type": "replace_keyboard",
                    "rule": f"Клавиатурная замена '{word[i]}' → '{new_char}' (соседняя клавиша)",
                    "position": None
                }
        return None

    # ========================================
    # ПРАВИЛО 29: lower_upper (Строчная вместо заглавной)
    # ========================================
    def apply_lower_upper(self, word: str) -> dict:
        if len(word) > 0 and word[0].isupper():
            error_word = word[0].lower() + word[1:]
            return {
                "original": word,
                "error": error_word,
                "type": "lower_upper",
                "rule": "Первая буква заменена на строчную",
                "position": None
            }
        return None

    # ========================================
    # ПРАВИЛО 30: upper_lower (Заглавная вместо строчной)
    # ========================================
    def apply_upper_lower(self, word: str) -> dict:
        if len(word) > 0 and word[0].islower():
            error_word = word[0].upper() + word[1:]
            return {
                "original": word,
                "error": error_word,
                "type": "upper_lower",
                "rule": "Первая буква заменена на заглавную",
                "position": None
            }
        return None

        # ========================================
    # ПРАВИЛО 31: hyphen_fused (Дефис → слитно)
    # ========================================
    def apply_hyphen_fused(self, word: str) -> dict:
        """Убирает дефис: из-за → изза, как-то → както"""
        if '-' in word:
            error_word = word.replace('-', '')
            return {
                "original": word,
                "error": error_word,
                "type": "hyphen_fused",
                "rule": "Дефис удалён (слитное написание вместо дефисного)",
                "position": None
            }
        return None

    # ========================================
    # ПРАВИЛО 32: fused_hyphen (Слитно → дефис)
    # ========================================
    def apply_fused_hyphen(self, word: str) -> dict:
        if '-' in word:
            return None
        word_lower = word.lower()
        particle_suffixes = ['то', 'либо', 'нибудь']
        particle_prefixes = ['кое']
        
        # СНАЧАЛА проверяем приставки
        for prefix in particle_prefixes:
            if word_lower.startswith(prefix) and len(word) > len(prefix) + 1:
                error_word = word[:len(prefix)] + '-' + word[len(prefix):]
                return {
                    "original": word,
                    "error": error_word,
                    "type": "fused_hyphen",
                    "rule": f"Добавлен дефис после приставки '{prefix}-'",
                    "position": None
                }
        
        # ПОТОМ проверяем суффиксы
        for suffix in particle_suffixes:
            if word_lower.endswith(suffix) and len(word) > len(suffix) + 1:
                split_idx = len(word) - len(suffix)
                error_word = word[:split_idx] + '-' + word[split_idx:]
                return {
                    "original": word,
                    "error": error_word,
                    "type": "fused_hyphen",
                    "rule": f"Добавлен дефис перед частицей '-{suffix}'",
                    "position": None
                }
        
        return None

    # ========================================
    # ПРАВИЛО 33: adv_split (Раздельно вместо слитно для наречий)
    # ========================================
    def apply_adv_split(self, word: str) -> dict:
        """Разбивает слитное наречие на два слова: вблизи → в близи"""
        word_lower = word.lower()
        # Распространённые слитные наречия
        fused_adverbs = [
            ('вблизи', 'в', 'близи'),
            ('впоследствии', 'в', 'последствии'),
            ('впоследствии', 'в', 'последствии'),
            ('вобщем', 'в', 'общем'),
            ('вначале', 'в', 'начале'),
            ('впоследствии', 'в', 'последствии'),
            ('исподтишка', 'испод', 'тишка'),
            ('невзначай', 'не', 'взначай'),
            ('невпопад', 'не', 'впопад'),
            ('впоследствии', 'в', 'последствии'),
        ]
        for fused, part1, part2 in fused_adverbs:
            if word_lower == fused:
                error_word = f"{part1} {part2}"
                if word[0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": word,
                    "error": error_word,
                    "type": "adv_split",
                    "rule": f"Наречие '{fused}' разбито на '{part1} {part2}'",
                    "position": None
                }
        return None

    # ========================================
    # ПРАВИЛО 34: adv_fused (Слитно вместо раздельно для наречий)
    # ========================================
    def apply_adv_fused(self, words: list, idx: int) -> dict:
        """Склеивает раздельное наречие: в близи → вблизи"""
        if idx <= 0:
            return None
        prev_word = words[idx-1].lower()
        curr_word = words[idx].lower()
        
        # Пары (первая часть, вторая часть, слитное написание)
        split_adverbs = [
            ('в', 'близи', 'вблизи'),
            ('в', 'последствии', 'впоследствии'),
            ('в', 'общем', 'вобщем'),
            ('в', 'начале', 'вначале'),
            ('не', 'взначай', 'невзначай'),
            ('не', 'впопад', 'невпопад'),
            ('испод', 'тишка', 'исподтишка'),
        ]
        
        for part1, part2, fused in split_adverbs:
            if prev_word == part1 and curr_word == part2:
                error_word = fused
                if words[idx-1][0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": f"{words[idx-1]} {words[idx]}",
                    "error": error_word,
                    "type": "adv_fused",
                    "rule": f"Наречие '{part1} {part2}' склеено в '{fused}'",
                    "position": idx,
                    "prev_position": idx - 1
                }
        return None

    # ========================================
    # ПРАВИЛО 35: prep_fused (Слитно вместо раздельно для предлогов)
    # ========================================
    def apply_prep_fused(self, words: list, idx: int) -> dict:
        """Склеивает раздельный предлог: в течение → втечение"""
        if idx <= 0:
            return None
        prev_word = words[idx-1].lower()
        curr_word = words[idx].lower()
        
        # Пары (предлог, существительное, ошибочное слитное написание)
        split_preps = [
            ('в', 'течение', 'втечение'),
            ('в', 'продолжение', 'впродолжение'),
            ('в', 'заключение', 'взаключение'),
            ('в', 'следствие', 'вследствие'),
            ('не', 'смотря', 'несмотря'),
            ('не', 'взирая', 'невзирая'),
        ]
        
        for part1, part2, fused in split_preps:
            if prev_word == part1 and curr_word == part2:
                error_word = fused
                if words[idx-1][0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": f"{words[idx-1]} {words[idx]}",
                    "error": error_word,
                    "type": "prep_fused",
                    "rule": f"Предлог '{part1} {part2}' склеен в '{fused}'",
                    "position": idx,
                    "prev_position": idx - 1
                }
        return None

    # ========================================
    # ПРАВИЛО 36: conj_split (Раздельно вместо слитно для союзов)
    # ========================================
    def apply_conj_split(self, word: str) -> dict:
        """Разбивает слитный союз на два слова: зато → за то"""
        word_lower = word.lower()
        fused_conjunctions = [
            ('зато', 'за', 'то'),
            ('зачем', 'за', 'чем'),
            ('отчего', 'от', 'чего'),
            ('почему', 'по', 'чему'),
            ('также', 'так', 'же'),
            ('тоже', 'то', 'же'),
            ('чтобы', 'что', 'бы'),
            ('потому', 'по', 'тому'),
        ]
        for fused, part1, part2 in fused_conjunctions:
            if word_lower == fused:
                error_word = f"{part1} {part2}"
                if word[0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": word,
                    "error": error_word,
                    "type": "conj_split",
                    "rule": f"Союз '{fused}' разбит на '{part1} {part2}'",
                    "position": None
                }
        return None

    # ========================================
    # ПРАВИЛО 37: conj_fused (Слитно вместо раздельно для союзов)
    # ========================================
    def apply_conj_fused(self, words: list, idx: int) -> dict:
        """Склеивает раздельный союз: за то → зато"""
        if idx <= 0:
            return None
        prev_word = words[idx-1].lower()
        curr_word = words[idx].lower()
        
        split_conjunctions = [
            ('за', 'то', 'зато'),
            ('за', 'чем', 'зачем'),
            ('от', 'чего', 'отчего'),
            ('по', 'чему', 'почему'),
            ('так', 'же', 'также'),
            ('то', 'же', 'тоже'),
            ('что', 'бы', 'чтобы'),
            ('по', 'тому', 'потому'),
        ]
        
        for part1, part2, fused in split_conjunctions:
            if prev_word == part1 and curr_word == part2:
                error_word = fused
                if words[idx-1][0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": f"{words[idx-1]} {words[idx]}",
                    "error": error_word,
                    "type": "conj_fused",
                    "rule": f"Союз '{part1} {part2}' склеен в '{fused}'",
                    "position": idx,
                    "prev_position": idx - 1
                }
        return None

    # ========================================
    # ПРАВИЛО 38: particle_no_hyphen (Без дефиса для частиц)
    # ========================================
    def apply_particle_no_hyphen(self, word: str) -> dict:
        """Убирает дефис у частиц: кто-то → кто то"""
        word_lower = word.lower()
        particle_suffixes = ['-то', '-либо', '-нибудь', '-ка', '-ко']
        particle_prefixes = ['кое-', 'кто-', 'что-', 'где-', 'когда-', 'как-', 'почему-']
        
        for suffix in particle_suffixes:
            if word_lower.endswith(suffix):
                split_idx = len(word) - len(suffix) + 1  # +1 чтобы убрать дефис
                error_word = word[:split_idx-1] + ' ' + word[split_idx:]
                return {
                    "original": word,
                    "error": error_word,
                    "type": "particle_no_hyphen",
                    "rule": f"Дефис перед частицей '{suffix}' заменён на пробел",
                    "position": None
                }
        
        for prefix in particle_prefixes:
            if word_lower.startswith(prefix):
                split_idx = len(prefix) - 1  # позиция дефиса
                error_word = word[:split_idx] + ' ' + word[split_idx+1:]
                return {
                    "original": word,
                    "error": error_word,
                    "type": "particle_no_hyphen",
                    "rule": f"Дефис после '{prefix[:-1]}' заменён на пробел",
                    "position": None
                }
        
        return None

        # ========================================
    # ПРАВИЛО 39: translit_phonetic (Фонетические замены в заимствованиях)
    # ========================================
    def apply_translit_phonetic(self, word: str) -> dict:
        """
        Применяет фонетические замены, типичные для заимствованных слов.
        Работает с любыми словами, содержащими характерные паттерны.
        """
        word_lower = word.lower()
        
        # Общие паттерны ошибок в заимствованных словах
        patterns = [
            ('ер', 'ор', 'er → or'),       # менеджер → менеджор
            ('е', 'э', 'e → э'),            # интернет → интэрнет
            ('и', 'ы', 'i → ы'),            # бизнес → бизныс
            ('а', 'э', 'a → э'),            # маркетинг → мэргетинг
            ('о', 'а', 'o → a'),            # компьютер → кампьютер
            ('и', 'е', 'i → e'),            # дизайн → дезайн
        ]
        
        for pattern_from, pattern_to, rule_name in patterns:
            if pattern_from in word_lower:
                error_word = word_lower.replace(pattern_from, pattern_to, 1)
                if word[0].isupper():
                    error_word = error_word.capitalize()
                return {
                    "original": word,
                    "error": error_word,
                    "type": "translit_phonetic",
                    "rule": f"Типичная ошибка в заимствованном слове: {rule_name}",
                    "position": None
                }
        return None

    # ========================================
    # ПРАВИЛО 40: translit_swap (Перестановка в длинных словах)
    # ========================================
    def apply_translit_swap(self, word: str) -> dict:
        """
        Переставляет буквы в длинных словах (типично для заимствований).
        Работает со словами длиннее 6 букв.
        """
        if len(word) < 7:
            return None
        
        # Выбираем случайную позицию для перестановки (не первую букву)
        idx = random.randint(2, len(word) - 2)
        error_word = word[:idx] + word[idx+1] + word[idx] + word[idx+2:]
        
        return {
            "original": word,
            "error": error_word,
            "type": "translit_swap",
            "rule": f"Перестановка букв '{word[idx]}' и '{word[idx+1]}' в длинном слове",
            "position": None
        }

    # ========================================
    # ПРАВИЛО 41: name_translit (Ошибки в именах собственных)
    # ========================================
    def apply_name_translit(self, word: str) -> dict:
        """
        Применяет типичные ошибки транслитерации к словам с заглавной буквы.
        Работает с любыми именами собственными.
        """
        # Проверяем, что слово начинается с заглавной буквы (имя собственное)
        if not word[0].isupper():
            return None
        
        word_lower = word.lower()
        
        # Типичные ошибки транслитерации
        translit_errors = [
            ('ш', 'с', 'ш → с'),      # Шекспир → Секспир
            ('э', 'е', 'э → е'),       # Эйнштейн → Ейнштейн
            ('й', 'и', 'й → и'),       # Фрейд → Фреид
            ('о', 'а', 'о → а'),       # Наполеон → Напалеон
            ('е', 'и', 'е → и'),       # Шекспир → Шикспир
        ]
        
        for pattern_from, pattern_to, rule_name in translit_errors:
            if pattern_from in word_lower[1:]:  # Не трогаем первую букву
                # Находим позицию замены (не в первой букве)
                idx = word_lower.index(pattern_from, 1)
                error_word = word[:idx] + pattern_to + word[idx+1:]
                return {
                    "original": word,
                    "error": error_word,
                    "type": "name_translit",
                    "rule": f"Ошибка транслитерации имени: {rule_name}",
                    "position": None
                }
        return None


def process_text(text: str, rules: list, error_rate: float = 0.3) -> tuple:
    generator = ErrorGenerator()
    words = re.findall(r'\b\w+\b|[^\w\s]', text)
    result_words = []
    
    for idx, word in enumerate(words):
        # Пропускаем пунктуацию
        if not re.match(r'\b\w+\b', word):
            result_words.append(word)
            continue
            
        # С вероятностью error_rate применяем правило
        if random.random() < error_rate:
            applied = False
            for rule_func in rules:
                # Проверяем, принимает ли правило контекст (words, idx) или только word
                sig = inspect.signature(rule_func)
                if len(sig.parameters) == 1:
                    # Обычное правило (принимает только word)
                    error = rule_func(word)
                else:
                    # Контекстное правило (принимает words, idx)
                    error = rule_func(words, idx)
                
                if error:
                    error["position"] = len(result_words)
                    generator.errors.append(error)
                    
                    # ИСПРАВЛЕНИЕ: для правил, склеивающих слова, удаляем предыдущее слово
                    if error.get("type") in ["ne_fused", "adv_fused", "prep_fused", "conj_fused"]:
                        if result_words:
                            result_words.pop()  # Удаляем предыдущее слово (например, "не" или "в")
                    
                    result_words.append(error["error"])
                    applied = True
                    break
            
            if not applied:
                result_words.append(word)
        else:
            result_words.append(word)
    
    result_text = ' '.join(result_words)
    result_text = re.sub(r'\s+([,.!?;:])', r'\1', result_text)
    return result_text, generator.errors

if __name__ == "__main__":
    generator = ErrorGenerator()
    
    # ========================================
    # НОВЫЙ БЛОК: Обработка wiki.txt и сохранение в JSON
    # ========================================
    print("\n" + "=" * 80)
    print("ОБРАБОТКА ТЕКСТА И СОХРАНЕНИЕ В JSON")
    print("=" * 80)
    
    try:
        # Загружаем текст
        with open("wiki.txt", "r", encoding="utf-8") as f:
            text = f.read()
        print(f"✅ Загружен wiki.txt ({len(text)} символов)")
        
        # Собираем все правила из класса
        all_rules = [getattr(generator, name) for name in dir(generator) if name.startswith('apply_')]
        print(f"✅ Найдено {len(all_rules)} правил")
        
        # Обрабатываем текст (error_rate=0.2 означает, что ~20% слов будут изменены)
        error_text, errors = process_text(text, all_rules, error_rate=0.2)
        
        # Сохраняем ошибки в JSON
        with open("generated_errors.json", "w", encoding="utf-8") as f:
            json.dump(errors, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Внесено {len(errors)} ошибок")
        print(f"✅ Результаты сохранены в generated_errors.json")
        
        # Показываем первые 5 ошибок
        print("\n🔍 Примеры ошибок:")
        for err in errors[:5]:
            print(f"  {err['original']} → {err['error']} [{err['type']}]")
            
    except FileNotFoundError:
        print("❌ wiki.txt не найден. Положи файл в ту же папку, что и скрипт.")
