#!/usr/bin/env python3
"""Create synthetic corrupted Russian text and gold M2 from error_generator."""

from __future__ import annotations

import argparse
import difflib
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra_path in (str(ROOT), str(ROOT / "src")):
    if extra_path not in sys.path:
        sys.path.insert(0, extra_path)

from razdel import tokenize  # noqa: E402

from error_generator import ErrorGenerator, process_text  # noqa: E402
from grammophone.m2 import format_m2  # noqa: E402
from grammophone.types import FRAME_O, Edit, Sentence  # noqa: E402

CLEAN_SENTENCES = [
    "Он приехал в город утром.",
    "Надо хорошо учиться, чтобы сдать экзамен.",
    "Мы сделали домашнее задание и пошли гулять.",
    "Она написала длинное письмо другу.",
    "В комнате было светло и уютно.",
    "Ребята быстро побежали к реке.",
    "Мама приготовила вкусный обед.",
    "Этот дом построили много лет назад.",
    "Он много читает и знает историю.",
    "Летом мы поедем на море.",
    "Кто-то оставил книгу на столе.",
    "Всё получилось лучше, чем мы ожидали.",
    "Солнце медленно поднималось над лесом.",
    "Мальчик решил задачу без ошибок.",
    "Они встретились около школы после уроков.",
    "Я думаю, что это правильное решение.",
    "Ветер стих, и наступила тишина.",
    "Дедушка рассказал интересную историю.",
    "Мы долго искали нужную улицу.",
    "Она уверенно ответила на вопрос.",
    "Дети играли во дворе до вечера.",
    "Нужно внимательно проверять работу.",
    "Он закончил университет в прошлом году.",
    "Каждый день он ходит на работу.",
    "Мы не знаем, что будет дальше.",
    "Эта книга показалась мне интересной.",
    "Он никогда не опаздывает на встречи.",
    "В парке растут высокие деревья.",
    "Она положила письмо в конверт.",
    "Мой друг любит путешествовать по стране.",
    "После дождя воздух стал чистым.",
    "Мы решили пойти в театр вечером.",
    "Он купил билеты на поезд заранее.",
    "Учитель объяснил новую тему классу.",
    "Врач посоветовал ему больше отдыхать.",
    "Эта задача решается очень просто.",
    "Они построили новый дом за городом.",
    "Я хочу научиться хорошо рисовать.",
    "Птицы улетели в тёплые края.",
    "На столе лежала раскрытая книга.",
    "Группа студентов успешно сдала экзамены.",
    "Рассказ о путешествии всем понравился.",
    "Мальчик съел яблоко и выпил воды.",
    "Объём работы оказался слишком большим.",
    "Прекрасный вид открывался с горы.",
    "Он съел пол-лимона и ушёл.",
    "Мы гуляли в течение часа.",
    "Он приехал из-за границы.",
    "Кто-то оставил кое-какие вещи.",
    "Он тоже пришёл, зато ненадолго.",
    "Я хочу, чтобы ты пришёл.",
    "Мы сидели вблизи дома.",
    "Мальчик объяснил правило.",
    "Мы плыли по морю на корабле.",
    "Он положил книгу на стол.",
    "Он вырос в деревне.",
    "Переводчик перевёл письмо.",
    "У меня есть ключик от замка.",
    "Бегущий человек быстро устал.",
    "Он хорошо слышит и видит.",
    "Каждый день он ходит в школу.",
    "Красный шар летел высоко.",
    "Нельзя опаздывать на урок.",
    "Я не знаю ответа.",
    "Полдома осталось без света.",
    "Мы говорили о течении реки.",
    "Он спрятался за то дерево.",
    "Шекспир написал много пьес.",
    "Менеджер подписал документы.",
    "В субботу мы пошли в класс.",
]


def _tokens(text: str) -> list[str]:
    return [tok.text for tok in tokenize(text) if tok.text]


def _norm(text: str) -> str:
    return " ".join(str(text).lower().replace("ё", "е").split())


def _match_slug(
    old_tokens: list[str],
    new_tokens: list[str],
    errors: list[dict],
    used: set[int],
) -> tuple[str, int | None]:
    old_join = _norm(" ".join(old_tokens))
    new_join = _norm(" ".join(new_tokens))
    old_flat = old_join.replace(" ", "")
    new_flat = new_join.replace(" ", "")
    best_idx: int | None = None
    best_score = 0
    for idx, err in enumerate(errors):
        if idx in used:
            continue
        err_text = _norm(err.get("error", ""))
        orig_text = _norm(err.get("original", ""))
        score = 0
        if err_text and (err_text == old_join or err_text.replace(" ", "") == old_flat):
            score += 4
        if orig_text and (
            orig_text == new_join or orig_text.replace(" ", "") == new_flat
        ):
            score += 4
        err_words = set(err_text.split())
        old_words = set(old_join.split())
        if err_words & old_words:
            score += 1
        orig_words = set(orig_text.split())
        new_words = set(new_join.split())
        if orig_words & new_words:
            score += 1
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx is not None:
        return str(errors[best_idx].get("type", "spell")), best_idx
    for idx, err in enumerate(errors):
        if idx not in used:
            return str(err.get("type", "spell")), idx
    return "spell", None


def _all_rules() -> list:
    generator = ErrorGenerator()
    return [
        getattr(generator, name)
        for name in dir(generator)
        if name.startswith("apply_")
    ]


def generate_synthetic(
    count: int = 500,
    seed: int = 42,
    error_rate: float = 0.2,
    out_text: str | Path = "examples/synthetic.txt",
    out_m2: str | Path = "examples/synthetic.gold.m2",
) -> tuple[Path, Path]:
    """Generate corrupted text and matching gold M2; return output paths."""

    random.seed(seed)
    rules = _all_rules()
    sentences: list[Sentence] = []
    edits_by_sentence: dict[int, list[Edit]] = {}
    slug_counts: Counter[str] = Counter()
    for idx in range(count):
        clean = CLEAN_SENTENCES[idx % len(CLEAN_SENTENCES)]
        shuffled_rules = list(rules)
        random.shuffle(shuffled_rules)
        corrupted, errors = process_text(
            clean, shuffled_rules, error_rate=error_rate
        )
        corrupted = corrupted.strip() or clean
        corr_tokens = _tokens(corrupted)
        clean_tokens = _tokens(clean)
        if not corr_tokens:
            corr_tokens = _tokens(clean)
            corrupted = clean
        matcher = difflib.SequenceMatcher(
            None, corr_tokens, clean_tokens, autojunk=False
        )
        edits: list[Edit] = []
        used: set[int] = set()
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            old_tokens = corr_tokens[i1:i2]
            new_tokens = clean_tokens[j1:j2]
            slug, err_idx = _match_slug(
                old_tokens, new_tokens, errors, used
            )
            if err_idx is not None:
                used.add(err_idx)
            edits.append(
                Edit(
                    start=i1,
                    end=i2,
                    repl=new_tokens,
                    type=slug,
                    source="synthetic",
                    conf=1.0,
                    frame=FRAME_O,
                )
            )
            slug_counts[slug] += 1
        sentences.append(
            Sentence(
                idx=idx,
                text=corrupted,
                o_tokens=corr_tokens,
                protected_o=set(),
            )
        )
        edits_by_sentence[idx] = edits
    text_path = Path(out_text)
    m2_path = Path(out_m2)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    m2_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(
        "\n".join(sentence.text for sentence in sentences) + "\n",
        encoding="utf-8",
    )
    m2_path.write_text(
        format_m2(sentences, edits_by_sentence, noop_style="line"),
        encoding="utf-8",
    )
    return text_path, m2_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic gold data")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--error-rate", type=float, default=0.2)
    parser.add_argument("--out-text", default="examples/synthetic.txt")
    parser.add_argument("--out-m2", default="examples/synthetic.gold.m2")
    args = parser.parse_args(argv)
    try:
        text_path, m2_path = generate_synthetic(
            count=args.count,
            seed=args.seed,
            error_rate=args.error_rate,
            out_text=args.out_text,
            out_m2=args.out_m2,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {text_path} and {m2_path} ({args.count} sentences)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
