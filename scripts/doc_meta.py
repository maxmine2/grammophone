"""Metadata for generated documentation: rule notes and generator coverage."""

from __future__ import annotations

RULE_INFO: dict[str, tuple[str, str, str]] = {
    "caps.sent_start": (
        "Sentence-initial lowercase word is capitalized.",
        "`привет мир` → `Привет мир` (test_caps_positive)",
        "Only token 0 is checked; lowercase after an opening quote is not capitalized.",
    ),
    "tsya": (
        "-тся/-ться disambiguation via context triggers and optional Stanza re-parse.",
        "`Нужно учится` → `Нужно учиться` (test_tsya_positive)",
        "Without Stanza uses trigger fallback; both/none-valid yields an ambiguous span; live Stanza unverified.",
    ),
    "nn.short_participle": (
        "Short participle with `нн` where the `н` variant is PRTS and the `нн` variant is not.",
        "`написанна` → `написана` (test_nn_short_positive)",
        "Heuristic: known non-adjectival words are skipped; precision not evaluated on real text.",
    ),
    "nn.generic": (
        "ADJF/PRTF/ADJS last n-cluster toggle when both variants are known and tag sets differ.",
        "`длинна` → `длина` (test_nn_generic_positive)",
        "Ambiguous; emits nothing without LLM arbitration.",
    ),
    "conj_split": (
        "Fused conjunction/adverb from the fixed table split into two tokens.",
        "`тоже` → `то же` (test_pairs_split_positive)",
        "Fixed table only; ambiguous; LLM-gated.",
    ),
    "conj_fused": (
        "Two-token fixed pair from the table merged into one token.",
        "`то же` → `тоже` (test_pairs_fused_positive)",
        "Fixed table only; ambiguous; LLM-gated.",
    ),
    "agree.adj_noun": (
        "Adjective/participle modifier of a NOUN: compare Case, Number, Gender (Sing).",
        "`красная стол` → `красный стол` (test_agree_adj_noun_positive)",
        "Stanza-only; skips PROPN heads and heads with conj children; live Stanza unverified.",
    ),
    "agree.subj_verb": (
        "Verb with nsubj (Case=Nom): past Number+Gender or present/future Person+Number.",
        "`Они идёт` → `Они идут` (test_agree_subj_verb_positive)",
        "Stanza-only; skips collective/numeral/quantifier subjects; live Stanza unverified.",
    ),
    "gov.prep_case": (
        "NOUN/PRON under ADP (deprel `case`) must use a case allowed by PREP_CASES.",
        "`к стол` → `к столу` (test_gov_prep_case_positive)",
        "UD `case` relation; up to 3 allowed cases; live Stanza unverified.",
    ),
    "pre_pri": (
        "Word with a wrong ПРЕ-/ПРИ- prefix where the toggled variant is the only known word.",
        "`превет` → `привет` (test_pre_pri_positive_and_negative)",
        "Dictionary-validated only; both-known words are skipped.",
    ),
    "alternating_vowel": (
        "Root alternation toggle (лаг/лож, раст/рос, ...) when only the toggled variant is known.",
        "`полагить` → `положить` (test_alternating_vowel_positive_and_negative)",
        "Fixed root list; dictionary-validated only.",
    ),
    "s_z_prefix": (
        "Initial з- corrected to с- when the с- variant is the only known word.",
        "`зделать` → `сделать` (test_prefix_rules_positive_and_negative)",
        "Dictionary-validated only; non-initial prefixes are not handled.",
    ),
    "z_s_prefix": (
        "Prefix з/с (раз-/рас-, без-/бес-, ...) corrected by following consonant voicing.",
        "`разписать` → `расписать` (test_prefix_rules_positive_and_negative)",
        "Fixed prefix list; dictionary-validated only.",
    ),
    "schik_chik": (
        "-щик/-чик suffix corrected by preceding stem consonant (д, т, з, с, ж).",
        "`переводщик` → `переводчик` (test_suffix_rules_positive_and_negative)",
        "Dictionary-validated; loanword exceptions not modeled.",
    ),
    "ik_ek": (
        "-ик/-ек suffix toggle when only the toggled variant is known.",
        "`ключек` → `ключик` (test_suffix_rules_positive_and_negative)",
        "Dictionary-validated only.",
    ),
    "ashch_ushch": (
        "Participle -ущ-/-ющ-/-ащ-/-ящ- toggle when only the toggled variant is known.",
        "`ищащий` → `ищущий` (test_suffix_rules_positive_and_negative)",
        "Dictionary-validated only; no conjugation analysis.",
    ),
    "et_it": (
        "3rd-person singular verb -ит/-ет toggle validated as a known verb form.",
        "`делаит` → `делает` (test_ending_rules_positive_and_negative)",
        "Dictionary-validated; both-known forms are skipped.",
    ),
    "yt_it": (
        "-ыт after a hushing consonant corrected to -ит for a known 3sg verb.",
        "`слышыт` → `слышит` (test_ending_rules_positive_and_negative)",
        "Dictionary-validated only.",
    ),
    "yy_iy": (
        "Adjective -ый/-ий ending toggle validated as a known adjective.",
        "`хорошый` → `хороший` (test_ending_rules_positive_and_negative)",
        "Dictionary-validated; both-known forms are skipped.",
    ),
    "single_double": (
        "Single consonant doubled when the doubled variant is a known word.",
        "`граматика` → `грамматика` (test_geminate_rules_positive_and_negative)",
        "Dictionary-validated only; includes н; known proper-name candidates are skipped.",
    ),
    "double_single": (
        "Doubled consonant collapsed when the collapsed variant is a known word.",
        "`ппрограмма` → `программа` (test_geminate_rules_positive_and_negative)",
        "Dictionary-validated only; includes н; known proper-name candidates are skipped.",
    ),
    "duplicate": (
        "Repeated adjacent vowel or ь/ъ removed when the collapsed form is a known word.",
        "`соообщил` → `сообщил` (test_duplicate_positive_and_negative)",
        "Dictionary-validated; duplicated consonants are covered by double_single.",
    ),
    "drop_vowel": (
        "Missing vowel inserted when exactly one known candidate matches the typo family.",
        "`вдовль` → `вдоволь` (test_drop_vowel_positive_and_negative)",
        "Dictionary-validated; rare words need an extra dictionary.",
    ),
    "drop_consonant": (
        "Missing consonant or sign inserted when exactly one known candidate matches.",
        "`машинално` → `машинально` (test_drop_consonant_positive_and_negative)",
        "Dictionary-validated; rare words need an extra dictionary.",
    ),
    "swap_adj": (
        "Adjacent letters swapped when exactly one known candidate matches the same POS family.",
        "`плнаы` → `планы` (test_swap_positive_and_negative)",
        "Dictionary-validated; also covers translit_swap; capitalization and proper names are guarded.",
    ),
    "swap_dist": (
        "Two non-adjacent letters swapped when exactly one known candidate matches.",
        "`Поюнм` → `Помню` (test_swap_positive_and_negative)",
        "Dictionary-validated; POS compatibility required; can miss multi-edit errors.",
    ),
    "unstressed_dict": (
        "Vowel confusion (а/о, е/и, я/е) corrected when exactly one known candidate matches.",
        "`митодика` → `методика` (test_substitution_rules_positive_and_negative)",
        "Dictionary-validated; ambiguous known-word homographs require context or a frequency list.",
    ),
    "replace_phonetic": (
        "Consonant phonetic confusion (д/т, з/с, в/ф, ж/ш, б/п, г/к) corrected by dictionary.",
        "`нушно` → `нужно` (test_substitution_rules_positive_and_negative)",
        "Consonant pairs only; vowel pairs are covered by unstressed_dict.",
    ),
    "replace_keyboard": (
        "Keyboard-neighbor substitution corrected when exactly one known candidate matches.",
        "`вилом` → `видом` (test_substitution_rules_positive_and_negative)",
        "Dictionary-validated; POS compatibility and tag overlap choose among candidates.",
    ),
    "translit_phonetic": (
        "Lowercase loanword spelling (е/э, и/ы, а/э, ер/ор) corrected by dictionary.",
        "`кофэ` → `кофе` (test_substitution_rules_positive_and_negative)",
        "Dictionary-validated; rare loanwords need an extra dictionary.",
    ),
    "name_translit": (
        "Capitalized proper-name transliteration corrected when exactly one known candidate matches.",
        "`Дэтройте` → `Детройте` (test_substitution_rules_positive_and_negative)",
        "Dictionary-validated; proper-name source tokens fall back to name patterns only.",
    ),
    "soft_hard": (
        "ь before е/ё/ю/я corrected to ъ when the ъ variant is the only known word.",
        "`обьявление` → `объявление` (test_sign_rules_positive_and_negative)",
        "Dictionary-validated only.",
    ),
    "hard_soft": (
        "ъ corrected to ь when the ь variant is the only known word.",
        "`семъя` → `семья` (test_sign_rules_positive_and_negative)",
        "Dictionary-validated only.",
    ),
    "pol_fused": (
        "Missing hyphen in пол- before a vowel, л or capital letter when the rest is known.",
        "`поллимона` → `пол-лимона` (test_pol_rules_positive_and_negative)",
        "Requires the remainder to be a known word; dictionary-validated.",
    ),
    "pol_hyphen": (
        "Extra hyphen in пол- before a lowercase consonant other than л.",
        "`пол-дома` → `полдома` (test_pol_rules_positive_and_negative)",
        "Requires the fused variant to be a known word.",
    ),
    "ne_split": (
        "Separate не + word fused when the fused word is known; definite words det, others LLM-gated.",
        "`не льзя` → `нельзя` (test_ne_rules_positive_and_negative)",
        "General pairs are ambiguous and require LLM arbitration.",
    ),
    "ne_fused": (
        "Fused неX split into не X when X is known and the fused token is unknown.",
        "`незнаю` → `не знаю` (test_ne_rules_positive_and_negative)",
        "Dictionary-validated only; known fused words are not split.",
    ),
    "hyphen_fused": (
        "Fixed fused particle/hyphen word restored from the hyphen table.",
        "`ктото` → `кто-то` (test_hyphen_rules_positive_and_negative)",
        "Fixed table only.",
    ),
    "fused_hyphen": (
        "Extra hyphen removed when the fused token is the only known word.",
        "`за-то` → `зато` (test_hyphen_rules_positive_and_negative)",
        "Excludes valid hyphenated table entries and пол- words.",
    ),
    "particle_no_hyphen": (
        "Two-token particle pair from the fixed table joined with a hyphen.",
        "`кто то` → `кто-то` (test_hyphen_rules_positive_and_negative)",
        "Fixed table only; both tokens are replaced.",
    ),
    "adv_split": (
        "Fixed adverb split pair fused (ambiguous, LLM-gated).",
        "`в близи` → `вблизи` (test_phrase_rules_positive_and_negative)",
        "Fixed table only; ambiguous; LLM-gated.",
    ),
    "adv_fused": (
        "Fixed fused adverb correction split into two tokens.",
        "`вобщем` → `в общем` (test_phrase_rules_positive_and_negative)",
        "Fixed table only; both parts must be known words.",
    ),
    "prep_fused": (
        "Fused preposition split (det) or split preposition fused (ambiguous, LLM-gated).",
        "`втечение` → `в течение` (test_phrase_rules_positive_and_negative)",
        "Ambiguous split pairs require a following `на` and LLM arbitration.",
    ),
    "ii_ie_prep": (
        "в + течение/продолжение/заключение -ие/-ии toggle (ambiguous, LLM-gated).",
        "`в течение` → `в течении` (test_phrase_rules_positive_and_negative)",
        "Noun vs preposition choice is semantic; LLM-gated.",
    ),
    "comma.subordinate": (
        "Insert a comma before a subordinate-clause conjunction or relative word.",
        "`Он сказал что придёт` → `Он сказал, что придёт` (test_comma_subordinate_positive_and_negative)",
        "Heuristic list; skips compound conjunctions and preceding coordinating conjunctions.",
    ),
    "comma.intro": (
        "Insert a comma before/after an introductory word or phrase.",
        "`Конечно он придёт` → `Конечно, он придёт` (test_comma_intro_positive_and_negative)",
        "Fixed intro list; ambiguous words like `однако` and `наконец` are skipped.",
    ),
    "comma.coord": (
        "Insert a comma before `а`/`но` when both sides contain a verb.",
        "`Он пришёл а она ушла` → `Он пришёл, а она ушла` (test_comma_coord_positive_and_negative)",
        "Only `а`/`но` with verbs on both sides; other conjunctions are not covered.",
    ),
    "comma.gerund": (
        "Insert commas around a single-token gerund when neighbors are not dependents.",
        "`Он улыбаясь вошёл` → `Он, улыбаясь, вошёл` (test_comma_gerund_positive_and_negative)",
        "Skips gerund phrases with dependent words; prepositional `спустя` excluded.",
    ),
    "comma.dangling": (
        "Delete a comma placed directly after a preposition before a word.",
        "`Он был в, доме` → `Он был в доме` (test_comma_dangling_positive_and_negative)",
        "Only commas immediately after a single-token preposition are removed.",
    ),
}

RULE_INFO.update({
    "abbrev_dot": (
        "Graphic abbreviations `др`, `им`, `ул`, `руб` receive the missing final dot in context.",
        "`и др` → `и др.` (test_loan_and_abbrev_rules)",
        "Fixed context list only; spacing inside multi-letter abbreviations is not visible at token level.",
    ),
    "numeral_ordinal": (
        "Ordinal suffix after digits is normalized (`3-ий`, `5-ый` → `3-й`, `5-й`).",
        "`3-ий` → `3-й` (test_loan_and_abbrev_rules)",
        "Numeric ordinal tokens are exempted from digit protection; other number formatting is untouched.",
    ),
    "numeral_roman": (
        "Lowercase Roman numeral before `век`/`столетие` is uppercased.",
        "`xix век` → `XIX век` (test_loan_and_abbrev_rules)",
        "Requires a following century word; Roman numerals in other contexts are skipped.",
    ),
    "abbrev_lower_case": (
        "Abbreviation case: `вуз` lowercase (except sentence-initial `Вуз`), `ЗАГС` uppercase.",
        "`он ВУЗ` → `он вуз` (test_loan_and_abbrev_rules)",
        "Fixed list; overlaps `caps.abbr` for this pair.",
    ),
    "caps.proper_name": (
        "Lowercase token whose only parses are proper-name tags (Name/Surn/Geox/Orgn/Trad) is capitalized.",
        "`москва` → `Москва` (test_caps_rules)",
        "Uses pymorphy tags; ambiguous common/proper homographs are skipped.",
    ),
    "caps.earth_moon": (
        "`земля`/`луна`/`солнце` capitalized in an astronomy context.",
        "`планета земля` → `планета Земля` (test_caps_rules)",
        "Fixed astronomy trigger words; other contexts stay lowercase.",
    ),
    "caps.org_phrase": (
        "Fixed phrases of organizations/holidays/documents receive their normative capitalization.",
        "`новый год` → `Новый год` (test_caps_rules)",
        "Fixed phrase list only.",
    ),
    "caps.position": (
        "Official title phrases are capitalized (`президент рф` → `Президент РФ`).",
        "`президент рф` → `Президент РФ` (test_caps_rules)",
        "Fixed phrase list; ordinary `президент` stays lowercase.",
    ),
    "caps.vy": (
        "Polite `вы`/`ваш` forms are capitalized in a letter marked by `уважаемый`.",
        "`уважаемый иван, вы пришли` → `… Вы пришли` (test_caps_rules)",
        "Only triggered by a polite marker token in the sentence.",
    ),
    "caps.lower_common": (
        "Mid-sentence capitalized months, weekdays, languages, nationalities and demonyms are lowercased.",
        "`он Русский` → `он русский` (test_caps_rules)",
        "Uses pymorphy lemmas and common-parse guard; sentence start and all-caps are skipped.",
    ),
    "caps.religion": (
        "`библия`/`коран`/`талмуд` capitalized; `бог`/`господь` is an ambiguous LLM-gated span.",
        "`библия` → `Библия` (test_caps_rules)",
        "Religious names are context-sensitive; `бог` is never changed deterministically.",
    ),
    "caps.abbr": (
        "Fixed acronym case table: `мгу`→`МГУ`, `сми`→`СМИ`, `вуз` lowercase.",
        "`мгу` → `МГУ` (test_caps_rules)",
        "Fixed list; inflected acronym forms are not covered.",
    ),
    "caps.after_colon_quote": (
        "Lowercase first word inside a quotation after `:` is capitalized.",
        "`он сказал: «привет»` → `… «Привет»` (test_caps_rules)",
        "Token-level quote/colon adjacency only.",
    ),
    "caps.excessive_all": (
        "All-caps known word in running text is normalized to sentence case.",
        "`ПРИВЕТ мир` → `Привет мир` (test_caps_rules)",
        "Skips known acronyms, protected tokens and short words.",
    ),
    "caps.alternating": (
        "Mixed-case token such as `ПрИвЕт` is normalized to normal capitalization.",
        "`ПрИвЕт` → `Привет` (test_caps_rules)",
        "Uses dictionary known-word check.",
    ),
    "prep_derived": (
        "Derived prepositions: glued typos split; semantic split pairs are LLM-gated.",
        "`всилу` → `в силу`; `на счет` → ambiguous `насчёт` (test_compound_rules)",
        "Fixed tables; ambiguous `на счёт`/`в виду`/`на подобие` require LLM.",
    ),
    "particle_hyphen_extra": (
        "Particles `-ка`, `-таки`, `кое-`/`кой-` receive or lose the hyphen.",
        "`всетаки` → `всё-таки`; `давайка` → `давай-ка` (test_compound_rules)",
        "Fixed tables and narrow imperative patterns.",
    ),
    "compound_words": (
        "Compound nouns/adjectives: fixed hyphen table, `полу-` and compound-prefix hyphen removal.",
        "`югозапад` → `юго-запад`; `диванкровать` → `диван-кровать` (test_compound_rules)",
        "Fixed tables plus ambiguous split-pair list; general compounding is not inferred.",
    ),
    "reduplication": (
        "Repeated words `еле-еле`, `чуть-чуть`, `давным-давно` get the normative hyphen.",
        "`елееле` → `еле-еле`; `чуть чуть` → `чуть-чуть` (test_compound_rules)",
        "Fixed reduplication table only.",
    ),
    "compound_numeral": (
        "Fixed numeral typos (`полторо` → `полтора`, `тристо` → `триста`).",
        "`полторо` → `полтора` (test_compound_rules)",
        "Small fixed table; full numeral declension is handled by `numeral_case`.",
    ),
    "noun_case_ending": (
        "Noun `-е`/`-и` ending corrected by dictionary or preposition case government.",
        "`санаторие` → `санатории`; `о земли` → `о земле` (test_ending_rules)",
        "Adjacent preposition table only; ambiguous homographic lemmas stay untouched.",
    ),
    "ii_ie_case": (
        "-ие/-ии noun ending after prepositions; `о`/`при` det, `в`/`на` ambiguous LLM-gated.",
        "`о сочетание` → `о сочетании` (test_ending_rules)",
        "Requires both forms to be known; duplicates `ii_ie_prep` for fixed words.",
    ),
    "ending_after_hush": (
        "Adjective/noun endings after hushing consonants and `ц` toggled by dictionary.",
        "`свежого` → `свежего`; `плечой` → `плечей` (test_ending_rules)",
        "Dictionary-validated; stress-dependent о/ё choice is not modeled.",
    ),
    "adj_ending": (
        "Adjective endings toggled to a known adjective/participle form.",
        "`синая` → `синяя` (test_ending_rules)",
        "Dictionary-validated; proper-only source parses are allowed when the candidate is an adjective.",
    ),
    "pron_ending": (
        "Common pronoun misspellings corrected (`ево` → `его`, `чево` → `чего`).",
        "`ево` → `его` (test_ending_rules)",
        "Fixed small list only.",
    ),
    "verb_esh_ish": (
        "2sg verb endings `-ешь`/`-ишь` toggled to a known 2nd-person verb form.",
        "`делаишь` → `делаешь` (test_ending_rules)",
        "Dictionary-validated; both-known forms are skipped.",
    ),
    "ut_yut": (
        "3rd-person plural endings `-ут`/`-ют` toggled to a known verb form.",
        "`читаут` → `читают` (test_ending_rules)",
        "Dictionary-validated; pymorphy distortion parses are accepted as errors.",
    ),
    "at_yat": (
        "3rd-person plural endings `-ат`/`-ят` toggled to a known verb form.",
        "`ходют` → `ходят` (test_ending_rules)",
        "Dictionary-validated; shares the 3pl candidate set with `ut_yut`.",
    ),
    "imperative_ending": (
        "Imperative forms: `положь`→`положи`, `ляжь`→`ляг`; `-ите`/`-ьте` toggle.",
        "`положь` → `положи` (test_ending_rules)",
        "Fixed irregular table plus dictionary-validated suffix toggle.",
    ),
    "short_adj_hush": (
        "Extra `ь` after a hushing consonant removed when the result is a short adjective.",
        "`свежь` → `свеж` (test_ending_rules)",
        "Requires candidate ADJS; nouns like `молодёжь` are untouched.",
    ),
    "gen_plural": (
        "Genitive plural forms: fixed exceptions and dictionary-validated ending removal.",
        "`сапогов` → `сапог`; `яблоков` → `яблок` (test_ending_rules)",
        "Fixed table + suffix removal; noun count contexts are not parsed.",
    ),
    "plural_form": (
        "Nominative plural forms: `директоры`→`директора` det; homographs are LLM-gated.",
        "`директоры` → `директора`; `договора` ambiguous (test_ending_rules)",
        "Fixed table; `договора`/`учители` require contextual arbitration.",
    ),
    "numeral_case": (
        "Case forms of 50–80 and 200–400 corrected by the nearest lexeme form.",
        "`пятидесятью` → `пятьюдесятью` (test_ending_rules)",
        "Levenshtein ≤2 over pymorphy numerals with matching ending; rare forms may be missed.",
    ),
    "loan_double": (
        "Single/double consonant in lowercase loanwords corrected even when source parses as a proper noun.",
        "`тенис` → `теннис` (test_loan_and_abbrev_rules)",
        "Dictionary-validated; candidate must have a common (non-proper) parse.",
    ),
    "loan_indeclinable": (
        "Inflected indeclinable loanword reduced to its invariant form.",
        "`пальтом` → `пальто` (test_loan_and_abbrev_rules)",
        "Fixed list of indeclinables; valid homographs such as `метром` are skipped by dictionary check.",
    ),
    "loan_name": (
        "Fixed foreign proper-name spellings (`гете` → `Гёте`, `шекспир` → `Шекспир`).",
        "`гете` → `Гёте` (test_loan_and_abbrev_rules)",
        "Fixed name table only.",
    ),
    "surname_ending": (
        "Unknown capitalized surname-like token toggled to a known surname/name case form.",
        "`Петровой`-type forms via suffix table",
        "Dictionary-validated; limited ending table; rare surnames may be missed.",
    ),
    "compound_name": (
        "Fixed compound proper names/toponyms receive hyphen and capitals.",
        "`ньюйорк` → `Нью-Йорк` (test_loan_and_abbrev_rules)",
        "Fixed table only.",
    ),
    "raz_roz_prefix": (
        "`раз-/роз-`, `рас-/рос-`, `воз-/вз-` prefix vowel toggled to a known word.",
        "`разыск` → `розыск` (test_prefix_rules)",
        "Dictionary-validated; stress-based choice is inferred from the dictionary.",
    ),
    "i_y_after_prefix": (
        "`и`/`ы` after consonant prefixes toggled by prefix type (native vs foreign).",
        "`предистория` → `предыстория`; `контрыгра` → `контригра` (test_prefix_rules)",
        "Fixed prefix lists; exceptions beyond `меж-`/`сверх-` are not exhaustive.",
    ),
    "hard_sign_prefix": (
        "Missing `ъ` after a consonant prefix before `е/ё/ю/я` restored.",
        "`подезд` → `подъезд`; `обём` → `объём` (test_prefix_rules)",
        "Dictionary-validated; both-known words such as `сесть`/`съесть` are skipped.",
    ),
    "foreign_prefix": (
        "Hyphen after `экс-/вице-/обер-/...` restored; extra hyphen removed after fused prefixes.",
        "`экспрезидент` → `экс-президент` (test_prefix_rules)",
        "Prefix tables; unknown remainders after hyphen prefixes are skipped.",
    ),
    "prefix_vowel_variant": (
        "Vowel variant in prefixes/prepositions (`с`/`со`, `в`/`во`, ...) toggled to a known word.",
        "`соделать` → `сделать` (test_prefix_rules)",
        "Dictionary-validated; standalone preposition pairs are context-dependent.",
    ),
    "silent_consonant": (
        "Unpronounceable consonant clusters (`стн/сн`, `здн/зн`, `лнц/нц`, ...) toggled by dictionary.",
        "`чесный` → `честный`; `сонце` → `солнце` (test_root_rules)",
        "Dictionary-validated; correct words `костный`/`хвастливый` are known and skipped.",
    ),
    "sibilant_letters": (
        "`жы/шы`, `чя/щя`, `чю/щю` corrected to normative `жи/ши`, `ча/ща`, `чу/щу`.",
        "`жызнь` → `жизнь`; `чяй` → `чай` (test_root_rules)",
        "Dictionary-validated; only wrong-direction patterns are generated.",
    ),
    "y_i_after_c": (
        "`ы`/`и` after `ц` toggled by dictionary, with the `циган`→`цыган` exception.",
        "`цырк` → `цирк`; `циган` → `цыган` (test_root_rules)",
        "Dictionary-validated; both-known forms are skipped except the explicit exception.",
    ),
    "o_yo_after_sibilant": (
        "`о`/`ё` after `ж/ш/ч/щ` toggled to a known word.",
        "`жолтый` → `жёлтый` (test_root_rules)",
        "Dictionary-validated; stress is not modeled.",
    ),
    "shch_cluster": (
        "`щ`/`сч/зч/шч/жч` and `жж/зж` clusters corrected by dictionary.",
        "`мущина` → `мужчина`; `извощик` → `извозчик` (test_root_rules)",
        "Dictionary-validated; first known candidate wins.",
    ),
    "soft_sign_hush": (
        "`ь` after a hushing consonant added/removed by noun/verb/adverb grammar.",
        "`мыш` → `мышь`; `реж` → `режь`; `товарищь` → `товарищ` (test_root_rules)",
        "Dictionary + grammeme guard; proper-only parses are accepted as error sources.",
    ),
    "soft_sign_inside": (
        "`ь` inserted/removed inside a word when the resulting word is known.",
        "`палто` → `пальто`; `спичьки` → `спички` (test_root_rules)",
        "Dictionary-validated; can overlap `soft_hard`/`hard_soft` only on different signs.",
    ),
    "ec_ic_suffix": (
        "`-ец-`/`-иц-` suffix endings toggled to a known noun.",
        "`братиц` → `братец` (test_suffix_rules)",
        "Dictionary-validated; suffix ending list only.",
    ),
    "ichk_echk_suffix": (
        "`-ичк-`/`-ечк-` suffix endings toggled to a known noun.",
        "`-ичка/-ечка` families (test_suffix_rules)",
        "Dictionary-validated; many pairs are both known and therefore skipped.",
    ),
    "enk_onk_suffix": (
        "`-еньк-`/`-оньк-` suffix toggled to a known word.",
        "`малонький` → `маленький` (test_suffix_rules)",
        "Dictionary-validated; no adjective-class analysis.",
    ),
    "k_sk_adjective": (
        "`-к-`/`-ск-` adjective suffix corrected from a known adjective form.",
        "`узский` → `узкий`; `тюрский` → `тюркский` (test_suffix_rules)",
        "Dictionary-validated; requires ADJF/ADJS/PRTF candidate.",
    ),
    "ev_ov_suffix": (
        "`-ев-`/`-ов-` adjective/noun endings toggled by dictionary.",
        "`делевой` → `деловой` (test_suffix_rules)",
        "Dictionary-validated; stress-based choice is not modeled.",
    ),
    "eva_ova_suffix": (
        "`-ова-`/`-ева-`/`-ыва-` verb suffix vowels toggled by dictionary.",
        "`танцовать` → `танцевать` (test_suffix_rules)",
        "Dictionary-validated; verb POS filter.",
    ),
    "iva_yva_suffix": (
        "`-ива-`/`-ыва-` verb suffix vowels toggled by dictionary.",
        "`рассказивать` → `рассказывать` (test_suffix_rules)",
        "Dictionary-validated; verb POS filter.",
    ),
    "em_im_participle": (
        "`-ем-`/`-им-` participle endings toggled by dictionary.",
        "`любемый` → `любимый` (test_suffix_rules)",
        "Dictionary-validated; no conjugation analysis.",
    ),
    "vsh_sh_suffix": (
        "`-вш-`/`-ш-` participle suffix toggled to a known participle form.",
        "`осмелеший`-type forms (test_suffix_rules)",
        "Dictionary-validated; many participles are absent from pymorphy.",
    ),
    "ink_enk_suffix": (
        "`-инк-`/`-енк-` suffix toggled to a known noun.",
        "`-инка/-енка` families (test_suffix_rules)",
        "Dictionary-validated; many pairs are both known and therefore skipped.",
    ),
    "comparative_suffix": (
        "Comparative `-ее/-ей/-е` ending reduced to a known comparative/adverb.",
        "`громчее` → `громче` (test_suffix_rules)",
        "Dictionary-validated; comparative POS/grammeme guard.",
    ),
    "adv_suffix": (
        "Final `-а/-о/-и` of an adverb toggled to a known adverb.",
        "`слево` → `слева`; `справо` → `справа` (test_suffix_rules)",
        "Dictionary-validated; requires ADVB parse.",
    ),
    "keyboard_layout": (
        "Latin homoglyphs mixed into Cyrillic words mapped to Cyrillic, including tokenizer-split runs.",
        "`пpивет` → `привет` (test_technical_rules)",
        "Only `a c e o p x y k m t h b` lookalikes; pure-Latin tokens stay protected.",
    ),
    "foreign_symbol": (
        "Greek homoglyph letters inside a Russian word mapped to Cyrillic when the result is known.",
        "`αрбуз` → `арбуз` (test_technical_rules)",
        "Dictionary-validated; Greek-only words stay unchanged.",
    ),
    "upper_lower": (
        "Mid-sentence capitalized common word is lowercased when all parses are common.",
        "`дом Много В Он` → `дом много в он` (test_caps_rules)",
        "Skips proper-name parses, all-caps abbreviations, polite `Вы` and religious names.",
    ),
    "hyphen_dash": (
        "Spaced hyphen joined (`из - за`, `кое - какие`, `пол - лимона`), merged into particle/hyphenated word, or turned into a dash.",
        "`из - за` → `из-за`; `слово - слово` → `слово — слово` (test_technical_rules)",
        "Token-level only; spacing inside ordinary text is normalized by tokenization.",
    ),
    "ellipsis": (
        "Two or more dots replaced by the single ellipsis character `…`.",
        "`...` → `…` (test_technical_rules)",
        "Token-level check only.",
    ),
    "quotes_guillemets": (
        "Straight double quotes paired into `«`/`»`.",
        "`\"привет\"` → `«привет»` (test_technical_rules)",
        "Alternates per sentence; unmatched quotes still produce edits.",
    ),
    "fused_split_fixed": (
        "Fixed fused function words split: `какбудто`, `потомучто`, `таккак`, `такимобразом`.",
        "`какбудто` → `как будто` (test_technical_rules)",
        "Fixed table only; both parts must be known.",
    ),
    "word_repeat": (
        "Adjacent identical word tokens: the second token is deleted.",
        "`это это` → `это` (test_technical_rules)",
        "No syntactic guard; intentional emphatic repeats are also edited.",
    ),
    "yo.semantic": (
        "Ambiguous semantic `е`/`ё` pairs (`все`/`всё`) are LLM-gated spans.",
        "`все` → ambiguous `всё` (test_technical_rules)",
        "No local edit; pure `е/ё` noise filtering is bypassed only for this slug.",
    ),
    "ne_ni": (
        "Split `ни` + pronoun (`ни кто`) is an ambiguous candidate for fused `никто`.",
        "`ни кто` → ambiguous `никто` (test_rules_full)",
        "Fixed pronoun table; never changes text without LLM arbitration.",
    ),
    "nedo_prefix": (
        "`не` + `до...` verb is an ambiguous candidate for the fused `недо-` prefix.",
        "`не договорить` → ambiguous `недоговорить` (test_rules_full)",
        "Requires the fused word to be known; semantic недо-/не до- choice is LLM-gated.",
    ),
})

GENERATOR_COVERAGE: list[tuple[str, str, str]] = [
    ("adv_fused", "rule: `adv_fused`", "Fixed fused adverb table."),
    ("adv_split", "rule: `adv_split`", "Fixed split adverb table; ambiguous."),
    ("alternating_vowel", "rule: `alternating_vowel`", "Dictionary-validated root alternations."),
    ("ashch_ushch", "rule: `ashch_ushch`", "Dictionary-validated participle suffix toggle."),
    ("conj_fused", "rule: `conj_fused`", "Fixed pair table; ambiguous."),
    ("conj_split", "rule: `conj_split`", "Fixed pair table; ambiguous."),
    ("double_single", "rule: `double_single`", "Dictionary-validated doubled consonant."),
    ("drop_consonant", "rule: `drop_consonant`", "Dictionary-validated missing consonant insertion."),
    ("drop_vowel", "rule: `drop_vowel`", "Dictionary-validated missing vowel insertion."),
    ("duplicate", "rules: `duplicate`, `double_single`", "Dictionary-validated removal of repeated letter."),
    ("e_yo", "noise filter", "е/ё-only edits are rejected as normalization noise."),
    ("et_it", "rule: `et_it`", "Dictionary-validated 3sg verb ending."),
    ("fused_hyphen", "rule: `fused_hyphen`", "Dictionary-validated extra hyphen removal."),
    ("hard_soft", "rule: `hard_soft`", "Dictionary-validated ъ → ь."),
    ("hyphen_fused", "rule: `hyphen_fused`", "Fixed hyphen table."),
    ("ii_ie_prep", "rule: `ii_ie_prep`", "Ambiguous -ие/-ии toggle; LLM-gated."),
    ("ik_ek", "rule: `ik_ek`", "Dictionary-validated suffix toggle."),
    ("lower_upper", "rule: `caps.sent_start`", "Only sentence-initial lowercase is corrected."),
    ("name_translit", "rule: `name_translit`", "Dictionary-validated proper-name transliteration."),
    ("ne_fused", "rule: `ne_fused`", "Dictionary-validated split of fused неX."),
    ("ne_split", "rule: `ne_split`", "Definite words det; general pairs ambiguous."),
    ("particle_no_hyphen", "rule: `particle_no_hyphen`", "Fixed particle pair table."),
    ("pol_fused", "rule: `pol_fused`", "Hyphenation after пол-; remainder must be known."),
    ("pol_hyphen", "rule: `pol_hyphen`", "Hyphenation after пол-; fused form must be known."),
    ("pre_pri", "rule: `pre_pri`", "Dictionary-validated ПРЕ-/ПРИ- prefix."),
    ("prep_fused", "rule: `prep_fused`", "Fused split det; split pair ambiguous."),
    ("replace_keyboard", "rule: `replace_keyboard`", "Dictionary-validated keyboard-neighbor substitution."),
    ("replace_phonetic", "rule: `replace_phonetic`", "Consonant phonetic confusion; vowel pairs via unstressed_dict."),
    ("s_z_prefix", "rule: `s_z_prefix`", "Dictionary-validated initial з- → с-."),
    ("schik_chik", "rule: `schik_chik`", "Stem-consonant suffix rule."),
    ("single_double", "rule: `single_double`", "Dictionary-validated missing doubled consonant."),
    ("soft_hard", "rule: `soft_hard`", "Dictionary-validated ь → ъ before е/ё/ю/я."),
    ("swap_adj", "rule: `swap_adj`", "Dictionary-validated adjacent transposition; also covers translit_swap."),
    ("swap_dist", "rule: `swap_dist`", "Dictionary-validated non-adjacent transposition."),
    ("translit_phonetic", "rule: `translit_phonetic`", "Dictionary-validated loanword spelling."),
    ("translit_swap", "rule: `swap_adj`", "Adjacent long-word transposition handled by swap_adj."),
    ("unstressed_dict", "rule: `unstressed_dict`", "Dictionary-validated unstressed vowel confusion."),
    ("upper_lower", "rule: `upper_lower`", "Dictionary-validated mid-sentence lowercasing of common words."),
    ("yt_it", "rule: `yt_it`", "Dictionary-validated -ыт → -ит after hushing."),
    ("yy_iy", "rule: `yy_iy`", "Dictionary-validated adjective ending."),
    ("z_s_prefix", "rule: `z_s_prefix`", "Prefix з/с voicing rule."),
]
