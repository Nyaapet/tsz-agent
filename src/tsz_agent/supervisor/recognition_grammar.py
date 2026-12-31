"""Cheap, high-precision checks on the actual surface form, including substitutions."""

import re

from .recognition import _mask


def needs_article(word: str, frame: str, sub_pos: str) -> bool:
    """Clear bare singular objects, not a noun modifier, proper name or mass use."""
    return bool(
        sub_pos == "N-COUNT"
        and not word.casefold().endswith("s")
        and word.casefold()
        not in {
            "school",
            "church",
            "college",
            "bed",
            "hospital",
            "home",
            "work",
            "class",
            "prison",
            "breakfast",
            "lunch",
            "dinner",
            "time",
            "help",
            "sport",
        }
        and re.search(
            r"\b(?:need|needs|chose|saw|sells?|found|buys?|bought|drew|met|gave me|brought|made|put|keeps?|repairing|tied|circled|planted|rented|live[sd]? in|moved into|light|have|has|for) +____(?=[.?!,]|$| (?:at|of|to|in|for|on|near|by|from|before|after|with|yesterday|every|behind|beside|under|next)\b)",
            frame.casefold(),
        )
    )


def grammar_error(word: str, text: str, sub_pos: str, frames: tuple[str, ...] = ()) -> str:
    try:
        mask = _mask(text, word).casefold()
    except ValueError:
        return "词形未唯一命中"
    t = text.casefold().replace("’", "'")
    before, after = mask.split("____", 1)
    w = word.casefold()
    if len(text.split()) not in range(3, 19) or re.search(r"[<>_+\[\]]|a\(n\)", t):
        return "例句格式不合规"
    article = re.search(r"\b(an?)\s+$", before)
    if article:
        vowel = w.startswith(("honest", "honor", "hour", "heir")) or (
            w.startswith(("a", "e", "i", "o", "unh", "unp", "une", "unf", "unu", "ug", "up", "unl"))
            and not w.startswith(("one", "euro"))
        )
        if (
            not w.startswith(("herb", "uni", "use"))
            and (w[0] != "u" or vowel)
            and ((article[1] == "an") != vowel)
        ):
            return "冠词与读音不匹配"
        if sub_pos in {"N-UNCOUNT-ABSTRACT", "N-UNCOUNT-MASS", "N-PLURAL", "N-COLL-UNCOUNT"}:
            # Guard the article at this occurrence, never authorize other uses.
            fixed = sub_pos in {"N-UNCOUNT-ABSTRACT", "N-UNCOUNT-MASS"} and any(
                len(f.split()) >= 3
                and f.casefold().endswith(" " + article[1] + " " + w)
                and (" " + before + w).endswith(" " + f.casefold())
                for f in frames
            )
            if not fixed:
                return "不可数或复数义不能直接接不定冠词"
    if needs_article(w, mask, sub_pos):
        return "单数可数名词缺少限定词"
    if (
        sub_pos == "N-COUNT"
        and re.search(r"\b(?:two|three|four|five|six|seven|eight|nine|ten|pair of) +$", before)
        and not w.endswith("s")
        and w not in {"fish", "sheep", "deer", "children", "feet", "men", "women", "teeth"}
    ):
        return "数量与单数词形不一致"
    if (
        sub_pos.startswith("V-")
        and sub_pos != "V-MOD"
        and not w.endswith(("s", "ed", "ing"))
        and w
        not in {
            "put",
            "cut",
            "hit",
            "read",
            "hurt",
            "let",
            "set",
            "cost",
            "shut",
            "run",
            "come",
            "be",
            "become",
            "spread",
            "split",
        }
        and re.fullmatch(
            r"(?:he|she|it|(?:the|my|our|your|their|her|his) (?:brother|sister|father|mother|friend|teacher|sun|moon|child|dog|cat|lamp)) +",
            before,
        )
    ):
        return "第三人称单数与动词原形不匹配"
    modal = r"(?:can|could|must|may|would|shall|should|will|cannot|might)"
    if re.search(rf"\b{modal} {modal}\b", t):
        return "情态动词重复"
    if re.search(r"\b(?:i|they|we|he|she|you) (?:be|not) [a-z]+", t):
        return "缺少正确的系动词或助动词"
    if w == "anymore" and not re.search(r"n't|\b(?:not|no|never|hardly)\b|\?", t):
        return "该义需要否定或疑问结构"
    if re.search(
        r"\b(?:one|each|every|another|this|that|a|an) (?:apples|students|books|chairs|tickets|stickers|players|children)\b",
        t,
    ) or re.search(
        r"\b(?:many|several|both|few|these|those|two|three|four|five|six|seven|eight|nine|ten) (?:student|tree|apple|book|bag|ticket|tiger|creature|desk|seat|box)\b",
        t,
    ):
        return "数量与名词单复数不匹配"
    if re.search(
        r"\b(?:has|have|need|needs|ate|saw|there are) (?:hundred|thousand)\s+[a-z]+s\b", t
    ):
        return "百或千前缺少限定"
    if re.search(
        r"\b(?:will|shall|can)\b[^.!?]*\byesterday\b|\b(?:met|went|arrived|bought)\b[^.!?]*\btomorrow\b",
        t,
    ):
        return "时间与时态不符"
    if w in {
        "himself",
        "herself",
        "itself",
        "themselves",
        "ourselves",
        "yourself",
        "myself",
        "yourselves",
    }:
        expected = {
            "i": "myself",
            "she": "herself",
            "he": "himself",
            "we": "ourselves",
            "they": "themselves",
            "the boy": "himself",
            "the girl": "herself",
            "the children": "themselves",
            "the cat": "itself",
        }
        subject = next((k for k in expected if t.startswith(k + " ")), None)
        if (
            subject
            and w != expected[subject]
            and re.search(r"\b(?:look at|wash|by|hurt)\s+$", before)
        ):
            return "反身代词与主语不一致"
    if re.search(r"\b(?:look|looks|looked) same\b|\b(?:have|has|had) quiz\b", t):
        return "限定词缺失"
    if (
        sub_pos == "N-PLURAL"
        and not w.endswith("s")
        and w
        not in {
            "people",
            "children",
            "men",
            "women",
            "feet",
            "teeth",
            "mice",
            "fish",
            "sheep",
            "police",
            "cattle",
        }
    ):
        return "当前发布词形未体现复数义"
    if (
        sub_pos == "PRON-RELATIVE"
        and w in {"who", "whom"}
        and re.search(r"\b(?:book|house|car|desk|table|thing|box|school|city) $", before)
    ):
        return "关系代词缺少指人先行词"
    if (
        sub_pos in {"PRON-INTERROGATIVE", "DET-INTERROGATIVE"}
        and not before.strip()
        and not t.endswith("?")
    ):
        return "句首疑问词缺少问句"
    if sub_pos == "V-MOD" and not re.search(r"[a-z]", after):
        return "情态动词缺少后续动词"
    if (
        sub_pos.startswith("N-")
        and re.search(r"\b(?:many|several|these|those|both|few) $", before)
        and sub_pos in {"N-COUNT", "N-SING"}
        and not w.endswith("s")
    ):
        return "可数名词需要复数"
    return ""


# Test the specific surface pair, never reject a lemma without context.
# These prompts disproportionately reveal the missing target even with a
# second plausible translation. Reject at stem selection, before paid review.
_FIXED_FRAMES = {
    "painter": r"\bpaint(?:s|ed|ing)?\b",
    "winner": r"\b(?:win|wins|won|winning)\b",
    "toilet": r"\bflush(?:es|ed|ing)? (?:the |a )?____",
    "sun": r"____ (?:rises|rose) in the east",
    "east": r"\bsun (?:rises|rose) in the ____",
    "air": r"\b(?:window|door)\b.*\bfresh ____",
    "bell": r"\b(?:ring|rings|rang|rung) (?:the |a )?____",
    "slice": r"\b____ of bread\b",
    "planet": r"\b(?:mars|earth|venus|jupiter)\b.*\b____ from the sun\b",
    "line": r"\bdraw a straight ____",
    "knife": r"\bcut\b.*\bwith (?:a|the) ____",
    "laugh": r"\b____ at\b.*\bfunny\b",
    "joke": r"\b____\b.*\b(?:laugh|laughed|laughing)\b",
    "simple": r"\b____ and easy\b",
    "drive": r"\b____ (?:a|the) car\b",
    "pupil": r"\b____ (?:of|in) (?:the|her|his) eye\b",
    "fortune": r"\b(?:make|makes|made|making|cost|costs|costing|earn|earned|winning|won) (?:a |an )?(?:small |huge |absolute )?____\b",
    "attention": r"\b(?:pay|pays|paid|paying) (?:close |special |more )?____\b",
    "decision": r"\b(?:make|makes|made|making|take|took) (?:a |the |my |his |her |our |their )?(?:final |difficult )?____\b",
    "advantage": r"\b(?:take|takes|taken|taking|took) ____ of\b",
    "mind": r"\b(?:make|made|making) up (?:my|your|his|her|our|their) ____\b",
    "breath": r"\b(?:hold|held|holding) (?:my|your|his|her|our|their) ____\b",
    "pop": r"\b____ music\b",
    "plus": r"\b____ \w+ (?:equals|is)\b",
    "minus": r"\b____ \w+ (?:equals|is)\b",
    "example": r"(?:^|[,.] )for ____(?:,|[.!?]?$)",
    "course": r"\bof ____(?:,|[.!?]?$)",
    "least": r"\bat ____ (?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b",
    "traffic": r"\b____ (?:lights?|jam)\b",
    "ice": r"\b____ cream\b",
    "cream": r"\bice ____\b",
}


def collocation_cue(word: str, masked: str) -> str:
    pattern = _FIXED_FRAMES.get(word.casefold())
    if pattern and re.search(pattern, " ".join(masked.casefold().split())):
        return "固定搭配或算式暴露目标词"
    return ""
