"""Interpretable decipherment: a frozen LLM audits the evidence assembled by the first two stages.

The auditor reads, for each query, the evidence card: the detected radicals with confidences, coarse positions
and glosses, and the leading candidates with their radicals, layouts and annotated positions. It examines the
card from two sides:

  semantic verification   does the composition of the leading candidate agree with what the detected radicals
                          mean? The auditor commits to it or marks the case uncertain.
  positional audit        diagnoses the evidence (consistent / suspected misdetection / ambiguous / insufficient)
                          and, inside an ambiguity group, picks the candidate whose annotated layout matches
                          the detected positions.

An ambiguity group is the set of leading candidates that share the radical set of the first one, so that
compositional scores cannot separate them. The auditor may re-order candidates inside this group only, and
only a high-confidence pick is applied; it never retrieves, adds or removes candidates.

Verdict
  COMMIT   the auditor backs the leading candidate
  OPEN     the case is uncertain but the evidence is coherent: several readings remain defensible
  DEFER    the case is uncertain and the evidence itself is suspect (a confident detection fits no candidate,
           or the evidence is too weak): route to expert review
  ERROR    the auditor could not be reached or returned no valid reply: the card has no verdict

The LLM is reached through an OpenAI-compatible endpoint:
  export LLM_API_KEY=...  LLM_MODEL=...  [LLM_API_BASE=https://api.openai.com/v1]
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from radevo import data

SEMANTIC_PROMPT = (
    "你是甲骨文考释助手。视觉-组合管线已把一个未释甲骨字的候选按构形匹配度排序。"
    "你的任务不是重新排序，而是用语义证据做有限校正：\n"
    "1) 判断第1名候选的构形理据是否与检出部首的古义自洽；\n"
    "2) 仅当列表中另一候选的构形理据与检出部首古义【明显更吻合】时，才建议上调该候选"
    "(decision=PROMOTE)；把握不大一律 KEEP；证据不足或部首可疑标 uncertain=true；\n"
    "3) 给出 2-4 条论证主张，每条注明证据来源: perception(检出部首及置信度)/"
    "dictionary(部首古义或候选字源)/composition(部件组合与布局)/atlas(部首演化)。\n"
    "只输出 JSON: {\"decision\":\"KEEP|PROMOTE\",\"promote_char\":\"\",\"confidence\":"
    "\"high|medium|low\",\"uncertain\":false,\"steps\":[{\"claim\":\"\",\"source\":\"\"}]}"
)
POSITION_PROMPT = (
    "你是甲骨文考释审定人。视觉-组合管线已给出候选排序，并附检出部首的图内方位与候选的专家布局标注。"
    "你的任务：\n"
    "A) 诊断证据状态 diagnosis：\n"
    "   consistent=检出部首与第1名构形自洽；\n"
    "   misdetection_suspected=某高置信检出部首装不进前列候选构形、或与其他部首矛盾"
    "（此时给 suspect_radical=嫌疑部首, likely_truth=可能的形近真部首, 可空）；\n"
    "   collision_ambiguous=碰撞组内布局证据也难分；insufficient=证据整体太弱。\n"
    "B) 若给出【碰撞组】（这些候选部件集合与第1名完全相同, 组合分数无法区分）：比较检出部首的"
    "图内方位与各候选的专家方位标注，在组内选出布局最吻合者 tie_pick 及 tie_confidence"
    "（high/medium/low）；难以判断时 tie_pick 留空。禁止选组外候选。\n"
    "C) steps 给 2-4 条主张，来源标签: perception/position/dictionary/composition/atlas。\n"
    "只输出 JSON: {\"diagnosis\":\"\",\"suspect_radical\":\"\",\"likely_truth\":\"\","
    "\"tie_pick\":\"\",\"tie_confidence\":\"\",\"steps\":[{\"claim\":\"\",\"source\":\"\"}]}"
)


def semantic_card(card, semantics, k):
    lines = ["【检出部首（含置信度与古义）】"]
    for r in card["radicals"][:5]:
        if r["p"] < 0.15:
            continue
        gloss, role, _ = semantics.get(r["radical"], ("", "", ""))
        lines.append(f"- {r['radical']} (p={r['p']:.2f}) 古义: {gloss[:60]}" + (f" ▏构字角色: {role[:50]}" if role else ""))
    lines.append(f"\n【管线排序的前 {k} 名候选（构形匹配度从高到低）】")
    for i, c in enumerate(card["candidates"][:k]):
        lines.append(f"{i + 1}. {c['char']} ▏部件: {'|'.join(c['radicals'])} ▏布局: {c['layout'] or c['ids'] or '?'}")
    lines.append("\n请按系统提示输出 JSON。")
    return "\n".join(lines)


def position_card(card, semantics, group, k):
    lines = ["【检出部首（置信度 ▏图内方位 ▏古义）】"]
    for r in card["radicals"][:5]:
        if r["p"] < 0.15:
            continue
        gloss = semantics.get(r["radical"], ("", "", ""))[0]
        lines.append(f"- {r['radical']} (p={r['p']:.2f}, 方位:{r['position'] or '?'}) 古义: {gloss[:50]}")
    lines.append(f"\n【前 {k} 名候选（部件 ▏布局 ▏专家方位标注）】")
    for i, c in enumerate(card["candidates"][:k]):
        lines.append(f"{i + 1}. {c['char']} ▏部件: {'|'.join(c['radicals'])} ▏布局: {c['layout'] or c['ids'] or '?'}"
                     f" ▏方位: {c['placement'][:70]}")
    if group:
        lines.append(f"\n【碰撞组（部件集合与第1名相同, 请按布局吻合在组内择一）】: {' '.join(group)}")
    lines.append("\n请按系统提示输出 JSON。")
    return "\n".join(lines)


def ambiguity_group(card, k):
    """Leading candidates whose radical set equals that of the first candidate (at least two)."""
    cands = card["candidates"][:k]
    if not cands:
        return []
    first = frozenset(cands[0]["radicals"])
    group = [c["char"] for c in cands if frozenset(c["radicals"]) == first]
    return group if len(group) >= 2 else []


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text[text.find("{"):text.rfind("}") + 1])


class AuditError(RuntimeError):
    """The auditor could not be reached or returned no valid reply."""


def ask(client, model, system, user, key):
    """One request to the auditor. Returns the JSON object of the reply, which has to contain `key`;
    raises AuditError after three failed attempts."""
    error = None
    for attempt in range(3):
        if attempt:
            time.sleep(3 * 2 ** (attempt - 1))
        try:
            r = client.chat.completions.create(model=model, messages=[{"role": "system", "content": system},
                                                                      {"role": "user", "content": user}])
            reply = parse_json(r.choices[0].message.content)
            if isinstance(reply, dict) and key in reply:
                return reply
            error = f"reply without '{key}'"
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
    raise AuditError(error)


def verdict(semantic, positional):
    diagnosis = positional.get("diagnosis") or ""
    if "misdetection" in diagnosis:
        diagnosis = "misdetection_suspected"
    if not semantic.get("uncertain"):
        return "COMMIT", diagnosis
    return ("DEFER" if diagnosis in ("misdetection_suspected", "insufficient") else "OPEN"), diagnosis


def configured():
    """True if the environment names an LLM endpoint."""
    return bool(os.environ.get("LLM_API_KEY") and os.environ.get("LLM_MODEL"))


def audit_cards(cards, top=10, concurrency=4):
    """Audit evidence cards (as written by scripts/decipher.py). Returns {"model", "results"}; a result holds
    the verdict, the leading candidate after local adjudication, the diagnosis and the source-tagged report.
    A card whose requests fail gets the verdict ERROR and keeps the leading candidate of the pipeline."""
    if not configured():
        raise SystemExit("set LLM_API_KEY and LLM_MODEL (and LLM_API_BASE for a non-default endpoint)")
    from openai import OpenAI
    model = os.environ["LLM_MODEL"]
    client = OpenAI(api_key=os.environ["LLM_API_KEY"],
                    base_url=os.environ.get("LLM_API_BASE", "https://api.openai.com/v1"))
    semantics = data.radical_descriptions()

    def audit(card):
        group = ambiguity_group(card, top)
        top1 = card["candidates"][0]["char"] if card["candidates"] else None
        try:
            sem = ask(client, model, SEMANTIC_PROMPT, semantic_card(card, semantics, top), "decision")
            pos = ask(client, model, POSITION_PROMPT, position_card(card, semantics, group, top), "diagnosis")
        except AuditError as e:
            return {"id": card["id"], "verdict": "ERROR", "error": str(e), "leading": top1,
                    "pipeline_top1": top1, "ambiguity_group": group}
        leading = top1
        pick = pos.get("tie_pick") or ""
        if group and pick in group and pos.get("tie_confidence") == "high":
            leading = pick                                   # local adjudication inside the ambiguity group
        v, diagnosis = verdict(sem, pos)
        return {"id": card["id"], "verdict": v, "leading": leading, "pipeline_top1": top1,
                "ambiguity_group": group, "tie_pick": pick, "tie_confidence": pos.get("tie_confidence"),
                "diagnosis": diagnosis, "suspect_radical": pos.get("suspect_radical"),
                "likely_truth": pos.get("likely_truth"), "uncertain": bool(sem.get("uncertain")),
                "suggestion": {"decision": sem.get("decision"), "promote_char": sem.get("promote_char"),
                               "confidence": sem.get("confidence")},
                "report": {"semantic": sem.get("steps", []), "positional": pos.get("steps", [])}}

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(audit, cards))
    if results and all(r["verdict"] == "ERROR" for r in results):
        raise SystemExit(f"no card was audited ({results[0]['error']}): "
                         "check LLM_API_KEY, LLM_MODEL and LLM_API_BASE")
    return {"model": model, "results": results}


def summary(results):
    counts = {k: sum(1 for r in results if r["verdict"] == k) for k in ("COMMIT", "OPEN", "DEFER")}
    failed = sum(1 for r in results if r["verdict"] == "ERROR")
    moved = sum(1 for r in results if r["leading"] != r["pipeline_top1"])
    return (f"{len(results)} cards | " + " ".join(f"{k} {n}" for k, n in counts.items())
            + (f" | not audited: {failed}" if failed else "")
            + f" | re-ordered inside an ambiguity group: {moved}")
