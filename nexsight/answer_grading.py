"""Core270 grading compatibility with a bundled canonical implementation.

The canonical module is copied verbatim from the legacy evaluator; its source
SHA is recorded in docs/SOURCE_PROVENANCE.json. Choice-only helpers remain
compatible with LVBench/VideoMME without changing Core270 semantics.
"""
from __future__ import annotations
from pathlib import Path
import re
from typing import Any


from . import _canonical_answer_grading as _CANONICAL


def canonical_grader_source_path() -> Path:
    """Return the package-local copy used by this release."""
    return Path(_CANONICAL.__file__).resolve()


effective_answer_spec=_CANONICAL.effective_answer_spec
apply_post_judge_rules=_CANONICAL.apply_post_judge_rules
parse_time_seconds=_CANONICAL.parse_time_seconds
normalize_alnum_cn=_CANONICAL.normalize_alnum_cn
flatten_answer_values=_CANONICAL.flatten_answer_values
extract_first_number=_CANONICAL.extract_first_number
CHOICE_LABEL_RE=re.compile(r'(?<![A-Za-z])([A-Z])(?![A-Za-z])')


def extract_choice_label(prediction: str | None,labels: list[str] | None=None) -> str | None:
    valid_labels={str(label).upper() for label in (labels or ['A','B','C','D'])}
    predicted=(prediction or '').strip()
    if not predicted:return None
    direct=predicted.upper().strip(' \t\r\n.。,:：;；()[]{}')
    if direct in valid_labels:return direct
    matches=[label for label in CHOICE_LABEL_RE.findall(predicted.upper()) if label in valid_labels]
    return matches[0] if len(set(matches))==1 else None


def answer_spec_judge(answer_spec: dict[str,Any],prediction: str | None) -> dict[str,Any]:
    if answer_spec.get('kind')!='choice':
        return _CANONICAL.answer_spec_judge(answer_spec,prediction)
    if not (prediction or '').strip():return {'correct':False,'reason':'预测答案为空','confidence':1.0}
    labels=answer_spec.get('labels')
    if not isinstance(labels,list) or not labels:labels=['A','B','C','D']
    actual=extract_choice_label(prediction,labels);correct=actual==str(answer_spec.get('value')).upper().strip()
    return {'correct':correct,'reason':'answer_spec：选项标签匹配' if correct else 'answer_spec：选项标签缺失、歧义或不匹配','confidence':1.0}


def judge_answer_spec_prediction(*,answer_spec: dict[str,Any],question: str,question_type: str,
                                ground_truth: str,prediction: str | None,time_tolerance_sec: float=0.0) -> dict[str,Any]:
    if answer_spec.get('kind')!='choice':
        return _CANONICAL.judge_answer_spec_prediction(answer_spec=answer_spec,question=question,
            question_type=question_type,ground_truth=ground_truth,prediction=prediction,time_tolerance_sec=time_tolerance_sec)
    return apply_post_judge_rules(question=question,question_type=question_type,ground_truth=ground_truth,
        prediction=prediction,judge_result=answer_spec_judge(answer_spec,prediction),time_tolerance_sec=time_tolerance_sec)


def __getattr__(name):
    return getattr(_CANONICAL,name)
