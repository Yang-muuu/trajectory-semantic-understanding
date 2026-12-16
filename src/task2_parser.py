"""Structured natural-language query parser for B01 Task 2 cross-modal retrieval."""

from __future__ import annotations

import json
import logging
import os
import re
import time as monotonic_clock
import unicodedata
from collections import Counter, defaultdict
from datetime import date, time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

if __package__:
    from .common import get_query_text
    from .llm_client import call_llm_json
    from .neural_segmenter import ALT_CLASSES, PLANAR_CLASSES, SPD_CLASSES
else:
    from common import get_query_text
    from llm_client import call_llm_json
    from neural_segmenter import ALT_CLASSES, PLANAR_CLASSES, SPD_CLASSES


_LOG = logging.getLogger(__name__)

_TIME_OF_DAY_WORDS = (
    "凌晨", "清晨", "早上", "上午", "中午", "正午", "下午", "傍晚", "黄昏", "晚上", "夜间", "深夜",
)

_MODIFIER_WORDS = (
    "陡峭", "断崖式", "断崖", "急促", "顿挫", "大落差", "微小落差",
    "缓阶", "柔和", "平缓", "缓慢", "长平台", "短平台", "大仰角", "急速", "急剧", "骤降", "精准",
    "大跨度", "小跨度", "微波", "低速", "龟速", "高速",
)

_REGION_RELATION_ALIASES = {
    "dwell_pass_through": "pass_through",
    "enter": "pass_through",
    "visit": "pass_through",
    "in_region": "pass_through",
    "not_enter": "not_pass_through",
    "exclude": "not_pass_through",
    "dwell_enter_offset": "dwell_enter_offset_before_overlap_start",
    "dwell_exit_offset": "dwell_exit_offset_from_event_start",
}

# Canonical mapping from diverse Chinese phrasings to (layer, canonical_label)
_SYNONYM_MAP: dict[str, tuple[str, str]] = {
    # Planar / flight phase
    "直线飞行": ("planar", "直线飞行"),
    "直线": ("planar", "直线飞行"),
    "平飞": ("planar", "直线飞行"),
    "巡航": ("planar", "直线飞行"),
    "航路巡航": ("planar", "直线飞行"),
    "精准巡航": ("planar", "直线飞行"),
    "往返巡航": ("planar", "往返巡航"),
    "往返": ("planar", "往返巡航"),
    "折返": ("planar", "往返巡航"),
    "盘旋绕飞": ("planar", "盘旋绕飞"),
    "盘旋机动": ("planar", "盘旋绕飞"),
    "盘旋": ("planar", "盘旋绕飞"),
    "拓展盘旋": ("planar", "盘旋绕飞"),
    "绕飞": ("planar", "盘旋绕飞"),
    "八字绕飞": ("planar", "八字绕飞"),
    "8字绕飞": ("planar", "八字绕飞"),
    "8字形机动": ("planar", "八字绕飞"),
    "8字机动": ("planar", "八字绕飞"),
    "八字形机动": ("planar", "八字绕飞"),
    "8字": ("planar", "八字绕飞"),
    "跑道巡逻": ("planar", "跑道巡逻"),
    "跑道形机动": ("planar", "跑道巡逻"),
    "战术跑道巡逻": ("planar", "跑道巡逻"),
    "跑道机动": ("planar", "跑道巡逻"),
    "地面停放": ("planar", "地面停放"),
    "停放": ("planar", "地面停放"),
    "滑行": ("planar", "滑行"),
    "起飞": ("planar", "起飞"),
    "进近": ("planar", "进近"),
    "着陆": ("planar", "进近"),
    "其他复杂机动": ("planar", "其他复杂机动"),
    "复杂机动": ("planar", "其他复杂机动"),
    # Altitude
    "巡航保持": ("alt", "巡航保持"),
    "低空平飞": ("alt", "巡航保持"),
    "高度保持": ("alt", "巡航保持"),
    "高度稳定": ("alt", "巡航保持"),
    "高度保持稳定": ("alt", "巡航保持"),
    "定高": ("alt", "巡航保持"),
    "爬升": ("alt", "爬升"),
    "航路爬升": ("alt", "爬升"),
    "高度上升": ("alt", "爬升"),
    "高度持续上升": ("alt", "爬升"),
    "上升": ("alt", "爬升"),
    "下降": ("alt", "下降"),
    "航路下降": ("alt", "下降"),
    "高度下降": ("alt", "下降"),
    "高度持续下降": ("alt", "下降"),
    "阶梯型上升": ("alt", "阶梯型上升"),
    "阶梯型爬升": ("alt", "阶梯型上升"),
    "阶梯式上升": ("alt", "阶梯型上升"),
    "阶梯式爬升": ("alt", "阶梯型上升"),
    "阶梯上升": ("alt", "阶梯型上升"),
    "阶梯爬升": ("alt", "阶梯型上升"),
    "阶梯型下降": ("alt", "阶梯型下降"),
    "阶梯式下降": ("alt", "阶梯型下降"),
    "阶梯下降": ("alt", "阶梯型下降"),
    "高度周期波动": ("alt", "高度周期波动"),
    "高度上下波动": ("alt", "高度周期波动"),
    "高度反复波动": ("alt", "高度周期波动"),
    "高度波动": ("alt", "高度周期波动"),
    # Speed
    "速度保持": ("spd", "速度保持"),
    "速度保持稳定": ("spd", "速度保持"),
    "速度稳定": ("spd", "速度保持"),
    "稳速": ("spd", "速度保持"),
    "定速": ("spd", "速度保持"),
    "匀速": ("spd", "速度保持"),
    "加速": ("spd", "加速"),
    "持续加速": ("spd", "加速"),
    "减速": ("spd", "减速"),
    "持续减速": ("spd", "减速"),
    "阶梯型加速": ("spd", "阶梯型加速"),
    "阶梯式加速": ("spd", "阶梯型加速"),
    "阶梯加速": ("spd", "阶梯型加速"),
    "阶梯型减速": ("spd", "阶梯型减速"),
    "阶梯式减速": ("spd", "阶梯型减速"),
    "阶梯减速": ("spd", "阶梯型减速"),
    "速度周期波动": ("spd", "速度周期波动"),
    "速度反复波动": ("spd", "速度周期波动"),
    "速度上下波动": ("spd", "速度周期波动"),
    "速度波动": ("spd", "速度周期波动"),
}


class BehaviorEventSpec(BaseModel):
    """One semantic behavior interval required by a Task 2 retrieval query."""

    model_config = ConfigDict(allow_inf_nan=False)
    event_id: str = Field(default="e1")
    layer: Literal["planar", "alt", "spd"] = Field(default="planar")
    canonical_label: str
    min_duration_s: float | None = Field(default=None, ge=0)
    modifiers: list[str] = Field(default_factory=list)
    during_alt_min: float | None = Field(default=None)
    during_alt_max: float | None = Field(default=None)
    during_spd_min: float | None = Field(default=None)
    during_spd_max: float | None = Field(default=None)


class TransitionSpec(BaseModel):
    """Ordering / direct-transition constraint between two behavior events."""

    from_event: str
    to_event: str
    direct: bool = False


class EventOverlapSpec(BaseModel):
    """Overlap, containment, or boundary-alignment relation between two events."""

    model_config = ConfigDict(allow_inf_nan=False)

    event_a: str
    event_b: str
    min_overlap_s: float | None = Field(default=60.0, ge=0)
    relation: Literal["overlap", "contains", "start_near_end"] = "overlap"
    offset_min_s: float | None = None
    offset_max_s: float | None = None
    during_alt_min: float | None = None
    during_alt_max: float | None = None
    during_spd_min: float | None = None
    during_spd_max: float | None = None

    @field_validator("min_overlap_s", mode="before")
    @classmethod
    def _default_overlap(cls, value):
        return 60.0 if value is None else value


class RegionRelationSpec(BaseModel):
    """Spatial/temporal constraint between a polygon region and track/behavior events."""

    model_config = ConfigDict(allow_inf_nan=False)

    region_id: str
    relation: Literal[
        "pass_through",
        "not_pass_through",
        "pass_after_event",
        "dwell_overlap",
        "dwell_contains_event",
        "dwell_exit_offset_from_event_start",
        "dwell_enter_offset_before_overlap_start",
    ] = "pass_through"
    observed_window: bool = False
    target_event_ids: list[str] = Field(default_factory=list)
    min_overlap_s: float | None = Field(default=None, ge=0)
    offset_min_s: float | None = None
    offset_max_s: float | None = None


class ParsedRetrievalQuery(BaseModel):
    """Complete structured specification parsed from a Task 2 natural-language query."""

    model_config = ConfigDict(allow_inf_nan=False)

    date_iso: str | None = None
    start_time_hms: str | None = None
    end_time_hms: str | None = None
    time_of_day: str | None = None
    global_alt_min: float | None = None
    global_alt_max: float | None = None
    global_spd_min: float | None = None
    global_spd_max: float | None = None
    speed_modifier: str | None = None
    rank_by_union_duration: bool = False
    events: list[BehaviorEventSpec] = Field(default_factory=list)
    transitions: list[TransitionSpec] = Field(default_factory=list)
    overlaps: list[EventOverlapSpec] = Field(default_factory=list)
    region_relations: list[RegionRelationSpec] = Field(default_factory=list)


def normalize_behavior_label(raw_label: str, hint_layer: str | None = None) -> tuple[str, str]:
    """Map any Chinese behavior phrasing onto canonical (layer, label)."""
    cleaned = raw_label.strip()
    if cleaned in _SYNONYM_MAP:
        return _SYNONYM_MAP[cleaned]
    # Strip known modifier prefixes to find core behavior
    stripped = cleaned
    for mod in sorted(_MODIFIER_WORDS, key=len, reverse=True):
        stripped = stripped.replace(mod, "")
    stripped = stripped.strip(" 的过程阶段行为")
    if stripped in _SYNONYM_MAP:
        return _SYNONYM_MAP[stripped]
    # In longer descriptions, prefer the requested layer, then the most specific synonym.
    matches = [(key, behavior) for key, behavior in _SYNONYM_MAP.items() if key in cleaned]
    if matches:
        return max(matches, key=lambda match: (match[1][0] == hint_layer, len(match[0])))[1]
    if hint_layer == "alt":
        return ("alt", cleaned if cleaned in ALT_CLASSES else "巡航保持")
    if hint_layer == "spd":
        return ("spd", cleaned if cleaned in SPD_CLASSES else "速度保持")
    return ("planar", cleaned if cleaned in PLANAR_CLASSES else "其他复杂机动")


def normalize_region_id(raw_id: str, available_ids: list[str]) -> str:
    """Match a parsed region identifier to the exact region_id in question['区域']."""
    if not available_ids:
        return raw_id.strip()
    if raw_id in available_ids:
        return raw_id
    compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", raw_id)).lower()
    for avail in available_ids:
        if re.sub(r"\s+", "", unicodedata.normalize("NFKC", avail)).lower() == compact:
            return avail
    # Match bare letter e.g. "A" -> "区域 A"
    bare = compact.replace("区域", "")
    for avail in available_ids:
        if re.sub(r"\s+", "", unicodedata.normalize("NFKC", avail)).lower().replace("区域", "") == bare:
            return avail
    return raw_id.strip()


_PARSER_SYSTEM_PROMPT = """你是航空航迹跨模态检索查询解析器。请把用户的自然语言检索条件解析为严格 JSON 对象。

标准行为词表（canonical_label 必须从中选取）：
- planar 层：["直线飞行","往返巡航","盘旋绕飞","八字绕飞","跑道巡逻","地面停放","滑行","起飞","进近","其他复杂机动"]
  （航路巡航/巡航/精准巡航→直线飞行；跑道形机动→跑道巡逻；8字形机动→八字绕飞；盘旋机动/拓展盘旋→盘旋绕飞）
- alt 层：["巡航保持","爬升","下降","阶梯型上升","阶梯型下降","高度周期波动"]
  （高度稳定/高度保持稳定/低空平飞→巡航保持；高度上升/高度持续上升/航路爬升→爬升；
   高度下降/高度持续下降/航路下降→下降；高度上下波动→高度周期波动）
- spd 层：["速度保持","加速","减速","阶梯型加速","阶梯型减速","速度周期波动"]
  （速度保持稳定→速度保持；持续加速→加速；持续减速→减速；速度反复波动→速度周期波动）

关键规则：
1. 所有时长、偏移量一律换算为**秒**（1分钟=60秒）；所有高度换算为**米**；所有速度换算为 **m/s**（**千米/小时必须除以 3.6**，如 200 千米/小时 = 55.556 m/s）。
2. 仅按原文明示的起始日期填写 YYYY-MM-DD。明确钟点范围使用 start_time_hms/end_time_hms；凌晨、上午等只填 time_of_day。
3. 否定区域（如“不满足‘经过区域 E’”“未进入区域 D”）必须标为 relation="not_pass_through"。
   明确在某行为后经过区域用 pass_after_event，目标为该行为；“起飞且经过”仅是 pass_through。只关联原文提到的区域。
4. 区域停留、驻留、滞留和进出偏移只能写在 region_relations，严禁在 events 使用 layer="dwell"。
   events 和 overlaps 只包含飞行行为。单纯经过或进入用 "pass_through"，连续停留和偏移须分别填写所有关系：
   - "dwell_contains_event"：某行为从开始到结束完全处于区域连续停留期间
   - "dwell_overlap"：区域连续停留与某行为（或多个行为的重合时段）重叠不少于 min_overlap_s 秒
   - "dwell_exit_offset_from_event_start"：离开区域时刻落在目标事件（或重合时段）开始后 [offset_min_s, offset_max_s] 秒内
   - "dwell_enter_offset_before_overlap_start"：进入区域时刻落在目标重合时段开始前 [offset_min_s, offset_max_s] 秒内（正数表示提前的秒数，如提前30至33分钟→[1800, 1980]）
5. 把修饰词写入相应事件的 modifiers。顿挫、大跨度、短平台等修饰语不另建事件，也不改变阶梯型标签（例如“顿挫的阶梯式爬升”→阶梯型上升，modifiers=["顿挫"]）。整条航迹的龟速、低速或高速填 speed_modifier，不推断匀速。
6. 每一事件有唯一编号，所有引用都必须对应已声明的不同飞行事件，区域编号只能出现在 region_relations。
   start_near_end 表示 event_b 开始减 event_a 结束，结束前的偏移为负数。分别重叠用两条 overlaps，三者同时重合用两个 target_event_ids 的 dwell_overlap。仅在重合时段内的高度和速度上下限填 overlaps 中的 during_alt_min/max、during_spd_min/max。“A期间包含B并直接转为C”且 A 与 B、C 跨层时，分别记录 A 与 B、A 与 C 的重叠。
7. “该次、上述、前述”引用既有事件编号。使用同一次区域停留核对其中的持续时间和偏移。只有明示“观测时间范围”的进出偏移设置 observed_window=true，要求前后观测时刻均在范围内。连续停留期间的局部高度/速度不得扩大为全迹约束。
8. 明示直接转、紧接、立即转入时设 direct=true，普通“随后”设 direct=false。只说先后或依次时只填写 transitions。“A期间包含B并直接转为C”中的直接转移是 B→C，同一对事件不可同时直接转移和重叠。只有按累计时长降序检索、多个行为重合只计一次时设 rank_by_union_duration=true，保留所有备选事件。“重叠只计一次”是计时规则。

输出严格 JSON Schema：
{
  "date_iso": null | "YYYY-MM-DD",
  "start_time_hms": null | "HH:MM:SS",
  "end_time_hms": null | "HH:MM:SS",
  "time_of_day": null | "上午",
  "global_alt_min": null | float,
  "global_alt_max": null | float,
  "global_spd_min": null | float,
  "global_spd_max": null | float,
  "speed_modifier": null | "龟速",
  "rank_by_union_duration": false,
  "events": [
    {"event_id":"e1","layer":"planar","canonical_label":"直线飞行","min_duration_s":300,"modifiers":[],"during_alt_min":null,"during_alt_max":null,"during_spd_min":null,"during_spd_max":null}
  ],
  "transitions": [{"from_event":"e1","to_event":"e2","direct":true}],
  "overlaps": [{"event_a":"e1","event_b":"e2","min_overlap_s":300,"relation":"overlap","offset_min_s":null,"offset_max_s":null,"during_alt_min":null,"during_alt_max":null,"during_spd_min":null,"during_spd_max":null}],
  "region_relations": [{"region_id":"区域 A","relation":"dwell_overlap","observed_window":false,"target_event_ids":["e2"],"min_overlap_s":300,"offset_min_s":null,"offset_max_s":null}]
}
只输出一个合法 JSON 对象，不要解释。"""


_FEWSHOT_MESSAGES = [
    {"role": "user", "content": "区域 X。爬升与加速重合至少2分钟，进入X在重合开始前1至4分钟。"},
    {"role": "assistant", "content": '{"events":[{"event_id":"a","layer":"alt","canonical_label":"爬升"},{"event_id":"b","layer":"spd","canonical_label":"加速"}],"overlaps":[{"event_a":"a","event_b":"b","min_overlap_s":120}],"region_relations":[{"region_id":"区域 X","relation":"dwell_enter_offset_before_overlap_start","target_event_ids":["a","b"],"offset_min_s":60,"offset_max_s":240}]}'},
    {"role": "user", "content": "找出先做小跨度的阶梯式减速、随后加速的航迹。"},
    {"role": "assistant", "content": '{"events":[{"event_id":"a","layer":"spd","canonical_label":"阶梯型减速","modifiers":["小跨度"]},{"event_id":"b","layer":"spd","canonical_label":"加速"}],"transitions":[{"from_event":"a","to_event":"b","direct":false}]}'},
    {"role": "user", "content": "盘旋期间包含一段爬升并直接转为高度保持。"},
    {"role": "assistant", "content": '{"events":[{"event_id":"a","layer":"planar","canonical_label":"盘旋绕飞"},{"event_id":"b","layer":"alt","canonical_label":"爬升"},{"event_id":"c","layer":"alt","canonical_label":"巡航保持"}],"transitions":[{"from_event":"b","to_event":"c","direct":true}],"overlaps":[{"event_a":"a","event_b":"b"},{"event_a":"a","event_b":"c"}]}'},
]

_BEHAVIOR_RE = re.compile("|".join(map(re.escape, sorted(_SYNONYM_MAP, key=len, reverse=True))))
_HIGH_SPEED = r"(?<!最)高速"
_HIGH_SPEED_RE = re.compile(_HIGH_SPEED + r"(?:移动|飞行|巡航|范围)?")
_MODIFIER_RE = re.compile(r"(?:" + "|".join(
    _HIGH_SPEED if word == "高速" else re.escape(word) for word in sorted(_MODIFIER_WORDS, key=len, reverse=True)
) + r")(?:的)?$")
_NUMBER = r"-?\d+(?:\.\d+)?"
_INTERVAL = rf"({_NUMBER})\s*(分钟|秒)?\s*(?:至|到|[-～~])\s*第?({_NUMBER})\s*(分钟|秒)"
_MIN_DURATION = re.compile(rf"(?:不少于|不低于|至少|持续(?:达)?|连续(?:达)?|维持|时长为)\s*({_NUMBER})\s*(分钟|秒)")
_OVERLAP_WORDS = r"重叠|重合|同期|并行|同时发生"
_COMPLEX_QUERY = re.compile(
    _OVERLAP_WORDS + r"|(?:持续|连续)(?:停留|滞留|驻留|逗留)|观测时间范围|直接\s*(?:转|衔接)"
)
_MEASUREMENTS = {"alt": ("高度", r"米(?![/每])|m(?![/a-z])"),
                 "spd": ("速度", r"(?:千米|公里)[/每]小时|km/h|米[/每]秒|m/s")}
_RANGE_RE = {
    layer: re.compile(rf"{name}[^，,。；;、\d-]{{0,14}}?({_NUMBER})\s*({unit})?\s*(?:至|到|~|～)\s*({_NUMBER})\s*({unit})", re.I)
    for layer, (name, unit) in _MEASUREMENTS.items()
}
_LOWER_LIMIT = r"不低于|不少于|不小于|大于等于|至少|大于|高于|>=|≥|>"
_UPPER_LIMIT = r"不高于|不超过|不大于|小于等于|至多|低于|小于|<=|≤|<"
_LIMIT_RE = {
    layer: re.compile(rf"{name}[^，,。；;、\d-]{{0,12}}?(?:(?P<lower>{_LOWER_LIMIT})|{_UPPER_LIMIT})"
                      rf"\s*(?P<value>{_NUMBER})\s*(?P<unit>{unit})", re.I)
    for layer, (name, unit) in _MEASUREMENTS.items()
}
_SUFFIX_LIMIT_RE = {
    layer: re.compile(rf"{name}[^，,。；;、\d-]{{0,12}}?({_NUMBER})\s*({unit})\s*(以上|以下)", re.I)
    for layer, (name, unit) in _MEASUREMENTS.items()
}


def _seconds(value: str, unit: str) -> float:
    """Convert the duration or offset stated in the question to seconds."""
    return float(value) * (60 if unit == "分钟" else 1)


def _speed(value: str, unit: str) -> float:
    """Convert a measured speed bound to metres per second."""
    return float(value) / (1 if unit.lower() in ("m/s", "米/秒", "米每秒") else 3.6)


def _region_pattern(region_id: str) -> str:
    """Match a supplied polygon name with optional whitespace after 区域."""
    name = re.sub(r"^区域\s*", "", unicodedata.normalize("NFKC", region_id).strip())
    return rf"区域\s*{re.escape(name)}(?![A-Za-z0-9_])"


def _extract_deterministic_hints(query_text: str, region_ids: list[str]) -> dict:
    """Extract explicit date, clock, time-of-day, and region polarity."""
    hints: dict = {
        "date_iso": None,
        "start_time_hms": None,
        "end_time_hms": None,
        "time_of_day": None,
        "negated_regions": set(),
    }
    if dm := re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", query_text):
        hints["date_iso"] = f"{int(dm.group(1)):04d}-{int(dm.group(2)):02d}-{int(dm.group(3)):02d}"
    elif dm2 := re.search(r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)", query_text):
        hints["date_iso"] = f"{int(dm2.group(1)):04d}-{int(dm2.group(2)):02d}-{int(dm2.group(3)):02d}"
    if hints["date_iso"]:
        try:
            date.fromisoformat(hints["date_iso"])
        except ValueError:
            hints["date_iso"] = None
    if tm := re.search(r"(\d{1,2}:\d{2}(?::\d{2})?)\s*(?:至|到|-|~|～)\s*(\d{1,2}:\d{2}(?::\d{2})?)", query_text):
        h1, h2 = tm.group(1), tm.group(2)
        try:
            hints["start_time_hms"], hints["end_time_hms"] = (
                time.fromisoformat(h.zfill(8 if h.count(":") == 2 else 5)).isoformat() for h in (h1, h2)
            )
        except ValueError:
            pass
    for tod in _TIME_OF_DAY_WORDS:
        if tod in query_text:
            hints["time_of_day"] = "中午" if tod == "正午" else tod
            break
    if region_ids:
        names = {rid: _region_pattern(rid) for rid in region_ids}
        region = "(?:" + "|".join(sorted(names.values(), key=len, reverse=True)) + ")"
        coordinated = rf"{region}(?:\s*(?:以及|或者|和|与|及|或|、)\s*{region})*"
        negation = (
            r"(?:不满足[“『「\"']?|(?:未|没有|从未|绝不|决不)(?:曾)?|"
            r"不得|禁止|严禁|不允许|不能|不可|勿|不|"
            r"排除|不含|避开|绕开|远离)\s*"
            r"(?:(?:经过|进入|通过|到访|穿过|途经|穿越|飞越|飞经)(?:或|及|和)?\s*){0,2}"
        )
        for match in re.finditer(negation + coordinated, query_text, re.I):
            hints["negated_regions"].update(rid for rid, name in names.items() if re.search(name, match[0], re.I))
    return hints


def _apply_sanity_guards(parsed: ParsedRetrievalQuery, query_text: str, region_ids: list[str]) -> ParsedRetrievalQuery:
    """Normalize labels, region IDs, date/time, and negations after LLM parsing."""
    hints = _extract_deterministic_hints(query_text, region_ids)

    # 1. Explicit date / time guard
    parsed.date_iso = hints["date_iso"]
    parsed.start_time_hms = hints["start_time_hms"]
    parsed.end_time_hms = hints["end_time_hms"]
    parsed.time_of_day = hints["time_of_day"]

    # Canonicalize known synonyms without guessing a label for unknown text.
    for ev in parsed.events:
        if not _BEHAVIOR_RE.search(ev.canonical_label):
            raise ValueError(f"无法识别行为 {ev.canonical_label}，修饰词请填写在对应事件的 modifiers 中")
        layer, canonical = normalize_behavior_label(ev.canonical_label, hint_layer=ev.layer)
        ev.layer = layer  # type: ignore[assignment]
        ev.canonical_label = canonical

    speed_cues = ("龟速" in query_text, "低速" in query_text, bool(_HIGH_SPEED_RE.search(query_text)))
    parsed.speed_modifier = next((word for word, present in zip(("龟速", "低速", "高速"), speed_cues)
                                  if present and not any(word in ev.modifiers for ev in parsed.events)), None)

    parsed.region_relations = [rel for rel in parsed.region_relations
                               if normalize_region_id(rel.region_id, region_ids) in region_ids]
    seen_neg = set()
    for rel in parsed.region_relations:
        rel.region_id = normalize_region_id(rel.region_id, region_ids)
        if "offset" in rel.relation:
            action = "进入" if "enter" in rel.relation else "离开"
            clauses = re.split(r"[。；;]", query_text)
            rel.observed_window = any(
                re.search(_region_pattern(rel.region_id), clause, re.I) and action in clause
                and re.search("观测时间范围|观测区间|观测时间窗", clause)
                for clause in clauses
            ) or (len(region_ids) == 1 and any(
                action in clause and "观测时间范围" in clause for clause in clauses))

        if rel.region_id in hints["negated_regions"]:
            seen_neg.add(rel.region_id)
    parsed.region_relations = [rel for rel in parsed.region_relations if rel.region_id not in seen_neg]
    for neg_rid in region_ids:
        if neg_rid in hints["negated_regions"]:
            parsed.region_relations.append(RegionRelationSpec(region_id=neg_rid, relation="not_pass_through"))

    # If regions were supplied in question["区域"] but parser missed any positive non-negated region, add pass_through
    covered = {rel.region_id for rel in parsed.region_relations}
    for rid in region_ids:
        if rid not in covered and re.search(_region_pattern(rid), query_text, re.I):
            parsed.region_relations.append(RegionRelationSpec(region_id=rid, relation="pass_through"))

    return parsed


def _explicit_bounds(clause: str, layer: str) -> tuple[float | None, float | None] | None:
    """Read an explicitly scoped range and handle a shared unit on either bound."""
    if match := _RANGE_RE[layer].search(clause):
        if layer == "alt":
            return float(match[1]), float(match[3])
        return _speed(match[1], match[2] or match[4]), _speed(match[3], match[4])
    if match := _LIMIT_RE[layer].search(clause):
        value = float(match["value"]) if layer == "alt" else _speed(match["value"], match["unit"])
        return (value, None) if match["lower"] else (None, value)
    if match := _SUFFIX_LIMIT_RE[layer].search(clause):
        value = float(match[1]) if layer == "alt" else _speed(match[1], match[2])
        return (value, None) if match[3] == "以上" else (None, value)
    return None


def _lexical_query(query_text: str, region_ids: list[str]) -> ParsedRetrievalQuery:
    """Recover explicit lexical constraints, reusing mentions within Allen relation clauses."""
    parsed = ParsedRetrievalQuery()
    hints = _extract_deterministic_hints(query_text, region_ids)
    names = {rid: re.compile(_region_pattern(rid), re.I) for rid in region_ids}
    parsed.rank_by_union_duration = bool(re.search(r"(?:累计|合计|总)(?:持续)?时长(?:进行|按|为|的|\s)*(?:从长到短|由长到短|降序)", query_text))
    event_by_label = {}
    previous = []
    last_mention = None
    last_pair = []
    containment = {}
    last_region = None
    previous_clause = ""
    previous_clause_end = 0
    previous_range_event = None
    previous_overlap = None
    previous_end = 0
    for clause_match in re.finditer(r"[^，,。；;、]+", query_text):
        clause = clause_match[0]
        separator = query_text[previous_clause_end:clause_match.start()].strip()
        range_event = previous_range_event if separator == "、" else None
        range_overlap = previous_overlap if separator in ("、","，",",") and not re.search("全程|整条|全航迹",clause) else None
        matches = list(_BEHAVIOR_RE.finditer(clause))
        local = []
        for j, mention in enumerate(matches):
            layer, label = _SYNONYM_MAP[mention[0]]
            prefix = clause[matches[j-1].end() if j else 0:mention.start()]
            if re.search(
                r"(?:未出现|未发生|未经历|未进行|不含|不包含|没有(?:出现|发生|经历)?|"
                r"不存在|不得(?:出现|进行)?|禁止|严禁|不允许|不能|排除|无)\s*(?:任何|过)?$",
                prefix,
            ):
                continue
            connector = query_text[previous_end:clause_match.start() + mention.start()]
            direct = bool(re.search(r"(?:直接|紧接着?|紧邻|立即|无缝)\s*(?:转|衔接|进入|开始|进行|变为|切换|$)", connector))
            ordered = direct or bool(re.search(r"随后|然后|接着|最后|再进行|继而|再次", connector))
            # A threshold following the preceding mention belongs to that event.
            if j:
                prefix = re.sub(r"^\s*(?:过程|阶段)?\s*" + _MIN_DURATION.pattern, "", prefix)
            declaration = re.search(_MIN_DURATION.pattern + r"\s*(?:以上|以下)?\s*的?[^，,。；;、]{0,6}$", prefix)
            # Multiple adjacent modifiers can qualify the same event.
            modifiers = []
            remaining = prefix.rstrip()
            while modifier := _MODIFIER_RE.search(remaining):
                modifiers.append(modifier[0].removesuffix("的"))
                remaining = remaining[:modifier.start()].rstrip(" 和与且、")
            key = (layer, label)
            prior = event_by_label.get(key)
            if prior is None or (ordered and prior is not last_mention and "再次" in connector):
                event = BehaviorEventSpec(event_id=f"e{len(parsed.events)+1}", layer=layer, canonical_label=label)
                parsed.events.append(event)
                event_by_label[key] = event
            else:
                event = prior
            if ordered and last_mention is not None and last_mention is not event:
                transition = TransitionSpec(from_event=last_mention.event_id, to_event=event.event_id, direct=direct)
                if transition not in parsed.transitions:
                    parsed.transitions.append(transition)
            if last_mention is not None and last_mention is not event:
                if last_mention.layer != layer and re.search(r"(?:期间|期内|过程中)[^。；;]*?(?:包含|包括)", connector):
                    containment[event.event_id] = last_mention.event_id
                elif direct and last_mention.layer == layer and not re.search(r"[。；;]", connector):
                    if parent := containment.get(last_mention.event_id):
                        containment[event.event_id] = parent
            if declaration and event.min_duration_s is None:
                event.min_duration_s = _seconds(declaration[1], declaration[2])
            # Bind a trailing threshold before a second event in the same clause.
            tail = clause[mention.end():matches[j+1].start() if j+1 < len(matches) else len(clause)]
            trailing = _MIN_DURATION.match(re.sub(r"^\s*(?:过程|阶段)?\s*", "", tail))
            if trailing and event.min_duration_s is None:
                event.min_duration_s = _seconds(trailing[1], trailing[2])
            for value in reversed(modifiers):
                if value == "急剧":
                    value = "急速"
                if value not in event.modifiers:
                    event.modifiers.append(value)
            if mention[0] == "精准巡航" and "精准" not in event.modifiers:
                event.modifiers.append("精准")
            if event not in local:
                local.append(event)
            last_mention = event
            previous_end = clause_match.start() + mention.end()

        for rid, pattern in names.items():
            if pattern.search(clause):
                last_region = rid
                after = re.search(r"(起飞|进近|滑行)(?:之)?后\s*(?:才)?(?:经过|进入|通过)\s*" + pattern.pattern, clause, re.I)
                if after:
                    event = event_by_label.get(("planar", after[1]))
                    if event is not None:
                        parsed.region_relations.append(RegionRelationSpec(
                            region_id=rid, relation="pass_after_event", target_event_ids=[event.event_id]))

        overlaps = list(re.finditer(_OVERLAP_WORDS, clause))
        if overlaps:
            tail = clause[overlaps[-1].end():]
            duration = (_MIN_DURATION.search(tail) or re.search(rf"({_NUMBER})\s*(分钟|秒)\s*以上", tail)
                        or _MIN_DURATION.search(clause))
        else:
            duration = _MIN_DURATION.search(clause)
        interval = re.search(_INTERVAL, clause)
        ref = local or previous
        dwell_clause = bool(re.search(r"停留|驻留|滞留|逗留|区域", clause))
        if overlaps and local and re.search(r"^(?:并|也|且)与|该(?:机动|过程|阶段)(?:期间)?(?:同时)?(?:需)?与", clause):
            local_layers = {e.layer for e in local}
            anchor = (
                last_pair[0]
                if last_pair and last_pair[0] not in local and last_pair[0].layer not in local_layers
                else next((e for e in reversed(previous) if e not in local and e.layer not in local_layers), None)
            )
            if anchor is None and len(local) == 1:
                anchor = last_pair[0] if last_pair else next((e for e in reversed(previous) if e is not local[0]), None)
            if anchor is not None and anchor not in local:
                ref = [anchor, *local]
        joint_reference = bool(re.search(r"两者|二者|重合时段|同时开始|开始重合", clause))
        if dwell_clause and overlaps and re.search(r"(?:上述|前述|该次).*?(?:及|和|与)", clause):
            joint_reference = True
        if len(ref) < 2 and joint_reference:
            ref = last_pair or parsed.events[-2:]
        if re.search(r"分别|均|及.*过程也|以及.*过程重合|同时与.*以及", clause) and len(ref) >= 3:
            pairs = [(ref[0], event) for event in ref[1:] if ref[0].layer != event.layer]
        elif len(ref) == 2 and ref[0].layer != ref[1].layer:
            pairs = [(ref[0], ref[1])]
        else:
            pairs = []
        min_seconds = _seconds(duration[1], duration[2]) if duration else None
        if overlaps and pairs and not dwell_clause:
            last_pair = list(pairs[-1])
        if min_seconds is not None and not re.search(_OVERLAP_WORDS, clause):
            if len(ref) == 1 and not dwell_clause and ref[0].min_duration_s is None:
                ref[0].min_duration_s = min_seconds
        if min_seconds is not None and re.search(_OVERLAP_WORDS, clause) and not dwell_clause:
            for a, b in pairs:
                if not any({r.event_a, r.event_b} == {a.event_id, b.event_id} for r in parsed.overlaps):
                    parsed.overlaps.append(EventOverlapSpec(event_a=a.event_id, event_b=b.event_id, min_overlap_s=min_seconds))
        if last_region and ref:
            relation = None
            bounds = {}
            if interval and re.search(r"前|后", clause) and (
                    action := re.search(r"(?:进入|离开|停留结束)", clause) or
                    re.search(r"(?:进入|离开|停留结束)", previous_clause)):
                entering = action[0] == "进入"
                relation = "dwell_enter_offset_before_overlap_start" if entering else "dwell_exit_offset_from_event_start"
                bounds = {"offset_min_s": _seconds(interval[1], interval[2] or interval[4]),
                          "offset_max_s": _seconds(interval[3], interval[4]),
                          "observed_window": "观测时间范围" in (previous_clause + clause)}
            elif min_seconds is not None and dwell_clause and overlaps:
                relation = "dwell_overlap"
            elif dwell_clause and re.search(r"(?:完全|全程|整个).*?(?:处于|位于|在区域)|从开始到结束.*?处于", clause):
                relation = "dwell_contains_event"
            if relation and last_region not in hints["negated_regions"]:
                parsed.region_relations.append(RegionRelationSpec(
                    region_id=last_region, relation=relation, target_event_ids=[e.event_id for e in ref],
                    min_overlap_s=min_seconds if relation == "dwell_overlap" else None, **bounds))

        flank = re.search(rf"结束前\s*({_NUMBER})\s*(分钟|秒)\s*(?:至|到)\s*结束后\s*({_NUMBER})\s*(分钟|秒)", clause)
        if flank and (len(local) >= 2 or local and previous and local[0] is not previous[-1]):
            b, a = local[:2] if len(local) >= 2 else (previous[-1], local[0])
            parsed.overlaps.append(EventOverlapSpec(
                event_a=a.event_id, event_b=b.event_id, relation="start_near_end",
                offset_min_s=-_seconds(flank[1], flank[2]), offset_max_s=_seconds(flank[3], flank[4])))

        for layer in ("alt", "spd"):
            bounds = _explicit_bounds(clause, layer)
            if bounds is None:
                continue
            scope = clause if "期间" in clause or overlaps else previous_clause
            if local or re.search("全程|整条|全航迹",clause):
                range_overlap = None
            if parsed.overlaps and re.search(_OVERLAP_WORDS, scope) and not re.search("全程|整条|全航迹",clause):
                range_overlap = parsed.overlaps[-1]
            if range_overlap is not None:
                setattr(range_overlap, f"during_{layer}_min", bounds[0])
                setattr(range_overlap, f"during_{layer}_max", bounds[1])
            else:
                if ("期间" in clause or previous_clause.rstrip().endswith("期间")) and (local or previous):
                    range_event = (local or previous)[-1]
                if range_event is not None:
                    setattr(range_event, f"during_{layer}_min", bounds[0])
                    setattr(range_event, f"during_{layer}_max", bounds[1])
                else:
                    setattr(parsed, f"global_{layer}_min", bounds[0])
                    setattr(parsed, f"global_{layer}_max", bounds[1])
        if local:
            previous = local
        previous_clause = clause
        previous_clause_end = clause_match.end()
        previous_range_event = range_event
        previous_overlap = range_overlap if any(_explicit_bounds(clause, h) for h in ("alt","spd")) else None

    for child, parent in containment.items():
        if not any(r.relation == "overlap" and {r.event_a, r.event_b} == {parent, child} for r in parsed.overlaps):
            parsed.overlaps.append(EventOverlapSpec(event_a=parent, event_b=child))
    return _apply_sanity_guards(parsed, query_text, region_ids)


def _clean_model_payload(raw: dict) -> dict:
    """Normalize known gateway aliases before validating the structured response."""
    payload = dict(raw)
    removed_ids = set()
    if isinstance(events := raw.get("events"), list):
        kept = []
        for event in events:
            if isinstance(event, dict) and str(event.get("layer", "")).strip().casefold() == "dwell":
                if isinstance(event.get("event_id"), str):
                    removed_ids.add(event["event_id"])
            else:
                kept.append(event)
        payload["events"] = kept
        removed_ids.difference_update(event["event_id"] for event in kept
                                      if isinstance(event, dict) and isinstance(event.get("event_id"), str))
    for key, fields in (("transitions", ("from_event", "to_event")), ("overlaps", ("event_a", "event_b"))):
        if removed_ids and isinstance(rows := raw.get(key), list):
            payload[key] = [row for row in rows if not isinstance(row, dict) or not any(
                isinstance(row.get(field), str) and row[field] in removed_ids for field in fields)]
    if isinstance(relations := raw.get("region_relations"), list):
        cleaned = []
        for relation in relations:
            if isinstance(relation, dict) and isinstance(relation.get("relation"), str):
                name = relation["relation"].strip().casefold()
                relation = {**relation, "relation": _REGION_RELATION_ALIASES.get(name, name)}
            cleaned.append(relation)
        payload["region_relations"] = cleaned
    return payload


_HAS_ALT_NUM = re.compile(r"\d+(?:\.\d+)?\s*(?:米|千米|公里|km|m(?!\s*/))|高度[^，。；;]{0,12}\d", re.I)
_HAS_SPD_NUM = re.compile(r"\d+(?:\.\d+)?\s*(?:m/s|米/秒|米每秒|km/h|公里/小时|千米/小时|节|kt|kn)|速度[^，。；;]{0,12}\d", re.I)


def _needs_cross_check(lexical: ParsedRetrievalQuery, text: str) -> bool:
    return bool(len(lexical.events) >= 2 or lexical.overlaps or _COMPLEX_QUERY.search(text)
                or any(t.direct for t in lexical.transitions)
                or any(r.relation == "not_pass_through" or "offset" in r.relation for r in lexical.region_relations)
                or re.search(r"偏移|结束[前后]|未出现|不包含|不得|排除", text))


def _validate_model_parse(parsed: ParsedRetrievalQuery, lexical: ParsedRetrievalQuery, text: str) -> None:
    """Reject ungrounded and incomplete relations and restore explicit lexical measurements."""
    cross_check = _needs_cross_check(lexical, text)
    if cross_check:
        for field in ("date_iso", "start_time_hms", "end_time_hms", "time_of_day", "speed_modifier"):
            setattr(parsed, field, getattr(lexical, field))
        negatives = [r for r in lexical.region_relations if r.relation == "not_pass_through"]
        if negatives:
            excluded = {r.region_id for r in negatives}
            parsed.region_relations = [r for r in parsed.region_relations if r.region_id not in excluded]
            parsed.region_relations.extend(r.model_copy(deep=True) for r in negatives)
    if not lexical.events and parsed.events:
        raise ValueError("原文未包含行为词，不得凭空构造事件")
    if lexical.speed_modifier and parsed.speed_modifier != lexical.speed_modifier:
        raise ValueError("全程速度修饰词必须与原文一致")
    events = {e.event_id: e for e in parsed.events}
    if "" in events or len(events) != len(parsed.events):
        raise ValueError("事件编号必须非空且唯一")
    events_by_label: dict[tuple[str, str], list[BehaviorEventSpec]] = defaultdict(list)
    for event in parsed.events:
        events_by_label[event.layer, event.canonical_label].append(event)
    lexical_counts = Counter((e.layer, e.canonical_label) for e in lexical.events)
    unexpected = events_by_label.keys() - lexical_counts.keys()
    missing = lexical_counts - Counter({label: len(group) for label, group in events_by_label.items()})
    label_errors = []
    if unexpected:
        label_errors.append(f"含有原文未指明的行为 {sorted(label for _, label in unexpected)}，修饰词应放入 modifiers，不另建事件")
    if any(len(group) > lexical_counts[key] for key, group in events_by_label.items() if key in lexical_counts):
        label_errors.append("原文未明示重复行为")
    if missing:
        label_errors.append(f"缺少明示行为 {sorted(label for _, label in missing.elements())}")
    if label_errors:
        raise ValueError("；".join(label_errors))
    occurrences: Counter[tuple[str, str]] = Counter()
    event_ids = {}
    anchored_counts = Counter(m for e in lexical.events for m in e.modifiers)
    for hint in lexical.events:
        label = (hint.layer, hint.canonical_label)
        event = events_by_label[label][occurrences[label]]
        occurrences[label] += 1
        event_ids[hint.event_id] = event.event_id
        if cross_check:
            # Strip a modifier only if it was anchored exclusively to other events and not repeated in text.
            event.modifiers = [
                m for m in event.modifiers
                if m not in anchored_counts or m in hint.modifiers or text.count(m) > anchored_counts[m]
            ]
        for mod in hint.modifiers:
            if mod not in event.modifiers:
                event.modifiers.append(mod)
        if hint.min_duration_s is not None:
            event.min_duration_s = hint.min_duration_s
        for layer in ("alt", "spd"):
            for side in ("min", "max"):
                key = f"during_{layer}_{side}"
                if (value := getattr(hint, key)) is not None:
                    setattr(event, key, value)
                    setattr(parsed, f"global_{layer}_{side}", getattr(lexical, f"global_{layer}_{side}"))
    for layer in ("alt", "spd"):
        for side in ("min", "max"):
            key = f"global_{layer}_{side}"
            if (value := getattr(lexical, key)) is not None:
                setattr(parsed, key, value)
    for layer, pattern in (("alt", _HAS_ALT_NUM), ("spd", _HAS_SPD_NUM)):
        lexical_has = (
            getattr(lexical, f"global_{layer}_min") is not None
            or getattr(lexical, f"global_{layer}_max") is not None
            or any(getattr(e, f"during_{layer}_min") is not None or getattr(e, f"during_{layer}_max") is not None
                   for e in lexical.events)
        )
        if not lexical_has and not pattern.search(text):
            setattr(parsed, f"global_{layer}_min", None)
            setattr(parsed, f"global_{layer}_max", None)
            for ev in parsed.events:
                setattr(ev, f"during_{layer}_min", None)
                setattr(ev, f"during_{layer}_max", None)
    parsed.speed_modifier = lexical.speed_modifier
    parsed.rank_by_union_duration = lexical.rank_by_union_duration
    relation_text = text
    if parsed.rank_by_union_duration:
        relation_text = re.sub(r"(?:重叠|重合)(?:部分|时段|时间)?\s*(?:只|仅)(?:计算|计入|计)?一次", "", text)
    discard_overlaps = (lexical.transitions or parsed.rank_by_union_duration) and not lexical.overlaps and not re.search(
        _OVERLAP_WORDS + r"|同时|结束前|结束后", relation_text
    )
    invalid_transitions = [r for r in parsed.transitions
                           if r.from_event == r.to_event or not {r.from_event, r.to_event} <= events.keys()]
    if invalid_transitions and lexical.transitions:
        parsed.transitions = [r for r in parsed.transitions if r not in invalid_transitions]
        for hint in lexical.transitions:
            a, b = event_ids[hint.from_event], event_ids[hint.to_event]
            replacement = TransitionSpec(from_event=a, to_event=b, direct=hint.direct)
            if a != b and replacement not in parsed.transitions:
                parsed.transitions.append(replacement)
    if lexical.overlaps or any(r.relation == "dwell_overlap" for r in lexical.region_relations):
        parsed.overlaps = [r for r in parsed.overlaps
                           if r.event_a != r.event_b and {r.event_a, r.event_b} <= events.keys()]
    relations = [(r.from_event, r.to_event) for r in parsed.transitions]
    if not discard_overlaps:
        relations.extend((r.event_a, r.event_b) for r in parsed.overlaps)
    if any(a == b or a not in events or b not in events for a, b in relations):
        raise ValueError("时序与重叠关系必须引用两个不同的已声明事件")
    for hint in lexical.transitions:
        a, b = event_ids[hint.from_event], event_ids[hint.to_event]
        if a != b and not any(r.from_event == a and r.to_event == b and r.direct == hint.direct
                              for r in parsed.transitions):
            raise ValueError(f"缺少正确的转移 {a}({events[a].canonical_label}) → "
                             f"{b}({events[b].canonical_label}) (direct={hint.direct})")
    for hint in lexical.overlaps:
        a, b = event_ids[hint.event_a], event_ids[hint.event_b]
        candidates = [r for r in parsed.overlaps if r.relation == hint.relation and
                      ((r.event_a, r.event_b) == (a, b) or
                       hint.relation == "overlap" and (r.event_b, r.event_a) == (a, b))]
        if not candidates and a != b:
            parsed.overlaps.append(hint.model_copy(update={"event_a": a, "event_b": b}))
        elif candidates:
            for key in ("min_overlap_s", "offset_min_s", "offset_max_s", "during_alt_min", "during_alt_max", "during_spd_min", "during_spd_max"):
                if (value := getattr(hint, key)) is not None:
                    for candidate in candidates:
                        setattr(candidate, key, value)
        if hint.during_spd_min is not None:
            parsed.global_spd_min = lexical.global_spd_min
        if hint.during_spd_max is not None:
            parsed.global_spd_max = lexical.global_spd_max
        if hint.during_alt_min is not None:
            parsed.global_alt_min = lexical.global_alt_min
        if hint.during_alt_max is not None:
            parsed.global_alt_max = lexical.global_alt_max
    seen_pairs = {}
    for trn in parsed.transitions:
        pair = (trn.from_event,trn.to_event)
        if pair[::-1] in seen_pairs or (pair in seen_pairs and seen_pairs[pair] != trn.direct):
            raise ValueError("同一对事件不能同时反向或兼有直接和间接转移")
        seen_pairs[pair] = trn.direct
    parsed.transitions = [TransitionSpec(from_event=a,to_event=b,direct=v) for (a,b),v in seen_pairs.items()]
    direct_pairs = {frozenset((r.from_event, r.to_event)) for r in parsed.transitions if r.direct}
    for r in parsed.overlaps:
        if r.relation == "overlap" and frozenset((r.event_a, r.event_b)) in direct_pairs:
            a, b = r.event_a, r.event_b
            raise ValueError(f"{a}({events[a].canonical_label}) 与 {b}({events[b].canonical_label}) 不能同时直接转移和重叠")
        if discard_overlaps:
            continue
        if r.relation in ("overlap", "contains") and events[r.event_a].layer == events[r.event_b].layer:
            raise ValueError(f"同一维度（{events[r.event_a].layer}）的互斥状态不能同时重叠")
        if r.relation == "start_near_end" and (r.offset_min_s is None or r.offset_max_s is None):
            raise ValueError("start_near_end 必须有带符号的两个偏移端点")
    if discard_overlaps:
        parsed.overlaps.clear()
    dwell_hints = [r for r in lexical.region_relations if r.target_event_ids]
    targets_by_relation: dict[tuple[str, str], set[frozenset[str]]] = defaultdict(set)
    for hint in dwell_hints:
        targets_by_relation[hint.region_id, hint.relation].add(frozenset(event_ids[eid] for eid in hint.target_event_ids))
    for hint in dwell_hints:
        key = (hint.region_id, hint.relation)
        candidates = [r for r in parsed.region_relations if (r.region_id, r.relation) == key]
        target_ids = list(dict.fromkeys(event_ids[eid] for eid in hint.target_event_ids))
        expected = targets_by_relation[key]
        if len(candidates) == len(expected) == 1:
            if set(candidates[0].target_event_ids) != set(target_ids):
                candidates[0].target_event_ids = target_ids
        else:
            if any(frozenset(r.target_event_ids) not in expected for r in candidates):
                raise ValueError(f"{hint.relation} 绑定的目标事件与原文不符")
            candidates = [r for r in candidates if set(r.target_event_ids) == set(target_ids)]
            if len(candidates) > 1:
                raise ValueError(f"{hint.relation} 重复绑定同一组目标事件")
        if not candidates:
            parsed.region_relations = [r for r in parsed.region_relations
                                       if r.region_id != hint.region_id or r.relation != "pass_through"]
            parsed.region_relations.append(hint.model_copy(update={"target_event_ids": target_ids}))
        else:
            relation = candidates[0]
            for key in ("min_overlap_s", "offset_min_s", "offset_max_s"):
                if (value := getattr(hint, key)) is not None:
                    setattr(relation, key, value)
            if "offset" in hint.relation:
                relation.observed_window = hint.observed_window
    for r in parsed.region_relations:
        if r.relation == "not_pass_through" and not any(
                x.region_id == r.region_id and x.relation == "not_pass_through"
                for x in lexical.region_relations):
            raise ValueError("否定区域必须有原文明示")
        if r.relation.startswith("dwell_") or r.relation == "pass_after_event":
            if not r.target_event_ids or not set(r.target_event_ids) <= events.keys():
                raise ValueError(f"{r.relation} 必须引用已声明的目标事件")
        if "offset" in r.relation and (r.offset_min_s is None or r.offset_max_s is None):
            raise ValueError(f"{r.relation} 必须有两个偏移端点")
    if parsed.rank_by_union_duration and not parsed.events:
        raise ValueError("按累计时长排序缺少行为")
    if re.search(_OVERLAP_WORDS, text) and len(parsed.events) >= 2 and not parsed.overlaps and not any(
            len(r.target_event_ids) >= 2 for r in parsed.region_relations):
        if re.search(r"两者|二者|分别|均同期|同时与|重合时段", text) and not parsed.rank_by_union_duration:
            raise ValueError("缺少事件之间的重叠关系")
    for spec in (parsed, *parsed.events, *parsed.overlaps, *parsed.region_relations):
        fields = spec.model_dump()
        for name, lo in fields.items():
            if name.endswith("_min") or name.endswith("_min_s"):
                hi = fields.get(name.replace("_min", "_max"))
                if lo is not None and hi is not None and lo > hi:
                    raise ValueError(f"范围端点倒置 {name}")


def _unambiguous_query(text: str, lexical: ParsedRetrievalQuery) -> bool:
    """Allow explicit filters and fully bound event chains to bypass the Hub."""
    if (_COMPLEX_QUERY.search(text) or lexical.overlaps
            or re.search(
                r"同时|期间|期内|过程中|包含|停留|滞留|驻留|逗留|"
                r"(?:开始|结束|进入|离开|起飞|进近|滑行)(?:之)?[前后]|偏移|观测区间|观测时间窗|"
                r"(?:前|后)\s*\d+\s*(?:分钟|秒)|\d+\s*(?:分钟|秒)\s*(?:以内|之内|内|前|后)|"
                r"前者|后者|该阶段|该过程|该机动|该行为|上述|前述|其中|二者|两者|各自|分别|并发|伴随",
                text,
            )
            or any(r.relation not in ("pass_through", "not_pass_through") for r in lexical.region_relations)):
        return False
    cleaned = re.sub(r"不(?:超过|低于|高于|小于|大于|少于|多于)", "", text)
    for rel in lexical.region_relations:
        if rel.relation == "not_pass_through":
            pat = _region_pattern(rel.region_id)
            cleaned = re.sub(
                r"(?:不满足[“『「\"']?|(?:未|没有|从未|绝不|决不)(?:曾)?|"
                r"不得|禁止|严禁|不允许|不能|不可|勿|不|"
                r"排除|不含|避开|绕开|远离)\s*"
                r"(?:(?:经过|进入|通过|到访|穿过|途经|穿越|飞越|飞经)(?:或|及|和)?\s*){0,2}"
                + rf"(?:(?:[^，,。；;]*?(?:以及|或者|和|与|及|或|、)\s*)*{pat})",
                "",
                cleaned,
                flags=re.I,
            )
    if re.search(
        r"不得|禁止|严禁|不允许|不能|不可|勿|未出现|未发生|未经历|未进行|不含|不包含|没有|不存在|排除|避开|绕开",
        cleaned,
    ):
        return False
    if re.search(r"\d+:\d+", text) and not lexical.start_time_hms:
        return False
    if re.search(r"\d{4}[年/-]\d+", text) and not lexical.date_iso:
        return False
    if len(_MIN_DURATION.findall(text)) > sum(e.min_duration_s is not None for e in lexical.events):
        return False
    for layer in _MEASUREMENTS:
        limits = [(getattr(lexical, f"global_{layer}_min"), getattr(lexical, f"global_{layer}_max"))]
        limits.extend((getattr(e, f"during_{layer}_min"), getattr(e, f"during_{layer}_max"))
                      for e in lexical.events)
        if any(lo is not None and hi is not None and lo > hi for lo, hi in limits):
            return False
        if re.search(_MEASUREMENTS[layer][0] + r"[^，。；、,;]{0,12}\d", text) and not any(
                lo is not None or hi is not None for lo, hi in limits):
            return False
    if len(_BEHAVIOR_RE.findall(text)) != len(lexical.events):
        return False
    if len(lexical.events) > 1:
        # Cross-layer multi-event queries can encode implicit overlaps or subtle scope.
        if len({e.layer for e in lexical.events}) > 1:
            return False
        return len(lexical.transitions) == len(lexical.events)-1
    return bool(lexical.events or lexical.region_relations or lexical.speed_modifier
                or lexical.date_iso or lexical.time_of_day or lexical.start_time_hms
                or any(getattr(lexical, f"global_{layer}_{bound}") is not None
                       for layer in _MEASUREMENTS for bound in ("min", "max")))


def parse_retrieval_query(question: dict, *, simulate: bool | None = None) -> ParsedRetrievalQuery:
    """Resolve explicit filters locally and validate Hub interpretations of ambiguous scope."""
    sid = question["样本编号"]
    query_text = unicodedata.normalize("NFKC", get_query_text(question))
    region_ids = [r["区域编号"] for r in question.get("区域", [])]
    lexical = _lexical_query(query_text, region_ids)
    if simulate or _unambiguous_query(query_text, lexical):
        return lexical
    run_rem = None
    run_epoch = os.getenv("B01_RUN_DEADLINE_EPOCH", "").strip()
    if run_epoch:
        try:
            run_rem = float(run_epoch) - monotonic_clock.time()
        except ValueError:
            run_rem = None
    if run_rem is not None and run_rem < 15.0:
        return lexical
    enable_thinking = bool(_COMPLEX_QUERY.search(query_text))
    if run_rem is not None and run_rem < 90.0:
        enable_thinking = False
    request_timeout = 600 if enable_thinking else 240
    now = monotonic_clock.monotonic()
    deadline = now + request_timeout + 120.0
    if run_rem is not None:
        deadline = min(deadline, now + run_rem)
    # Numeric and polarity anchors reduce drift on long queries. The Hub still resolves event scope.
    anchors = {
        "原文行为词": [m[0] for m in _BEHAVIOR_RE.finditer(query_text)],
        "否定区域": [x.region_id for x in lexical.region_relations if x.relation=="not_pass_through"],
        "时长词": [m[0] for m in _MIN_DURATION.finditer(query_text)],
    }
    cross_check = _needs_cross_check(lexical, query_text)
    if cross_check:
        anchors["时间"] = {key: getattr(lexical, key) for key in
                           ("date_iso", "start_time_hms", "end_time_hms", "time_of_day") if getattr(lexical, key)}
        anchors["行为约束"] = [[e.canonical_label, e.modifiers, e.min_duration_s] for e in lexical.events]
    anchor_text = json.dumps(anchors,ensure_ascii=False,separators=(",",":"))
    messages = [
        {"role": "system", "content": _PARSER_SYSTEM_PROMPT},
        *_FEWSHOT_MESSAGES,
        {"role": "user", "content": f"可用区域：{region_ids}\n词面提示（重复提及可能指同一事件）：{anchor_text}\n查询：{query_text}"},
    ]
    try:
        for attempt in range(2):
            raw = None
            try:
                phase = "parse" if attempt == 0 else "parse-repair"
                # Reuse the existing validation retry for material disagreements.
                thinking = enable_thinking and attempt == 0
                raw = call_llm_json(messages, sample_id=f"{sid}:{phase}", max_tokens=2048 if thinking else 1024,
                                    timeout=90 if attempt else request_timeout, simulate=simulate, enable_thinking=thinking,
                                    deadline=deadline, allow_repair=thinking or not cross_check)
                if raw.get("simulated"):
                    return lexical
                if not any(key in raw for key in ParsedRetrievalQuery.model_fields):
                    raise ValueError("缺少检索字段")
                parsed = ParsedRetrievalQuery.model_validate(_clean_model_payload(raw))
                supplied_speed = parsed.speed_modifier
                parsed = _apply_sanity_guards(parsed, query_text, region_ids)
                if lexical.speed_modifier:
                    parsed.speed_modifier = supplied_speed
                _validate_model_parse(parsed, lexical, query_text)
                return parsed
            except ValueError as exc:
                if attempt:
                    raise
                if raw is not None:
                    messages.append({"role": "assistant", "content": json.dumps(raw, ensure_ascii=False)})
                messages.append({"role": "user", "content": f"上一轮校验失败：{str(exc)[:500]}。请按原文重新生成完整 JSON。"})
    except Exception as exc:
        _LOG.warning("[%s] Hub LLM query parsing failed, using fallback parser: %s", sid, exc)
    return lexical
