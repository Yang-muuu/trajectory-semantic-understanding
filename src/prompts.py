"""Chinese Task 1 verification prompts and compact JSON evidence encoding."""

import json
import math
import re


_CONTRACT = (
    '仅核验本次列出的候选项，缺测不代表零。只返回一个JSON对象，唯一字段为answer。'
    '格式为{"answer":"<A|B|C|D>"}。将占位符替换为所选的大写字母，不输出解释。'
)


def _pack(value):
    """Encode repeated row keys once and round display values to millisecond precision."""
    if isinstance(value, dict):
        return {key: _pack(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) >= 12 and isinstance(value[0], dict) and all(
            isinstance(row, dict) and row.keys() == value[0].keys() for row in value
        ):
            keys = list(value[0])
            return {"列": keys, "行": [[_pack(row[key]) for key in keys] for row in value]}
        return [_pack(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        number = round(value, 3)
        return int(number) if number.is_integer() else number
    return value


def _messages(instruction: str, question: str, evidence: dict) -> list[dict]:
    """Keep the schema instruction separate from question and observation data."""
    if evidence.get("phase_contrasts"):
        instruction += ("phase_contrasts为[起秒,止秒,专用阶段,置信,通用阶段,置信,高度观测覆盖率,"
                        "最大间断秒,有效垂直速率m/s]。优先核实分歧窗口的原始观测，不把长间断当作平飞。")
    payload = json.dumps(_pack(evidence), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return [
        {"role": "system", "content": instruction + _CONTRACT},
        {"role": "user", "content": question + "\n核验证据（JSON）\n" + payload},
    ]


def build_task1_seq_messages(question_text: str, evidence: dict) -> list[dict]:
    """Ask the Hub to compare ordered single-layer or joint-state sequences."""
    # Omit partial cost tables when the alternatives mix incompatible axes.
    if "physics_alignment_cost" in evidence and None in evidence["physics_alignment_cost"].values():
        evidence = {k: v for k, v in evidence.items() if not k.startswith("physics_")}
    if (("alt_segments" in evidence or "spd_segments" in evidence)
            and None in evidence.get("dp_alignment_cost", {}).values()):
        evidence = {k: v for k, v in evidence.items() if k not in ("dp_alignment_cost", "stage_physical_profile")}
    return _messages(
        "local_windows为长航迹重叠窗融合[动作,起止秒,观测折扣置信度]，weak_windows列观测覆盖率与弱帧占比。缺测段降低证据权重。"
        "axis_alignment每行是维度、等点8块与等时12块的动态对齐代价，越低越好，缺测和无法区分的维度不作裁决。"
        "dp_alignment_cost为所问层或联合三层的最优断点物理对齐代价，越低越好。若与神经排序冲突，重点核对分歧阶段。"
        "stage_physical_profile列为[阶段,t0,t1,Δh,Δv,净转°,总转°,一致度,直度]，单层只据所问层判定。"
        "physics_sequence源于直接实测，覆盖充分时优先据此判定首尾升降、变速、平台、阶梯与直航拆分。physics_alignment_cost越低越吻合。"
        "单层题核对predicted_sequence与所问层，平面题的实测分块为blocks_5。"
        "三层联合题核对joint_timeline，结合early_blocks_4辨别早期变化，代价已融合等时12块与等点8块的实测对齐。"
        "若出现tied_axis，最低代价并列。differing_stages列出分歧阶段，observations为分时段实测，观测块与阶段不必一一对应。"
        "有close_alignment时，stage_blocks列为阶段序号、blocks_8首末块号(从1起)、起止秒。"
        "仅列区分候选的阶段，physical_cost为物理对齐代价，差异小于0.01视为近似并列，逐段复核；"
        "神经代价唯一领先且实测同向时优先该项。"
        "把对应序列与parsed_option_sequences从早到晚逐段核对。"
        "优先参考option_alignment_cost（越低越吻合）和min_cost_options；实测profile_10pts、edge_fixes、blocks_5或blocks_8有明确反例时可偏离最低代价项。"
        "若选项同时区分“巡航”与“直线飞行”，定高定速直航为巡航，升降或变速直航为直线飞行。只对比区分各选项的关键阶段，简明输出JSON。时间为相对秒。",
        question_text, evidence,
    )


def build_task1_narrative_messages(question_text: str, evidence: dict) -> list[dict]:
    """Ask the Hub to check UTC claims against observations and inferred phases."""
    windows = evidence.get("windows", [])
    if len(windows) >= 4:
        columns = [k for k in dict.fromkeys(k for w in windows for k in w)
                   if any(w.get(k) is not None for w in windows)]
        table = {"列": columns, "行": [[w.get(k) for k in columns] for w in windows]}
        evidence = {**evidence, "windows": table}
    return _messages(
        "option_claim_checks核对局部量值、区间升降率和转向，先复核矛盾所在的时间窗；待核、缺测及未列项均不判错，不能按吻合数投票。"
        "先检查各项中时间、端点变化及转向有无直接反证，再比较剩余描述；不能因叙述长或细节多而优选。"
        "按UTC日期与区间核对高度(m)、水平速度、方向、转角和机场关系。"
        "原始水平速度为m/s，1A选项常把km/h（=3.6×m/s）写成“m/s”，请用两种单位核对选项水平速度。"
        "spd_kmh_*和kmh为km/h，其余原始速度和垂直升降速率为m/s。"
        "正转角(+)=右转/顺时针，负转角(-)=左转/逆时针。"
        "时长与UTC时刻分开理解。单时刻窗口通常取前后15秒，观测稀疏时扩至30秒。"
        "out_of_track为真时，cited_utc超出观测范围，该窗口没有观测。未列出的outlier_*_count为零。"
        "地面里程碑和神经标签为估计。"
        "flight_phase为飞行阶段，maneuver为平面机动。锚点方位为自锚点看飞机。",
        question_text, evidence,
    )


def build_task1_region_messages(question_text: str, evidence: dict) -> list[dict]:
    """Ask the Hub to verify snapshot membership or clipped regional accounting."""
    return _messages("逐区域核对选项所问字段。区分到访、已有停留、新进入和离开。"
                     "窗口起点已在区内不计新进入；重复进入须保留，同刻按输入顺序。快照核对完整区域集合。",
                     question_text, evidence)


_REGION_SCHEMA = (
    "phases=[阶段,机动,t0,t1,秒,超速,高度违规,多机动时的[机动,t0,t1]列表]；"
    "违规项=null或[交集秒,是否全程(0/1),违规区间下标或[下标,秒]列表]；"
    "extrema=[值,t_rel,UTC,到访下标,早中晚,阶段,机动]；"
    "first_*=[区域,首次t_rel,UTC,末次结束t_rel,UTC]；"
    "earlier_*=[区域1,区域2,更早区域]；"
    "phase_switches=[区域,到访下标,t_rel,UTC,前阶段,后阶段]；"
    "maneuver_summary=访问内实测2D转角及物理机动[机动,t0,t1,超速重叠秒,高度违规重叠秒]；"
    "visit_profile=[t_rel,高度m,速度m/s,垂直速率m/s]。"
)
_UTC_FRACTION = re.compile(r"((?:\d{2}:\d{2}:\d{2}|\d{1,2}时\d{1,2}分\d{1,2})\.\d)\d+(?=秒?$)")


def _region_display(value):
    """Round measurements and trim UTC fractions throughout the serialized evidence."""
    if isinstance(value, dict):
        return {key: _region_display(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_region_display(item) for item in value]
    if isinstance(value, float):
        return round(value, 1) if math.isfinite(value) else None
    if isinstance(value, str):
        return _UTC_FRACTION.sub(r"\1", value)
    return value


def _compact_violation(report: dict) -> list | None:
    if report["overlap_s"] <= 0.0:
        return None
    intersections = report["intersections"]
    if len(intersections) == 1:
        where = intersections[0]["interval_index"]
    else:
        where = [[part["interval_index"], part["overlap_s"]] for part in intersections]
    return [report["overlap_s"], int(report["full_coverage"]), where]


def _compact_region_phase(phase: dict) -> list:
    row = [phase[key] for key in ("flight_phase", "maneuver", "start_rel_t", "end_rel_t", "duration_s")]
    row.extend(_compact_violation(phase[f"{kind}_violation"]) for kind in ("speed", "altitude"))
    if len(phase.get("maneuvers", [])) > 1:
        row.append([[part["maneuver"], part["start_rel_t"], part["end_rel_t"]] for part in phase["maneuvers"]])
    return row


def _compact_visit_profile(profile: list[list], max_pts: int = 6) -> list[list]:
    """Keep the measurements at the visit's ends and its observed scalar extrema."""
    if len(profile) <= max_pts:
        return profile
    keep = {0, len(profile) - 1}
    for col in (1, 2):
        indices = [i for i, row in enumerate(profile) if row[col] is not None]
        if indices:
            keep.update(op(indices, key=lambda i: profile[i][col]) for op in (min, max))
    while len(keep) < max_pts:
        remaining = set(range(len(profile))) - keep
        keep.add(max(remaining, key=lambda i: (min(abs(profile[i][0] - profile[j][0]) for j in keep), -i)))
    return [profile[i] for i in sorted(keep)]


def _compact_region_rules(evidence: dict) -> dict:
    """Serialize region facts into row arrays without changing the solver's evidence."""
    extrema_keys = ("speed_min", "speed_max", "altitude_min", "altitude_max")
    extrema_fields = ("value", "time_rel", "time_utc", "visit_index", "visit_position", "flight_phase", "maneuver")
    total_visits = sum(len(region["visits"]) for region in evidence["regions"].values())
    regions = {}
    for name, region in evidence["regions"].items():
        compact = {key: val for key, val in region.items() if key not in extrema_keys and key != "visits"}
        compact["extrema"] = {key: [region[key].get(field) for field in extrema_fields] if region[key] else None
                              for key in extrema_keys}
        compact["visits"] = [
            dict(visit, phases=[_compact_region_phase(phase) for phase in visit["phases"]],
                 visit_profile=_compact_visit_profile(visit["visit_profile"]) if total_visits >= 4 else visit["visit_profile"])
            for visit in region["visits"]
        ]
        regions[name] = compact
    cross = evidence["cross_region_timing"]
    timing = {}
    for kind in ("speed", "altitude"):
        key = f"first_{kind}_violations"
        timing[key] = [[row[field] for field in ("region", "first_rel_t", "first_utc", "last_end_rel_t", "last_end_utc")]
                       for row in cross[key]]
        key = f"earlier_first_{kind}_violation"
        timing[key] = [[*row["regions"], row["earlier_region"]] for row in cross[key]]
    timing["phase_switches"] = [
        [row[field] for field in ("region", "visit_index", "time_rel", "time_utc", "from_phase", "to_phase")]
        for row in cross["phase_switches"]
    ]
    milestones = {}
    for label, value in evidence["ground_milestones_rel"].items():
        if label in {"park", "taxi"}:
            milestones[label] = [span for span in value if span[1] - span[0] > 1.0]
        else:
            milestones[label] = value
    return _region_display({
        "option_claim_checks": evidence.get("option_claim_checks", {}),
        "clause_matrix": evidence.get("clause_matrix", {}),
        "phase_contrasts": evidence.get("phase_contrasts", []),
        "visit_checks": evidence.get("visit_checks", {}),
        "schema": _REGION_SCHEMA, "regions": regions, "cross_region_timing": timing,
        "track_speed_max": evidence["track_speed_max"], "ground_milestones_rel": milestones,
    })


def build_task1_region_rules_messages(question_text: str, evidence: dict) -> list[dict]:
    """Ask the Hub to compare visits, clipped phases, extrema and violations."""
    return _messages(
        "clause_matrix按分号列局部检验。visit_checks按访问列[序号,起秒,止秒,超速秒,高度违规秒,模型推断进出阶段]。"
        "option_claim_checks按分号编号，仅核对列明的子事实，访问从1计数，表内下标从0计数。"
        "逐项排查同一区域同次访问的排除与引用矛盾。实测升降、速度、违规窗口和极值优先于模型阶段，未列项不判错。"
        "依schema读表，逐区域、逐次到访核对阶段、平面机动及违规交集。规则端点合规，速度阈值用m/s。"
        "用longer_violation核对哪个违规总时长更长，用跨区时间表核对首次违规与阶段切换。"
        "核对极值所属阶段与访问内位置，结合实测visit_profile及ground_milestones_rel复核升降与起降。",
        question_text, _compact_region_rules(evidence),
    )
