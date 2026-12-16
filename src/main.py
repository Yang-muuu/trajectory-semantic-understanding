"""Official CLI entrypoint for B01 Multimodal Trajectory Semantic Understanding."""

from __future__ import annotations

import argparse
import hashlib
import json
from threading import Lock
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

if sys.version_info < (3, 12):
    raise SystemExit("本算法需要 Python 3.12 或以上版本")

if __package__:
    from .adsb_phase_net import ADSBPhaseSegmenter, DEFAULT_ADSB_WEIGHTS
    from .common import emit_line, read_jsonl, validate_submission, write_jsonl
    from .neural_segmenter import DEFAULT_WEIGHTS, TrajectorySegmenter
    from .task1_solver import solve_task1_dataset
    from .task2_retriever import TrackCorpusIndex, solve_task2_dataset
else:
    from adsb_phase_net import ADSBPhaseSegmenter, DEFAULT_ADSB_WEIGHTS
    from common import emit_line, read_jsonl, validate_submission, write_jsonl
    from neural_segmenter import DEFAULT_WEIGHTS, TrajectorySegmenter
    from task1_solver import solve_task1_dataset
    from task2_retriever import TrackCorpusIndex, solve_task2_dataset


class TaskProgress:
    """Validate completed answers and atomically persist only fully checked partial batches."""

    def __init__(self, folder, task, questions, valid_ids=None):
        """Only resume runner-bound tasks. Unbound official CLI calls always start fresh."""
        self.path=folder/(task+".partial.jsonl")
        self.task=task
        self.valid_ids=valid_ids if valid_ids is not None else set()
        self.questions={q["样本编号"]:q for q in questions}
        self.lock=Lock()
        self.start=time.monotonic()
        self.done={}
        token=os.getenv("B01_CHECKPOINT_KEY","")
        self.key=token if len(token)==64 and os.getenv("LLM_SIMULATE")!="1" else ""
        if self.key and self.path.is_file() and os.getenv("B01_FORCE_RERUN")!="1":
            try:
                envelope=json.loads(self.path.read_text("utf8"))
                rows=envelope["rows"]
                if (envelope["key"]==self.key and envelope["digest"]==self._digest(rows)
                        and all(self._valid(row) for row in rows) and len({row["样本编号"] for row in rows})==len(rows)):
                    self.done={row["样本编号"]:row for row in rows}
            except (OSError,KeyError,ValueError,TypeError,AttributeError):
                pass
            print(f"[RESUME] {task} verified {len(self.done)}/{len(questions)}",flush=True)
        self.initial=len(self.done)
        if self.key and self.path.exists() and not self.initial:
            self._persist()

    def _valid(self,row):
        """Validate against the original sample, including all top-k track IDs."""
        sid=row["样本编号"]
        if sid not in self.questions or set(row)!={"样本编号","结果"}:
            return False
        if self.task=="task1":
            return row["结果"] in ("A","B","C","D")
        return not validate_submission([row],[],{sid:int(self.questions[sid]["top_k"])},self.valid_ids)

    def _digest(self,rows):
        """Bind the canonical partial answers to the known runtime identity."""
        data=json.dumps([self.key,self.task,rows],ensure_ascii=False,sort_keys=True).encode()
        return hashlib.sha256(data).hexdigest()

    def _persist(self):
        """An interrupted write must leave the last complete snapshot usable."""
        rows=[self.done[k] for k in self.questions if k in self.done]
        tmp=self.path.with_suffix(".tmp")
        with tmp.open("w",encoding="utf8",newline="\n") as fh:
            json.dump({"key":self.key,"digest":self._digest(rows),"rows":rows},fh,ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(self.path)

    def pending(self,questions):
        """Preserve input order while excluding verified completions."""
        return [q for q in questions if q["样本编号"] not in self.done]

    def accept(self,result):
        """Commit completions from worker threads without sharing a partially written file."""
        row={k:result[k] for k in ("样本编号","结果")}
        if not self._valid(row):
            raise ValueError("Invalid answer, progress checkpoint not updated")
        with self.lock:
            sid=row["样本编号"]
            if sid in self.done:
                raise ValueError("Duplicate answer")
            self.done[sid]=row
            n,total=len(self.done),len(self.questions)
            if self.key and (n%10==0 or n==total):
                self._persist()
            if n%5==0 or n==total:
                rate=(n-self.initial)/max(.001,time.monotonic()-self.start)
                emit_line(f"[PROGRESS] {self.task} {n}/{total} per_min={rate*60:.2f} eta_s={(total-n)/rate:.1f}")

    def flush(self):
        """Persist any buffered completions on early exit or error."""
        with self.lock:
            if self.key and self.done:
                self._persist()

    def ordered(self):
        """Reassemble the official output in input order."""
        return [self.done[k] for k in self.questions]


def main() -> None:
    """Parse competition CLI flags, run Task 1 and/or Task 2, validate, and write submission.jsonl."""
    parser = argparse.ArgumentParser(description="B01 多模态航迹语义理解与跨模态检索系统")
    parser.add_argument("--task", choices=("all", "task1", "task2", "1", "2"), default="all")
    parser.add_argument("--test", action="store_true", help="兼容评测服务参数")
    parser.add_argument("--input-dir", type=Path, default=Path(os.getenv("DATA_ROOT", "/input")))
    parser.add_argument("--out-dir", type=Path, default=Path(os.getenv("OUTPUT_DIR", "/output")))
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--phase-weights", type=Path, default=DEFAULT_ADSB_WEIGHTS)
    parser.add_argument("--max-workers", type=int, default=None)
    args = parser.parse_args()
    if args.max_workers is not None and args.max_workers < 1:
        parser.error("--max-workers 必须为正整数")

    if os.getenv("LLM_SIMULATE") != "1":
        os.environ["B01_STRICT_NO_FALLBACK"] = "1"
        if not os.getenv("LLM_MODEL", "").strip():
            parser.error("生产环境缺少平台注入的中枢模型名称")
    input_dir = args.input_dir.resolve()
    output_dir = args.out_dir.resolve()
    if input_dir == output_dir or input_dir in output_dir.parents:
        parser.error("输出目录不能等于或位于只读输入目录内")

    selected = ("task1", "task2") if args.task == "all" else ("task" + args.task[-1],)
    required = []
    if "task1" in selected:
        required.extend(("task1/01_segment_questions.jsonl", "task1/02_region_questions.jsonl"))
    if "task2" in selected:
        required.extend(("task2/01_retrieval_questions.jsonl", "task2/02_tracks.csv"))
    missing = [name for name in required if not (input_dir / name).is_file()]
    if missing:
        parser.error(f"输入目录 {input_dir} 缺少：{', '.join(missing)}")

    output_path = output_dir / "submission.jsonl"
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        if output_path.is_dir():
            raise IsADirectoryError(f"答案文件路径被目录占用：{output_path}")
        with TemporaryDirectory(prefix=".output-check-", dir=output_dir) as probe:
            write_jsonl(Path(probe) / output_path.name, ())
    except OSError as exc:
        parser.error(f"无法写入输出目录 {output_dir}，请检查宿主机目录和挂载权限。{exc}")

    t_all = time.time()
    print(f"输入：{input_dir}\n输出：{output_dir}\n任务：{args.task}", flush=True)
    segmenter = TrajectorySegmenter(weights_path=args.weights)
    print(
        f"轻量时序语义网络已加载：{args.weights.name} | device={segmenter.device} | params={segmenter.model.count_parameters()}",
        flush=True,
    )

    answers: list[dict] = []
    expected_task1_ids: list[str] = []
    expected_task2_topk: dict[str, int] = {}
    valid_track_ids: set[str] = set()

    if "task1" in selected:
        t0 = time.time()
        phase_segmenter = None
        if args.phase_weights.is_file():
            phase_segmenter = ADSBPhaseSegmenter(weights_path=args.phase_weights)
            print(f"ADS-B 飞行阶段网络已加载：{args.phase_weights.name} | device={phase_segmenter.device}", flush=True)
        seg_qs = read_jsonl(input_dir / "task1/01_segment_questions.jsonl")
        reg_qs = read_jsonl(input_dir / "task1/02_region_questions.jsonl")
        expected_task1_ids = [q["样本编号"] for q in seg_qs] + [q["样本编号"] for q in reg_qs]
        progress=TaskProgress(output_dir,"task1",seg_qs+reg_qs)
        try:
            solve_task1_dataset(progress.pending(seg_qs),progress.pending(reg_qs),segmenter,
                                phase_segmenter=phase_segmenter,max_workers=args.max_workers,on_result=progress.accept)
        finally:
            progress.flush()
        if phase_segmenter is not None and hasattr(phase_segmenter, "to_cpu"):
            phase_segmenter.to_cpu()
        if "task2" not in selected and hasattr(segmenter, "to_cpu"):
            segmenter.to_cpu()
        t1_ans=progress.ordered()
        answers.extend(t1_ans)
        print(f"任务1完成：{len(t1_ans)} 条，耗时 {time.time() - t0:.1f}s", flush=True)

    if "task2" in selected:
        t0 = time.time()
        ret_qs = read_jsonl(input_dir / "task2/01_retrieval_questions.jsonl")
        csv_path = input_dir / "task2/02_tracks.csv"
        expected_task2_topk = {q["样本编号"]: int(q["top_k"]) for q in ret_qs}
        if set(expected_task1_ids).intersection(expected_task2_topk):
            parser.error("任务 1 与任务 2 的样本编号存在冲突")
        corpus = TrackCorpusIndex.from_csv(csv_path, segmenter)
        if hasattr(segmenter, "to_cpu"):
            segmenter.to_cpu()
        valid_track_ids = corpus.valid_track_ids
        print(f"任务2航迹库预处理与神经分段完成：{len(valid_track_ids)} 条航迹，耗时 {time.time() - t0:.1f}s", flush=True)
        t1_s = time.time()
        progress=TaskProgress(output_dir,"task2",ret_qs,valid_track_ids)
        try:
            solve_task2_dataset(progress.pending(ret_qs),csv_path,segmenter,corpus=corpus,
                                max_workers=args.max_workers,on_result=progress.accept)
        finally:
            progress.flush()
        t2_ans=progress.ordered()
        answers.extend(t2_ans)
        print(f"任务2检索精排完成：{len(t2_ans)} 条，耗时 {time.time() - t1_s:.1f}s", flush=True)

    errors = validate_submission(answers, expected_task1_ids, expected_task2_topk, valid_track_ids)
    if errors:
        raise ValueError("提交文件自检失败：" + "；".join(errors[:10]))

    write_jsonl(output_path, answers)
    print(f"提交文件已生成：{output_path}，共 {len(answers)} 条，总耗时 {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
