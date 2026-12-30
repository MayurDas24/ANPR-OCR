
import csv
import json
import time
from pathlib import Path

import cv2

from src.video.tracker import (
    PlateTracker,
    crop_plate,
    draw_detection,
    build_track_report,
    MAX_MISSED_FRAMES,
)

FRAME_STRIDE = 3
OCR_INTERVAL_SAMPLED_FRAMES = 5


def _resolve_track_id(track_id, parent):
    while parent.get(track_id, track_id) != track_id:
        track_id = parent[track_id]
    return track_id


def _build_track_mapping(accepted_merges):
    parent = {}

    for merge in accepted_merges:
        primary = merge["primary_track"]
        duplicate = merge["merged_track"]

        parent.setdefault(primary, primary)
        parent.setdefault(duplicate, duplicate)

        root_primary = _resolve_track_id(primary, parent)
        root_duplicate = _resolve_track_id(duplicate, parent)

        if root_primary != root_duplicate:
            parent[root_duplicate] = root_primary

    return {
        track_id: _resolve_track_id(track_id, parent)
        for track_id in parent
    }


def process_video(
    input_path,
    output_dir,
    detector,
    ocr,
    frame_stride=FRAME_STRIDE,
):
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Video not found: {input_path}")

    if frame_stride < 1:
        raise ValueError("frame_stride must be >= 1")

    output_dir.mkdir(parents=True, exist_ok=True)

    stem = input_path.stem

    output_video = output_dir / f"{stem}_annotated.mp4"
    output_csv = output_dir / f"{stem}_events.csv"
    output_json = output_dir / f"{stem}_summary.json"
    trajectory_csv = output_dir / f"{stem}_trajectories.csv"
    frame_records = output_dir / f".{stem}_frame_records.jsonl"

    tracker = PlateTracker()
    last_ocr_sample = {}

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if source_fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video metadata.")

    duration = total_frames / source_fps if total_frames else 0.0

    frame_index = 0
    sampled_frame_number = 0
    processed_frames = 0
    total_detections = 0

    ocr_calls = 0
    ocr_skipped = 0
    ocr_failures = 0

    detector_seconds = 0.0
    tracking_seconds = 0.0
    ocr_seconds = 0.0
    first_pass_seconds = 0.0
    render_seconds = 0.0

    print(f"Processing video: {input_path.name}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {source_fps}")
    print(f"Frame stride: {frame_stride}")
    print(f"OCR interval: every {OCR_INTERVAL_SAMPLED_FRAMES} sampled frames")

    first_pass_start = time.perf_counter()

    try:
        with frame_records.open("w", encoding="utf-8") as records_file:

            while True:
                success, frame = cap.read()

                if not success:
                    break

                if frame_index % frame_stride == 0:
                    timestamp = frame_index / source_fps

                    # Detection
                    stage_start = time.perf_counter()
                    detections = detector.detect(frame)
                    detector_seconds += time.perf_counter() - stage_start

                    # Tracking
                    stage_start = time.perf_counter()
                    assignments = tracker.update(
                        detections,
                        timestamp,
                    )
                    tracking_seconds += time.perf_counter() - stage_start

                    frame_detections = []

                    # OCR scheduling
                    for detection_index, detection in enumerate(detections):
                        track_id = assignments[detection_index]
                        box = detection["box"]

                        should_run_ocr = (
                            track_id not in last_ocr_sample
                            or sampled_frame_number
                            - last_ocr_sample[track_id]
                            >= OCR_INTERVAL_SAMPLED_FRAMES
                        )

                        if should_run_ocr:
                            crop = crop_plate(frame, box)

                            if crop is not None:
                                try:
                                    stage_start = time.perf_counter()
                                    prediction = ocr.predict(crop)
                                    ocr_seconds += time.perf_counter() - stage_start

                                    tracker.add_ocr(track_id, prediction)
                                    ocr_calls += 1
                                    last_ocr_sample[track_id] = sampled_frame_number

                                except Exception as exc:
                                    ocr_failures += 1
                                    last_ocr_sample[track_id] = sampled_frame_number
                                    print(
                                    f"OCR failed for track {track_id}: {exc}"
                                    )
                            else:
                                ocr_skipped += 1
                        else:
                            ocr_skipped += 1

                        frame_detections.append({
                            "track_id": track_id,
                            "box": [float(v) for v in box],
                        })

                        total_detections += 1

                    records_file.write(json.dumps({
                        "frame_index": frame_index,
                        "timestamp": timestamp,
                        "active_tracks": len(tracker.tracks),
                        "detections": frame_detections,
                    }) + "\n")

                    processed_frames += 1
                    sampled_frame_number += 1

                    if processed_frames % 25 == 0:
                        print(
                            f"Processed {processed_frames} frames | "
                            f"Detections: {total_detections} | "
                            f"OCR calls: {ocr_calls} | "
                            f"Active tracks: {len(tracker.tracks)}"
                        )

                frame_index += 1

    finally:
        cap.release()

    first_pass_seconds = time.perf_counter() - first_pass_start

    # Save pre-merge trajectories.
    with trajectory_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "track_id",
            "timestamp",
            "x1",
            "y1",
            "x2",
            "y2",
        ])

        for track_id, track in sorted(tracker.all_tracks().items()):
            for observation in track.get("history", []):
                writer.writerow([
                    track_id,
                    observation["timestamp"],
                    *observation["box"],
                ])

    # Merge duplicate tracks.
    accepted_merges = tracker.merge_duplicate_tracks()
    track_mapping = _build_track_mapping(accepted_merges)

    final_tracks = tracker.all_tracks()
    report = build_track_report(tracker)

    report_by_id = {
        item["track_id"]: item
        for item in report
    }

    # Second pass: render annotated video.
    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise RuntimeError(
            "Could not reopen input video for rendering."
        )

    output_fps = source_fps / frame_stride

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not initialize output video writer."
        )

    rendered_frames = 0
    render_frame_index = 0

    render_start = time.perf_counter()

    try:
        with frame_records.open("r", encoding="utf-8") as records_file:
            while True:
                success, frame = cap.read()

                if not success:
                    break

                if render_frame_index % frame_stride == 0:
                    line = records_file.readline()

                    if not line:
                        raise RuntimeError(
                            "Frame metadata ended before video rendering."
                        )

                    record = json.loads(line)
                    timestamp = record["timestamp"]

                    for item in record["detections"]:
                        original_id = item["track_id"]

                        final_id = track_mapping.get(
                            original_id,
                            original_id,
                        )

                        track = final_tracks.get(final_id)

                        if track is None:
                            continue

                        plate_text, vote_score = tracker.final_prediction(
                            track
                        )

                        track_report = report_by_id.get(final_id, {})

                        confidence_level = track_report.get(
                            "confidence_level",
                            "LOW",
                        )

                        draw_detection(
                            frame,
                            item["box"],
                            final_id,
                            plate_text,
                            vote_score,
                            confidence_level=confidence_level,
                        )

                    cv2.putText(
                        frame,
                        f"Time: {timestamp:.2f}s",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Active tracks: {record.get('active_tracks', 0)}",
                        (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )

                    writer.write(frame)
                    rendered_frames += 1

                render_frame_index += 1

    finally:
        cap.release()
        writer.release()

    render_seconds = time.perf_counter() - render_start

    if rendered_frames != processed_frames:
        raise RuntimeError(
            f"Render mismatch: processed={processed_frames}, "
            f"rendered={rendered_frames}"
        )

    if not output_video.exists() or output_video.stat().st_size == 0:
        raise RuntimeError(
            "Annotated video was not generated correctly."
        )

    # Export final CSV.
    fieldnames = [
        "track_id",
        "plate_text",
        "vote_score",
        "observations",
        "ctc_observations",
        "nrtr_observations",
        "ocr_joint_observations",
        "ocr_agreements",
        "ocr_agreement_ratio",
        "ctc_top_candidate",
        "nrtr_top_candidate",
        "ctc_supports_winner",
        "nrtr_supports_winner",
        "confidence_level",
        "review_required",
        "average_detection_confidence",
        "first_seen_seconds",
        "last_seen_seconds",
    ]

    with output_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        csv_writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        csv_writer.writeheader()
        csv_writer.writerows(report)

    total_seconds = first_pass_seconds + render_seconds

    summary = {
        "project": "IndoAI ANPR",
        "input_video": input_path.name,
        "source_fps": source_fps,
        "source_frames": total_frames,
        "duration_seconds": round(duration, 3),
        "processed_frames": processed_frames,
        "rendered_frames": rendered_frames,
        "frame_stride": frame_stride,
        "total_detections": total_detections,
        "unique_plate_tracks": len(report),
        "ocr_calls": ocr_calls,
        "ocr_skipped": ocr_skipped,
        "ocr_failures": ocr_failures,
        "ocr_interval_sampled_frames": OCR_INTERVAL_SAMPLED_FRAMES,
        "performance": {
            "first_pass_seconds": round(first_pass_seconds, 3),
            "detector_seconds": round(detector_seconds, 3),
            "tracking_seconds": round(tracking_seconds, 3),
            "ocr_seconds": round(ocr_seconds, 3),
            "render_seconds": round(render_seconds, 3),
            "total_processing_seconds": round(total_seconds, 3),
            "processing_fps": round(
                processed_frames / total_seconds,
                3,
            ) if total_seconds > 0 else 0,
        },
        "ocr_model": "Awiros original dual-head",
        "tracking_method": (
            "Greedy association using predicted position, "
            "IoU and centre distance"
        ),
        "duplicate_track_analysis": {
            "enabled": True,
            "accepted_merges": accepted_merges,
            "tracks_after_deduplication": len(report),
        },
        "max_missed_frames": MAX_MISSED_FRAMES,
        "annotation_track_ids": "Final merged track IDs",
        "vote_score_note": (
            "Normalized OCR voting weight, not calibrated probability."
        ),
        "confidence_thresholds": {
            "HIGH": {
                "vote_score_min": 0.75,
                "agreement_ratio_min": 0.80,
                "observations_min": 5,
            },
            "MEDIUM": {
                "vote_score_min": 0.50,
                "agreement_ratio_min": 0.50,
                "observations_min": 3,
            },
            "LOW": "Does not meet the MEDIUM thresholds.",
        },
        "confidence_level_note": (
            "HIGH, MEDIUM and LOW are operational review labels based "
            "on OCR voting, CTC/NRTR agreement and observation count. "
            "They are not calibrated probabilities or verified "
            "recognition accuracy estimates. LOW tracks require review."
        ),
        "tracks": report,
    }

    with output_json.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    frame_records.unlink(missing_ok=True)

    print("\nVIDEO PROCESSING COMPLETE")
    print("Processed frames:", processed_frames)
    print("Detections:", total_detections)
    print("OCR calls:", ocr_calls)
    print("OCR skipped:", ocr_skipped)
    print("OCR failures:", ocr_failures)
    print("Final tracks:", len(report))
    print("Processing seconds:", round(total_seconds, 2))
    print("Annotated video:", output_video)
    print("Events CSV:", output_csv)
    print("Summary JSON:", output_json)

    return {
        "video": str(output_video),
        "csv": str(output_csv),
        "json": str(output_json),
        "trajectories": str(trajectory_csv),
        "processed_frames": processed_frames,
        "total_detections": total_detections,
        "unique_plate_tracks": len(report),
        "ocr_calls": ocr_calls,
        "ocr_skipped": ocr_skipped,
        "ocr_failures": ocr_failures,
    }
