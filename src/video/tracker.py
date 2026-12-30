"""
Reusable IndoAI ANPR video tracking module.

Extracted from the validated video processing implementation.
Models are supplied by the caller; this module does not load models.
"""

import sys

import csv

import json

import math

from pathlib import Path

from collections import defaultdict

from difflib import SequenceMatcher

import cv2

import numpy as np

CROP_PADDING_RATIO = 0.03

MAX_MISSED_FRAMES = 30

MIN_IOU_MATCH = 0.01

MAX_CENTER_DISTANCE = 2.0

MIN_ASSOCIATION_SCORE = 0.18

NRTR_WEIGHT = 0.65

CTC_WEIGHT = 0.35

DUPLICATE_TIME_TOLERANCE = 0.26

DUPLICATE_MIN_IOU = 0.3

DUPLICATE_MAX_DISTANCE = 0.35

DUPLICATE_STRONG_IOU = 0.6

DUPLICATE_GEOMETRY_DISTANCE = 0.25

DUPLICATE_TEXT_SIMILARITY = 0.65

def normalize_text(text):
    return ''.join((char for char in str(text).upper() if char.isalnum()))

def safe_float(value, default=0.0):
    try:
        result = float(value)
        if np.isfinite(result):
            return result
    except (TypeError, ValueError):
        pass
    return default

def text_similarity(a, b):
    a = normalize_text(a)
    b = normalize_text(b)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()

def box_center(box):
    x1, y1, x2, y2 = map(float, box)
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def box_diagonal(box):
    x1, y1, x2, y2 = map(float, box)
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    return math.sqrt(width * width + height * height)

def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0

def crop_plate(frame, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    pad_x = (x2 - x1) * CROP_PADDING_RATIO
    pad_y = (y2 - y1) * CROP_PADDING_RATIO
    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(width, int(x2 + pad_x))
    y2 = min(height, int(y2 + pad_y))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    return crop if crop.size else None

class PlateTracker:

    def __init__(self):
        self.tracks = {}
        self.completed_tracks = {}
        self.next_id = 1

    def get_track_text(self, track):
        combined = defaultdict(float)
        for text, weight in track['ctc_votes'].items():
            combined[text] += weight
        for text, weight in track['nrtr_votes'].items():
            combined[text] += weight
        if not combined:
            return ''
        return max(combined, key=combined.get)

    def predicted_box(self, track, timestamp):
        dt = max(0.0, timestamp - track['last_seen_seconds'])
        box = np.array(track['box'], dtype=float)
        velocity = np.array(track['velocity'], dtype=float)
        predicted = box + velocity * dt
        return predicted.tolist()

    def association_score(self, detection, track, timestamp):
        det_box = detection['box']
        pred_box = self.predicted_box(track, timestamp)
        iou = calculate_iou(det_box, pred_box)
        det_center = box_center(det_box)
        pred_center = box_center(pred_box)
        distance = math.dist(det_center, pred_center)
        diagonal = max(box_diagonal(det_box), box_diagonal(pred_box), 1.0)
        normalized_distance = distance / diagonal
        if iou < MIN_IOU_MATCH and normalized_distance > MAX_CENTER_DISTANCE:
            return None
        det_w = max(1.0, det_box[2] - det_box[0])
        det_h = max(1.0, det_box[3] - det_box[1])
        pred_w = max(1.0, pred_box[2] - pred_box[0])
        pred_h = max(1.0, pred_box[3] - pred_box[1])
        width_ratio = max(det_w / pred_w, pred_w / det_w)
        height_ratio = max(det_h / pred_h, pred_h / det_h)
        if width_ratio > 3.5 or height_ratio > 3.5:
            return None
        distance_score = math.exp(-normalized_distance / MAX_CENTER_DISTANCE)
        score = 0.55 * iou + 0.45 * distance_score
        previous_text = self.get_track_text(track)
        if previous_text:
            text_bonus = 0.0
            score += 0.05 * text_bonus
        if score < MIN_ASSOCIATION_SCORE:
            return None
        return score

    def create_track(self, detection, timestamp):
        track_id = self.next_id
        self.next_id += 1
        box = list(map(float, detection['box']))
        self.tracks[track_id] = {'track_id': track_id, 'box': box, 'previous_box': box, 'velocity': [0.0, 0.0, 0.0, 0.0], 'last_seen_seconds': timestamp, 'first_seen_seconds': timestamp, 'observations': 0, 'missed': 0, 'detection_confidences': [], 'ctc_votes': defaultdict(float), 'nrtr_votes': defaultdict(float), 'ctc_observations': 0, 'nrtr_observations': 0, 'ocr_joint_observations': 0, 'ocr_agreements': 0, 'history': [{'timestamp': timestamp, 'box': box.copy()}]}
        return track_id

    def update(self, detections, timestamp):
        assignments = {}
        unmatched_tracks = set(self.tracks.keys())
        used_detections = set()
        candidates = []
        for detection_index, detection in enumerate(detections):
            for track_id, track in self.tracks.items():
                score = self.association_score(detection, track, timestamp)
                if score is not None:
                    candidates.append((score, detection_index, track_id))
        candidates.sort(reverse=True)
        for score, detection_index, track_id in candidates:
            if detection_index in used_detections:
                continue
            if track_id not in unmatched_tracks:
                continue
            detection = detections[detection_index]
            track = self.tracks[track_id]
            old_box = np.array(track['box'], dtype=float)
            new_box = np.array(detection['box'], dtype=float)
            dt = max(timestamp - track['last_seen_seconds'], 0.001)
            measured_velocity = (new_box - old_box) / dt
            track['velocity'] = (0.65 * np.array(track['velocity']) + 0.35 * measured_velocity).tolist()
            track['previous_box'] = track['box']
            track['box'] = new_box.tolist()
            track['last_seen_seconds'] = timestamp
            track['missed'] = 0
            track['observations'] += 1
            track['history'].append({'timestamp': timestamp, 'box': new_box.tolist()})
            track['detection_confidences'].append(safe_float(detection.get('confidence')))
            assignments[detection_index] = track_id
            used_detections.add(detection_index)
            unmatched_tracks.remove(track_id)
        for track_id in list(unmatched_tracks):
            track = self.tracks[track_id]
            track['missed'] += 1
            if track['missed'] > MAX_MISSED_FRAMES:
                self.completed_tracks[track_id] = self.tracks.pop(track_id)
        for detection_index, detection in enumerate(detections):
            if detection_index in used_detections:
                continue
            track_id = self.create_track(detection, timestamp)
            track = self.tracks[track_id]
            track['observations'] = 1
            track['detection_confidences'].append(safe_float(detection.get('confidence')))
            assignments[detection_index] = track_id
        return assignments

    def add_ocr(self, track_id, prediction):
        track = self.tracks[track_id]
        ctc = prediction.get('ctc', {})
        nrtr = prediction.get('nrtr', {})
        ctc_text = normalize_text(ctc.get('text', ''))
        nrtr_text = normalize_text(nrtr.get('text', ''))
        ctc_conf = safe_float(ctc.get('confidence'))
        nrtr_conf = safe_float(nrtr.get('confidence'))
        if ctc_text:
            track['ctc_votes'][ctc_text] += CTC_WEIGHT * ctc_conf
            track['ctc_observations'] += 1
        if nrtr_text:
            track['nrtr_votes'][nrtr_text] += NRTR_WEIGHT * nrtr_conf
            track['nrtr_observations'] += 1

        # Record agreement only when both heads produced a prediction.
        track.setdefault("ocr_joint_observations", 0)
        track.setdefault("ocr_agreements", 0)

        if ctc_text and nrtr_text:
            track["ocr_joint_observations"] += 1
            if ctc_text == nrtr_text:
                track["ocr_agreements"] += 1

    def final_prediction(self, track):
        combined = defaultdict(float)
        for text, weight in track['ctc_votes'].items():
            combined[text] += weight
        for text, weight in track['nrtr_votes'].items():
            combined[text] += weight
        if not combined:
            return ('', 0.0)
        winner = max(combined, key=combined.get)
        total_weight = sum(combined.values())
        score = combined[winner] / total_weight if total_weight > 0 else 0.0
        return (winner, score)

    def compare_duplicate_tracks(self, track_a, track_b):
        history_a = track_a.get('history', [])
        history_b = track_b.get('history', [])
        if not history_a or not history_b:
            return (False, {})
        matched = []
        for obs_a in history_a:
            nearest = min(history_b, key=lambda obs: abs(obs['timestamp'] - obs_a['timestamp']))
            dt = abs(nearest['timestamp'] - obs_a['timestamp'])
            if dt > DUPLICATE_TIME_TOLERANCE:
                continue
            box_a = obs_a['box']
            box_b = nearest['box']
            iou = calculate_iou(box_a, box_b)
            center_a = box_center(box_a)
            center_b = box_center(box_b)
            distance = math.dist(center_a, center_b)
            diagonal = max(box_diagonal(box_a), box_diagonal(box_b), 1.0)
            normalized_distance = distance / diagonal
            matched.append({'iou': iou, 'distance': normalized_distance})
        if not matched:
            return (False, {})
        strong_matches = [item for item in matched if item['iou'] >= DUPLICATE_MIN_IOU or item['distance'] <= DUPLICATE_MAX_DISTANCE]
        required_matches = min(2, len(history_a), len(history_b))
        if len(strong_matches) < required_matches:
            return (False, {})
        avg_iou = sum((item['iou'] for item in strong_matches)) / len(strong_matches)
        avg_distance = sum((item['distance'] for item in strong_matches)) / len(strong_matches)
        text_a, _ = self.final_prediction(track_a)
        text_b, _ = self.final_prediction(track_b)
        similarity = text_similarity(text_a, text_b)
        geometry_match = avg_iou >= DUPLICATE_STRONG_IOU or avg_distance <= DUPLICATE_GEOMETRY_DISTANCE
        text_match = similarity >= DUPLICATE_TEXT_SIMILARITY
        duplicate = geometry_match and text_match
        details = {'matched_observations': len(matched), 'strong_matches': len(strong_matches), 'average_iou': round(avg_iou, 4), 'average_normalized_distance': round(avg_distance, 4), 'ocr_similarity': round(similarity, 4)}
        return (duplicate, details)

    def merge_duplicate_tracks(self):
        tracks = self.all_tracks()
        track_ids = sorted(tracks.keys())
        merge_map = {track_id: track_id for track_id in track_ids}

        def root(track_id):
            while merge_map[track_id] != track_id:
                merge_map[track_id] = merge_map[merge_map[track_id]]
                track_id = merge_map[track_id]
            return track_id
        merge_candidates = []
        for i, id_a in enumerate(track_ids):
            for id_b in track_ids[i + 1:]:
                track_a = tracks[id_a]
                track_b = tracks[id_b]
                duplicate, details = self.compare_duplicate_tracks(track_a, track_b)
                if duplicate:
                    merge_candidates.append({'track_a': id_a, 'track_b': id_b, 'details': details})
        merge_candidates.sort(key=lambda item: (item['details']['average_iou'], -item['details']['average_normalized_distance']), reverse=True)
        accepted_merges = []
        for candidate in merge_candidates:
            id_a = candidate['track_a']
            id_b = candidate['track_b']
            root_a = root(id_a)
            root_b = root(id_b)
            if root_a == root_b:
                continue
            merge_map[root_b] = root_a
            accepted_merges.append({'primary_track': root_a, 'merged_track': root_b, 'details': candidate['details']})
        groups = defaultdict(list)
        for track_id in track_ids:
            groups[root(track_id)].append(track_id)
        merged_tracks = {}
        for primary_id, group_ids in groups.items():
            primary = tracks[primary_id]
            for duplicate_id in group_ids:
                if duplicate_id == primary_id:
                    continue
                duplicate = tracks[duplicate_id]
                for key in ('ctc_votes', 'nrtr_votes'):
                    for text, weight in duplicate[key].items():
                        primary[key][text] += weight
                primary['observations'] += duplicate['observations']
                primary['ctc_observations'] += duplicate['ctc_observations']
                primary['nrtr_observations'] += duplicate['nrtr_observations']

                # Preserve OCR agreement evidence across merged tracks.
                primary['ocr_joint_observations'] = (
                    primary.get('ocr_joint_observations', 0)
                    + duplicate.get('ocr_joint_observations', 0)
                )
                primary['ocr_agreements'] = (
                    primary.get('ocr_agreements', 0)
                    + duplicate.get('ocr_agreements', 0)
                )

                primary['detection_confidences'].extend(duplicate['detection_confidences'])
                primary['history'].extend(duplicate.get('history', []))
                primary_last_seen_before_merge = primary['last_seen_seconds']

                primary['first_seen_seconds'] = min(
                    primary['first_seen_seconds'],
                    duplicate['first_seen_seconds']
                )

                if duplicate['last_seen_seconds'] > primary_last_seen_before_merge:
                    primary['box'] = duplicate['box'].copy()
                    primary['velocity'] = duplicate['velocity'].copy()
                    primary['previous_box'] = duplicate['previous_box'].copy()

                primary['last_seen_seconds'] = max(
                    primary_last_seen_before_merge,
                    duplicate['last_seen_seconds']
                )
            primary['history'].sort(key=lambda item: item['timestamp'])
            merged_tracks[primary_id] = primary
        self.tracks = {track_id: track for track_id, track in merged_tracks.items() if track['missed'] <= MAX_MISSED_FRAMES}
        self.completed_tracks = {track_id: track for track_id, track in merged_tracks.items() if track['missed'] > MAX_MISSED_FRAMES}
        print('\nDUPLICATE TRACK ANALYSIS')
        if accepted_merges:
            for item in accepted_merges:
                print(f"Track {item['merged_track']} merged into Track {item['primary_track']}")
                print('  Evidence:', json.dumps(item['details']))
        else:
            print('No tracks met the duplicate merge criteria.')
        print('Tracks before merging:', len(track_ids))
        print('Tracks after merging:', len(merged_tracks))
        return accepted_merges

    def all_tracks(self):
        return {**self.completed_tracks, **self.tracks}

def draw_detection(frame, box, track_id, plate_text, score, confidence_level="LOW"):
    x1, y1, x2, y2 = map(int, box)

    colors = {
        "HIGH": (0, 200, 0),
        "MEDIUM": (0, 165, 255),
        "LOW": (0, 0, 255),
    }
    color = colors.get(confidence_level, (0, 0, 255))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    review_label = " | REVIEW" if confidence_level == "LOW" else ""

    label = (
        f"ID {track_id}: {plate_text or 'READING...'} "
        f"| {confidence_level}{review_label} | vote {score:.2f}"
    )

    cv2.putText(
        frame,
        label,
        (x1, max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )

def build_track_report(tracker):
    report = []
    for track_id, track in sorted(tracker.all_tracks().items()):
        plate_text, vote_score = tracker.final_prediction(track)
        confidences = track['detection_confidences']
        average_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        joint = track.get("ocr_joint_observations", 0)
        agreements = track.get("ocr_agreements", 0)
        agreement_ratio = agreements / joint if joint else 0.0

        ctc_votes = track["ctc_votes"]
        nrtr_votes = track["nrtr_votes"]

        ctc_top_candidate = (
            max(ctc_votes, key=ctc_votes.get)
            if ctc_votes else None
        )
        nrtr_top_candidate = (
            max(nrtr_votes, key=nrtr_votes.get)
            if nrtr_votes else None
        )

        ctc_supports_winner = (
            ctc_top_candidate == plate_text
            if plate_text else False
        )
        nrtr_supports_winner = (
            nrtr_top_candidate == plate_text
            if plate_text else False
        )

        if (
            vote_score >= 0.75
            and agreement_ratio >= 0.80
            and track["observations"] >= 5
        ):
            confidence_level = "HIGH"
        elif (
            vote_score >= 0.50
            and agreement_ratio >= 0.50
            and track["observations"] >= 3
        ):
            confidence_level = "MEDIUM"
        else:
            confidence_level = "LOW"

        report.append({
            "track_id": track_id,
            "plate_text": plate_text or "UNREADABLE",
            "vote_score": round(vote_score, 4),
            "ocr_joint_observations": joint,
            "ocr_agreements": agreements,
            "ocr_agreement_ratio": round(agreement_ratio, 4),
            "ctc_top_candidate": ctc_top_candidate,
            "nrtr_top_candidate": nrtr_top_candidate,
            "ctc_supports_winner": ctc_supports_winner,
            "nrtr_supports_winner": nrtr_supports_winner,
            "confidence_level": confidence_level,
            "review_required": confidence_level == "LOW",
            "observations": track["observations"],
            "ctc_observations": track["ctc_observations"],
            "nrtr_observations": track["nrtr_observations"],
            "average_detection_confidence": round(average_confidence, 4),
            "first_seen_seconds": round(track["first_seen_seconds"], 3),
            "last_seen_seconds": round(track["last_seen_seconds"], 3),
        })
    return report
