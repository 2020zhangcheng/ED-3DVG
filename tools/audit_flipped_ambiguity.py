#!/usr/bin/env python3
"""Audit linguistic ambiguity on Clean-correct vs. 3-Bucket flipped samples.

Analyzes per-sample dumps produced by tools/eval_scanrefer_flip_rate.py and exports
a stratified sample of flipped utterances for direct manual verification.
"""

import argparse
import json
import os
import random
import re

# Explicit observer-orientation anchors that fix the viewer's coordinate frame.
_ANCHOR_RE = re.compile(
    r'\b(?:'
    r'facing|face\b|looking\s+(?:at|toward|towards|into|from|to)|look\s+(?:at|toward)|'
    r'stand|standing|walk|walking|enter|entering|upon\s+entering|sit|sitting|'
    r'when\s+you|if\s+you|you\s+see|you\s+are|you\s+walk|you\s+stand|you\s+look|'
    r'to\s+your|on\s+your|your\s+(?:left|right|back|front)|'
    r'from\s+(?:the\s+)?(?:door|doorway|entrance|entryway|hallway|camera|view|perspective)|'
    r'with\s+your\s+back|back\s+to\s+the'
    r')\b',
    re.I,
)

# Non-spatial / verb uses of "left" or body/object-intrinsic left/right.
_NON_SPATIAL_LEFT_RE = re.compile(
    r'\b(?:left\s+(?:open|closed|ajar|over|on|in|out|alone|behind)|'
    r'(?:was|were|is|are|been)\s+left)\b',
    re.I,
)
_INTRINSIC_PART_RE = re.compile(
    r'\b(?:left|right)\s+(?:arm|armrest|handle|hand\s+side\s+of\s+the\s+(?:chair|sofa|couch)|'
    r'cushion|pillow|drawer|door\s+of|foot|leg|wheel|speaker|monitor|sink)\b',
    re.I,
)

# Relation / spatial / attribute words used to judge underspecification in multiple scenes.
_SPATIAL_OR_REL_RE = re.compile(
    r'\b(?:left|right|leftmost|rightmost|front|behind|back|next|beside|near|close|'
    r'between|under|underneath|beneath|above|below|over|on\s+top|atop|corner|'
    r'middle|center|against|across|opposite|facing|attached|hanging|farthest|furthest|'
    r'closest|nearest|first|second|third|fourth|end|top|bottom|wall|window|door)\b',
    re.I,
)
_ATTR_RE = re.compile(
    r'\b(?:black|white|brown|blue|red|green|gray|grey|beige|tan|yellow|orange|pink|'
    r'purple|silver|gold|wooden|wood|metal|leather|plastic|fabric|glass|dark|light|'
    r'small|smaller|smallest|large|larger|largest|big|bigger|biggest|tall|taller|'
    r'short|shorter|long|longer|longest|wide|wider|round|circular|square|rectangular|'
    r'empty|open|closed|folded|rolling|office|dining|folding|armchair|swivel)\b',
    re.I,
)


def _classify_sample(rec):
    orig = re.sub(r'\s+([,.;!?])', r'\1', rec['orig_utterance']).strip()
    aug = re.sub(r'\s+([,.;!?])', r'\1', rec['aug_utterance']).strip()
    bucket = rec['bucket']
    words = re.findall(r"[a-zA-Z0-9']+", orig.lower())
    n_words = len(words)

    # Category 1: Unanchored viewer-dependent spatial frame (Buckets A or B without explicit observer anchor)
    unanchored_vd = (bucket in ('A', 'B')) and not bool(_ANCHOR_RE.search(orig))

    # Category 2: Underspecified / weakly discriminative description in a multi-instance scene
    has_distractor = (not rec.get('is_unique', False)) or (rec.get('n_distractors', 0) > 0)
    has_rel = bool(_SPATIAL_OR_REL_RE.search(orig))
    has_attr = bool(_ATTR_RE.search(orig))
    underspecified_multi = has_distractor and (
        (n_words <= 6 and not has_rel)
        or (n_words <= 5 and not (has_rel and has_attr))
    )

    # Category 3: Non-spatial / object-intrinsic edge cases (mainly affects Bucket A/B swap)
    edge_case = False
    if rec.get('rewritten', False) and bucket == 'A':
        if _NON_SPATIAL_LEFT_RE.search(orig) or _INTRINSIC_PART_RE.search(orig):
            edge_case = True

    any_flag = unanchored_vd or underspecified_multi or edge_case
    return {
        'unanchored_vd': unanchored_vd,
        'underspecified_multi': underspecified_multi,
        'edge_case': edge_case,
        'any_flag': any_flag,
        'n_words': n_words,
        'orig_clean': orig,
        'aug_clean': aug,
    }


def _rate_block(items):
    n = len(items)
    if n == 0:
        return {'n': 0}
    c1 = sum(x['flags']['unanchored_vd'] for x in items)
    c2 = sum(x['flags']['underspecified_multi'] for x in items)
    c3 = sum(x['flags']['edge_case'] for x in items)
    cu = sum(x['flags']['any_flag'] for x in items)
    return {
        'n': n,
        'unanchored_vd': (c1, 100.0 * c1 / n),
        'underspecified_multi': (c2, 100.0 * c2 / n),
        'edge_case': (c3, 100.0 * c3 / n),
        'any_flag': (cu, 100.0 * cu / n),
    }


def _print_group(title, items):
    fl = [x for x in items if x['rec']['flipped25']]
    st = [x for x in items if not x['rec']['flipped25']]
    rf = _rate_block(fl)
    rs = _rate_block(st)
    if rf['n'] == 0 or rs['n'] == 0:
        return
    print(f'  [{title}]')
    print(
        f"    Flipped (C->W, N={rf['n']:4d}): "
        f"UnanchoredVD={rf['unanchored_vd'][0]:3d} ({rf['unanchored_vd'][1]:5.1f}%) | "
        f"UnderspecMulti={rf['underspecified_multi'][0]:3d} ({rf['underspecified_multi'][1]:5.1f}%) | "
        f"EdgeCase={rf['edge_case'][0]:2d} ({rf['edge_case'][1]:4.1f}%) | "
        f"Union={rf['any_flag'][0]:3d} ({rf['any_flag'][1]:5.1f}%)"
    )
    print(
        f"    Stayed  (C->C, N={rs['n']:4d}): "
        f"UnanchoredVD={rs['unanchored_vd'][0]:4d} ({rs['unanchored_vd'][1]:5.1f}%) | "
        f"UnderspecMulti={rs['underspecified_multi'][0]:4d} ({rs['underspecified_multi'][1]:5.1f}%) | "
        f"EdgeCase={rs['edge_case'][0]:2d} ({rs['edge_case'][1]:4.1f}%) | "
        f"Union={rs['any_flag'][0]:4d} ({rs['any_flag'][1]:5.1f}%)"
    )


def analyze_file(path, sample_out=None, per_bucket=10, seed=42):
    with open(path) as f:
        data = json.load(f)
    dset = data['dataset']
    samples = data['samples']
    enriched = [{'rec': r, 'flags': _classify_sample(r)} for r in samples]

    print(f'\n==================== {dset.upper()} ({path}) ====================')
    print(f'Total Clean@0.25-correct: {len(enriched)}, Flipped (C->W): {sum(x["rec"]["flipped25"] for x in enriched)}')
    for label, pred in [
        ('Overall', lambda x: True),
        ('Bucket A (Chirality)', lambda x: x['rec']['bucket'] == 'A'),
        ('Bucket B (View-Dep)', lambda x: x['rec']['bucket'] == 'B'),
        ('Bucket C (View-Indep D4)', lambda x: x['rec']['bucket'] == 'C'),
        ('Flipped@0.50 subset', lambda x: x['rec']['clean_iou'] > 0.50),
    ]:
        if label == 'Flipped@0.50 subset':
            sub = [x for x in enriched if x['rec']['clean_iou'] > 0.50]
            fl50 = [x for x in sub if x['rec']['flipped50']]
            st50 = [x for x in sub if not x['rec']['flipped50']]
            rf = _rate_block(fl50)
            rs = _rate_block(st50)
            print(f'  [{label}]')
            print(
                f"    Flipped@0.50 (N={rf['n']:4d}): UnanchoredVD={rf['unanchored_vd'][1]:5.1f}% | "
                f"UnderspecMulti={rf['underspecified_multi'][1]:5.1f}% | EdgeCase={rf['edge_case'][1]:4.1f}% | "
                f"Union={rf['any_flag'][0]:3d} ({rf['any_flag'][1]:5.1f}%)"
            )
            print(
                f"    Stayed @0.50 (N={rs['n']:4d}): UnanchoredVD={rs['unanchored_vd'][1]:5.1f}% | "
                f"UnderspecMulti={rs['underspecified_multi'][1]:5.1f}% | EdgeCase={rs['edge_case'][1]:4.1f}% | "
                f"Union={rs['any_flag'][0]:4d} ({rs['any_flag'][1]:5.1f}%)"
            )
        else:
            _print_group(label, [x for x in enriched if pred(x)])

    rng = random.Random(seed)
    audit = []
    for bkt in ('A', 'B', 'C'):
        pool = [x for x in enriched if x['rec']['flipped25'] and x['rec']['bucket'] == bkt]
        rng.shuffle(pool)
        for x in pool[:per_bucket]:
            r = x['rec']
            audit.append({
                'dataset': dset,
                'bucket': bkt,
                'idx': r['idx'],
                'scan_id': r['scan_id'],
                'target_cat': r['target_cat'],
                'n_distractors': r['n_distractors'],
                'clean_iou': round(r['clean_iou'], 3),
                'aug_iou': round(r['aug_iou'], 3),
                'orig': x['flags']['orig_clean'],
                'aug': x['flags']['aug_clean'],
                'rule_flags': {k: v for k, v in x['flags'].items() if k in ('unanchored_vd', 'underspecified_multi', 'edge_case', 'any_flag')},
            })

    if sample_out:
        os.makedirs(os.path.dirname(sample_out), exist_ok=True)
        with open(sample_out, 'w') as f:
            json.dump(audit, f, indent=2)
        print(f'  Exported {len(audit)} stratified flipped samples -> {sample_out}')
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--files', nargs='+', required=True)
    parser.add_argument('--out_prefix', default=None)
    parser.add_argument('--per_bucket', type=int, default=10)
    args = parser.parse_args()

    for path in args.files:
        base = os.path.basename(path).replace('_clean_correct_samples_pvground.json', '')
        out_sample = (
            os.path.join(os.path.dirname(path), f'{base}_flipped_audit_30.json')
            if args.out_prefix is None else f'{args.out_prefix}_{base}.json'
        )
        analyze_file(path, sample_out=out_sample, per_bucket=args.per_bucket)


if __name__ == '__main__':
    main()
