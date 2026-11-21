"""Match BEAT2 predictions, available ground truth, and an optional baseline by clip ID."""

import argparse
import csv
import sys
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


def index_clips(paths, prefix):
    clips = {}
    for path in paths:
        name = PurePosixPath(path).name
        if not (name.startswith(prefix) and name.endswith(".npz")):
            continue
        clip_id = name[len(prefix):-4]
        if not clip_id:
            raise ValueError("Empty clip ID in {}".format(path))
        if clip_id in clips:
            raise ValueError("Duplicate clip {} in {} and {}".format(
                clip_id, clips[clip_id], path
            ))
        clips[clip_id] = path
    return clips


def zip_members(path):
    with ZipFile(path) as archive:
        return [item.filename for item in archive.infolist() if not item.is_dir()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="SemTalk test prediction ZIP")
    parser.add_argument("--ground-truth-archive", type=Path, help="ZIP containing gt_<clip_id>.npz for the predictions")
    parser.add_argument("--compare", type=Path, help="another method's res_<clip_id>.npz directory")
    args = parser.parse_args()
    try:
        members = zip_members(args.archive)
        released = index_clips(members, "res_")
        if not released:
            raise ValueError("No res_<clip_id>.npz predictions found")
        reference_archive = args.ground_truth_archive or args.archive
        reference_members = zip_members(reference_archive) if args.ground_truth_archive else members
        references = index_clips(reference_members, "gt_")
        if references or args.ground_truth_archive:
            missing_gt = sorted(released.keys() - references.keys())
            if missing_gt:
                raise ValueError("Missing ground truth for: {}".format(", ".join(missing_gt)))
        candidate = {}
        if args.compare is not None:
            if not args.compare.is_dir():
                raise ValueError("Comparison directory does not exist: {}".format(args.compare))
            candidate = index_clips(
                (path.as_posix() for path in args.compare.rglob("res_*.npz") if path.is_file()),
                "res_",
            )
            missing = sorted(released.keys() - candidate.keys())
            extra = sorted(candidate.keys() - released.keys())
            if missing or extra:
                raise ValueError("Clip IDs differ. Missing: {}. Extra: {}.".format(
                    ", ".join(missing) or "none", ", ".join(extra) or "none"
                ))
    except (OSError, BadZipFile, ValueError) as error:
        parser.exit(1, "{}\n".format(error))

    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    columns = ["clip_id", "semtalk_zip_member", "ground_truth_zip", "ground_truth_zip_member"]
    if args.compare is not None:
        columns.append("comparison_path")
    writer.writerow(columns)
    for clip_id in sorted(released):
        row = [clip_id, released[clip_id], str(reference_archive) if references else "",
               references.get(clip_id, "")]
        if args.compare is not None:
            row.append(candidate[clip_id])
        writer.writerow(row)


if __name__ == "__main__":
    main()
