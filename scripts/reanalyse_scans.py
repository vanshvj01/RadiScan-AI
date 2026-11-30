"""Re-run stored scans through the current pipeline.

Each scan is analysed once, at upload, and the result is stored. Scans
uploaded before the automatic clean-up step existed (20 Oct 2026) were analysed
on the raw upload: a phone photo of a film keeps the chair, the room and the
hand in its image and in its Grad-CAM maps. This script analyses them again
with today's pipeline and replaces their stored results.

    .venv\\Scripts\\activate
    python scripts\\reanalyse_scans.py            # only scans with no clean-up
    python scripts\\reanalyse_scans.py --all      # every completed scan
    python scripts\\reanalyse_scans.py --dry-run  # list what would change

Doctors' reviews and signed reports are kept: they belong to the scan, not to
the old prediction. The AI result they were written against does change, so
re-read a reviewed scan before relying on its review.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from services.api.core.tasks import _run_inference  # noqa: E402
from services.api.db import session as db_session  # noqa: E402
from services.api.db.models import Scan, ScanStatus  # noqa: E402


def needs_cleanup(scan: Scan) -> bool:
    """True when the stored result predates the clean-up step."""
    if not scan.heatmap_dir:
        return True
    return not (Path(scan.heatmap_dir) / "_enhanced.png").exists()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--all", action="store_true", help="re-run every completed scan")
    ap.add_argument("--dry-run", action="store_true", help="list scans, change nothing")
    args = ap.parse_args()

    db_session.create_tables()  # applies any pending column additions
    db = db_session.SessionLocal()
    try:
        scans = (
            db.query(Scan)
            .filter(Scan.status.in_([ScanStatus.completed, ScanStatus.failed]))
            .order_by(Scan.id)
            .all()
        )
        todo = [s for s in scans if args.all or needs_cleanup(s)]
        print(f"{len(todo)} of {len(scans)} scans to re-analyse")
        if args.dry_run or not todo:
            for s in todo:
                print(f"  scan {s.id}  {s.filename}")
            return 0

        failed = 0
        for s in todo:
            if not Path(s.stored_path).exists():
                print(f"  scan {s.id}: original upload missing, skipped")
                failed += 1
                continue
            # Old heatmaps would linger for findings no longer in the top-k.
            if s.heatmap_dir and Path(s.heatmap_dir).is_dir():
                for f in Path(s.heatmap_dir).glob("*.png"):
                    f.unlink()
            if s.prediction is not None:
                db.delete(s.prediction)  # its report goes with it
                db.commit()
            try:
                _run_inference(s.id, db)
                print(f"  scan {s.id}: done")
            except Exception as exc:  # keep going; the scan is marked failed
                print(f"  scan {s.id}: FAILED ({type(exc).__name__}: {exc})")
                failed += 1
        print(f"Finished: {len(todo) - failed} re-analysed, {failed} failed")
        return 1 if failed else 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
