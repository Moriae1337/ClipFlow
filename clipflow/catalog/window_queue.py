"""Persist window evidence and round-robin dispatch order, with one SQLite writer."""

import json

from clipflow.catalog.index_queue import _ACTIVE, IndexQueue
from clipflow.catalog.payloads import encode_json
from clipflow.infrastructure.sqlite import atomic_write


def _rows(cursor):
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


class WindowQueue(IndexQueue):
    def prepare(self, job, *, signature, frame_count, fps, window_frames, recipe):
        with atomic_write(self.connection):
            self.connection.execute(
                "INSERT OR IGNORE INTO window_manifests VALUES (?,?,?,?,?,?)",
                (job["job_id"], encode_json(signature), frame_count, fps, window_frames, encode_json(recipe)),
            )
            self.connection.execute("UPDATE window_manifests SET signature_json=? WHERE job_id=?",
                                    (encode_json(signature), job["job_id"]))
            saved = self.connection.execute(
                "SELECT frame_count,fps,window_frames FROM window_manifests WHERE job_id=?", (job["job_id"],)
            ).fetchone()
            if saved[:2] != (frame_count, fps):
                raise ValueError("Changed source frame clock")
            for start in range(0, frame_count, saved[2]):
                self.connection.execute(
                    "INSERT OR IGNORE INTO window_tasks(job_id,start_frame,end_frame) VALUES (?,?,?)",
                    (job["job_id"], start, min(frame_count, start + saved[2])),
                )

    def start_parent(self, job_id):
        self.connection.execute(
            """UPDATE indexing_jobs SET attempts=attempts+(status<>'running'),status='running',error=NULL,
            started_at=COALESCE(started_at,CURRENT_TIMESTAMP),finished_at=NULL WHERE job_id=?""", (job_id,)
        )

    def recover(self, retry_failed):
        super().recover(retry_failed)
        with atomic_write(self.connection):
            self.connection.execute(
                f"""UPDATE window_tasks SET status='pending',error=NULL,result_json=NULL
                WHERE job_id IN (SELECT job_id FROM indexing_jobs WHERE analysis_version=? AND {_ACTIVE})
                AND (status='running' OR (status='failed' AND ?))""", (self.version, int(retry_failed))
            )

    def claim(self, busy=()):
        with atomic_write(self.connection):
            base = f"""SELECT w.window_id,w.job_id,w.start_frame,w.end_frame,w.attempts,
                indexing_jobs.path,indexing_jobs.source_id,m.signature_json,m.frame_count,m.fps
                FROM window_tasks w JOIN indexing_jobs USING(job_id) JOIN window_manifests m USING(job_id)
                WHERE analysis_version=? AND {_ACTIVE} AND w.status='pending'
                AND indexing_jobs.status IN ('pending','running')"""
            order = " ORDER BY last_dispatch,indexing_jobs.job_id,w.start_frame LIMIT 1"
            rows = []
            if busy:
                rows = _rows(self.connection.execute(
                    base + f" AND indexing_jobs.job_id NOT IN ({','.join('?' for _ in busy)})" + order,
                    (self.version, *busy),
                ))
            if not rows:
                rows = _rows(self.connection.execute(base + order, (self.version,)))
            if not rows:
                return None
            job = rows[0]
            self.start_parent(job["job_id"])
            self.connection.execute(
                "UPDATE indexing_jobs SET last_dispatch=(SELECT MAX(last_dispatch)+1 FROM indexing_jobs) WHERE job_id=?",
                (job["job_id"],),
            )
            self.connection.execute(
                "UPDATE window_tasks SET status='running',attempts=attempts+1 WHERE window_id=?", (job["window_id"],)
            )
        job.update(signature=json.loads(job.pop("signature_json")), status="running", attempts=job["attempts"] + 1)
        return job

    def finish_window(self, job, *, result=None, error=None):
        with atomic_write(self.connection):
            changed = self.connection.execute(
                """UPDATE window_tasks SET status=?,error=?,result_json=? WHERE window_id=? AND status='running'""",
                ("failed" if error is not None else "succeeded", error,
                 encode_json(result) if result is not None else None, job["window_id"]),
            ).rowcount
            if changed != 1:
                raise ValueError("Window is no longer running")

    def terminal(self):
        return _rows(self.connection.execute(
            f"""SELECT indexing_jobs.* FROM indexing_jobs JOIN window_manifests USING(job_id)
            WHERE analysis_version=? AND {_ACTIVE} AND status IN ('pending','running')
            AND NOT EXISTS(SELECT 1 FROM window_tasks w WHERE w.job_id=indexing_jobs.job_id
                           AND w.status IN ('pending','running'))""", (self.version,)
        ))

    def evidence(self, job_id):
        return _rows(self.connection.execute(
            "SELECT * FROM window_tasks WHERE job_id=? ORDER BY start_frame", (job_id,)
        ))

    def report(self):
        report = super().report()
        windows = _rows(self.connection.execute(
            f"""SELECT w.window_id,w.job_id,w.start_frame,w.end_frame,w.status,w.attempts,w.error
            FROM window_tasks w JOIN indexing_jobs USING(job_id)
            WHERE analysis_version=? AND {_ACTIVE} ORDER BY indexing_jobs.job_id,w.start_frame""", (self.version,)
        ))
        report["window_counts"] = dict.fromkeys(("pending", "running", "succeeded", "failed"), 0)
        for window in windows:
            report["window_counts"][window["status"]] += 1
        return {**report, "windows": windows}
