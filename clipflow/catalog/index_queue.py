"""Durable per-content indexing state; a catalog lock owns recovery and claiming."""

from clipflow.infrastructure.sqlite import atomic_write

# Retain obsolete history, but work/report only content with a registered location.
_ACTIVE = """EXISTS(SELECT 1 FROM media_files m
    WHERE m.source_id=indexing_jobs.source_id)"""


class IndexQueue:
    """Keep attempts and completed work across worker exits, scoped to one recipe."""

    def __init__(self, connection, version):
        self.connection, self.version = connection, version

    def enqueue(self, files):
        # One deterministic location per content ID, even when the folder has copies.
        sources = {}
        for entry in files:
            if entry["status"] != "error":
                sources.setdefault(entry["source_id"], entry["path"])
        with atomic_write(self.connection):
            for source_id, path in sources.items():
                self.connection.execute(
                    """INSERT INTO indexing_jobs(source_id,analysis_version,path) VALUES (?,?,?)
                    ON CONFLICT(source_id,analysis_version) DO UPDATE SET
                        status=CASE WHEN path<>excluded.path AND status='succeeded'
                                    THEN 'pending' ELSE status END,
                        path=excluded.path""",
                    (source_id, self.version, path),
                )

            # A changed representative must not hide a surviving copy in another folder.
            self.connection.execute(
                f"""UPDATE indexing_jobs SET
                    path=(SELECT MIN(path) FROM media_files WHERE source_id=indexing_jobs.source_id),
                    status=CASE WHEN status='succeeded' THEN 'pending' ELSE status END
                WHERE analysis_version=? AND {_ACTIVE} AND NOT EXISTS(
                    SELECT 1 FROM media_files m WHERE m.path=indexing_jobs.path
                    AND m.source_id=indexing_jobs.source_id)""",
                (self.version,),
            )

    def recover(self, retry_failed):
        """Only call while holding the OS lock: a running row then belongs to a dead worker."""
        with atomic_write(self.connection):
            self.connection.execute(
                f"""UPDATE indexing_jobs SET status='pending',error=NULL,started_at=NULL,finished_at=NULL
                WHERE analysis_version=? AND {_ACTIVE} AND (status='running' OR (status='failed' AND ?))""",
                (self.version, int(retry_failed)),
            )

    def claim(self):
        with atomic_write(self.connection):
            row = self.connection.execute(
                f"SELECT job_id FROM indexing_jobs WHERE analysis_version=? AND {_ACTIVE} "
                "AND status='pending' ORDER BY job_id LIMIT 1",
                (self.version,),
            ).fetchone()
            if row is None:
                return None
            self.connection.execute(
                """UPDATE indexing_jobs SET status='running',attempts=attempts+1,error=NULL,
                analysis_id=NULL,shot_count=NULL,started_at=CURRENT_TIMESTAMP,finished_at=NULL WHERE job_id=?""",
                row,
            )
        cursor = self.connection.execute("SELECT * FROM indexing_jobs WHERE job_id=?", row)
        return dict(zip((column[0] for column in cursor.description), cursor.fetchone()))

    def finish(self, job, *, result=None, error=None):
        with atomic_write(self.connection):
            changed = self.connection.execute(
                """UPDATE indexing_jobs SET status=?,error=?,analysis_id=?,shot_count=?,finished_at=CURRENT_TIMESTAMP
                WHERE job_id=? AND status='running'""",
                ("failed" if error is not None else "succeeded", error,
                 result["analysis_id"] if result else None, len(result["shots"]) if result else None, job["job_id"]),
            ).rowcount
            if changed != 1:
                raise ValueError("Indexing job is no longer running")

    def report(self):
        cursor = self.connection.execute(
            f"SELECT * FROM indexing_jobs WHERE analysis_version=? AND {_ACTIVE} ORDER BY job_id", (self.version,)
        )
        names = [column[0] for column in cursor.description]
        jobs = [dict(zip(names, row)) for row in cursor]
        counts = dict.fromkeys(("pending", "running", "succeeded", "failed"), 0)
        for job in jobs:
            counts[job["status"]] += 1
        return {"analysis_version": self.version, "counts": counts, "jobs": jobs}
