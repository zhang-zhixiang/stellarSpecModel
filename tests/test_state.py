from concurrent.futures import ThreadPoolExecutor

from stellarSpecModel.download.sources import TaskItem
from stellarSpecModel.download.state import TaskQueue


def _item(i: int) -> TaskItem:
    return TaskItem(
        task_id=f"dir/spec_{i}.fits",
        url=f"https://example.org/spec_{i}.fits",
        filename=f"dir/spec_{i}.fits",
        params={"teff": 5000.0 + 100.0 * i, "logg": 4.5, "mh": 0.0},
        resolution="r50000",
        expected_size=1024,
    )


def test_upsert_preserves_done_and_tracks_retries(tmp_path):
    db = tmp_path / "download_state.sqlite3"
    with TaskQueue(db) as q:
        items = [_item(0), _item(1), _item(2)]
        q.upsert_tasks(items, "phoenix")
        assert q.summary() == {"total": 3, "done": 0, "pending": 3, "downloading": 0, "failed": 0}

        q.mark_done(items[0].task_id, raw_path="raw/dir/spec_0.fits")
        q.mark_downloading(items[1].task_id)
        q.mark_failed(items[2].task_id, "connection reset")
        q.mark_failed(items[2].task_id, "timeout")

        # Simulate crash recovery + re-upsert
        assert q.reset_interrupted() == 1
        q.upsert_tasks(items, "phoenix")
        assert q.summary() == {"total": 3, "done": 1, "pending": 1, "downloading": 0, "failed": 1}

        runnable_all = q.get_runnable()
        assert [r.task_id for r in runnable_all] == ["dir/spec_1.fits", "dir/spec_2.fits"]
        assert runnable_all[1].retries == 2
        assert "timeout" in (runnable_all[1].error or "")

        runnable_capped = q.get_runnable(max_retries=2)
        assert [r.task_id for r in runnable_capped] == ["dir/spec_1.fits"]

        q.set_meta({"source": "phoenix", "wave_frame": "vacuum"})
        assert q.get_meta()["wave_frame"] == "vacuum"


def test_task_queue_thread_safety(tmp_path):
    db = tmp_path / "state.sqlite3"
    items = [_item(i) for i in range(40)]
    with TaskQueue(db) as q:
        q.upsert_tasks(items, "bosz2024")

        def _worker(item: TaskItem):
            q.mark_downloading(item.task_id)
            q.mark_done(item.task_id, raw_path=f"raw/{item.filename}")

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_worker, items))

        assert q.summary()["done"] == 40
        assert q.get_unfinished() == []


def test_summary_scoped_to_task_ids(tmp_path):
    db = tmp_path / "scoped.sqlite3"
    items = [
        TaskItem(task_id=f"t{i}", url=f"https://example.org/{i}", filename=f"{i}.fits", params={}, resolution="r50000")
        for i in range(5)
    ]
    with TaskQueue(db) as q:
        q.upsert_tasks(items, "bosz2024")
        q.mark_done("t0", raw_path="raw/0.fits")
        q.mark_failed("t1", "timeout")
        q.mark_done("t2", raw_path="raw/2.fits")

        global_counts = q.summary()
        assert global_counts == {"total": 5, "done": 2, "pending": 2, "downloading": 0, "failed": 1}

        subset_counts = q.summary(task_ids=["t2", "t3", "t4"])
        assert subset_counts == {"total": 3, "done": 1, "pending": 2, "downloading": 0, "failed": 0}
