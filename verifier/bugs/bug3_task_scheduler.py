"""Simple task scheduler with priority queue and worker pool."""
import heapq
import time
import threading
from collections import defaultdict

PRIORITY_HIGH = 0
PRIORITY_NORMAL = 5
PRIORITY_LOW = 10


class Task:
    def __init__(self, task_id, fn, priority=PRIORITY_NORMAL, depends_on=None):
        self.task_id = task_id
        self.fn = fn
        self.priority = priority
        self.depends_on = depends_on or []
        self.status = "pending"
        self.result = None
        self.error = None
        self.created_at = time.time()

    def __lt__(self, other):
        return self.priority < other.priority


class Scheduler:
    def __init__(self, max_workers=4):
        self.max_workers = max_workers
        self._queue = []
        self._tasks = {}
        self._completed = set()
        self._dependents = defaultdict(list)
        self._lock = threading.Lock()
        self._workers = []
        self._running = False

    def submit(self, task):
        """Submit a task for execution."""
        with self._lock:
            self._tasks[task.task_id] = task
            for dep in task.depends_on:
                self._dependents[dep].append(task.task_id)
            if not task.depends_on:
                heapq.heappush(self._queue, task)
            # BUG-A (line 46): tasks with deps where ALL deps already completed never get enqueued
            # — should check if all depends_on are in self._completed and enqueue if so

    def start(self):
        """Start worker threads."""
        self._running = True
        for i in range(self.max_workers):
            t = threading.Thread(target=self._worker_loop, daemon=True)
            t.start()
            self._workers.append(t)

    def stop(self):
        """Stop the scheduler."""
        self._running = False
        # BUG-B (line 57): doesn't join worker threads — stop() returns while workers still running

    def _worker_loop(self):
        while self._running:
            task = None
            with self._lock:
                if self._queue:
                    task = heapq.heappop(self._queue)
                    task.status = "running"
            if task is None:
                time.sleep(0.01)
                continue
            try:
                task.result = task.fn()
                task.status = "completed"
            except Exception as e:
                task.error = str(e)
                task.status = "failed"
            self._on_task_done(task)

    def _on_task_done(self, task):
        with self._lock:
            self._completed.add(task.task_id)
            for dep_id in self._dependents.get(task.task_id, []):
                dep_task = self._tasks[dep_id]
                if all(d in self._completed for d in dep_task.depends_on):
                    if dep_task.status == "failed":  # BUG-C (line 80): checks dep_task.status not the dependency's status — should check if any dep FAILED
                        continue
                    heapq.heappush(self._queue, dep_task)

    def get_status(self):
        """Return status summary."""
        with self._lock:
            counts = defaultdict(int)
            for task in self._tasks.values():
                counts[task.status] += 1
            return dict(counts)

    def wait_all(self, timeout=None):
        """Wait for all tasks to complete."""
        start = time.time()
        while True:
            with self._lock:
                if len(self._completed) == len(self._tasks):  # BUG-D (line 93): failed tasks are added to _completed too, so this returns "done" even if tasks failed
                    return True
            if timeout and (time.time() - start) > timeout:
                return False
            time.sleep(0.05)

    def get_results(self):
        """Get results of all completed tasks."""
        return {
            tid: task.result
            for tid, task in self._tasks.items()
            if task.status == "completed"
            # BUG-E (line 103): silently drops failed tasks from results — caller has no way to know tasks failed unless they check get_status() separately
        }
