"""Ask OpenML for the records behind the YAHPO instances of the three task lists. Read only; no account, no personal data.

Usage: .venv-main/bin/python post_hoc/openml_fetch.py
Writes post_hoc/out/openml_records.json: the fields used by dataset_map.py, the URL of each record and the time of
the request (0 in the stored file). Each id is asked as a data set id and as a task id, so that the reading of the id can be checked.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from post_hoc.common import OUT, task_rows

API = "https://www.openml.org/api/v1/json"


def get(kind: str, i: str) -> dict:
    """The record of data set or task i, or {"error": ...} if OpenML has none."""
    url = f"{API}/{kind}/{i}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                d = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code == 412:  # OpenML's answer for an unknown id
                err = json.loads(e.read())["error"]
                return {"url": url, "error": f"{err['code']}: {err['message']}"}
            if attempt == 4:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(2 ** attempt)
    if kind == "data":
        x = d["data_set_description"]
        return {"url": url, "dataset_id": x["id"], "name": x["name"], "version": x["version"], "status": x.get("status"),
                "md5": x.get("md5_checksum")}
    x = d["task"]
    src = next(v["data_set"] for v in x["input"] if v["name"] == "source_data")
    return {"url": url, "task_name": x["task_name"], "task_type": x["task_type"], "dataset_id": src["data_set_id"]}


def main() -> None:
    ids = sorted({r["instance"] for r in task_rows() if r["instance"].isdigit()}, key=int)
    data, tasks = {}, {}
    for i in ids:
        data[i], tasks[i] = get("data", i), get("task", i)
    for t in list(tasks.values()):  # the data sets behind the tasks
        j = t.get("dataset_id")
        if j and j not in data:
            data[j] = get("data", j)
    out = {"requested_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "api": API, "data": data, "task": tasks}
    (OUT / "openml_records.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(len(data), "data set records,", len(tasks), "task records")


if __name__ == "__main__":
    main()
