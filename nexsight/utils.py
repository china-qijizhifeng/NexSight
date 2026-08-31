import copy
import json
import os
import time
import traceback
from concurrent import futures
from functools import partial
from typing import Any, Iterator, List

from tqdm import tqdm
from typing_extensions import Callable

__all__ = ["parallel", "print_error"]


def print_error(error_str):
    with open("error.log", "a") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {error_str}\n")


def parallel(
    dataset: List[Any],
    process_func: Callable[[Any], Any],
    threads: int | futures.ThreadPoolExecutor = 50,
    cache_file: str | None = None,
    get_key_func: Callable[[Any], Any] | None = None,
    desc: str | None = None,
    max_try: int = 3,
    sleep_time: int = 1,
) -> Iterator[Any]:
    """
    Run process_func on each item of dataset in a parallel way, equivalent to
    ```
    for data in tqdm(dataset, desc=desc):
        yield process_func(data)
    ```

    Parameters:
    - dataset: list of data.
    - process_func: process function, only return if success.
    - threads: parallel on how many threads or a ThreadPoolExecutor to use.
    - cache_file: cache output to file, jsonl format.
    - get_key_func: `key = get_key_func(data)`, for cache unique and sort.
    - desc: desc of tqdm, if none, use process_func's name.
    - max_try: max of try as process_func may failure.
    - sleep_time: sleep time between each try, default is 1 second.

    Returns:
    - iterator of processed data
    """
    cached = {}
    if cache_file:
        if os.path.exists(cache_file):
            for line in open(cache_file):
                data = json.loads(line)
                if data["finish"] and data["key"] not in cached:
                    cached[data["key"]] = data
            with open(cache_file, "w") as f:
                for _, data in cached.items():
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")
            print(f"Load #{len(cached)} results from {cache_file}")
        elif os.path.dirname(cache_file):
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)

    collection = []
    for i, data in enumerate(dataset):
        if get_key_func is None:
            key = i
        else:
            key = get_key_func(data)
        if key in cached:
            collection.append(cached[key])
        else:
            collection.append({"input": data, "key": key, "finish": False})
    collection.sort(key=lambda data: data["key"])
    print(
        f"#{len([x for x in collection if not x['finish']])} examples need to process."
    )

    def processor(data):
        if not data["finish"]:
            ntry = 0
            while ntry < max_try:
                ntry += 1
                try:
                    result = process_func(copy.deepcopy(data["input"]))
                    if result is not None:
                        data["output"] = result
                        break
                except:
                    time.sleep(sleep_time)

                    print_error(traceback.format_exc())
            data["finish"] = data.get("output") is not None
        return data

    if desc is None:
        desc = process_func.__name__

    # A single worker should be truly serial. Besides avoiding unnecessary
    # executor overhead, this keeps clients and event-loop-backed tools on the
    # caller thread and makes Ctrl-C able to interrupt the active sample.
    if isinstance(threads, int) and threads == 1:
        failure_count = 0
        with tqdm(total=len(dataset), ncols=0, desc=desc) as pbar:
            for item in collection:
                data = processor(item)
                if cache_file:
                    with open(cache_file, "a") as f:
                        f.write(json.dumps(data, ensure_ascii=False) + "\n")
                if not data["finish"]:
                    failure_count += 1
                    pbar.set_description(f"{desc} (fail {failure_count})", refresh=True)
                pbar.update()
                yield data.get("output")

        if cache_file and os.path.exists(cache_file) and failure_count == 0:
            os.remove(cache_file)
        return

    if isinstance(threads, int):
        executor = futures.ThreadPoolExecutor(threads)
    else:
        assert isinstance(threads, futures.ThreadPoolExecutor)
        executor = threads

    with tqdm(total=len(dataset), ncols=0, desc=desc) as pbar:
        process_futures = [executor.submit(processor, data) for data in collection]
        failure_count = 0
        for future in futures.as_completed(process_futures):
            data = future.result()
            if cache_file:
                with open(cache_file, "a") as f:
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")
            if not data["finish"]:
                failure_count += 1
                pbar.set_description(f"{desc} (fail {failure_count})", refresh=True)
            pbar.update()
            yield data.get("output")

    if not isinstance(threads, futures.ThreadPoolExecutor):
        executor.shutdown()

    if cache_file and os.path.exists(cache_file) and failure_count == 0:
        os.remove(cache_file)


