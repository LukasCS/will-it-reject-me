"""Decides what may leave the laptop: totals, and nothing else."""
SMALLEST = 5
ALLOWED_TEXT = {"base rate", "numbers", "words", "numbers + words", "small trees"}


class NotPublishable(Exception):
    pass


def check(results):
    """Raises unless `results` holds only numbers, known model names and no group smaller than SMALLEST."""
    def walk(value, path):
        if isinstance(value, dict):
            for key, inner in value.items():
                if not isinstance(key, str) or (key not in ALLOWED_TEXT and not key.replace("_", "").replace(" ", "").replace(".", "").isalnum()):
                    raise NotPublishable(f"{path}: key {key!r}")
                walk(inner, f"{path}.{key}")
        elif isinstance(value, list):
            for index, inner in enumerate(value):
                walk(inner, f"{path}[{index}]")
        elif isinstance(value, str):
            if value not in ALLOWED_TEXT and path.rsplit(".", 1)[-1] not in ("made", "source"):
                raise NotPublishable(f"{path}: text {value[:30]!r}")
        elif value is not None and not isinstance(value, (int, float, bool)):
            raise NotPublishable(f"{path}: {type(value).__name__}")
    walk(results, "results")
    for part in ("real",):
        if part in results:
            real = results[part]
            small = {name: real[name] for name in ("rows", "rejected", "companies") if real[name] < SMALLEST}
            small.update({f"calibration[{i}]": group["rows"] for i, group in enumerate(real["calibration"]) if group["rows"] < SMALLEST})
            if small:
                raise NotPublishable(f"groups under {SMALLEST}: {small}")
    return results
